"""Measure a fixed five-epoch learning curve on the frozen M6.1 Mac sample."""

import argparse
from dataclasses import asdict
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from src.data.loaders import load_annotations, load_development
from src.data.pipeline import sha256, write_json
from src.eval.gate_f_preflight import ReplayWindow
from src.eval.reference_runs import RunLimits, RunResources
from src.models.base import iter_timestamp_group_batches, timestamp_group_boundaries
from src.models.history import HistoryReplay
from src.models.reference_training import ReferenceDetector, ReferenceSchedule, _optimizer
from tools.m6_mac_pilot import SEED, make_plan, validate_checkpoint

CHECKPOINT_EPOCHS = (1, 3, 5)
LIMITS = RunLimits(21_600, 8_192, 512, 15_360)
OVERNIGHT_LIMITS = RunLimits(43_200, 8_192, 512, 15_360)
EXTENDED_TRAIN_TARGETS = 50_000
EXTENDED_VAL_TARGETS = 5_000
RECALL_CUTOFFS = (25, 50, 100, 250)


def compact_validation_windows(val, labels, original_windows):
    """Preserve every labeled event and sample background without splitting timestamps."""
    boundaries = timestamp_group_boundaries(val)
    positive, background = [], []
    for lo, hi in original_windows:
        first, last = np.searchsorted(boundaries, [lo, hi])
        for begin, end in zip(boundaries[first:last], boundaries[first + 1:last + 1]):
            window = (int(begin), int(end))
            destination = positive if labels.iloc[begin:end].any() else background
            destination.append(window)
    count = sum(hi - lo for lo, hi in positive)
    for i in np.random.default_rng(SEED + 2).permutation(len(background)):
        lo, hi = background[i]
        if count + hi - lo <= 1_000:
            positive.append((lo, hi))
            count += hi - lo
        if count == 1_000:
            return sorted(positive)
    raise ValueError("Could not select exactly 1,000 whole-group validation events")


def expanded_validation_windows(val, annotations, plan):
    sizes = [len(batch) for batch in iter_timestamp_group_batches(
        val, batch_size=32, validate=False
    )]
    ends = np.cumsum(sizes).tolist()
    windows = list(zip([0, *ends[:-1]], ends))
    original = {tuple(window) for window in plan["validation_windows"]}
    background = [i for i, (lo, hi) in enumerate(windows)
                  if (lo, hi) not in original and not annotations.label.iloc[lo:hi].any()]
    selected = set(original)
    count = plan["validation_targets"]
    for i in np.random.default_rng(SEED + 1).permutation(background):
        lo, hi = windows[i]
        if count + hi - lo <= EXTENDED_VAL_TARGETS:
            selected.add((lo, hi))
            count += hi - lo
        if count == EXTENDED_VAL_TARGETS:
            break
    if count != EXTENDED_VAL_TARGETS:
        raise ValueError("Could not extend validation to exactly 5,000 whole-group events")
    return sorted(selected)


def extend_training_plan(parts, annotations, plan, plan_path, requested_targets):
    start, _ = plan["train_offsets"]
    stamps = parts["train"].timestamp
    last = start + requested_targets - 1
    if last >= len(stamps):
        raise ValueError("The verified training split is too short for the requested targets")
    stop = int(stamps.searchsorted(stamps.iloc[last], side="right"))
    val = parts["val"]
    ordered = (compact_validation_windows(val, annotations.label, plan["validation_windows"])
               if requested_targets == 10_000 else expanded_validation_windows(val, annotations, plan))
    rows = [i for lo, hi in ordered for i in range(lo, hi)]
    return {
        **plan,
        "validation_windows": [list(window) for window in ordered],
        "validation_event_idx": val.event_idx.iloc[rows].tolist(),
        "validation_targets": len(rows),
        "purpose": f"fixed-settings {requested_targets // 1000}K diagnostic learning curve",
        "requested_train_targets": requested_targets,
        "epochs": 5,
        "checkpoint_epochs": list(CHECKPOINT_EPOCHS),
        "train_offsets": [start, stop],
        "train_targets": stop - start,
        "base_plan_sha256": sha256(plan_path),
        "curve_runner_sha256": sha256(Path(__file__)),
    }


def load_frozen_plan(prepared, plan_path):
    parts = load_development(prepared)
    annotations = load_annotations(prepared, "val")
    plan = make_plan(parts, annotations)
    if plan != json.loads(plan_path.read_text()):
        raise ValueError("Frozen 25K data plan changed")
    return parts, annotations, plan


def recall_at_cutoffs(scores_file, annotations):
    with np.load(scores_file) as scored:
        ids, scores = scored["event_idx"], scored["scores"]
    labels = annotations.set_index("event_idx").loc[ids, "label"].to_numpy()
    order = np.lexsort((ids, -scores))
    positives = int(labels.sum())
    results = {"validation_positives": positives}
    for cutoff in RECALL_CUTOFFS:
        hits = int(labels[order[:cutoff]].sum())
        results[f"recall_at_{cutoff}"] = hits / positives
        results[f"positives_in_top_{cutoff}"] = hits
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--reference-for", type=Path,
                        help="Fit the reference paired to a completed proposed run directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-50k", action="store_true",
                      help="Write a frozen 50K plan to --output without starting training")
    mode.add_argument("--prepare-10k", action="store_true",
                      help="Write a frozen 10K plan to --output without starting training")
    mode.add_argument("--extended-plan", type=Path, help="Run a previously frozen size plan")
    args = parser.parse_args()

    if args.reference_for and (args.prepare_50k or args.prepare_10k):
        parser.error("--reference-for is only available when running")
    variant = "reference" if args.reference_for else "proposed"

    if args.prepare_50k or args.prepare_10k:
        if args.output.exists():
            raise FileExistsError(args.output)
        parts, annotations, plan = load_frozen_plan(args.prepared, args.plan)
        requested = 10_000 if args.prepare_10k else EXTENDED_TRAIN_TARGETS
        extended = extend_training_plan(parts, annotations, plan, args.plan, requested)
        write_json(args.output, extended)
        print(f"Prepared {extended['train_targets']} training targets and "
              f"{extended['validation_targets']} validation targets")
        return

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    epochs = []
    result = {"status": "failed", "epochs": epochs, "platform": platform.platform(),
              "torch": str(torch.__version__)}
    size_plan = json.loads(args.extended_plan.read_text()) if args.extended_plan else None
    requested = size_plan.get("requested_train_targets", EXTENDED_TRAIN_TARGETS) if size_plan else None
    if size_plan and requested not in (10_000, EXTENDED_TRAIN_TARGETS):
        raise ValueError("Expected a frozen 10K or 50K plan")
    limits = OVERNIGHT_LIMITS if requested == EXTENDED_TRAIN_TARGETS else LIMITS
    with RunResources(args.output, "cpu", limits) as resources:
        try:
            started = perf_counter()
            parts, annotations, plan = load_frozen_plan(args.prepared, args.plan)
            frozen_path = args.plan
            matched = None
            if args.reference_for:
                matched = json.loads((args.reference_for / "run_plan.json").read_text())
                completed = json.loads((args.reference_for / "summary.json").read_text())
                if completed["status"] != "completed":
                    raise ValueError("Matched proposed run must have completed")
            if args.extended_plan:
                plan = extend_training_plan(parts, annotations, plan, args.plan, requested)
                frozen_path = args.extended_plan
                if matched:
                    prior = matched["provenance"]
                    if prior["replay_plan"] != size_plan or prior["frozen_plan_sha256"] != sha256(frozen_path):
                        raise ValueError("Matched proposed run used a different frozen plan")
                    plan["curve_runner_sha256"] = prior["runner_sha256"]
                    if "requested_train_targets" not in size_plan:
                        plan.pop("requested_train_targets")
                if plan != size_plan:
                    raise ValueError("Frozen size plan changed")
            provenance = {"frozen_plan_sha256": sha256(frozen_path),
                          "runner_sha256": sha256(Path(__file__)), "replay_plan": plan}
            detector = ReferenceDetector(
                ReferenceSchedule(5, CHECKPOINT_EPOCHS), variant=variant,
                model_seed=SEED, provenance=provenance, guard=resources.check,
            )
            if matched:
                expected_config = {**matched["config"], "aux_weight": 0.0}
                proposed_variant = expected_config.pop("variant", None)
                reference_config = json.loads(json.dumps(detector.get_config()))
                if proposed_variant != "proposed" or reference_config != expected_config:
                    raise ValueError("Reference configuration differs from its proposed counterpart")
            replay = HistoryReplay(parts["warmup"], parts["train"], config=detector.history_config)
            detector.preparation = replay.preparation
            detector.model = detector._new_model(replay.categories).train()
            optimizer = _optimizer(detector.model)
            sampler = detector._training_sampler(replay)
            start, stop = plan["train_offsets"]
            warmup_count = len(parts["warmup"])
            window = ReplayWindow(replay, warmup_count + start, warmup_count + stop, resources.check)
            write_json(args.output / "run_plan.json", {
                "provenance": provenance, "config": detector.get_config(),
                "purpose": "fixed-settings diagnostic learning curve",
                "limits": asdict(limits),
            })
            result["setup_seconds"] = perf_counter() - started
            for epoch in range(1, detector.schedule.epochs + 1):
                print(f"Training epoch {epoch}", flush=True)
                started = perf_counter()
                stats = detector._fit_epoch(window, sampler, optimizer, epoch)
                row = {"epoch": epoch, "training_wall_seconds": perf_counter() - started,
                       "training_prefix_seconds": window.prefix_seconds, "training": stats}
                if stats["targets"] != plan["train_targets"]:
                    raise RuntimeError(f"Incomplete fit at epoch {epoch}")
                if bool(stats["auxiliary_targets"]) != (variant == "proposed"):
                    raise RuntimeError(f"Unexpected auxiliary supervision at epoch {epoch}")
                detector.epoch = epoch
                epoch_output = args.output / f"epoch_{epoch}"
                write_json(epoch_output / "training_audit.json",
                           detector.training_audits[-1].summary())
                resources.check_artifacts()
                epochs.append(row)
                write_json(args.output / "progress.json", epochs)
                if epoch not in CHECKPOINT_EPOCHS:
                    continue
                print(f"Validating epoch {epoch}", flush=True)
                checkpoint = epoch_output / "checkpoint.pt"
                torch.save(detector.checkpoint(), checkpoint)
                row["checkpoint_sha256"] = sha256(checkpoint)
                resources.check_artifacts()
                row.update(validate_checkpoint(parts, annotations, plan, checkpoint,
                                               epoch_output, resources))
                row.update(recall_at_cutoffs(epoch_output / "validation_scores.npz", annotations))
                write_json(args.output / "progress.json", epochs)
                print(json.dumps(row), flush=True)
            result["status"] = "completed"
        except Exception as exc:
            result["failure"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            result["resources"] = resources.metrics()
            write_json(args.output / "summary.json", result)


if __name__ == "__main__":
    main()

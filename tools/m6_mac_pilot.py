"""Prepare or run the M6.1 one-epoch Mac diagnostic on CERT development data."""

import argparse
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import torch

from src.data.loaders import load_annotations, load_development
from src.data.pipeline import sha256, write_json
from src.eval.gate_f_preflight import ReplayWindow
from src.eval.reference_runs import RunLimits, RunResources
from src.models.base import iter_timestamp_group_batches
from src.models.history import HistoryReplay
from src.models.reference_training import ReferenceDetector, ReferenceSchedule, _optimizer

SEED = 42
TRAIN_START = 912_664
TRAIN_TARGET = 25_000
VAL_TARGET = 2_500


def make_plan(parts, annotations):
    train, val = parts["train"], parts["val"]
    if (not np.array_equal(val.event_idx, annotations.event_idx)
            or annotations.attrs["preparation"] != val.attrs["preparation"]):
        raise ValueError("Validation annotations do not match the prepared events")
    stamps = train.timestamp
    if stamps.iloc[TRAIN_START - 1] >= stamps.iloc[TRAIN_START]:
        raise ValueError("Training start must be a complete timestamp boundary")
    stop = int(stamps.searchsorted(stamps.iloc[TRAIN_START + TRAIN_TARGET - 1], side="right"))

    # Partition validation chronologically into disjoint short, whole-group blocks.
    sizes = [len(batch) for batch in iter_timestamp_group_batches(val, batch_size=32, validate=False)]
    ends = np.cumsum(sizes).tolist()
    starts = [0, *ends[:-1]]
    memberships = annotations.incident_ids.tolist()
    incident_blocks = {}
    for row, incidents in enumerate(memberships):
        for incident in incidents:
            incident_blocks.setdefault(incident, []).append(row)

    rng = np.random.default_rng(SEED)
    chosen = set()
    count = 0
    # Allocate up to half the rows to incident windows. Use a central positive
    # per incident to spread coverage rather than following the largest incident.
    for incident in rng.permutation(sorted(incident_blocks)):
        rows = incident_blocks[incident]
        block = int(np.searchsorted(ends, rows[len(rows) // 2], side="right"))
        if block not in chosen and count + sizes[block] <= VAL_TARGET // 2:
            chosen.add(block)
            count += sizes[block]

    background = [i for i, (lo, hi) in enumerate(zip(starts, ends))
                  if not any(len(ids) for ids in memberships[lo:hi])]
    for item in rng.permutation(background):
        block = int(item)
        if count + sizes[block] <= VAL_TARGET:
            chosen.add(block)
            count += sizes[block]
        if count == VAL_TARGET:
            break

    windows = [[starts[i], ends[i]] for i in sorted(chosen)]
    rows = [i for lo, hi in windows for i in range(lo, hi)]
    selected = [memberships[i] for i in rows]
    positives = sum(bool(len(ids)) for ids in selected)
    incidents = {incident for ids in selected for incident in ids}
    if len(rows) < 2_450 or not 0 < positives < len(rows) or len(incidents) < 5:
        raise ValueError("Validation sample lacks the planned size or incident coverage")

    return {
        "purpose": "one-epoch diagnostic only", "seed": SEED, "epochs": 1,
        "variant": "proposed", "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True).strip(),
        "runner_sha256": sha256(Path(__file__)),
        "preparation": val.attrs["preparation"],
        "train_offsets": [TRAIN_START, stop], "train_targets": stop - TRAIN_START,
        "validation_windows": windows, "validation_event_idx": val.event_idx.iloc[rows].tolist(),
        "validation_targets": len(rows), "positive_events": positives,
        "distinct_incidents": len(incidents),
    }


def fit_checkpoint(parts, plan, output, resources):
    started = perf_counter()
    warmup, train = parts["warmup"], parts["train"]
    detector = ReferenceDetector(ReferenceSchedule(1, (1,)), variant="proposed",
                                 model_seed=SEED, provenance=plan, guard=resources.check)
    replay = HistoryReplay(warmup, train, config=detector.history_config)
    detector.preparation = replay.preparation
    detector.model = detector._new_model(replay.categories)
    index_seconds = perf_counter() - started
    start, stop = plan["train_offsets"]
    window = ReplayWindow(replay, len(warmup) + start, len(warmup) + stop, resources.check)
    started = perf_counter()
    stats = detector._fit_epoch(window, detector._training_sampler(replay),
                                _optimizer(detector.model), 1)
    fit_seconds = perf_counter() - started
    if stats["targets"] != plan["train_targets"] or not stats["auxiliary_targets"]:
        raise RuntimeError("Incomplete proposed fit or missing auxiliary supervision")
    detector.epoch = 1
    checkpoint = output / "epoch_1.pt"
    torch.save(detector.checkpoint(), checkpoint)
    resources.check_artifacts()
    write_json(output / "training_audit.json", detector.training_audits[0].summary())
    return checkpoint, {"training_index_seconds": index_seconds, "training_wall_seconds": fit_seconds,
                        "training_prefix_seconds": window.prefix_seconds, "training": stats,
                        "checkpoint_sha256": sha256(checkpoint)}


def validate_checkpoint(parts, annotations, plan, checkpoint, output, resources):
    started = perf_counter()
    detector = ReferenceDetector.restore(
        torch.load(checkpoint, map_location="cpu", weights_only=True), guard=resources.check,
    )
    val = parts["val"]
    detector.bind_replay(parts["warmup"], parts["train"], val)
    detector.update_state(parts["warmup"])
    detector.update_state(parts["train"])
    last = 0
    scores = []
    rows = []
    for start, stop in plan["validation_windows"]:
        if start > last:
            detector.update_state(val.iloc[last:start])
        scores.extend(detector.score_and_update(val.iloc[start:stop]))
        rows.extend(range(start, stop))
        last = stop
    ids = val.event_idx.iloc[rows].tolist()
    if ids != plan["validation_event_idx"] or len(scores) != len(ids) or not np.isfinite(scores).all():
        raise RuntimeError("Validation scores do not match the frozen sample")
    labels = [bool(len(ids)) for ids in annotations.incident_ids.iloc[rows]]
    np.savez(output / "validation_scores.npz", event_idx=ids, scores=scores)
    resources.check_artifacts()
    return {"validation_seconds": perf_counter() - started, "ap": average_precision_score(labels, scores),
            "auroc": roc_auc_score(labels, scores), "positive_fraction": sum(labels) / len(labels)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "run"))
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.phase == "run" and args.output is None:
        parser.error("run requires a fresh --output directory")
    if args.phase == "prepare":
        if args.plan.exists():
            raise FileExistsError(args.plan)
        parts = load_development(args.prepared)
        annotations = load_annotations(args.prepared, "val")
        write_json(args.plan, make_plan(parts, annotations))
        return

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    limits = RunLimits(7_200, 8_192, 512, 15_360)
    result = {"status": "failed", "platform": platform.platform(), "torch": str(torch.__version__)}
    with RunResources(args.output, "cpu", limits) as resources:
        try:
            started = perf_counter()
            parts = load_development(args.prepared)
            annotations = load_annotations(args.prepared, "val")
            plan = make_plan(parts, annotations)
            if plan != json.loads(args.plan.read_text()):
                raise ValueError("Frozen plan differs from the current data or setup")
            result["setup_seconds"] = perf_counter() - started
            write_json(args.output / "run_plan.json", plan)
            checkpoint, training = fit_checkpoint(parts, plan, args.output, resources)
            result.update(training)
            result.update(validate_checkpoint(parts, annotations, plan, checkpoint, args.output, resources))
            result["status"] = "completed"
        except Exception as exc:
            result["failure"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            result["resources"] = resources.metrics()
            write_json(args.output / "summary.json", result)


if __name__ == "__main__":
    main()

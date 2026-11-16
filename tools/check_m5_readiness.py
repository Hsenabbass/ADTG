"""Run the bounded 5.6 mechanics check on training observations only.

Run from the repository root with python -m tools.check_m5_readiness.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
import torch

from src.data.loaders import load_events
from src.data.pipeline import sha256, write_json
from src.eval.gate_f_preflight import ReplayWindow, _block_at, _weights_digest
from src.eval.reference_runs import RunLimits, RunResources
from src.models.base import iter_timestamp_group_batches
from src.models.contrasts import ContrastSampler
from src.models.history import HistoryReplay
from src.models.reference_training import ReferenceDetector, ReferenceSchedule, _optimizer

VARIANTS = ("reference", "proposed")
LIMITS = RunLimits(900, 8192, 512, 15360)


def fit_pair(replay, window, output, resources, provenance):
    results = {}
    for variant in VARIANTS:
        detector = ReferenceDetector(ReferenceSchedule(1, (1,)), variant=variant,
                                     provenance=provenance, guard=resources.check)
        detector.preparation = replay.preparation
        detector.model = detector._new_model(replay.categories)
        initial = _weights_digest(detector.model.state_dict())
        stats = detector._fit_epoch(window, detector._training_sampler(replay),
                                    _optimizer(detector.model), 1)
        if (stats["targets"] != window.stop - window.start or stats["optimizer_steps"] != 1
                or (variant == "proposed" and not stats["auxiliary_targets"])):
            raise RuntimeError(f"Incomplete {variant} fit or missing auxiliary supervision")
        detector.epoch = 1
        checkpoint = output / f"{variant}.pt"
        torch.save(detector.checkpoint(), checkpoint)
        resources.check_artifacts()
        audit = detector.training_audits[0].summary()
        write_json(output / f"{variant}_audit.json", audit)
        results[variant] = {
            "initial_weights": initial, "checkpoint_sha256": sha256(checkpoint),
            "stats": stats, "config": detector.get_config(),
            "event_plan": audit["event_plan_sha256"], "steps": audit["optimizer_steps_sha256"],
        }

    for key in ("initial_weights", "event_plan", "steps"):
        if results["reference"][key] != results["proposed"][key]:
            raise RuntimeError(f"Matched pair differs in {key}")
    return results


def audit_shuffle(replay, window, resources):
    window.reset()
    sampler = ContrastSampler(replay)
    totals, failures = Counter(), Counter()
    while group := window.next_group():
        for event in group:
            resources.check()
            plan = sampler.event_plan(event, epoch=1)
            controls = sampler.controls(plan)
            relation = event.relation
            totals[relation, "targets"] += 1
            totals[relation, "target_failures"] += not controls.shuffle_available
            totals[relation, "auxiliary_eligible"] += controls.auxiliary_eligible
            for path, candidate in controls.shuffled_paths:
                totals[relation, path] += 1
                if candidate.input is None:
                    failures[relation, path, candidate.search.outcome] += 1
        window.commit()
    return {
        "counts": [[*key, count] for key, count in sorted(totals.items())],
        "failures": [[*key, count] for key, count in sorted(failures.items())],
    }


def score_pair(replay, warmup, train, score_start, score_stop, output, phase, resources, fits):
    target = train.iloc[score_start:score_stop]
    results = {}
    for variant in VARIANTS:
        started = perf_counter()
        checkpoint = output / f"{variant}.pt"
        if sha256(checkpoint) != fits[variant]["checkpoint_sha256"]:
            raise RuntimeError(f"{variant} checkpoint identity changed")
        detector = ReferenceDetector.restore(
            torch.load(checkpoint, map_location="cpu", weights_only=True), guard=resources.check,
        )
        if replay.preparation != detector.preparation or replay.categories != detector.model.vocabularies:
            raise RuntimeError("Checkpoint and replay preparation differ")
        # Restrict this mechanics check to later training rows. The production
        # score-and-update path still checks the exact indexed input and prefix.
        detector.replay = replay
        detector.scoring_split = "train"
        detector.reset_state()
        detector.update_state(warmup)
        detector.update_state(train.iloc[:score_start])
        replay_seconds = perf_counter() - started
        started = perf_counter()
        scores = np.concatenate([
            detector.score_and_update(batch)
            for batch in iter_timestamp_group_batches(target, batch_size=32, validate=False)
        ])
        expected_end = len(warmup) + score_stop
        if (len(scores) != len(target) or not np.isfinite(scores).all()
                or replay.committed != expected_end):
            raise RuntimeError(f"Incomplete {variant} scores or replay")
        seconds = perf_counter() - started
        path = output / f"{phase}_{variant}_scores.npz"
        np.savez(path, event_idx=target.event_idx.to_numpy(), scores=scores)
        resources.check_artifacts()
        results[variant] = {"targets": len(scores), "prefix_seconds": replay_seconds,
                            "score_seconds": seconds, "scores_sha256": sha256(path)}
        if phase == "restore":
            with np.load(output / f"fit_{variant}_scores.npz") as expected:
                np.testing.assert_array_equal(target.event_idx.to_numpy(), expected["event_idx"])
                np.testing.assert_array_equal(scores, expected["scores"])
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "restore"))
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.phase == "fit":
        args.output.mkdir(parents=True, exist_ok=False)
    status = args.output / f"{args.phase}_summary.json"
    if status.exists():
        raise FileExistsError(status)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    result = {"status": "failed"}
    with RunResources(args.output, "cpu", LIMITS) as resources:
        try:
            started = perf_counter()
            warmup, train = (load_events(args.prepared, split, dataset="full")
                             for split in ("warmup", "train"))
            replay = HistoryReplay(warmup, train)
            start, stop = _block_at(train, 256, 50)
            score_stop = int(train.timestamp.searchsorted(train.timestamp.iloc[stop + 255], side="right"))
            result.update(preparation=replay.preparation, train_window=[start, stop],
                          score_window=[stop, score_stop], load_index_seconds=perf_counter() - started)
            if args.phase == "fit":
                provenance = {
                    "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    "runner_sha256": sha256(Path(__file__)), "torch": str(torch.__version__),
                    **{key: result[key] for key in ("preparation", "train_window", "score_window")},
                }
                window = ReplayWindow(replay, len(warmup) + start, len(warmup) + stop, resources.check)
                result["fits"] = fit_pair(replay, window, args.output, resources, provenance)
                result["strict_shuffle"] = audit_shuffle(replay, window, resources)
            else:
                original = json.loads((args.output / "fit_summary.json").read_text())
                if original["status"] != "completed" or any(
                    original[key] != result[key] for key in ("preparation", "train_window", "score_window")
                ):
                    raise RuntimeError("Restore workload differs from the completed fit")
            fits = result["fits"] if args.phase == "fit" else original["fits"]
            result["scoring"] = score_pair(replay, warmup, train, stop, score_stop, args.output,
                                           args.phase, resources, fits)
            result["status"] = "completed"
        except Exception as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            result["resources"] = resources.metrics()
            write_json(status, result)


if __name__ == "__main__":
    main()

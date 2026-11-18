"""Training-only Gate F measurements. No annotations or validation are loaded."""

import argparse
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
from platform import platform, python_version
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from src.data.loaders import load_events
from src.data.pipeline import write_json
from src.eval.reference_runs import RunLimits, RunResources
from src.models import reference
from src.models.contrasts import ContrastSampler, Coverage
from src.models.history import HistoryReplay
from src.models.history_inputs import ModelInput
from src.models.reference_training import ReferenceDetector, ReferenceSchedule, _optimizer, synchronize

SEED = 42
EPOCH = 1
POSITIONS = (5, 50, 95)


class Timings(Counter):
    def wrap(self, name, function):
        def timed(*args, **kwargs):
            started = perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                self[name] += perf_counter() - started

        return timed


def _block_at(train, block_size, percent):
    """Find the greedy whole-group block containing the requested train ordinal."""
    timestamps = train.timestamp.array.asi8
    boundaries = np.r_[0, np.flatnonzero(timestamps[1:] != timestamps[:-1]) + 1, len(train)]
    wanted = len(train) * percent // 100
    start = previous = 0
    for end in boundaries[1:]:
        if previous > start and end - start > block_size:
            if previous > wanted:
                return start, previous
            start = previous
        previous = int(end)
    return start, previous


class ReplayWindow:
    """Expose one optimizer block after committing its full observed prefix."""

    def __init__(self, replay, start, stop, guard):
        self.replay, self.start, self.stop, self.guard = replay, start, stop, guard
        self.prefix_seconds = 0.0

    def reset(self):
        started = perf_counter()
        self.replay.reset()
        while self.replay.committed < self.start:
            self.replay.commit()
            if self.replay.committed % 1024 < 16:
                self.guard()
        if self.replay.committed != self.start:
            raise ValueError("Window must start on a whole timestamp group")
        self.prefix_seconds = perf_counter() - started

    def next_group(self):
        if self.replay.committed == self.stop:
            return ()
        group = self.replay.next_group()
        if not group or group[-1].event_idx >= self.stop:
            raise ValueError("Window must end after a whole timestamp group")
        return group

    def commit(self):
        self.replay.commit()


def _weights_digest(weights):
    digest = sha256()
    for name, value in weights.items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def _profile_variant(replay, window, device, variant, output, resources, *, single_block=True):
    schedule = ReferenceSchedule(1, (1,))
    detector = ReferenceDetector(schedule, device=device, variant=variant, guard=resources.check)
    detector.preparation = replay.preparation
    initial = detector._new_model(replay.categories)
    initial_digest = _weights_digest(initial.state_dict())
    sampler = ContrastSampler(replay, config=detector.sampler_config)
    started = perf_counter()
    window.reset()
    warm_window = ReplayWindow(replay, window.start, window.next_group()[-1].event_idx + 1,
                               resources.check)
    detector.model = detector._new_model(replay.categories).to(device).train()
    detector._fit_epoch(warm_window, sampler, _optimizer(detector.model), EPOCH)
    detector.training_audits.clear()
    warmup_seconds = perf_counter() - started
    detector.model = initial.to(device).train()
    synchronize(detector.device)
    optimizer = _optimizer(detector.model)
    times = Timings()
    sampler.event_plan = times.wrap("event_retrieval_and_contrasts", sampler.event_plan)
    sampler.controls = times.wrap("donor_search_and_retrieval", sampler.controls)
    window.commit = times.wrap("group_commit", replay.commit)
    with (patch.object(reference, "_tensor", times.wrap("tensor_packing_and_upload", reference._tensor)),
          patch.object(reference, "_flatten", times.wrap("tensor_packing_and_upload", reference._flatten))):
        stats = detector._fit_epoch(window, sampler, optimizer, EPOCH)
        replay_seconds = window.prefix_seconds
        if (stats["targets"] != window.stop - window.start
                or (single_block and stats["optimizer_steps"] != 1)):
            raise RuntimeError(f"Incomplete training window: {stats}")
        audit = detector.training_audits[0].summary()
        detector.epoch = EPOCH
        checkpoint = output / f"{variant}.pt"
        started = perf_counter()
        snapshot = detector.checkpoint()
        checkpoint_transfer = perf_counter() - started
        started = perf_counter()
        torch.save(snapshot, checkpoint)
        resources.check_artifacts()
        checkpoint_size = checkpoint.stat().st_size
        loaded = torch.load(checkpoint, map_location="cpu", weights_only=True)
        checkpoint_io = perf_counter() - started
        checkpoint.unlink()
        started = perf_counter()
        frozen = ReferenceDetector.restore(loaded, device=device, guard=resources.check)
        synchronize(frozen.device)
        restore_seconds = perf_counter() - started
        window.reset()
        score_times = Timings()
        build = score_times.wrap("retrieval", ModelInput.build)
        frozen._input_scores = score_times.wrap("model_and_score_download", frozen._input_scores)
        before = times["tensor_packing_and_upload"]
        def inputs():
            while group := window.next_group():
                resources.check()
                for event in group:
                    yield build(replay, event)
                replay.commit()

        started = perf_counter()
        scores = frozen._score_inputs(inputs())
        synchronize(frozen.device)
        score_seconds = perf_counter() - started
        packing = times["tensor_packing_and_upload"] - before
        score_times["tensor_packing_and_upload"] = packing
        score_times["model_and_score_download"] -= packing
        times["tensor_packing_and_upload"] = before
    return {
        "variant": variant, "initial_weights_sha256": initial_digest,
        "disposable_warmup_seconds": warmup_seconds,
        "config": detector.get_config(), "training": stats, "train_seconds_per_target":
        (stats["training_seconds"] + replay_seconds) / stats["targets"],
        "training_breakdown_seconds": {
            **times, "prefix_replay": replay_seconds,
            "model_audit_and_other": stats["training_seconds"] - sum(times.values()),
        },
        "matching": {key: value for key, value in audit.items() if key.endswith("_sha256")},
        "checkpoint_seconds": {"snapshot": checkpoint_transfer, "io": checkpoint_io,
                               "restore": restore_seconds},
        "checkpoint_bytes": checkpoint_size, "score_targets": len(scores),
        "score_seconds": score_seconds, "score_prefix_seconds": window.prefix_seconds,
        "score_breakdown_seconds": {
            **score_times, "model_replay_and_other": score_seconds - sum(score_times.values()),
        },
    }


def _coverage(replay, limit, resources, result, save):
    sampler, coverage = ContrastSampler(replay), Coverage()
    totals = Counter()
    started = perf_counter()
    while (group := replay.next_group()) and group[0].split == "warmup":
        resources.check()
        replay.commit()
    result["warmup_targets"] = replay.committed
    result["warmup_seconds"] = perf_counter() - started
    examined = 0

    def snapshot():
        result.update(
            examined=examined, reached_end=not replay.next_group(),
            coverage=[{"key": key, "count": count} for key, count in sorted(coverage.counts.items())],
            required_paths=[{"key": key, "count": count} for key, count in sorted(totals.items())],
        )

    try:
        while (group := replay.next_group()) and examined < limit:
            plans = []
            for event in group:
                resources.check()
                plan = sampler.event_plan(event, epoch=EPOCH)
                plans.append((plan, sampler.controls(plan)))
            replay.commit()
            for plan, controls in plans:
                coverage.record(plan, controls)
                relation = plan.genuine.event.relation
                for path, candidate in controls.shuffled_paths:
                    totals[relation, path, "examined"] += 1
                    totals[relation, path, "failed"] += candidate.input is None
                totals[relation, "targets", "failed"] += not controls.shuffle_available
            previous, examined = examined, examined + len(plans)
            if examined // 128 != previous // 128:
                snapshot()
                save()
    finally:
        snapshot()


def run(prepared, output, *, device, seconds, position=None, coverage_targets=4096,
        mechanics_targets=None):
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
        raise ValueError("Disable Apple GPU fallback before preflight")
    if position is None and device != "cpu":
        raise ValueError("Donor coverage runs on the CPU")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    output.mkdir(parents=True, exist_ok=False)
    dataset = "pilot" if position is None else "full"
    resources = RunResources(output, device, RunLimits(seconds, 8192, 8192, 15360))
    result = {"status": "started", "dataset": dataset, "device": device, "position": position,
              "seed": SEED, "epoch": EPOCH, "limits_seconds": seconds, "profiles": [],
              "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
              "environment": {"platform": platform(), "python": python_version(),
                              "mps_available": torch.backends.mps.is_available(),
                              "threads": [4, 1], "fallback": 0, "precision": "float32",
                              "packages": {name: version(name) for name in
                                           ("torch", "numpy", "pandas", "pyarrow", "scikit-learn",
                                            "scipy", "psutil", "pytest")}}}

    def save():
        result["resources"] = resources.metrics()
        temporary = output / "summary.tmp"
        write_json(temporary, result)
        temporary.replace(output / "summary.json")
        resources.check_artifacts()

    with resources:
        try:
            save()
            if device == "mps" and not torch.backends.mps.is_available():
                raise RuntimeError("Apple GPU is unavailable")
            started = perf_counter()
            warmup, train = (load_events(prepared, part, dataset=dataset) for part in ("warmup", "train"))
            result.update(load_seconds=perf_counter() - started, train_targets=len(train),
                          preparation=train.attrs["preparation"])
            resources.check()
            if position is not None:
                start, stop = _block_at(train, ReferenceSchedule(1, (1,)).block_targets, position)
                if mechanics_targets is not None:
                    ordinal = min(len(train), start + mechanics_targets)
                    stop = int(train.timestamp.searchsorted(train.timestamp.iloc[ordinal - 1], side="right"))
                    result["requested_mechanics_targets"] = mechanics_targets
                result["train_window"] = [start, stop]
            started = perf_counter()
            replay = HistoryReplay(warmup, train)
            result["index_seconds"] = perf_counter() - started
            resources.check()
            warmup_targets = len(warmup)
            del warmup, train
            if position is None:
                result["requested_coverage_targets"] = coverage_targets
                _coverage(replay, coverage_targets, resources, result, save)
            else:
                window = ReplayWindow(replay, warmup_targets + start, warmup_targets + stop,
                                      resources.check)
                variants = ("reference", "proposed") if mechanics_targets is None else ("proposed",)
                for variant in variants:
                    result["profiles"].append(
                        _profile_variant(replay, window, device, variant, output, resources,
                                         single_block=mechanics_targets is None)
                    )
                    save()
            result["status"] = "completed"
        except Exception as exc:
            result.update(status="failed", failure=f"{type(exc).__name__}: {exc}")
        try:
            save()
        except (RuntimeError, TimeoutError) as exc:
            result.update(status="failed", failure=f"{type(exc).__name__}: {exc}")
            write_json(output / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--seconds", type=float, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--position", choices=POSITIONS, type=int)
    mode.add_argument("--coverage-targets", type=int)
    parser.add_argument("--mechanics-targets", type=int,
                        help="Profile the proposed model on a training window of at least this size")
    args = parser.parse_args()
    if args.coverage_targets is not None and args.coverage_targets < 1:
        parser.error("Coverage target count must be positive")
    if args.mechanics_targets is not None and (args.position is None or args.mechanics_targets < 1):
        parser.error("Mechanics profiling needs a position and a positive target count")
    result = run(args.prepared, args.output, device=args.device, seconds=args.seconds,
                 position=args.position, coverage_targets=args.coverage_targets,
                 mechanics_targets=args.mechanics_targets)
    print(json.dumps({key: result[key] for key in ("status", "device", "position", "resources")}),
          flush=True)
    return result["status"] != "completed"


if __name__ == "__main__":
    raise SystemExit(main())

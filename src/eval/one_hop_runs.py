"""Local Version 2 fit and frozen validation scoring using canonical artifacts."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from src.data.loaders import load_events
from src.data.pipeline import sha256, write_json
from src.eval.reference_runs import RunLimits, RunResources, prepared_provenance
from src.eval.runner import collect_environment_metadata, validate_replay
from src.models.base import (
    build_predictions_filename, format_predictions_table, iter_timestamp_group_batches,
    save_predictions_parquet,
)
from src.models.one_hop import OneHopConfig, OneHopSampling
from src.models.one_hop_training import OneHopDetector, OneHopTraining

MODEL_NAME = "one_hop_v2"
LOCAL_LIMITS = RunLimits(2700, 8192, 512, 15360)


def _prepared(root, dataset):
    path = root / "manifests/split_manifest_v1.json"
    manifest = json.loads(path.read_text())
    provenance = prepared_provenance(root, manifest, dataset, path)
    return provenance, manifest["datasets"][dataset]["partitions"]


def _environment(chunk_targets, device):
    return {
        **collect_environment_metadata(batch_size=chunk_targets, precision_mode="float32"),
        "torch_version": str(torch.__version__), "device": str(device),
        "cpu_intra_threads": torch.get_num_threads(),
        "cpu_inter_threads": torch.get_num_interop_threads(),
    }


def fit_prepared(root, output, *, dataset, training=OneHopTraining(), history=OneHopConfig(),
                 sampling=OneHopSampling(), limits=LOCAL_LIMITS, device="cpu"):
    """Read only warmup/train observations and save portable epoch snapshots."""
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    run = {"status": "failed", "dataset": dataset, "limits": asdict(limits), "checkpoints": []}
    trainer = None
    with RunResources(output, device, limits) as resources:
        try:
            resources.check()
            start = perf_counter()
            provenance, _ = _prepared(root, dataset)
            trainer = OneHopDetector(training=training, history=history, sampling=sampling,
                                     provenance=provenance, guard=resources.check, device=device)
            run.update(config=trainer.get_config(), provenance=provenance,
                       environment=_environment(training.chunk_targets, device))
            warmup, train = (load_events(root, split, dataset=dataset) for split in ("warmup", "train"))
            run["loading_seconds"] = perf_counter() - start

            def save(epoch, checkpoint):
                resources.check()
                start = perf_counter()
                file = output / f"epoch_{epoch}.pt"
                temporary = file.with_suffix(".tmp")
                try:
                    torch.save(checkpoint, temporary)
                    digest = sha256(temporary)
                    resources.check_artifacts()
                    temporary.replace(file)
                finally:
                    temporary.unlink(missing_ok=True)
                run["checkpoints"].append(
                    {"epoch": epoch, "file": file.name, "sha256": digest,
                     "write_seconds": perf_counter() - start},
                )

            trainer.fit(train, warmup=warmup, selection_hook=save)
            resources.check_artifacts()
            run["status"] = "complete"
        except Exception as exc:
            run["failure"] = f"{type(exc).__name__}: {exc}"
        if trainer is not None:
            run.update(index_seconds=trainer.index_seconds, epochs=trainer.epoch_stats)
        run["resources"] = resources.metrics()
    write_json(output / "fit.json", run)
    return run


def score_prepared(root, output, checkpoint_file, *, dataset, limits=LOCAL_LIMITS, device="cpu"):
    """Restore once, rebuild the prefix, then write one record per validation event."""
    root, output, checkpoint_file = Path(root), Path(output), Path(checkpoint_file)
    output.mkdir(parents=True, exist_ok=False)
    run = {"status": "failed", "dataset": dataset, "split": "val", "limits": asdict(limits)}
    val = scores = None
    offset = 0
    with RunResources(output, device, limits) as resources:
        try:
            resources.check()
            start = perf_counter()
            provenance, partitions = _prepared(root, dataset)
            warmup, train, val = (load_events(root, split, dataset=dataset)
                                  for split in ("warmup", "train", "val"))
            identity = {**provenance["preparation"], "partitions": partitions}
            validate_replay(train, warmup, val, (), "val", identity)
            scores = np.full(len(val), np.nan)
            run.update(checkpoint_sha256=sha256(checkpoint_file),
                       loading_seconds=perf_counter() - start)
            start = perf_counter()
            checkpoint = torch.load(checkpoint_file, map_location="cpu", weights_only=True)
            frozen = OneHopDetector.restore(checkpoint, guard=resources.check, device=device)
            if checkpoint["provenance"].get("preprocessing_sha256") != provenance["preprocessing_sha256"]:
                raise ValueError("Checkpoint preprocessing artifact differs from the prepared data")
            run.update(epoch=frozen.epoch, config=frozen.get_config(),
                       environment=_environment(frozen.training.chunk_targets, device))
            frozen.bind_replay(warmup, train, val)
            run["restoration_index_seconds"] = perf_counter() - start
            start = perf_counter()
            frozen.update_state(warmup)
            frozen.update_state(train)
            run["prefix_seconds"] = perf_counter() - start
            start = perf_counter()
            for group in iter_timestamp_group_batches(val, batch_size=frozen.training.chunk_targets,
                                                      validate=False):
                values = frozen.score_and_update(group)
                scores[offset:offset + len(values)] = values
                offset += len(values)
            run["scoring_seconds"] = perf_counter() - start
            resources.check()
            run["status"] = "complete"
        except Exception as exc:
            run["failure"] = f"{type(exc).__name__}: {exc}"

        if scores is not None:
            try:
                errors = [None] * offset + [run.get("failure")] * (len(scores) - offset)
                predictions = format_predictions_table(val, scores, error_reason=errors)
                seed = run.get("config", {}).get("sampling", {}).get("seed", 42)
                name = build_predictions_filename(MODEL_NAME, "val", seed)
                save_predictions_parquet(predictions, output / name, expected_event_idx=val.event_idx)
                run["scored"] = offset
                run["target_count"] = len(scores)
                run["predictions"] = name
                resources.check_artifacts()
            except Exception as exc:
                run["status"] = "failed"
                run.setdefault("failure", f"{type(exc).__name__}: {exc}")
        run["resources"] = resources.metrics()
    write_json(output / "score.json", run)
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("fit", help="train without labels or validation access")
    fit.add_argument("--settings", type=Path, help="JSON overrides for training, history, and sampling")
    score = commands.add_parser("score", help="score validation observations without fitting")
    score.add_argument("--checkpoint", type=Path, required=True)
    for command in (fit, score):
        command.add_argument("--prepared", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--dataset", choices=("pilot", "full"), required=True)
        command.add_argument("--device", choices=("cpu", "mps"), default="cpu")
        command.add_argument("--threads", type=int, default=4)
        command.add_argument("--seconds", type=float, default=LOCAL_LIMITS.seconds)
        command.add_argument("--memory-mib", type=int, default=LOCAL_LIMITS.memory_mib)
        command.add_argument("--new-disk-mib", type=int, default=LOCAL_LIMITS.new_disk_mib)
        command.add_argument("--free-disk-mib", type=int, default=LOCAL_LIMITS.free_disk_mib)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    common = {"dataset": args.dataset, "device": args.device,
              "limits": RunLimits(args.seconds, args.memory_mib, args.new_disk_mib, args.free_disk_mib)}
    if args.command == "fit":
        settings = json.loads(args.settings.read_text()) if args.settings else {}
        history = settings.get("history", {})
        for key in ("views", "relations"):
            if key in history:
                history[key] = tuple(history[key])
        unknown = set(settings) - {"training", "history", "sampling"}
        if unknown:
            parser.error(f"Unknown settings sections: {', '.join(sorted(unknown))}")
        run = fit_prepared(args.prepared, args.output, **common, history=OneHopConfig(**history),
                           training=OneHopTraining(**settings.get("training", {})),
                           sampling=OneHopSampling(**settings.get("sampling", {})))
    else:
        run = score_prepared(args.prepared, args.output, args.checkpoint, **common)
    if run["status"] != "complete":
        parser.exit(1, f"{run['failure']}\n")


if __name__ == "__main__":
    main()

"""Run one matched Version 2 fit or fresh-process throughput check on local CERT data."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from src.data.loaders import load_events
from src.data.pipeline import sha256, write_json
from src.eval.gate_f_preflight import _weights_digest
from src.eval.one_hop_runs import _environment, _prepared, fit_prepared
from src.eval.reference_runs import RunLimits, RunResources
from src.models.base import iter_timestamp_group_batches
from src.models.one_hop_training import OneHopDetector, OneHopTraining

FIRST_TARGET = 912_664
SIZES = (256, 10_000)


def fit(root, output, *, device, size, limits):
    training = OneHopTraining(first_target=FIRST_TARGET, stop_target=FIRST_TARGET + size)
    return fit_prepared(root, output, dataset="full", training=training, limits=limits, device=device)


def score(root, output, *, device, size, limits):
    """Restore weights, replay the same strictly earlier prefix, and score the fit window."""
    result = {"status": "failed", "device": device, "targets": size, "limits": asdict(limits)}
    with RunResources(output, device, limits) as resources:
        try:
            resources.check()
            began = perf_counter()
            fit_run = json.loads((output / "fit.json").read_text())
            if fit_run["status"] != "complete":
                raise ValueError("Scoring requires a completed pilot fit")
            artifacts = fit_run["checkpoints"]
            for artifact in artifacts:
                if sha256(output / artifact["file"]) != artifact["sha256"]:
                    raise ValueError("Pilot checkpoint checksum differs from the fit record")
            initial, trained = (torch.load(output / item["file"], weights_only=True, map_location="cpu")
                                for item in artifacts)
            result["initial_weights_sha256"] = _weights_digest(initial["weights"])
            result["final_weights_sha256"] = _weights_digest(trained["weights"])
            restored = OneHopDetector.restore(trained, device=device, guard=resources.check)
            config = restored.training
            if (config.first_target, config.stop_target) != (FIRST_TARGET, FIRST_TARGET + size):
                raise ValueError("The checkpoint used a different pilot window")
            result["environment"] = _environment(config.chunk_targets, device)
            result["checkpoint_loading_seconds"] = perf_counter() - began

            began = perf_counter()
            provenance, _ = _prepared(root, "full")
            if trained["provenance"]["preprocessing_sha256"] != provenance["preprocessing_sha256"]:
                raise ValueError("Pilot data uses different preprocessing")
            warmup, train = (load_events(root, split, dataset="full") for split in ("warmup", "train"))
            result["data_loading_seconds"] = perf_counter() - began
            window = train.iloc[config.first_target:config.stop_target]
            resources.check()
            began = perf_counter()
            restored.bind_replay(warmup, train)
            result["index_seconds"] = perf_counter() - began
            began = perf_counter()
            restored.update_state(warmup)
            restored.update_state(train.iloc[:config.first_target])
            result["prefix_seconds"] = perf_counter() - began
            began = perf_counter()
            scores = np.concatenate([
                restored.score_and_update(group)
                for group in iter_timestamp_group_batches(window, batch_size=config.chunk_targets)
            ])
            result["scoring_seconds"] = perf_counter() - began
            if len(scores) != size or not np.isfinite(scores).all():
                raise ValueError("Expected one finite score per complete pilot target")
            artifact = output / f"training_scores_{device}.npz"
            np.savez(artifact, event_idx=window.event_idx.to_numpy(), scores=scores)
            result.update(scores_file=artifact.name, scores_sha256=sha256(artifact))
            resources.check_artifacts()
            result["status"] = "complete"
        except Exception as exc:
            result["failure"] = f"{type(exc).__name__}: {exc}"
        result["resources"] = resources.metrics()
    write_json(output / f"score_{device}.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "score"))
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps"), required=True)
    parser.add_argument("--size", type=int, choices=SIZES, required=True)
    parser.add_argument("--seconds", type=float, default=900)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    worker = fit if args.phase == "fit" else score
    result = worker(args.prepared, args.output, device=args.device, size=args.size,
                    limits=RunLimits(args.seconds, 8192, 512, 15360))
    print(json.dumps({key: result[key] for key in ("status", "failure", "resources")
                      if key in result}), flush=True)
    if result["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

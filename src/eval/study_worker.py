"""Isolate each shared study fit or validation replay in a fresh process."""

import os
from pathlib import Path
import sys
from threading import Timer
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from src.data.pipeline import sha256
from src.eval.reference_runs import RunLimits, RunResources
from src.eval.runner import collect_environment_metadata, evaluate_predictions, validate_replay
from src.eval.study import MANIFEST, _read, _write
from src.eval.study_adapters import ADAPTERS
from src.eval.study_splits import load_study_annotations, load_study_frames, partition_facts
from src.models.base import (format_predictions_table, iter_timestamp_group_batches,
                             save_predictions_parquet, validate_predictions_table)


def _load_frames(request, root, identity, stage):
    frames = load_study_frames(root, request["dataset"], request["split"], include_validation=stage == "score")
    if any(frame.attrs.get("preparation") != request["provenance"]["preparation"]
           for frame in frames.values()):
        raise ValueError("Preparation changed after study registration")
    warmup, train = frames["warmup"], frames["train"]
    if stage == "score":
        validate_replay(train, warmup, frames["val"], (), "val", identity)
    elif (not len(warmup) or not len(train) or warmup.event_idx.iloc[0] != 0
          or warmup.event_idx.iloc[-1] + 1 != train.event_idx.iloc[0]
          or warmup.timestamp.iloc[-1] >= train.timestamp.iloc[0]
          or any(np.any(np.diff(frame.event_idx.to_numpy()) != 1) for frame in frames.values())):
        raise ValueError("Training replay requires the contiguous canonical prefix")
    elif any(partition_facts(frame) != identity["partitions"][name] for name, frame in frames.items()):
        raise ValueError("Training or replay membership does not match the study manifest")
    return frames


def _persist_predictions(output, ids, scores, reasons):
    predictions = format_predictions_table(ids, scores, error_reason=reasons)
    staging = output / "predictions.tmp"
    save_predictions_parquet(predictions, staging, expected_event_idx=ids)
    staging.replace(output / "predictions.parquet")
    saved = pd.read_parquet(output / "predictions.parquet")
    validate_predictions_table(saved, expected_event_idx=ids, require_all_ok=True)
    return saved


def _score(request, adapter, frames, guard, output, result):
    times = result["seconds"]
    target = frames["val"]
    scores = np.full(len(target), np.nan)
    scored = 0
    failure = None
    try:
        start = perf_counter()
        checkpoint = Path(request["checkpoint"])
        if sha256(checkpoint) != request["checkpoint_sha256"]:
            raise ValueError("Checkpoint changed before restore")
        detector = adapter.restore(request, checkpoint, frames, request["provenance"], guard)
        times["restore"] = perf_counter() - start
        guard.check()
        start = perf_counter()
        adapter.bind(detector, request, frames)
        detector.reset_state()
        expected_signature = adapter.fitted_signature(detector)
        times["bind_verify"] = perf_counter() - start
        start = perf_counter()
        for split in ("warmup", "train"):
            for batch in iter_timestamp_group_batches(frames[split], batch_size=request["batch_targets"]):
                guard.check()
                detector.update_state(batch)
        times["replay"] = perf_counter() - start
        start = perf_counter()
        for batch in iter_timestamp_group_batches(target, batch_size=request["batch_targets"]):
            guard.check()
            values = np.asarray(detector.score_and_update(batch), dtype=np.float64)
            if values.shape != (len(batch),) or not np.isfinite(values).all():
                raise ValueError("Adapter returned incomplete or nonfinite scores")
            scores[scored:scored + len(batch)] = values
            scored += len(batch)
        times["score"] = perf_counter() - start
        if request["disruption_seed"] is not None:
            result["disruption_audit"] = detector.disruption_audit.report()
        start = perf_counter()
        detector.reset_state()
        if adapter.fitted_signature(detector) != expected_signature:
            raise ValueError("Fitted weights or preprocessing changed during validation")
        result["fitted_signature"] = expected_signature
        times["verify_frozen"] = perf_counter() - start
    except Exception as exc:
        failure = exc
    result.update({"target_events": len(target), "scored_events": scored,
                   "membership_sha256": request["partitions"]["val"]["membership_sha256"],
                   "checkpoint_sha256": request["checkpoint_sha256"]})
    start = perf_counter()
    reasons = None if failure is None else [None] * scored + [type(failure).__name__] * (len(target) - scored)
    try:
        predictions = _persist_predictions(output, target.event_idx, scores, reasons)
    except ValueError:
        if failure is not None:
            raise failure
        raise
    if failure is not None:
        raise failure
    times["persist_verify"] = perf_counter() - start
    guard.check_artifacts()
    return predictions


def run_worker(output):
    request = _read(output / "request.json")
    root = Path(request["prepared_root"])
    identity = {**request["provenance"]["preparation"], "partitions": request["partitions"],
                "study_split": request["split"]}
    stage = request["stage"]
    adapter = ADAPTERS[request["model"]]
    result = {
        "seconds": {}, "artifacts": {},
        "environment": {
            **collect_environment_metadata(batch_size=request["batch_targets"],
                                           precision_mode="float32" if request["model"] in ("one_hop", "next_action_time", "rs_mem_ctdg") else "float64"),
            "threads": request["threads"], "device": "cpu",
        },
    }
    with RunResources(output, "cpu", RunLimits(**request["limits"])) as guard:
        try:
            torch.set_num_threads(request["threads"])
            torch.set_num_interop_threads(1)
            guard.check_artifacts()
            if sha256(root / MANIFEST) != identity["sha256"]:
                raise ValueError("Preparation manifest changed after study registration")
            start = perf_counter()
            frames = _load_frames(request, root, identity, stage)
            result["seconds"]["load_verify"] = perf_counter() - start
            guard.check()
            if stage == "fit":
                start = perf_counter()
                result.update(adapter.fit(request, frames, request["provenance"], output, guard))
                result["seconds"]["fit_save"] = perf_counter() - start
                artifacts = list(result["checkpoints"].values())
                if set(result["checkpoints"]) != {str(step) for step in request["checkpoints"]}:
                    raise ValueError("Fit omitted a declared checkpoint")
            elif stage == "score":
                predictions = _score(request, adapter, frames, guard, output, result)
                artifacts = ["predictions.parquet"]
                if request["mode"] == "validation":
                    start = perf_counter()
                    annotations = load_study_annotations(root, request["dataset"], request["split"], frames["val"])
                    metrics_path = output / "evaluation.json"
                    evaluation = evaluate_predictions(
                        predictions, annotations, frames["val"], model_name=request["model"],
                        seed=request["seed"], checkpoint_id=request["checkpoint_sha256"],
                        split_manifest=identity, protocol_version=request["provenance"]["protocol_version"],
                        data_version=request["provenance"]["data_version"], config=request["settings"],
                        strict=True, output_json_path=metrics_path,
                    )
                    result["seconds"]["evaluate"] = perf_counter() - start
                    result["ap"] = evaluation["metrics"]["ap_overall"]
                    result["both_classes_present"] = annotations.label.nunique() == 2
                    result["evaluator_valid"] = evaluation["run_status"]["valid_for_primary_comparison"]
                    artifacts.append(metrics_path.name)
            else:
                raise ValueError("Unknown worker stage")
            guard.check_artifacts()
            result["artifact_bytes"] = sum((output / name).stat().st_size for name in artifacts)
            result["artifacts"] = {name: sha256(output / name) for name in artifacts}
            result["status"] = "complete"
        except Exception as exc:
            result.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        result["resources"] = guard.metrics()
    _write(output / "worker_result.json", result)
    return 0 if result["status"] == "complete" else 1


if __name__ == "__main__":
    output = Path(sys.argv[1])
    # Also bound an orphaned worker when the parent has been killed.
    watchdog = Timer(_read(output / "request.json")["limits"]["seconds"], os._exit, args=(124,))
    watchdog.daemon = True
    watchdog.start()
    try:
        raise SystemExit(run_worker(output))
    finally:
        watchdog.cancel()

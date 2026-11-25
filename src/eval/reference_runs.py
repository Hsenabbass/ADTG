"""Bounded M5.3 development runs with external frozen-checkpoint selection."""

import argparse
from dataclasses import asdict, dataclass
import json
from math import isfinite
import os
from pathlib import Path
import shutil
from threading import Event, Thread
from time import perf_counter

import numpy as np
import pandas as pd
import psutil
import torch

from src.data.loaders import load_annotations, load_development
from src.data.pipeline import sha256, write_json
from src.eval.runner import (
    build_evaluation_filename, collect_environment_metadata, evaluate_predictions,
    get_git_commit_hash, validate_replay,
)
from src.eval.validation import require_exact_ids
from src.models.base import (
    build_predictions_filename, format_predictions_table, iter_consecutive_timestamp_groups,
    iter_timestamp_group_batches,
    save_predictions_parquet, validate_predictions_table,
)
from src.models.contrasts import SamplerConfig
from src.models.history import HistoryConfig
from src.models.reference import EncoderConfig
from src.models.reference_controls import VARIANTS, resolve_weight
from src.models.history_inputs import VIEWS
from src.models.reference_training import ReferenceDetector, ReferenceSchedule, synchronize

MIB = 1024 ** 2
MODEL_NAME = "reference"


@dataclass(frozen=True, slots=True)
class RunLimits:
    seconds: float
    memory_mib: int
    new_disk_mib: int
    free_disk_mib: int

    def __post_init__(self):
        if not isfinite(self.seconds) or min(asdict(self).values()) <= 0:
            raise ValueError("Declare finite positive time, memory and disk limits")


class RunResources:
    """Sample process-tree RSS and MPS driver allocation separately."""

    def __init__(self, output, device, limits):
        self.output, self.device, self.limits = output, torch.device(device), limits
        self.started = perf_counter()
        self.process = psutil.Process()
        self.rss_peak = self.process_peak = self.mps_peak = 0
        self.tree_available = True
        self.disk_free = 0
        self.failure = None
        self.stop = Event()
        self.worker = Thread(target=self._monitor, daemon=True)

    def __enter__(self):
        self._sample()
        self.worker.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.worker.join()

    def _sample(self):
        rss = self.process.memory_info().rss
        self.process_peak = max(self.process_peak, rss)
        if self.tree_available:
            try:
                for child in self.process.children(recursive=True):
                    try:
                        rss += child.memory_info().rss
                    except psutil.NoSuchProcess:
                        pass
            except (PermissionError, psutil.AccessDenied):
                self.tree_available = False
        self.rss_peak = max(self.rss_peak, rss)
        if self.device.type == "mps" and torch.backends.mps.is_available():
            self.mps_peak = max(self.mps_peak, torch.mps.driver_allocated_memory())
        self.disk_free = shutil.disk_usage(self.output).free

    def _monitor(self):
        try:
            while not self.stop.wait(0.05):
                self._sample()
        except Exception as exc:
            self.failure = f"Resource sampling failed: {exc}"

    def check(self):
        if perf_counter() - self.started >= self.limits.seconds:
            raise TimeoutError("Neural run exceeded its declared wall-clock limit")
        if self.failure is not None:
            raise RuntimeError(self.failure)
        if max(self.rss_peak, self.mps_peak) >= self.limits.memory_mib * MIB:
            raise RuntimeError("Neural run reached its declared memory limit")
        if self.disk_free < self.limits.free_disk_mib * MIB:
            raise RuntimeError("Neural run reached its free-disk floor")

    def check_artifacts(self):
        self.check()
        size = sum(path.stat().st_size for path in self.output.rglob("*") if path.is_file())
        if size >= self.limits.new_disk_mib * MIB:
            raise RuntimeError("Neural run reached its declared output limit")

    def metrics(self):
        return {
            "sampled_peak_process_tree_ram_mb": self.rss_peak / 1e6 if self.tree_available else None,
            "sampled_peak_process_ram_mb": self.process_peak / 1e6,
            "sampled_peak_mps_driver_mb": self.mps_peak / 1e6 if self.device.type == "mps" else None,
            "wall_seconds": perf_counter() - self.started,
        }


def _validate_parts(parts, manifest):
    validate_replay(parts["train"], parts["warmup"], parts["val"], (), "val", manifest)


def _validate_annotations(annotations, val, manifest):
    require_exact_ids(annotations, val.event_idx, context="Reference validation annotations")
    if manifest and annotations.attrs.get("preparation") != {
        key: manifest[key] for key in ("sha256", "dataset")
    }:
        raise ValueError("Annotations use a different preparation")


def evaluate_checkpoint(checkpoint, parts, annotations, *, manifest=None, checkpoint_id=None,
                        device="cpu", guard=None, resource_metadata=None):
    """Score complete ordinary validation with an independent, frozen detector."""
    predictions, result, _ = _evaluate_checkpoint(
        checkpoint, parts, annotations, manifest=manifest, checkpoint_id=checkpoint_id,
        device=device, guard=guard, resource_metadata=resource_metadata, disrupt=False,
    )
    return predictions, result


def _evaluate_checkpoint(checkpoint, parts, annotations, *, manifest, checkpoint_id,
                         device, guard, resource_metadata, disrupt):
    _validate_parts(parts, manifest)
    val = parts["val"]
    _validate_annotations(annotations, val, manifest)
    scores = np.full(len(val), np.nan)
    offset = 0
    decisions = []
    failure = None
    times = {}
    started = perf_counter()
    phase = "checkpoint_load_and_index_seconds"
    try:
        detector = ReferenceDetector.restore(checkpoint, device=device, guard=guard)
        detector.guard()
        detector.bind_replay(parts["warmup"], parts["train"], val)
        synchronize(detector.device)
        times[phase] = perf_counter() - started
        started, phase = perf_counter(), "prefix_replay_seconds"
        for split in ("warmup", "train"):
            detector.update_state(parts[split])
        synchronize(detector.device)
        times[phase] = perf_counter() - started
        started, phase = perf_counter(), "target_inference_seconds"
        batches = (iter_consecutive_timestamp_groups(val, validate=False) if disrupt else
                   iter_timestamp_group_batches(val, batch_size=detector.schedule.chunk_targets,
                                                validate=False))
        for group in batches:
            if disrupt:
                chunk, searches = detector.score_disrupted_and_update(group)
                decisions.extend(searches)
            else:
                chunk = detector.score_and_update(group)
            scores[offset:offset + len(chunk)] = chunk
            offset += len(chunk)
        synchronize(detector.device)
        times[phase] = perf_counter() - started
    except Exception as exc:
        times[phase] = perf_counter() - started
        failure = f"{type(exc).__name__}: {exc}"
    errors = [None] * offset + [failure] * (len(val) - offset)
    started = perf_counter()
    predictions = format_predictions_table(val, scores, error_reason=errors)
    provenance = checkpoint["provenance"]
    model_name = checkpoint["config"].get("variant", MODEL_NAME)
    result = evaluate_predictions(
        predictions, annotations, events_df=val,
        model_name=f"{model_name}_disrupted" if disrupt else model_name,
        seed=checkpoint["config"]["model_seed"], split_manifest=manifest,
        protocol_version=provenance.get("protocol_version", "03.3"),
        data_version=provenance.get("data_version", "cert_r5.2"),
        checkpoint_id=checkpoint_id, config=checkpoint["config"],
        resources={**(resource_metadata or {}), **times},
    )
    result["resources"]["evaluator_seconds"] = perf_counter() - started
    if not failure:
        result["resources"]["infer_ms_per_1k"] = times["target_inference_seconds"] * 1e6 / len(val)
    if failure:
        result["run_status"]["failure"] = failure
    return predictions, result, decisions


def _score_changes(paired):
    scored = paired.score_delta.dropna()
    return {
        "targets": len(paired), "scored": len(scored),
        "mean_delta": float(scored.mean()) if len(scored) else None,
        "mean_absolute_delta": float(scored.abs().mean()) if len(scored) else None,
    }


def evaluate_inference_disruption(checkpoint, parts, annotations, original, primary, *,
                                  manifest=None, checkpoint_id=None, device="cpu", guard=None):
    """Evaluate one selected proposed checkpoint with read-only validation donors."""
    config = checkpoint["config"]
    if config.get("variant") != "proposed" or config["aux_weight"] <= 0:
        raise ValueError("Inference disruption needs a proposed checkpoint with a positive weight")
    if not primary["run_status"]["valid_for_primary_comparison"]:
        raise ValueError("Inference disruption needs complete ordinary validation predictions")
    if checkpoint_id is not None and primary["checkpoint_id"] != checkpoint_id:
        raise ValueError("Primary predictions came from a different checkpoint")
    val = parts["val"]
    validate_predictions_table(original, expected_event_idx=val.event_idx, require_all_ok=True)
    disrupted, evaluation, decisions = _evaluate_checkpoint(
        checkpoint, parts, annotations, manifest=manifest, checkpoint_id=checkpoint_id,
        device=device, guard=guard, resource_metadata=None, disrupt=True,
    )
    paired = pd.DataFrame({
        "event_idx": val.event_idx.to_numpy(), "relation": val.relation_id.to_numpy(),
        "original_score": original.score.to_numpy(), "disrupted_score": disrupted.score.to_numpy(),
        "donor_outcome": [search.outcome for search in decisions] + ["unscored"] * (len(val) - len(decisions)),
        "donor_attempts": [search.attempts for search in decisions] + [0] * (len(val) - len(decisions)),
    })
    paired["score_delta"] = paired.disrupted_score - paired.original_score

    def report(rows):
        matched = rows[rows.donor_outcome == "accepted"]
        return {"coverage": len(matched) / len(rows) if len(rows) else None,
                "all_targets": _score_changes(rows), "matched": _score_changes(matched)}

    differences = {}
    for metric in ("ap_overall", "auroc_overall"):
        before, after = primary["metrics"][metric], evaluation["metrics"][metric]
        differences[metric] = {"original": before, "disrupted": after,
                               "delta": after - before if before is not None and after is not None else None}
    summary = {
        "checkpoint_id": checkpoint_id, "overall": report(paired),
        "by_relation": {str(key): report(rows) for key, rows in paired.groupby("relation")},
        "whole_split_metric_changes": differences,
        "donor_outcomes": paired.donor_outcome.value_counts().to_dict(),
    }
    return disrupted, paired, evaluation, summary


def prepared_provenance(root, manifest, dataset, path):
    identity = {"sha256": sha256(path), "dataset": dataset}
    preprocessing = manifest["datasets"][dataset]["preprocessing"]
    prep_hash = sha256(root / preprocessing)
    if prep_hash != manifest["artifacts"][preprocessing]["sha256"]:
        raise ValueError("Preprocessing artifact hash differs from manifest")
    repo = Path(__file__).resolve().parents[2]
    files = sorted((repo / "src").rglob("*.py"))
    files.append(repo / "requirements-reference.txt")
    return {
        "preparation": identity, "preprocessing_sha256": prep_hash,
        "protocol_version": manifest["protocol_version"], "data_version": manifest["data_version"],
        "code_commit": get_git_commit_hash(repo),
        "source_sha256": {str(file.relative_to(repo)): sha256(file) for file in files},
    }


def _selected_epoch(dataset, ledger):
    completed = [r for r in ledger if r["status"] == "completed"]
    if dataset == "pilot":
        return completed[-1]["epoch"] if completed else None
    eligible = [r for r in completed if r["both_classes"] and r["ap"] is not None]
    return min(eligible, key=lambda r: (-r["ap"], r["epoch"]))["epoch"] if eligible else None


def run_reference(root, output, *, dataset, schedule, limits, seed=42, device="cpu",
                  variant="reference", aux_weight=None, views=VIEWS, initial_checkpoint=None,
                  inference_disruption=False):
    """Run a declared schedule for one reference-family variant."""
    weight = resolve_weight(variant, aux_weight)
    if inference_disruption and (variant != "proposed" or weight <= 0):
        raise ValueError("Inference disruption requires the proposed variant with a positive weight")
    if variant in ("same_relation", "shuffled") and views != VIEWS:
        raise ValueError("The matched training controls require all three views")
    if dataset not in ("pilot", "full"):
        raise ValueError("Reference development requires pilot or full")
    if dataset == "pilot" and schedule.checkpoint_epochs != (schedule.epochs,):
        raise ValueError("The fixed pilot evaluates only the last scheduled checkpoint")
    if device not in ("cpu", "mps"):
        raise ValueError("Reference development supports CPU and Apple MPS")
    if device == "mps" and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
        raise ValueError("Disable automatic MPS fallback before reference development")

    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    resources = RunResources(output, device, limits)
    ledger = []
    parts = annotations = trainer = None
    summary = {"status": "failed", "valid_for_primary_comparison": False}
    with resources:
        try:
            manifest_path = root / "manifests/split_manifest_v1.json"
            manifest = json.loads(manifest_path.read_text())
            provenance = prepared_provenance(root, manifest, dataset, manifest_path)
            identity = {**provenance["preparation"], "partitions": manifest["datasets"][dataset]["partitions"]}
            trainer = ReferenceDetector(
                schedule, history=HistoryConfig(seed=seed), sampler=SamplerConfig(seed=seed, views=views),
                encoder=EncoderConfig(views=views), model_seed=seed, device=device,
                provenance=provenance, guard=resources.check, variant=variant, aux_weight=weight,
            )
            environment = collect_environment_metadata(batch_size=schedule.chunk_targets,
                                                       precision_mode="float32")
            environment.update({"device": device, "torch_version": str(torch.__version__),
                                "cpu_intra_threads": torch.get_num_threads(),
                                "cpu_inter_threads": torch.get_num_interop_threads()})
            initial_digest = sha256(initial_checkpoint) if initial_checkpoint is not None else None
            write_json(output / "run_plan.json", {
                "dataset": dataset, "provenance": provenance, "config": trainer.get_config(),
                "limits": asdict(limits), "environment": environment,
                "shared_initial_sha256": initial_digest, "inference_disruption": inference_disruption,
            })
            resources.check()
            if device == "mps" and not torch.backends.mps.is_available():
                raise RuntimeError("PyTorch MPS is unavailable on this host")
            started = perf_counter()
            parts = load_development(root, dataset=dataset)
            _validate_parts(parts, identity)
            summary["loading_seconds"] = perf_counter() - started

            def on_checkpoint(epoch, snapshot):
                nonlocal annotations
                resources.check()
                started = perf_counter()
                checkpoint_file = output / ("initial.pt" if epoch == 0 else f"epoch_{epoch}.pt")
                torch.save(snapshot, checkpoint_file)
                digest = sha256(checkpoint_file)
                snapshot_seconds = perf_counter() - started
                resources.check_artifacts()
                if epoch == 0:
                    summary["initial_checkpoint_sha256"] = digest
                    return
                record = {"epoch": epoch, "checkpoint_sha256": digest, "status": "launched",
                          "checkpoint_write_seconds": snapshot_seconds}
                ledger.append(record)
                write_json(output / "validation_ledger.json", ledger)
                eval_started = perf_counter()
                if annotations is None:
                    annotations = load_annotations(root, "val", dataset=dataset)
                # Read the saved artifact so candidate scores also exercise checkpoint restoration.
                restored = torch.load(checkpoint_file, map_location="cpu", weights_only=True)
                predictions, evaluation = evaluate_checkpoint(
                    restored, parts, annotations, manifest=identity, checkpoint_id=digest,
                    device=device, guard=resources.check,
                    resource_metadata={"environment": environment, **resources.metrics()},
                )
                started = perf_counter()
                candidate_dir = output / f"epoch_{epoch}"
                filename = build_predictions_filename(variant, "val", seed)
                save_predictions_parquet(predictions, candidate_dir / filename,
                                         expected_event_idx=parts["val"].event_idx)
                evaluation["resources"]["prediction_write_seconds"] = perf_counter() - started
                evaluation["resources"].update(resources.metrics())
                write_json(candidate_dir / build_evaluation_filename(variant, "val", seed), evaluation)
                status, counts = evaluation["run_status"], evaluation["counts"]
                if status["valid_for_primary_comparison"]:
                    resources.check_artifacts()
                record.update({
                    "status": "completed" if status["valid_for_primary_comparison"] else "failed",
                    "ap": evaluation["metrics"]["ap_overall"],
                    "both_classes": bool(counts.get("positive_events") and counts.get("negative_events")),
                    "validation_seconds": perf_counter() - eval_started,
                })
                write_json(output / "validation_ledger.json", ledger)
                if record["status"] == "failed":
                    raise RuntimeError(status.get("failure", "Invalid validation predictions"))

            initial = (torch.load(initial_checkpoint, map_location="cpu", weights_only=True)
                       if initial_checkpoint is not None else None)
            trainer.fit(parts["train"], warmup=parts["warmup"], selection_hook=on_checkpoint,
                        initial_checkpoint=initial)
            selected = _selected_epoch(dataset, ledger)
            summary.update(status="completed" if selected is not None else "no_admissible_checkpoint",
                           selected_epoch=selected,
                           valid_for_primary_comparison=dataset == "full" and selected is not None)
        except Exception as exc:
            summary["failure"] = f"{type(exc).__name__}: {exc}"
            if ledger and ledger[-1]["status"] == "launched":
                ledger[-1].update(status="failed", failure=summary["failure"])
                write_json(output / "validation_ledger.json", ledger)
            if parts is not None:
                val = parts["val"]
                failed = format_predictions_table(
                    val, np.full(len(val), np.nan), error_reason=[summary["failure"]] * len(val),
                )
                save_predictions_parquet(failed, output / "failed" / build_predictions_filename(
                    MODEL_NAME, "val", seed,
                ))
        if inference_disruption and summary.get("selected_epoch") is not None:
            try:
                resources.check()
                _write_disruption(
                    output, summary["selected_epoch"], parts, annotations, identity,
                    seed, device, resources,
                )
                summary["diagnostic_status"] = "completed"
            except Exception as exc:
                summary["diagnostic_status"] = "failed"
                summary["diagnostic_failure"] = f"{type(exc).__name__}: {exc}"
        summary["resources"] = resources.metrics()
        if trainer is not None:
            summary["training_index_seconds"] = trainer.training_index_seconds
            summary["epochs"] = trainer.epoch_stats
            if trainer.model is not None:
                summary["trainable_parameters"] = sum(p.numel() for p in trainer.model.parameters())
            if trainer.training_audits:
                write_json(output / "training_audit.json",
                           [audit.summary() for audit in trainer.training_audits])
        write_json(output / "run_status.json", summary)
    return summary


def _write_disruption(output, epoch, parts, annotations, manifest, seed, device, resources):
    directory = output / f"epoch_{epoch}"
    checkpoint_path = output / f"epoch_{epoch}.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    primary = json.loads((directory / build_evaluation_filename("proposed", "val", seed)).read_text())
    original = pd.read_parquet(directory / build_predictions_filename("proposed", "val", seed))
    disrupted, paired, result, summary = evaluate_inference_disruption(
        checkpoint, parts, annotations, original, primary, manifest=manifest,
        checkpoint_id=sha256(checkpoint_path), device=device, guard=resources.check,
    )
    directory = output / "inference_disruption"
    save_predictions_parquet(disrupted, directory / build_predictions_filename("proposed_disrupted", "val", seed),
                             expected_event_idx=parts["val"].event_idx)
    paired.to_parquet(directory / "paired_scores.parquet", index=False)
    write_json(directory / "evaluation.json", result)
    write_json(directory / "summary.json", summary)
    if not result["run_status"]["valid_for_primary_comparison"]:
        raise RuntimeError(result["run_status"].get("failure", "Invalid disrupted validation predictions"))
    resources.check_artifacts()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--dataset", required=True, choices=("pilot", "full"))
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--variant", choices=VARIANTS, default="reference")
    parser.add_argument("--aux-weight", type=float)
    parser.add_argument("--views", choices=("STC", "TC", "SC", "ST"), default="STC")
    parser.add_argument("--initial-checkpoint", type=Path)
    parser.add_argument("--inference-disruption", action="store_true")
    parser.add_argument("--epochs", required=True, type=int)
    parser.add_argument("--candidate-epochs", required=True, nargs="+", type=int)
    parser.add_argument("--chunk-targets", type=int, default=32)
    parser.add_argument("--max-seconds", required=True, type=float)
    parser.add_argument("--max-memory-mib", required=True, type=int)
    parser.add_argument("--max-new-disk-mib", required=True, type=int)
    parser.add_argument("--min-free-disk-mib", required=True, type=int)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    result = run_reference(
        args.prepared_root, args.output_root, dataset=args.dataset,
        schedule=ReferenceSchedule(args.epochs, tuple(args.candidate_epochs), chunk_targets=args.chunk_targets),
        limits=RunLimits(args.max_seconds, args.max_memory_mib, args.max_new_disk_mib, args.min_free_disk_mib),
        seed=args.seed, device=args.device, variant=args.variant, aux_weight=args.aux_weight,
        views=tuple(args.views), initial_checkpoint=args.initial_checkpoint,
        inference_disruption=args.inference_disruption,
    )
    print(result["status"])
    return 0 if result["status"] == "completed" and result.get("diagnostic_status") != "failed" else 1


if __name__ == "__main__":
    raise SystemExit(main())

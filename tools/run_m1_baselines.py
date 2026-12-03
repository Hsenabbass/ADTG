#!/usr/bin/env python3
"""Run and evaluate the three CERT development folds for each M1 baseline."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import multiprocessing as mp
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from file_context import DAY, sha256
from file_context_baselines import dump, selected_queue
from file_context_classical import grouped_keys, midas_scope
from prepare_m1_splits import DAILY_BUDGET, PAIRS, VERSION


MODELS = {"MIDAS-R": "midas-r", "GraphMixer": "graphmixer", "DyGFormer": "dygformer"}
THREADS = 2
SEED = 42
EPOCHS = 10
BATCH = 200
LEARNING_RATE = 0.001
UPSTREAM = "CTDG-link-anomaly-detection-de599d13401da64a55357332956b479d853e83d0"
TGB = "TGB-link-anomaly-detection-3688cc67b1f8851fb4c1916fcff3587b5e9a2716"


def read_export(root, artifact, **options):
    path = root / artifact["path"]
    if sha256(path) != artifact["sha256"]:
        raise ValueError(f"Input checksum mismatch for {artifact['path']}")
    return pd.read_csv(path, keep_default_na=False, **options)


def load_fold(root, record):
    frames = []
    for period in ("warmup", "train", "validation"):
        frame = read_export(root, record[period]["observations"], dtype={"id": str})
        if len(frame) != record[period]["events"]:
            raise ValueError(f"Observation count changed in {period}")
        frames.append(frame)
    warmup, train, validation = frames
    observed = pd.concat(frames, ignore_index=True)
    times = observed["timestamp"].to_numpy(dtype=np.int64)
    train_start, val_start = len(warmup), len(warmup) + len(train)
    if np.any(np.diff(times) < 0) or np.any(times[[train_start - 1, val_start - 1]]
                                             >= times[[train_start, val_start]]):
        raise ValueError("The observation order or a timestamp boundary changed")
    return observed, times, train_start, val_start


def midas(observed, times, val_start):
    started = perf_counter()
    users, _ = pd.factorize(observed["user"])
    hosts, host_ids = pd.factorize(observed["pc"])
    relations, names = pd.factorize(observed["relation"])
    keys = (users * len(host_ids) + hosts, users, hosts)
    groups = [grouped_keys(times, key * len(names) + relations) for key in keys]
    prepared = perf_counter() - started
    started = perf_counter()
    result = np.maximum.reduce([midas_scope(group, times[0], 3_600, 0.5) for group in groups])
    return result[val_start:], {
        "feature_and_history_preparation_seconds": prepared,
        "parameter_fit_seconds": None,
        "validation_scoring_seconds": None,
        "stream_replay_and_validation_scoring_seconds": perf_counter() - started,
    }


def frozen(path, contract_sha, expected_rows):
    result = json.loads((path / "fit.json").read_text())
    if (result["contract_sha256"] != contract_sha
            or result["validation_rows"] != expected_rows
            or result["score_sha256"] != sha256(path / "scores.npy")
            or ("checkpoint_sha256" in result
                and result["checkpoint_sha256"] != sha256(path / "checkpoint.pt"))):
        raise ValueError(f"Frozen result failed provenance checks in {path}")
    return result


def fit_fold(model, pair, data, record, source, output, contract_sha):
    if output.exists():
        frozen(output, contract_sha, record["validation"]["events"])
        print(f"{model} {pair}: reused verified outputs", flush=True)
        return
    started = perf_counter()
    start_time = datetime.now(timezone.utc).isoformat()
    print(f"{model} {pair}: started", flush=True)
    parent = output.parent
    parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=parent, prefix=f".{pair}-") as temporary, threadpool_limits(limits=THREADS):
        staging = Path(temporary) / pair
        staging.mkdir()
        observed, times, train_start, val_start = load_fold(data, record)
        loading = perf_counter() - started
        if model == "MIDAS-R":
            scores, timing = midas(observed, times, val_start)
        else:
            sys.path.extend(str(source / repo) for repo in (UPSTREAM, TGB))
            from m1_cert_learned import fit_model

            scores, timing = fit_model(model, pair, observed, times, train_start, val_start, staging)
        if scores.shape != (record["validation"]["events"],) or not np.isfinite(scores).all():
            raise ValueError(f"Invalid validation scores for {model} {pair}")
        np.save(staging / "scores.npy", scores, allow_pickle=False)
        details = {
            "model": model, "pair": pair, "started_utc": start_time,
            "training_rows": record["train"]["events"], "validation_rows": len(scores),
            "observation_loading_seconds": loading,
            **timing,
            "contract_sha256": contract_sha, "score_sha256": sha256(staging / "scores.npy"),
        }
        checkpoint = staging / "checkpoint.pt"
        if checkpoint.exists():
            details["checkpoint_sha256"] = sha256(checkpoint)
        details["fit_and_score_wall_seconds"] = perf_counter() - started
        details["finished_utc"] = datetime.now(timezone.utc).isoformat()
        dump(staging / "fit.json", details)
        staging.rename(output)
    print(f"{model} {pair}: frozen validation scores in {details['fit_and_score_wall_seconds']:.1f}s", flush=True)


def score_metrics(data, record, scores, budget):
    from collections import defaultdict
    from evaluate_three_relation import metric_slice

    started = perf_counter()
    info = record["validation"]
    targets = read_export(data, info["observations"], dtype={"id": str})
    answers = read_export(data, info["labels"], dtype=str)
    found = answers.merge(targets[["relation", "id"]].assign(position=np.arange(len(targets))),
                          on=["relation", "id"], how="left", validate="many_to_one")
    if found["position"].isna().any():
        raise ValueError("An annotation has no validation score")
    labels = np.zeros(len(targets), dtype=bool)
    labels[found["position"].to_numpy(dtype=int)] = True
    membership = defaultdict(set)
    for row in found.itertuples(index=False):
        membership[row.position].add(row.case_id)
    if labels.sum() != info["labeled_events"] or found["case_id"].nunique() != info["cases"]:
        raise ValueError("Validation denominators changed")

    relations = targets["relation"].to_numpy()
    tie_keys = (targets["relation"] + ":" + targets["id"]).to_numpy()
    days = targets["timestamp"].to_numpy() // DAY
    queue = selected_queue(scores, days, tie_keys, budget)
    if len(queue) != 7 * budget:
        raise ValueError("Expected seven full daily queues")
    overall = metric_slice(np.ones(len(labels), dtype=bool), scores, labels, membership, queue)
    metrics = {"overall": overall,
               "by_relation": {name: metric_slice(relations == name, scores, labels, membership, queue)
                               for name in sorted(set(relations))}}
    return metrics, perf_counter() - started


def evaluate(data, records, output, contract_sha, budget):
    results = {}
    for model, folder in MODELS.items():
        folds = {}
        for pair, record in records.items():
            path = output / folder / pair
            saved = frozen(path, contract_sha, record["validation"]["events"])
            scores = np.load(path / "scores.npy", allow_pickle=False)
            metrics, evaluation_seconds = score_metrics(data, record, scores, budget)
            folds[pair] = {
                **saved, **metrics, "label_evaluation_seconds": evaluation_seconds,
                "total_wall_seconds": saved["fit_and_score_wall_seconds"] + evaluation_seconds,
            }
        field = {"event_precision": "queue_precision", "event_recall": "event_recall",
                 "case_recall": "case_recall", "pooled_average_precision": "average_precision"}
        mean = {key: float(np.mean([p["overall"][name] for p in folds.values()]))
                for key, name in field.items()}
        for key in ["total_wall_seconds", "parameter_fit_seconds", "validation_scoring_seconds",
                    "stream_replay_and_validation_scoring_seconds"]:
            values = [p[key] for p in folds.values()]
            mean[key] = float(np.mean(values)) if values[0] is not None else None
        results[model] = {"folds": folds, "mean": mean}
    dump(output / "results.json", {"contract_sha256": contract_sha, "daily_budget": budget, "models": results})


def run(data, source, output, selected):
    manifest_path = data / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    records = manifest["pairs"]
    if (manifest["version"] != VERSION or tuple(records) != tuple(PAIRS)
            or manifest["source_day_alert_budget"] != DAILY_BUDGET):
        raise ValueError("Expected the frozen M1 development manifest and 50 daily alerts")
    output.mkdir(parents=True, exist_ok=True)
    contract_path = output / "contract.json"
    contract = {
        "partition_manifest_sha256": sha256(manifest_path), "seed": SEED, "epochs": EPOCHS,
        "batch_size": BATCH, "learning_rate": LEARNING_RATE, "daily_budget": DAILY_BUDGET,
        "hardware": "Apple M3 Pro, 18 GB", "platform": platform.platform(), "device": "cpu",
        "threads_per_job": THREADS, "jobs_at_once": len(records),
        "trainer": UPSTREAM, "dataset_infrastructure": TGB,
        "midas_r": {"tick_seconds": 3600, "decay": 0.5, "relation_separated": True},
    }
    if not contract_path.exists():
        dump(contract_path, contract)
    elif json.loads(contract_path.read_text()) != contract:
        raise ValueError("Use a fresh output directory for a changed run contract")
    contract_sha = sha256(contract_path)
    models = MODELS if selected == "all" else {selected: MODELS[selected]}
    for model, folder in models.items():
        with ProcessPoolExecutor(max_workers=len(records), mp_context=mp.get_context("spawn")) as pool:
            futures = [
                pool.submit(fit_fold, model, pair, data, record, source, output / folder / pair, contract_sha)
                for pair, record in records.items()
            ]
            for future in as_completed(futures):
                future.result()
    if all((output / folder / pair / "fit.json").is_file() for folder in MODELS.values() for pair in records):
        evaluate(data, records, output, contract_sha, DAILY_BUDGET)
        print(f"Wrote all baseline metrics to {output / 'results.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=["all", *MODELS], default="all")
    args = parser.parse_args()
    run(args.data.resolve(), args.sources.resolve(), args.output.resolve(), args.model)

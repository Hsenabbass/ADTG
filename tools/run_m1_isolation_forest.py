#!/usr/bin/env python3
"""Run ADTG's existing Isolation Forest on the frozen CERT development folds."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
import multiprocessing as mp
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from file_context import SOURCES, sha256
from file_context_baselines import dump
from file_context_order import ACTIONS
from prepare_m1_splits import DAILY_BUDGET, PAIRS, VERSION
from run_m1_baselines import load_fold, score_metrics


def prepare(observed, times, start):
    from three_relation_study import examples, focal_fields
    from typed_evidence import EvidenceIndex, Query

    logs = {name: observed.loc[observed["relation"] == name].rename(columns={"timestamp": "time"})
            for name in SOURCES}
    index = EvidenceIndex(logs, ACTIONS)
    endpoints = pd.concat([frame[["user_key", "host_key"]] for frame in index.logs.values()]).sort_index()
    if not endpoints.index.equals(observed.index):
        raise ValueError("Feature rows disagree with the frozen observation order")
    relations = observed["relation"].map(dict(zip(SOURCES, range(len(SOURCES)), strict=True))).to_numpy()
    action_ids = {pair: i for i, pair in enumerate(ACTIONS)}
    actions = np.fromiter((action_ids[key] for key in zip(observed["relation"], observed["activity"])),
                          dtype=np.int64, count=len(times))
    fields = focal_fields(index, (times, relations, actions, None, None, None))
    query = Query(times[start:], endpoints["user_key"].to_numpy()[start:],
                  endpoints["host_key"].to_numpy()[start:])
    return examples(index, query, fields[start:])


def verify(folder, record, contract_sha):
    saved = json.loads((folder / "fit.json").read_text())
    if (saved["contract_sha256"] != contract_sha or saved["validation_rows"] != record["validation"]["events"]
            or saved["score_sha256"] != sha256(folder / "scores.npy")
            or saved["checkpoint_sha256"] != sha256(folder / saved["checkpoint"])):
        raise ValueError(f"Frozen Isolation Forest outputs failed verification in {folder}")
    return saved


def fit_fold(data, pair, record, output, contract_sha):
    import three_relation_study as study

    folder = output / pair
    if folder.exists():
        return verify(folder, record, contract_sha)
    print(f"Isolation Forest {pair}: started", flush=True)
    with TemporaryDirectory(prefix=f".{pair}-", dir=output) as directory, threadpool_limits(limits=1):
        stage = Path(directory) / pair
        stage.mkdir()
        started_utc = datetime.now(timezone.utc).isoformat()
        started = perf_counter()
        observed, times, first, stop = load_fold(data, record)
        loaded = perf_counter()
        genuine = prepare(observed, times, first)
        prepared = perf_counter()
        # The established fitter takes ADTG's worker data tuple. Forest fitting
        # uses only the genuine fields and period indices.
        study.WORK = (genuine, None, None, None, None, (0, stop - first, len(times) - first))
        scores, metrics = study.fit_forest(stage)
        study.WORK = None
        if scores.shape != (record["validation"]["events"],) or not np.isfinite(scores).all():
            raise ValueError(f"Invalid Isolation Forest scores for {pair}")
        np.save(stage / "scores.npy", scores, allow_pickle=False)
        saved = {
            "model": "Isolation Forest", "pair": pair, "started_utc": started_utc,
            "training_rows": stop - first, "validation_rows": len(scores), "contract_sha256": contract_sha,
            "observation_loading_seconds": loaded - started,
            "feature_and_history_preparation_seconds": prepared - loaded,
            "parameter_fit_seconds": metrics["training_seconds"],
            "validation_scoring_seconds": metrics["score_replay_seconds"], "training_trace": metrics["trace"],
            "score_sha256": sha256(stage / "scores.npy"),
            "checkpoint": metrics["checkpoint"], "checkpoint_sha256": sha256(stage / metrics["checkpoint"]),
            "fit_and_score_wall_seconds": perf_counter() - started,
            "finished_utc": datetime.now(timezone.utc).isoformat(),
        }
        dump(stage / "fit.json", saved)
        stage.rename(folder)
    print(f"Isolation Forest {pair}: frozen validation scores", flush=True)
    return saved


def run(data, prior_results, output):
    import sklearn
    from three_relation_study import EPOCHS, SEED, TREES_PER_STAGE, TREE_SAMPLE

    manifest_path = data / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    records = manifest["pairs"]
    prior = json.loads(prior_results.read_text())
    manifest_sha = sha256(manifest_path)
    if (manifest["version"] != VERSION or tuple(records) != tuple(PAIRS)
            or manifest["source_day_alert_budget"] != DAILY_BUDGET or prior["daily_budget"] != DAILY_BUDGET
            or prior["partition_manifest_sha256"] != manifest_sha):
        raise ValueError("The observations and prior results must use the same frozen CERT splits")
    output.mkdir(parents=True, exist_ok=True)
    contract = {
        "partition_manifest_sha256": manifest_sha, "prior_results_sha256": sha256(prior_results),
        "scikit_learn": sklearn.__version__, "seed": SEED, "trees": EPOCHS * TREES_PER_STAGE,
        "trees_per_stage": TREES_PER_STAGE, "training_rows_per_tree": TREE_SAMPLE,
        "daily_budget": DAILY_BUDGET, "jobs_at_once": len(records), "threads_per_job": 1,
    }
    contract_path = output / "contract.json"
    if not contract_path.exists():
        dump(contract_path, contract)
    elif json.loads(contract_path.read_text()) != contract:
        raise ValueError("Use a fresh output directory for a changed run contract")
    contract_sha = sha256(contract_path)
    with ProcessPoolExecutor(max_workers=len(records), mp_context=mp.get_context("spawn")) as pool:
        jobs = [pool.submit(fit_fold, data, pair, record, output, contract_sha)
                for pair, record in records.items()]
        for job in jobs:
            job.result()

    folds = {pair: verify(output / pair, record, contract_sha) for pair, record in records.items()}
    for pair, saved in folds.items():
        scores = np.load(output / pair / "scores.npy", allow_pickle=False)
        metrics, seconds = score_metrics(data, records[pair], scores, DAILY_BUDGET)
        saved.update(**metrics, label_evaluation_seconds=seconds,
                     total_wall_seconds=saved["fit_and_score_wall_seconds"] + seconds)
    fields = {"event_precision": "queue_precision", "event_recall": "event_recall",
              "case_recall": "case_recall", "pooled_average_precision": "average_precision"}
    prior["models"]["Isolation Forest"] = {"folds": folds, "mean": {
        **{key: mean(fold["overall"][field] for fold in folds.values()) for key, field in fields.items()},
        "total_wall_seconds": mean(fold["total_wall_seconds"] for fold in folds.values()),
    }}
    dump(output / "results.json", {**prior, "isolation_forest_contract_sha256": contract_sha})
    print(f"Wrote combined metrics to {output / 'results.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--prior-results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(**vars(parser.parse_args()))

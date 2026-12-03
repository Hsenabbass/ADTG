#!/usr/bin/env python3
"""Run both TGN implementations concurrently on the frozen CERT folds."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import multiprocessing as mp
from pathlib import Path
from statistics import mean
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from file_context import SOURCES, sha256
from file_context_baselines import dump
from file_context_order import ACTIONS
from prepare_m1_splits import DAILY_BUDGET, PAIRS, VERSION
from run_m1_baselines import EPOCHS, MODELS, SEED, TGB, UPSTREAM, frozen, load_fold, score_metrics


FOLD_MODELS = {"Poštuvan TGN": "postuvan-tgn", "ADTG TGN (R-off)": "adtg-tgn-off",
               "ADTG TGN (R-on)": "adtg-tgn-on"}
WORKERS = 2 * len(PAIRS)
THREADS = 1


def prepare_adtg_observations(observed, times):
    """Build the CERT typed index and map replay rows back to the observation export."""
    import matched_r_training as model
    from three_relation_study import focal_fields
    from typed_evidence import EvidenceIndex, Query

    logs = {name: observed.loc[observed["relation"] == name].rename(columns={"timestamp": "time"})
            for name in SOURCES}
    index = EvidenceIndex(logs, ACTIONS)
    events = model.observed_edges(index, ACTIONS, int(times[-1]) + 1)
    sorted_rows = np.concatenate([frame.index.to_numpy() for frame in logs.values()])
    order = sorted_rows[np.argsort(times[sorted_rows], kind="stable")]
    if not np.array_equal(events[0], times[order]) or not np.array_equal(events[0], times):
        raise ValueError("The ADTG replay order disagrees with the frozen timestamps")
    rows = np.arange(len(times), dtype=np.int64)
    events = (*events[:-1], rows)
    query = Query(events[0], events[3], events[4] - index.users)
    return index, events, query, focal_fields(index, events), order


def prepare_adtg(observed, times, train_start, val_start):
    """Make the existing ADTG training records and remember the target order."""
    import matched_r_training as model
    from three_relation_study import examples, make_plan

    index, events, query, fields, order = prepare_adtg_observations(observed, times)
    rows = events[-1]
    genuine = examples(index, query, fields)
    plan = make_plan(index, events, query, fields, train_start, val_start)
    shape = (index.users + index.hosts, len(index.names), model.HIDDEN)
    args = (shape[0], shape[1], len(ACTIONS), train_start)
    train_targets = np.where(rows < train_start, -1, rows)
    validation_targets = np.where(rows < val_start, -1, rows)
    training = model.tape((*events[:-1], train_targets), (0, train_start, val_start), *args, plan)
    scoring = model.tape((*events[:-1], validation_targets), (0, train_start, val_start, len(rows)),
                         *args, None)
    target_order = order[val_start:] - val_start
    if not np.array_equal(np.sort(target_order), np.arange(len(rows) - val_start)):
        raise ValueError("The ADTG validation rows do not form a permutation of the fixed split")
    return (genuine, plan, training, scoring, shape, (train_start, val_start, len(rows))), target_order


def finish_fit(stage, destination, scores, record, contract_sha, details):
    if scores.shape != (record["validation"]["events"],) or not np.isfinite(scores).all():
        raise ValueError(f"Invalid score coverage in {destination}")
    np.save(stage / "scores.npy", scores, allow_pickle=False)
    dump(stage / "fit.json", {
        **details, "training_rows": record["train"]["events"], "validation_rows": len(scores),
        "contract_sha256": contract_sha, "score_sha256": sha256(stage / "scores.npy"),
        "checkpoint_sha256": sha256(stage / "checkpoint.pt"),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    })
    stage.rename(destination)


def fit_job(family, pair, data, record, source, output, contract_sha):
    import torch

    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(THREADS)
    variants = list(FOLD_MODELS)[:1] if family == "postuvan" else list(FOLD_MODELS)[1:]
    pending = []
    for variant in variants:
        destination = output / FOLD_MODELS[variant] / pair
        if destination.exists():
            frozen(destination, contract_sha, record["validation"]["events"])
        else:
            pending.append((variant, destination))
    if not pending:
        return

    job_start = datetime.now(timezone.utc).isoformat()
    print(f"{family} {pair}: job started", flush=True)
    with threadpool_limits(limits=THREADS):
        begin = perf_counter()
        observed, times, train_start, val_start = load_fold(data, record)
        loading = perf_counter() - begin
        if family == "postuvan":
            sys.path.extend(str(source / revision) for revision in (UPSTREAM, TGB))
            from m1_cert_postuvan_tgn import fit_postuvan
        else:
            from three_relation_study import fit_tgn

            begin = perf_counter()
            work, order = prepare_adtg(observed, times, train_start, val_start)
            prep = perf_counter() - begin
            print(f"{family} {pair}: prepared causal replay in {prep:.1f}s", flush=True)

        for variant, destination in pending:
            destination.parent.mkdir(parents=True, exist_ok=True)
            started = datetime.now(timezone.utc).isoformat()
            print(f"{variant} {pair}: fit started", flush=True)
            with TemporaryDirectory(prefix=f".{pair}-", dir=destination.parent) as tmp:
                stage = Path(tmp) / pair
                stage.mkdir()
                begin = perf_counter()
                if family == "postuvan":
                    scores, phases = fit_postuvan(pair, observed, times, train_start, val_start, stage)
                    preparation = 0.0
                else:
                    arm = "plain_tgn" if variant.endswith("(R-off)") else "r_tgn"
                    fitted, fit = fit_tgn(arm, stage, work)
                    scores = np.empty_like(fitted)
                    scores[order] = fitted
                    preparation = prep
                    phases = {"feature_and_history_preparation_seconds": prep,
                              "parameter_fit_seconds": fit["training_seconds"],
                              "validation_scoring_seconds": fit["score_replay_seconds"],
                              "stream_replay_and_validation_scoring_seconds": None,
                              "initialization_sha256": fit["initialization_sha256"],
                              "training_trace": fit["trace"], "r_weight": fit["r_weight"],
                              "contrast_counts": work[1].audit}
                finish_fit(stage, destination, scores, record, contract_sha, {
                    **phases, "model": variant, "pair": pair, "job_started_utc": job_start,
                    "started_utc": started, "observation_loading_seconds": loading,
                    "fit_and_score_wall_seconds": loading + preparation + perf_counter() - begin,
                })
            print(f"{variant} {pair}: frozen validation scores", flush=True)


def compare(data, records, baselines, output, contract_sha):
    prior_hash = sha256(baselines / "contract.json")
    prior = json.loads((baselines / "results.json").read_text())
    manifest_hash = sha256(data / "manifest.json")
    prior_contract = json.loads((baselines / "contract.json").read_text())
    if (prior["contract_sha256"] != prior_hash or prior["daily_budget"] != DAILY_BUDGET
            or prior_contract["partition_manifest_sha256"] != manifest_hash
            or set(prior["models"]) != set(MODELS)):
        raise ValueError("The prior results use a different score or population contract")
    models = prior["models"]
    # Check all frozen artifacts before accessing the new scores with labels.
    for method, location, digest in [(MODELS, baselines, prior_hash), (FOLD_MODELS, output, contract_sha)]:
        for folder in method.values():
            for pair, record in records.items():
                frozen(location / folder / pair, digest, record["validation"]["events"])
    for pair in records:
        off = json.loads((output / FOLD_MODELS["ADTG TGN (R-off)"] / pair / "fit.json").read_text())
        on = json.loads((output / FOLD_MODELS["ADTG TGN (R-on)"] / pair / "fit.json").read_text())
        if off["initialization_sha256"] != on["initialization_sha256"]:
            raise ValueError(f"ADTG TGN arms started with different weights for {pair}")
        for left, right in zip(off["training_trace"], on["training_trace"], strict=True):
            if any(left[key] != right[key] for key in ("targets", "ordinary", "optimizer_steps")):
                raise ValueError(f"R changed the training population or schedule for {pair}")

    for model, folder in {**MODELS, **FOLD_MODELS}.items():
        folds = {}
        for pair, record in records.items():
            fit = (baselines if model in MODELS else output) / folder / pair
            scores = np.load(fit / "scores.npy", allow_pickle=False)
            metrics, seconds = score_metrics(data, record, scores, DAILY_BUDGET)
            if model in MODELS:
                old = models[model]["folds"][pair]
                if any(old[key] != value for key, value in metrics.items()):
                    raise ValueError(f"Re-evaluation disagrees with the frozen {model} {pair} metrics")
                continue
            saved = json.loads((fit / "fit.json").read_text())
            folds[pair] = {**saved, **metrics, "label_evaluation_seconds": seconds,
                           "total_wall_seconds": saved["fit_and_score_wall_seconds"] + seconds}
        if folds:
            fields = {"event_precision": "queue_precision", "event_recall": "event_recall",
                      "case_recall": "case_recall", "pooled_average_precision": "average_precision"}
            models[model] = {"folds": folds, "mean": {
                **{key: mean(fold["overall"][value] for fold in folds.values())
                   for key, value in fields.items()},
                "total_wall_seconds": mean(fold["total_wall_seconds"] for fold in folds.values()),
            }}
    dump(output / "results.json", {"partition_manifest_sha256": manifest_hash,
                                   "baseline_contract_sha256": prior_hash,
                                   "tgn_contract_sha256": contract_sha,
                                   "daily_budget": DAILY_BUDGET, "models": models})
    print(f"Wrote combined metrics to {output / 'results.json'}", flush=True)


def run(data, sources, baselines, output):
    manifest_path = data / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    records = manifest["pairs"]
    if (manifest["version"] != VERSION or tuple(records) != tuple(PAIRS)
            or manifest["source_day_alert_budget"] != DAILY_BUDGET):
        raise ValueError("Expected the frozen M1 CERT fold manifest and daily budget")
    output.mkdir(parents=True, exist_ok=True)
    contract_path = output / "contract.json"
    contract = {"partition_manifest_sha256": sha256(manifest_path), "epochs": EPOCHS, "seed": SEED,
                "daily_budget": DAILY_BUDGET, "jobs_at_once": WORKERS, "threads_per_job": THREADS,
                "trainer": UPSTREAM, "dataset_infrastructure": TGB,
                "postuvan_learning_rate": 0.0001, "adtg_learning_rate": 0.003, "adtg_r_weight": 0.5}
    if not contract_path.exists():
        dump(contract_path, contract)
    elif json.loads(contract_path.read_text()) != contract:
        raise ValueError("Use a fresh output directory for a changed run contract")
    contract_sha = sha256(contract_path)
    with ProcessPoolExecutor(max_workers=WORKERS, mp_context=mp.get_context("spawn")) as pool:
        futures = [
            pool.submit(fit_job, family, pair, data, record, sources, output, contract_sha)
            for family in ("postuvan", "adtg") for pair, record in records.items()
        ]
        for future in as_completed(futures):
            future.result()
    compare(data, records, baselines, output, contract_sha)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("data", "sources", "baselines", "output"):
        parser.add_argument(f"--{argument}", type=lambda path: Path(path).resolve(), required=True)
    args = parser.parse_args()
    run(**vars(args))

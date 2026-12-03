#!/usr/bin/env python3
"""Fit the matched R-on GraphMixer and DyGFormer arms on the frozen CERT folds."""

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

from file_context import sha256
from file_context_baselines import dump
from prepare_m1_splits import DAILY_BUDGET, PAIRS, VERSION
from run_m1_baselines import (BATCH, EPOCHS, LEARNING_RATE, MODELS, SEED, TGB, THREADS, UPSTREAM,
                              frozen, load_fold, score_metrics)


LEARNED = {name: MODELS[name] for name in ("GraphMixer", "DyGFormer")}


def verify_off(model, observed, times, stop, folder, baseline_digest, expected_rows):
    import torch
    from m1_cert_learned import history, inputs, make_model, score_model

    saved = frozen(folder, baseline_digest, expected_rows)
    src, dst, clock, nodes, marks = inputs(observed, times)
    network = make_model(model, nodes, marks, history(src, dst, clock, stop))
    checkpoint = torch.load(folder / "checkpoint.pt", weights_only=True, map_location="cpu")
    if checkpoint["epoch"] != EPOCHS:
        raise ValueError("The frozen R-off checkpoint does not match the fit schedule")
    network.load_state_dict(checkpoint["model"])
    scores = score_model(network, src, dst, clock, stop)
    np.testing.assert_array_equal(scores, np.load(folder / "scores.npy", allow_pickle=False))
    return saved["score_sha256"]


def fit_one(model, pair, data, split, sources, baselines, output, contract_sha, baseline_sha, *,
            preserve_positions=True, expected_coverage=None):
    destination = output / LEARNED[model] / pair
    if destination.exists():
        frozen(destination, contract_sha, split["validation"]["events"])
        return
    sys.path.extend(str(sources / revision) for revision in (UPSTREAM, TGB))
    import torch
    from m1_cert_learned import fit_model

    parent = destination.parent
    parent.mkdir(parents=True, exist_ok=True)
    print(f"{model} {pair}: started", flush=True)
    with TemporaryDirectory(prefix=f".{pair}-", dir=parent) as directory, threadpool_limits(THREADS):
        torch.set_num_threads(THREADS)
        torch.set_num_interop_threads(1)
        stage = Path(directory) / pair
        stage.mkdir()
        started_utc = datetime.now(timezone.utc).isoformat()
        started = perf_counter()
        observed, times, first, stop = load_fold(data, split)
        loaded = perf_counter()
        off_sha = verify_off(model, observed, times, stop, baselines / LEARNED[model] / pair,
                             baseline_sha, split["validation"]["events"])
        print(f"{model} {pair}: R-off checkpoint reproduced saved scores exactly", flush=True)
        fit_start = perf_counter()
        scores, phases = fit_model(model, pair, observed, times, first, stop, stage,
                                   r_on=True, configure_threads=False, preserve_positions=preserve_positions,
                                   expected_coverage=expected_coverage)
        if scores.shape != (split["validation"]["events"],) or not np.isfinite(scores).all():
            raise ValueError(f"Invalid scores for {model} {pair}")
        np.save(stage / "scores.npy", scores, allow_pickle=False)
        dump(stage / "fit.json", {
            **phases, "model": model, "pair": pair, "started_utc": started_utc,
            "finished_utc": datetime.now(timezone.utc).isoformat(), "training_rows": stop - first,
            "validation_rows": len(scores), "contract_sha256": contract_sha,
            "observation_loading_seconds": loaded - started, "r_off_verification_seconds": fit_start - loaded,
            "r_off_score_sha256": off_sha, "score_sha256": sha256(stage / "scores.npy"),
            "checkpoint_sha256": sha256(stage / "checkpoint.pt"),
            "fit_and_score_wall_seconds": (loaded - started) + (perf_counter() - fit_start),
        })
        stage.rename(destination)
    print(f"{model} {pair}: frozen R-on validation scores", flush=True)


def coverage_total(folds):
    examples = [fold["swap_coverage"] for fold in folds.values()]
    return {focal: {relation: {key: sum(x[focal][relation][key] for x in examples)
                               for key in counts}
                    for relation, counts in choices.items()}
            for focal, choices in examples[0].items()}


def compare(data, records, baselines, output, contract_sha, baseline_sha):
    prior = json.loads((baselines / "results.json").read_text())
    fields = {"event_precision": "queue_precision", "event_recall": "event_recall",
              "case_recall": "case_recall", "pooled_average_precision": "average_precision"}
    if prior["contract_sha256"] != baseline_sha or prior["daily_budget"] != DAILY_BUDGET:
        raise ValueError("The frozen R-off results do not match the population and alert budget")
    checks = {}
    for model, folder in LEARNED.items():
        checks[model] = {}
        for pair, split in records.items():
            expected_rows = split["validation"]["events"]
            r_off = frozen(baselines / folder / pair, baseline_sha, expected_rows)
            r_on = frozen(output / folder / pair, contract_sha, expected_rows)
            if r_on["r_off_score_sha256"] != r_off["score_sha256"]:
                raise ValueError(f"R-off parity has not been verified for {model} {pair}")
            checks[model][pair] = r_on

    results = {}
    for model, folder in LEARNED.items():
        off = prior["models"][model]
        folds = {}
        for pair, split in records.items():
            saved = checks[model][pair]
            path = output / folder / pair
            metrics, seconds = score_metrics(data, split, np.load(path / "scores.npy", allow_pickle=False),
                                            DAILY_BUDGET)
            old_cases = set(off["folds"][pair]["overall"]["detected_cases"])
            new_cases = set(metrics["overall"]["detected_cases"])
            folds[pair] = {**saved, **metrics, "label_evaluation_seconds": seconds,
                           "total_wall_seconds": saved["fit_and_score_wall_seconds"] + seconds,
                           "cases_gained": len(new_cases - old_cases), "cases_lost": len(old_cases - new_cases)}
        results[model] = {"r_off": off, "r_on": {
            "folds": folds, "swap_coverage": coverage_total(folds), "mean": {
                **{key: mean(row["overall"][field] for row in folds.values()) for key, field in fields.items()},
                "total_wall_seconds": mean(row["total_wall_seconds"] for row in folds.values()),
            },
        }}
    dump(output / "results.json", {"contract_sha256": contract_sha, "baseline_contract_sha256": baseline_sha,
                                   "daily_budget": DAILY_BUDGET, "models": results})
    print(f"Wrote matched results to {output / 'results.json'}", flush=True)


def run(data, sources, baselines, output):
    from m1_cert_r import DONOR_ATTEMPTS, R_WEIGHT

    manifest_path = data / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    records = manifest["pairs"]
    baseline_path = baselines / "contract.json"
    baseline = json.loads(baseline_path.read_text())
    manifest_sha = sha256(manifest_path)
    expected_baseline = {"partition_manifest_sha256": manifest_sha, "seed": SEED, "epochs": EPOCHS,
                         "batch_size": BATCH, "learning_rate": LEARNING_RATE, "daily_budget": DAILY_BUDGET,
                         "threads_per_job": THREADS, "trainer": UPSTREAM, "dataset_infrastructure": TGB}
    if (manifest["version"] != VERSION or tuple(records) != tuple(PAIRS)
            or manifest["source_day_alert_budget"] != DAILY_BUDGET
            or any(baseline[key] != value for key, value in expected_baseline.items())):
        raise ValueError("Expected the frozen M1 population and R-off settings")
    baseline_sha = sha256(baseline_path)
    work = [(model, pair, split) for model in LEARNED for pair, split in records.items()]
    output.mkdir(parents=True, exist_ok=True)
    code = Path(__file__).resolve().parent
    contract = {**expected_baseline, "baseline_contract_sha256": baseline_sha, "r_weight": R_WEIGHT,
                "donor_attempts": DONOR_ATTEMPTS, "jobs_at_once": len(work),
                "code_sha256": {name: sha256(code / name) for name in
                                ("run_m1_r.py", "m1_cert_r.py", "m1_cert_learned.py", "run_m1_baselines.py")}}
    contract_path = output / "contract.json"
    if not contract_path.exists():
        dump(contract_path, contract)
    elif json.loads(contract_path.read_text()) != contract:
        raise ValueError("Use a fresh output directory for a changed R-on contract")
    contract_sha = sha256(contract_path)
    with ProcessPoolExecutor(max_workers=len(work), mp_context=mp.get_context("spawn")) as pool:
        jobs = [pool.submit(fit_one, model, pair, data, split, sources, baselines, output,
                            contract_sha, baseline_sha) for model, pair, split in work]
        for job in as_completed(jobs):
            job.result()
    compare(data, records, baselines, output, contract_sha, baseline_sha)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("data", "sources", "baselines", "output"):
        parser.add_argument(f"--{option}", type=lambda p: Path(p).resolve(), required=True)
    run(**vars(parser.parse_args()))

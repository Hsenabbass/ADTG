#!/usr/bin/env python3
"""Fit relaxed R-on on one frozen CERT split and compare the three arms."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from file_context import sha256
from file_context_baselines import dump
from m1_cert_r import DONOR_ATTEMPTS, R_WEIGHT
from prepare_m1_splits import DAILY_BUDGET, PAIRS, VERSION
from run_m1_baselines import BATCH, EPOCHS, LEARNING_RATE, SEED, TGB, THREADS, UPSTREAM, frozen, score_metrics
from run_m1_r import LEARNED, fit_one


def run(data, sources, baselines, strict_run, coverage_audit, output, split):
    manifest_path = data / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    record = manifest["pairs"][split]
    manifest_sha = sha256(manifest_path)
    settings = {"partition_manifest_sha256": manifest_sha, "seed": SEED, "epochs": EPOCHS,
                "batch_size": BATCH, "learning_rate": LEARNING_RATE, "daily_budget": DAILY_BUDGET,
                "threads_per_job": THREADS, "trainer": UPSTREAM, "dataset_infrastructure": TGB}
    if manifest["version"] != VERSION or manifest["source_day_alert_budget"] != DAILY_BUDGET:
        raise ValueError("Expected the frozen M1 CERT population and alert budget")
    prior = {}
    for arm, directory in (("r_off", baselines), ("strict", strict_run)):
        contract_path = directory / "contract.json"
        contract = json.loads(contract_path.read_text())
        contract_sha = sha256(contract_path)
        results_path = directory / "results.json"
        results = json.loads(results_path.read_text())
        if (any(contract.get(key) != value for key, value in settings.items())
                or results["contract_sha256"] != contract_sha or results["daily_budget"] != DAILY_BUDGET):
            raise ValueError(f"{arm} artifacts use different data or fit settings")
        prior[arm] = (directory, contract_sha, results)
    if (prior["strict"][2]["baseline_contract_sha256"] != prior["r_off"][1]
            or contract["r_weight"] != R_WEIGHT or contract["donor_attempts"] != DONOR_ATTEMPTS):
        raise ValueError("The saved strict run uses different reference artifacts or R settings")

    coverage = json.loads(coverage_audit.read_text())
    code = Path(__file__).resolve().parent
    if (coverage["manifest_sha256"] != manifest_sha or coverage["seed"] != SEED
            or coverage["strict_contract_sha256"] != prior["strict"][1]
            or coverage["planner_sha256"] != sha256(code / "m1_cert_r.py")):
        raise ValueError("The swap audit does not match the strict run and current planner")
    expected = {model: coverage["folds"][model][split]["relaxed"] for model in LEARNED}
    for model, folder in LEARNED.items():
        for arm, (directory, digest, results) in prior.items():
            fit = frozen(directory / folder / split, digest, record["validation"]["events"])
            reference = results["models"][model]
            if arm == "strict":
                reference = reference["r_on"]
            if reference["folds"][split]["score_sha256"] != fit["score_sha256"]:
                raise ValueError(f"{model} {arm} scores differ from the recorded reference")

    contract = {**settings, "split": split, "swap_policy": "relaxed", "r_weight": R_WEIGHT,
                "donor_attempts": DONOR_ATTEMPTS, "jobs_at_once": len(LEARNED),
                "prior_contracts": {arm: values[1] for arm, values in prior.items()},
                "coverage_audit_sha256": sha256(coverage_audit),
                "code_sha256": {name: sha256(code / name) for name in
                                ("run_m1_relaxed_pilot.py", "run_m1_r.py", "m1_cert_r.py",
                                 "m1_cert_learned.py", "run_m1_baselines.py")}}
    output.mkdir(parents=True, exist_ok=True)
    contract_path = output / "contract.json"
    if not contract_path.exists():
        dump(contract_path, contract)
    elif json.loads(contract_path.read_text()) != contract:
        raise ValueError("Use a fresh output directory for a changed pilot contract")
    contract_sha = sha256(contract_path)
    with ProcessPoolExecutor(max_workers=len(LEARNED), mp_context=mp.get_context("spawn")) as pool:
        jobs = [pool.submit(fit_one, model, split, data, record, sources, baselines, output, contract_sha,
                            prior["r_off"][1], preserve_positions=False, expected_coverage=expected[model])
                for model in LEARNED]
        for job in as_completed(jobs):
            job.result()

    evaluated = {}
    for model, folder in LEARNED.items():
        arms = {}
        for arm, (directory, digest, _) in {**prior, "relaxed": (output, contract_sha, None)}.items():
            path = directory / folder / split
            fit = frozen(path, digest, record["validation"]["events"])
            if arm == "relaxed" and fit["swap_coverage"] != expected[model]:
                raise ValueError(f"{model} relaxed coverage differs from the audit")
            metrics, seconds = score_metrics(data, record, np.load(path / "scores.npy", allow_pickle=False),
                                            DAILY_BUDGET)
            if arm in prior:
                reference = prior[arm][2]["models"][model]
                if arm == "strict":
                    reference = reference["r_on"]
                if any(reference["folds"][split][key] != value for key, value in metrics.items()):
                    raise ValueError(f"{model} {arm} metrics differ from the frozen comparison")
            arms[arm] = {**fit, **metrics, "label_evaluation_seconds": seconds,
                         "total_wall_seconds": fit["fit_and_score_wall_seconds"] + seconds}
        relaxed_cases = set(arms["relaxed"]["overall"]["detected_cases"])
        for arm in prior:
            old = set(arms[arm]["overall"]["detected_cases"])
            arms["relaxed"][f"cases_vs_{arm}"] = {"gained": len(relaxed_cases - old),
                                                 "lost": len(old - relaxed_cases)}
        evaluated[model] = arms
    dump(output / "results.json", {"contract_sha256": contract_sha, "split": split,
                                  "daily_budget": DAILY_BUDGET, "models": evaluated})
    print(f"Wrote three-arm comparison to {output / 'results.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("data", "sources", "baselines", "strict-run", "coverage-audit", "output"):
        parser.add_argument(f"--{option}", type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument("--split", choices=PAIRS, required=True)
    run(**vars(parser.parse_args()))

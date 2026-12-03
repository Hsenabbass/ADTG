"""Freeze paired tie permutations of the two-pass queues before evaluating their sensitivity."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from file_context import DAY, sha256
from file_context_baselines import dump
from m2_validator_graph_audit import archive_observations, open_archive, open_fold, read_json
from m2_validator_longitudinal import DATA as CERT
from m2_validator_replication import DATA, boundaries
from prepare_m1_splits import PAIRS, read_answers
from run_m1_baselines import read_export
from run_m2_preprocessing import ROOT, read_manifest, require_run_path

RUNS = ROOT / "runs"
POLICIES = ("neighbor", "full", "marginal")


def prepare_top(values, k):
    k = min(k, len(values))
    threshold = np.partition(values, len(values)-k)[len(values)-k]
    options = np.flatnonzero(values >= threshold)
    return options, -values[options], k


def choose(top, tie):
    options, priority, k = top
    return options[np.lexsort((tie[options], priority))[:k]]


def observe(dataset, pair):
    if dataset == "archive":
        return archive_observations()
    manifest, _ = read_manifest(DATA)
    field = "validation" if dataset == "short" else "train"
    obs = read_export(DATA, manifest[pair][field]["observations"], dtype={"id": str})
    if dataset == "short":
        return obs, (int(obs.timestamp.min()), int(obs.timestamp.max())+1)
    _, start, end = boundaries(manifest[pair])
    return obs[(obs.timestamp >= start) & (obs.timestamp < end)].reset_index(drop=True), (start, end)


def windows():
    for dataset in ("short", "replication", "archive"):
        for fold in (("archive",) if dataset == "archive" else PAIRS):
            yield dataset, fold, f"{dataset}-{fold}"


def freeze(out, repetitions):
    digests = {}
    for dataset, fold, label in windows():
        obs, _ = observe(dataset, fold)
        root = RUNS / (f"m2-validator-transitions-{dataset}-v1" if dataset != "replication" else
                       "m2-validator-replication-priorities-v1")
        fields = ("neighbor", "source", "target", "profile_frequency")
        scores = open_archive(root, fields) if dataset == "archive" else open_fold(root, fold, fields)
        base, full, margin = scores["neighbor"], .5*(scores["source"]+scores["target"]), scores["profile_frequency"]
        days = obs.timestamp.to_numpy() // DAY
        dates = np.unique(days)
        lexical = (obs.relation+":"+obs.id).to_numpy()
        queues = np.empty((3+repetitions, len(POLICIES), len(dates), 50), dtype=np.int32)
        for i, day in enumerate(dates):
            rows = np.flatnonzero(days == day)
            b, f, m = prepare_top(base[rows], 50), prepare_top(full[rows], 10), prepare_top(margin[rows], 10)
            tie = np.argsort(np.argsort(lexical[rows], kind="stable"), kind="stable")
            for iteration in range(len(queues)):
                if iteration == 0:
                    order = tie
                elif iteration == 1:
                    order = -tie
                elif iteration == 2:
                    order = np.arange(len(rows))
                else:
                    order = np.random.default_rng([int(day), iteration, 72342]).permutation(len(rows))
                original = choose(b, order)
                queues[iteration, 0, i] = rows[original]
                for policy, candidate in enumerate((f, m), start=1):
                    reserved = choose(candidate, order)
                    fill = original[~np.isin(original, reserved)]
                    queues[iteration, policy, i] = rows[np.r_[reserved, fill[:50-len(reserved)]]]
        path = out / f"{label}.npz"
        np.savez_compressed(path, queues=queues)
        digests[label] = sha256(path)
        print(label, repetitions, "paired random orders frozen", flush=True)
    dump(out / "freeze.json", {"sha256": digests, "policies": POLICIES, "random_repetitions": repetitions,
                               "deterministic": ["lexical", "reverse_lexical", "export_order"],
                               "code_sha256": sha256(Path(__file__))})


def evaluate(out):
    frozen = read_json(out / "freeze.json")
    if any(sha256(out / f"{k}.npz") != v for k, v in frozen["sha256"].items()):
        raise ValueError("Frozen tie comparison changed")
    by_window, group_cases = {}, defaultdict(list)
    for dataset, fold, name in windows():
        obs, (start, end) = observe(dataset, fold)
        answers = read_answers(CERT / "answers", start, end, obs)
        lookup = obs.reset_index(names="row").set_index(["relation", "id"])
        joined = answers.join(lookup[["row"]], on=["relation", "id"], validate="many_to_one")
        y = np.zeros(len(obs), bool)
        y[joined.row.to_numpy()] = True
        with np.load(out / f"{name}.npz") as saved:
            queues = saved["queues"]
        event_hits = y[queues].sum(axis=(2, 3))
        cases = np.array(sorted(answers.case_id.unique()))
        rows = np.zeros((len(obs),), dtype=np.uint64)
        if len(cases) >= 64:
            raise ValueError("Per-window bit mask exceeded its supported size")
        for j, case in enumerate(cases):
            rows[joined.row[joined.case_id == case].to_numpy()] |= np.uint64(1) << np.uint64(j)
        detected = np.bitwise_or.reduce(rows[queues].reshape(len(queues), len(POLICIES), -1), axis=-1)
        indicators = (detected[..., None] & (np.uint64(1) << np.arange(len(cases), dtype=np.uint64))) != 0
        group_cases[dataset].append((cases, indicators))
        by_window[name] = stats(event_hits, indicators.sum(axis=-1))
    grouped = {}
    for key, group in group_cases.items():
        unique = np.unique(np.concatenate([c for c, _ in group]))
        combined = np.zeros((*group[0][1].shape[:2], len(unique)), dtype=bool)
        for cases, v in group:
            combined[:, :, np.searchsorted(unique, cases)] |= v
        counts = combined.sum(axis=-1)
        grouped[key] = {"eligible_unique_cases": len(unique), "lexical": counts[0].tolist(),
                        "random_min_median_max": np.quantile(counts[3:], [0, .5, 1], axis=0).tolist(),
                        "random_graph_versus_neighbor": paired(counts[3:, 1]-counts[3:, 0])}
    dump(out / "verification.json", {"by_window": by_window, "distinct_cases": grouped, "policies": POLICIES})


def paired(delta):
    return {"more": int((delta > 0).sum()), "same": int((delta == 0).sum()), "fewer": int((delta < 0).sum()),
            "mean_difference": float(delta.mean())}


def stats(hits, cases):
    return {"deterministic_hits": hits[:3].tolist(), "deterministic_cases": cases[:3].tolist(),
            "random_hits_min_median_max": np.quantile(hits[3:], [0,.5,1], axis=0).tolist(),
            "random_cases_min_median_max": np.quantile(cases[3:], [0,.5,1], axis=0).tolist(),
            "paired_graph_case_difference": paired(cases[3:,1]-cases[3:,0])}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "evaluate"))
    cli.add_argument("--repetitions", type=int, default=256)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    require_run_path(args.output)
    if args.action == "freeze":
        if args.repetitions < 1:
            cli.error("Use at least one random tie order")
        args.output.mkdir(parents=True, exist_ok=False)
        freeze(args.output, args.repetitions)
    else:
        evaluate(args.output)

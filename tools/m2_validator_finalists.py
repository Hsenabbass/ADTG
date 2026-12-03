"""Score the context forest, joint neighbor distance, and direct mark-surprisal controls."""

import argparse
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

from file_context import sha256
from file_context_baselines import dump
from m2_validator_forest_ablation import forest_scores
from m2_validator_neighbors import coordinates
from m2_validator_periods import experiment
from m2_validator_review import calibrated
from run_m2_preprocessing import require_run_path


def local_distance(features, relations, cut, cap, seed):
    """Mean distance to up to 32 earlier examples on relation-local empirical coordinates."""
    raw = np.zeros(len(relations) - cut)
    rng = np.random.default_rng(seed)
    for group in np.unique(relations[cut:]):
        train = np.flatnonzero(relations[:cut] == group)
        if len(train) < 128:
            train = np.arange(cut)
        if cap and len(train) > cap:
            train = np.sort(rng.choice(train, cap, replace=False))
        if not len(train):
            raise ValueError("At least one earlier fitting example is required")
        query = np.flatnonzero(relations[cut:] == group)
        a, b = coordinates(features[train], features[cut + query])
        model = NearestNeighbors(algorithm="brute", n_neighbors=min(32,len(train)), n_jobs=1).fit(a)
        for begin in range(0, len(query), 2048):
            part = slice(begin, begin + 2048)
            raw[query[part]] = model.kneighbors(b[part])[0].mean(axis=1)
    return raw


def mark_controls(x, names):
    """One score per endpoint role from the strongest applicable mark's historical surprisal."""
    scores = {}
    for role in ("source", "target", "pair"):
        cols = [i for i, n in enumerate(names) if n.startswith("context:") and n.endswith(f"/{role}/surprisal")]
        if cols:
            scores[f"mark-{role}"] = np.nan_to_num(x[:, cols], nan=0.).max(axis=1)
    if scores:
        scores["mark-maximum"] = np.maximum.reduce(list(scores.values()))
    return scores


def score(block, seed=42, cap=0):
    x, r, b = block["X"], block["relation"], block["tgn"]
    names, cut, split = block["names"], block["cut"], int(block["split"])
    cal, test = slice(cut, split), slice(split, None)
    rcal, rtest = r[cal], r[test]
    def tail(raw):
        return calibrated(raw[:split-cut], raw[split-cut:], rcal, rtest)

    scores = {"tgn": b[test], "relation_tgn": calibrated(b[cal], b[test], rcal, rtest)}
    costs = {}
    begin = perf_counter()
    for key, raw in mark_controls(x[cut:], names).items():
        scores[key] = tail(raw)
    costs["direct_controls"] = perf_counter() - begin
    for family in ("context", "temporal"):
        begin = perf_counter()
        a, v = forest_scores(x[:cut], x[cal], x[test], names, family, seed)
        scores[family] = calibrated(a, v, rcal, rtest)
        costs[family] = perf_counter() - begin
    scores["context_temporal"] = (scores["context"] + scores["temporal"]) / 2
    begin = perf_counter()
    selected = [i for i, n in enumerate(names) if n.split(":", 1)[0] in ("temporal", "context")]
    raw = local_distance(x[:, selected], r, cut, cap, seed)
    scores["neighbor"] = tail(raw)
    costs["neighbor"] = perf_counter() - begin
    scores["anchor_neighbor"] = (scores["neighbor"] + scores["relation_tgn"]) / 2
    scores["anchor_context_temporal"] = (scores["relation_tgn"] + 2 * scores["context_temporal"]) / 3
    return scores, costs


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset", choices=["short", "long", "archive"])
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--refresh", type=int, default=7, help="Days between reference refreshes on a stream")
    cli.add_argument("--fit-days", type=int, default=4, help="Earlier complete fit dates on a stream")
    cli.add_argument("--cap", type=int, default=0, help="Maximum sampled rows per relation, zero for all")
    args = cli.parse_args()
    if args.refresh <= 0 or args.fit_days <= 0 or 0 < args.cap < 32 or args.cap < 0:
        cli.error("Invalid reference size or duration")
    if args.dataset == "short" and (args.refresh, args.fit_days) != (7, 4):
        cli.error("Short folds have one four-day fit and three-day calibration")
    require_run_path(args.output)
    args.output.mkdir(parents=True, exist_ok=False)
    dump(args.output / "contract.json", {"seed": args.seed, "neighbor_cap": args.cap, "refresh_days": args.refresh,
         "fit_days": args.fit_days, "calibration_days": 3, "dataset": args.dataset, "code_sha256": sha256(Path(__file__))})
    with threadpool_limits(1):
        experiment(args.dataset, args.output, partial(score, seed=args.seed, cap=args.cap), args.refresh, args.fit_days)

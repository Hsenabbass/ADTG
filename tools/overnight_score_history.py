"""Test if a frozen compatibility score is exceptional for the endpoints themselves."""
import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
import json
from time import perf_counter

import numpy as np
import pandas as pd

from src.data.loaders import load_events
from src.data.pipeline import sha256
from tools.compare_partner_allocation import block_labels, budget_results
from tools.overnight_review import read
from tools.overnight_study import PREPARED, OUT, RECORD
from tools.preservation_review import ranks


def shrink_cdf(previous, score, parent, strength):
    lower = bisect_left(previous, score)
    upper = bisect_right(previous, score)
    return ((lower + upper) / 2 + strength * parent) / (len(previous) + strength)


def percentiles(rows, prior=64):
    """Use earlier complete days from this review block, preserving its cold start."""
    archive = {}
    output = np.empty((len(rows), 3))
    for _, group in rows.groupby("day", sort=True):
        updates = defaultdict(list)
        for idx, score, rel, actor, resource in group[
            ["position", "score", "relation_id", "src_id", "dst_id"]
        ].itertuples(index=False, name=None):
            keys = ((), (rel,), (rel, "actor", actor), (rel, "resource", resource), (rel, actor, resource))
            root, relation, left, right, pair = [archive.get(key, ()) for key in keys]
            g = shrink_cdf(root, score, score, 1)
            r = shrink_cdf(relation, score, g, prior)
            a = shrink_cdf(left, score, r, prior)
            b = shrink_cdf(right, score, r, prior)
            p = shrink_cdf(pair, score, (a + b) / 2, prior)
            output[idx] = g, r, p
            for key in keys:
                updates[key].append(score)
        for key, values in updates.items():
            archive[key] = sorted([*archive.get(key, ()), *values])
    return output


def review(origin, size, seed, arm):
    folder = OUT / "runs" / f"f{origin}_{size}_{arm}_s{seed}"
    summary = read(folder / "summary.json")
    split = read(RECORD / "split_lock.json")[f"overnight_{origin}_{size}k"]
    _, first, end = split["offsets"]
    events = load_events(PREPARED, "train").iloc[first:end].set_index("event_idx")
    frame = events[["src_id", "dst_id", "relation_id", "timestamp", "action_id"]].copy()
    frame["day"] = frame.timestamp.dt.normalize()
    frame["position"] = np.arange(len(frame))
    results = {}
    for step in (5, 10):
        job, = [j for j in summary["jobs"].values() if j["stage"] == "score" and j["step"] == step]
        path = folder / job["attempt"] / "predictions.parquet"
        assert summary["complete"] and job["membership_sha256"] == split["val_sha"]
        assert sha256(path) == job["artifacts"][path.name]
        pred = pd.read_parquet(path).set_index("event_idx")
        assert frame.index.equals(pred.index) and pred.status.eq("ok").all()
        frame["score"] = frame[f"raw_{step}"] = pred.score
        t0 = perf_counter()
        frame[[f"{name}_{step}" for name in ("global", "relation", "pair")]] = percentiles(frame)
        seconds = perf_counter() - t0
        assert ranks(frame, frame.score).equals(ranks(frame, frame[f"global_{step}"]))
        evaluation = frame.join(block_labels(PREPARED, frame.index))
        results[str(step)] = {name: budget_results(evaluation, name, "raw", step)
                              for name in ("raw", "global", "relation", "pair")}
        results[str(step)]["additional_seconds"] = seconds
    (RECORD / f"score_history_f{origin}_{size}_{arm}_s{seed}.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("origins", type=int, nargs="+")
    parser.add_argument("--size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--arm", default="base")
    args = parser.parse_args()
    if 4 in args.origins:
        assert (RECORD / "confirmation_lock.json").is_file() and (RECORD / "score_history_lock.json").is_file()
    for origin in args.origins:
        review(origin, args.size, args.seed, args.arm)

"""Reapply the unchanged one-slot and five-exchange review policies to registered scores."""
from argparse import ArgumentParser
import json

import pandas as pd

from src.data.loaders import load_events
from src.data.pipeline import membership_sha256, sha256
from tools.apply_activity_review import apply
from tools.compare_partner_allocation import block_labels
from tools.overnight_review import read
from tools.overnight_study import PREPARED, OUT, RECORD
from tools.preservation_review import metric


def evaluate(origin, size, arm, seed):
    history = pd.concat([load_events(PREPARED, phase) for phase in ("warmup","train")], ignore_index=True)
    folder = OUT / "runs" / f"f{origin}_{size}_{arm}_s{seed}"
    jobs = read(folder / "summary.json")["jobs"].values()
    result = {}
    for step in (5, 10):
        job, = [j for j in jobs if j["step"] == step and j["stage"] == "score"]
        path = folder / job["attempt"] / "predictions.parquet"
        assert job["evaluator_valid"] and sha256(path) == job["artifacts"][path.name]
        predictions = pd.read_parquet(path)
        assert membership_sha256(predictions.event_idx) == job["membership_sha256"]
        events = history.set_index("event_idx").loc[predictions.event_idx, ["timestamp", "relation_id"]]
        table = events.join(block_labels(PREPARED, events.index))
        result[str(step)] = {}
        for mode in ("one", "exchange"):
            review, times = apply(history, predictions, mode)
            old, new = review.baseline_daily_rank, review.review_daily_rank
            assert table.index.equals(new.index)
            cells = {}
            for k in (50, 100):
                m = metric(table, old, new, k)
                m["gained_ids"] = table.index[table.label.eq(1) & old.gt(k) & new.le(k)].tolist()
                m["lost_ids"] = table.index[table.label.eq(1) & old.le(k) & new.gt(k)].tolist()
                cells[str(k)] = m
            result[str(step)][mode] = dict(budgets=cells, seconds=times)
    path = RECORD / f"prior_policy_f{origin}_{size}_{arm}_s{seed}.json"
    path.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("origins", nargs="+", type=int)
    parser.add_argument("--size", type=int, default=200)
    parser.add_argument("--arm", default="base")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if 4 in args.origins:
        assert (RECORD / "confirmation_lock.json").is_file()
    for origin in args.origins:
        evaluate(origin, args.size, args.arm, args.seed)

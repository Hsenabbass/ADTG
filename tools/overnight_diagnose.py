"""Describe high-scored unlabeled behavior and bound gains from reordering relation queues."""
import argparse
import json

import numpy as np
import pandas as pd

from src.data.loaders import load_events
from src.data.pipeline import sha256
from tools.compare_partner_allocation import block_labels
from tools.overnight_review import read
from tools.overnight_study import PREPARED, OUT, RECORD
from tools.preservation_review import ranks


def best_prefixes(day, k):
    # dp[j] holds the largest achievable label count after assigning j review slots.
    capacity = min(k, len(day))
    result = np.full(capacity+1, -capacity-1, dtype=int)
    result[0] = 0
    for _, relation in day.groupby("relation_id"):
        stream = relation.sort_values("rank").label.iloc[:capacity].to_numpy()
        prefix_hits = np.r_[0, np.cumsum(stream, dtype=int)]
        updated = result.copy()
        for take, hits in enumerate(prefix_hits[1:], start=1):
            updated[take:] = np.maximum(updated[take:], result[:-take] + hits)
        result = updated
    return int(result[capacity])


def evidence(group):
    gaps = group.loc[group.pair_gap_seconds.ge(0), "pair_gap_seconds"]
    return dict(events=len(group), actions={str(k):int(v) for k,v in group.action_id.value_counts().items()},
                no_previous_pair=int(group.pair_gap_seconds.lt(0).sum()),
                last_partner_for_both=int(group.partner_return.eq(0).sum()),
                absent_from_last_16_at_both=int(group.partner_return.eq(15).sum()),
                known_pair_gap_median_hours=float(gaps.median()/3600) if len(gaps) else None)


def diagnose(origin, size, model, step):
    folder = OUT / "runs" / f"f{origin}_{size}_{model}_s42"
    jobs = read(folder / "summary.json")["jobs"].values()
    job, = [j for j in jobs if j["stage"] == "score" and j["step"] == step]
    path = folder / job["attempt"] / "predictions.parquet"
    assert sha256(path) == job["artifacts"][path.name]
    pred = pd.read_parquet(path).set_index("event_idx").score
    _, start, end = read(RECORD / "split_lock.json")[f"overnight_{origin}_{size}k"]["offsets"]
    stream = load_events(PREPARED, "train").iloc[start:end].set_index("event_idx")
    assert stream.index.equals(pred.index)
    frame = stream[["action_id", "relation_id", "timestamp"]].copy()
    frame["day"] = frame.timestamp.dt.normalize()
    features = np.load(OUT / "sequence_features.npy", mmap_mode="r")[frame.index[0]:frame.index[-1]+1]
    frame["partner_return"], frame["pair_gap_seconds"] = features[:,0], features[:,2]
    frame["rank"] = ranks(frame, pred)
    frame = frame.join(block_labels(PREPARED, frame.index))
    frame["within_relation"] = frame.groupby(["day", "relation_id"])["rank"].rank(method="first").astype(int)
    positive = frame.label.eq(1)
    report = {}
    for k in (50, 100):
        hits = positive & frame["rank"].le(k)
        missed = positive & ~hits
        ceiling = sum(best_prefixes(day, k) for _, day in frame.groupby("day"))
        item = dict(labeled_hits=evidence(frame[hits]), missed_labels=evidence(frame[missed]),
                    high_unlabeled=evidence(frame[~positive & frame["rank"].le(k)]),
                    ordinary_unlabeled=evidence(frame[~positive & frame["rank"].gt(k)]),
                    hindsight_max_hits_moving_slots_between_relations=ceiling,
                    misses_already_below_budget_within_relation=int((missed & frame.within_relation.gt(k)).sum()))
        by_incident = {}
        for incident, group in frame[positive].explode("incident_ids").groupby("incident_ids"):
            by_incident[incident] = dict(labels=len(group), hits=int(group["rank"].le(k).sum()),
                                         best=int(group["rank"].min()), median=float(group["rank"].median()))
        item["incident_ranks"] = by_incident
        report[str(k)] = item
    (RECORD / f"diagnosis_f{origin}_{size}_{model}_{step}.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origins", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--size", type=int, default=200)
    parser.add_argument("--step", type=int, default=10)
    parser.add_argument("--model", default="base")
    args = parser.parse_args()
    if 4 in args.origins:
        assert (RECORD / "confirmation_lock.json").exists()
    for origin in args.origins:
        diagnose(origin, args.size, args.model, args.step)

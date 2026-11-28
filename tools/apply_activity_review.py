"""Produce a label-free daily review queue from stored scores inside canonical training."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.data.loaders import load_events
from tools.confirm_activity_review import exchange
from tools.preservation_replay import DAY, HOUR
from tools.preservation_review import candidate_ranks, ranks
from src.eval.activity_mix import activity_mix_evidence

FIELDS = ["event_idx", "timestamp", "src_id", "dst_id", "relation_id", "action_id"]


def routine_support(history, candidates):
    """Look up routine behavior only for the original top-50 alerts eligible to leave."""
    support = pd.Series(0, index=candidates.index, dtype="int64")
    needed = candidates.groupby(["src_id", "action_id"]).groups
    subset = history.loc[history.src_id.isin(candidates.src_id.unique())]
    for key, previous in subset.groupby(["src_id", "action_id"], sort=False):
        if key not in needed:
            continue
        times = previous.timestamp.to_numpy(dtype="datetime64[ns]").astype("int64")
        computers = previous.dst_id.to_numpy()
        for event in candidates.loc[needed[key]].itertuples():
            now = event.timestamp.value
            # Only earlier dates count as personal repetitions. Both ends respect
            # the exact 28-day boundary, including the time of day.
            start, stop = times.searchsorted((now - 28 * DAY, now // DAY * DAY))
            prior = times[start:stop]
            dates = prior // DAY
            delta = np.abs(prior % DAY - now % DAY)
            matching = (computers[start:stop] == event.dst_id) & (np.minimum(delta, DAY - delta) <= HOUR)
            matched = np.unique(dates[matching]).size
            if matched >= 8 and 2 * matched >= np.unique(dates).size:
                support.at[event.Index] = matched
    return support


def prepare(history, predictions):
    if not {"event_idx", "score"}.issubset(predictions):
        raise ValueError("Predictions need event_idx and score columns")
    ids = predictions.event_idx.to_numpy()
    if not len(ids) or not pd.api.types.is_integer_dtype(ids) or np.any(np.diff(ids) != 1):
        raise ValueError("Expected one nonempty contiguous, chronologically ordered evaluation window")
    if not np.isfinite(predictions.score.to_numpy(dtype=float)).all():
        raise ValueError("Scores must be finite")
    known = history.loc[history.event_idx.le(ids[-1]), FIELDS]
    if not known.timestamp.is_monotonic_increasing or not known.event_idx.is_unique:
        raise ValueError("History must be in chronological order with unique event identifiers")
    events = known.loc[known.event_idx.ge(ids[0])].set_index("event_idx").copy()
    if not np.array_equal(events.index, ids):
        raise ValueError("Scored observations do not match the supplied history")
    events["day"] = events.timestamp.dt.normalize()
    # The registered helper accepts a checkpoint-specific score column.
    events["score5"] = predictions.score.to_numpy()
    return known, events


def apply(history, predictions, policy):
    start = perf_counter()
    known, events = prepare(history, predictions)
    old = ranks(events, events.score5)
    ranked_at = perf_counter()
    events["activity_shift"] = activity_mix_evidence(known, events, actor="src_id", relation="relation_id")
    signal_at = perf_counter()
    if policy == "one":
        updated, _ = candidate_ranks(events, 5, "activity", "one")
    elif policy == "exchange":
        support = routine_support(known, events.loc[old.le(50)])
        updated = exchange(old, events, support)
    else:
        raise ValueError("Choose one or exchange")
    finished = perf_counter()
    result = events[["timestamp", "activity_shift"]].copy()
    result["score"] = events.score5
    result["baseline_daily_rank"] = old
    result["review_daily_rank"] = updated
    costs = dict(prepare_and_rank=ranked_at-start, activity_history=signal_at-ranked_at,
                 ordering=finished-signal_at, total=finished-start)
    return result, costs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared_root", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--policy", choices=["one", "exchange"], required=True)
    args = parser.parse_args()
    predictions = pd.read_parquet(args.predictions, columns=["event_idx", "score"])
    warm, train = [load_events(args.prepared_root, part)[FIELDS] for part in ("warmup", "train")]
    if not len(predictions) or predictions.event_idx.iloc[0] < train.event_idx.iloc[0]:
        raise ValueError("Choose a score window within canonical training")
    history = pd.concat([warm, train], ignore_index=True)
    reviewed, elapsed = apply(history, predictions, args.policy)
    if args.output.exists():
        raise FileExistsError(args.output)
    reviewed.to_parquet(args.output)
    print(f"{len(reviewed):,} events ordered in {elapsed['total']:.2f} seconds after reading inputs.")

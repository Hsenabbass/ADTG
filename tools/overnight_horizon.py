"""Measure how a frozen May model transfers as the scored stream grows to 500K events."""
import argparse
import json
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from src.data.loaders import load_events
from src.data.pipeline import membership_sha256, sha256
from src.eval.study_splits import load_study_frames
from src.models.base import iter_timestamp_group_batches
from src.models.one_hop_training import OneHopDetector
from tools.compare_partner_allocation import block_labels, budget_results
from tools.overnight_review import read
from tools.overnight_study import PREPARED, OUT, RECORD


def horizons(stream):
    lock = read(RECORD / "split_lock.json")
    first = lock["overnight_1_200k"]["offsets"][1]
    times = stream.timestamp
    boundaries = {}
    day = pd.Timedelta(days=1)
    for goal in (200000, 350000, 500000):
        midnight = times.iloc[first+goal].normalize()
        if goal == 200000 and times.searchsorted(midnight) - first < goal:
            midnight += day
        stop = int(times.searchsorted(midnight))
        part = stream.iloc[first:stop]
        assert 200000 <= len(part) <= 500000
        assert midnight <= pd.Timestamp(lock["overnight_4_200k"]["val_start"])
        boundaries[str(goal)] = dict(stop=stop, events=len(part), end_exclusive=str(midnight),
                                     membership=membership_sha256(part.event_idx))
    return boundaries


def write_lock():
    record = horizons(load_events(PREPARED, "train"))
    path = RECORD / "horizon_lock.json"
    if path.exists():
        assert read(path) == record
    else:
        path.write_text(json.dumps(record, indent=2) + "\n")


def frames_and_check(size, origin=1, end_offset=None):
    stream = load_events(PREPARED, "train")
    bounds = horizons(stream)
    assert bounds == read(RECORD / "horizon_lock.json")
    split = f"overnight_{origin}_{size}k"
    frames = load_study_frames(PREPARED, "full", split, include_validation=True)
    first, stop, _ = read(RECORD / "split_lock.json")[split]["offsets"]
    end_offset = bounds["500000"]["stop"] if end_offset is None else end_offset
    target = stream.iloc[stop:end_offset].copy()
    target["split"] = pd.Series("val", index=target.index, dtype=stream.split.dtype)
    for col in ("role_id", "dept_id"):
        seen = stream[col].iloc[first:stop].to_numpy()
        vocabulary = pd.Index(np.unique(seen[seen >= 0]))
        values = target[col].to_numpy()
        codes = vocabulary.get_indexer(values)
        target[col] = np.where(codes >= 0, codes, np.where(values == -1, -1, -2)).astype(values.dtype)
    pd.testing.assert_frame_equal(frames["val"], target.iloc[:len(frames["val"])])
    frames["val"] = target
    return frames, bounds


def score(arm, size, step, *, origin=1, end_offset=None, prefix="horizon", seed=42):
    frames, _ = frames_and_check(size, origin, end_offset)
    folder = OUT / "runs" / f"f{origin}_{size}_{arm}_s{seed}"
    jobs = read(folder / "summary.json")["jobs"].values()
    fit, = [j for j in jobs if j["stage"] == "fit"]
    official, = [j for j in jobs if j["stage"] == "score" and j["step"] == step]
    checkpoint = folder / fit["attempt"] / fit["checkpoints"][str(step)]
    predictions = folder / official["attempt"] / "predictions.parquet"
    assert sha256(checkpoint) == official["checkpoint_sha256"]
    assert sha256(predictions) == official["artifacts"][predictions.name]
    detector = OneHopDetector.restore(torch.load(checkpoint, map_location="cpu", weights_only=True))
    t0 = perf_counter()
    detector.bind_replay(**frames)
    for name in ("warmup", "train"):
        for batch in iter_timestamp_group_batches(frames[name], batch_size=1000):
            detector.update_state(batch)
    values = np.concatenate([detector.score_and_update(batch)
                             for batch in iter_timestamp_group_batches(frames["val"], batch_size=1000)])
    elapsed = perf_counter()-t0
    original_scores = pd.read_parquet(predictions)
    target = frames["val"]
    assert np.array_equal(original_scores.event_idx, target.event_idx.iloc[:len(original_scores)])
    np.testing.assert_allclose(values[:len(original_scores)], original_scores.score, rtol=0, atol=0)
    destination = OUT / f"{prefix}_{size}_{arm}_{step}.parquet"
    pd.DataFrame({"event_idx": target.event_idx.to_numpy(), "score": values}).to_parquet(destination)
    provenance = dict(checkpoint_sha256=official["checkpoint_sha256"], official_prefix=len(original_scores),
                      events=len(values), elapsed_seconds=elapsed, sha256=sha256(destination))
    (RECORD / f"{prefix}_{size}_{arm}_{step}_score.json").write_text(json.dumps(provenance, indent=2) + "\n")


def compare(arm, size, step):
    bounds = read(RECORD / "horizon_lock.json")
    stream = load_events(PREPARED, "train").set_index("event_idx")
    first = read(RECORD / "split_lock.json")[f"overnight_1_{size}k"]["offsets"][1]
    frame = stream.iloc[first:bounds["500000"]["stop"]][["timestamp", "relation_id", "action_id"]].copy()
    frame["day"] = frame.timestamp.dt.normalize()
    for model in {arm, "base"}:
        path = OUT / f"horizon_{size}_{model}_{step}.parquet"
        assert sha256(path) == read(RECORD / f"horizon_{size}_{model}_{step}_score.json")["sha256"]
        scores = pd.read_parquet(path).set_index("event_idx").score
        assert scores.index.equals(frame.index)
        frame[f"{model}_{step}"] = scores
    frame = frame.join(block_labels(PREPARED, frame.index))
    result = {}
    for goal, fixed in bounds.items():
        piece = frame.iloc[:fixed["events"]]
        assert membership_sha256(piece.index) == fixed["membership"]
        result[goal] = {model: budget_results(piece, model, "base", step) for model in {arm, "base"}}
    (RECORD / f"horizon_{size}_{arm}_{step}_result.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("lock", "score", "compare"))
    parser.add_argument("--size", type=int, default=200)
    parser.add_argument("--arm", default="base")
    parser.add_argument("--step", type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.operation == "lock":
        write_lock()
    elif args.operation == "score":
        score(args.arm, args.size, args.step)
    else:
        assert (RECORD / "replication_lock.json").exists()
        compare(args.arm, args.size, args.step)

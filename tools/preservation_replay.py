"""Reconstruct frozen one-hop input evidence, without reading incident annotations."""

import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data.loaders import load_events
from src.data.pipeline import sha256
from src.eval.study_splits import DEVELOPMENT_WINDOWS, load_study_frames, partition_facts
from src.models.one_hop import OneHopReplay
from src.models.one_hop_training import OneHopDetector
from tools.compare_action_surprise import read, score_job

OUT = Path("local_outputs/m6_62_preservation")
SNAPSHOT = Path("local_outputs/snapshots/r_on_before_login_hour")
HOUR = 3600 * 10**9
DAY = 24 * HOUR
BEGIN, END = 1577329, 1650222
FIELDS = ["event_idx", "raw_id", "timestamp", "src_id", "dst_id", "relation_id", "action_id"]


def extended_events(root, frames, split, end):
    """Project a longer evaluation stream using the original fit vocabulary."""
    train = load_events(root, "train")
    first, stop, _ = DEVELOPMENT_WINDOWS[split]
    extension = train.iloc[stop:end].copy()
    extension["split"] = pd.Series("val", index=extension.index, dtype=train.split.dtype)
    for name in ("role_id", "dept_id"):
        codes = train.iloc[first:stop][name]
        vocabulary = pd.Index(np.unique(codes[codes >= 0]))
        ranks = vocabulary.get_indexer(extension[name])
        extension[name] = np.where(ranks >= 0, ranks, np.where(extension[name] == -1, -1, -2)).astype(codes.dtype)
    assert extension.iloc[:len(frames["val"])].equals(frames["val"])
    return extension


def frames_for(root, month):
    fit_month = "october" if month == "november" else month
    split = "train_200k_" + fit_month
    frames = load_study_frames(root, "full", split, include_validation=True)
    study_dir = OUT / "december_original" if month == "december" else SNAPSHOT / fit_month
    expected = read(study_dir / "study.json")["execution"]["partitions"]
    assert {k: partition_facts(f) for k, f in frames.items()} == expected
    if month == "november":
        train = load_events(root, "train")
        extension = extended_events(root, frames, split, END)
        assert np.searchsorted(train.timestamp.to_numpy(), np.datetime64("2010-11-01")) == BEGIN
        assert np.searchsorted(train.timestamp.to_numpy(), np.datetime64("2010-11-15")) == END
        frames["val"] = extension
    return frames, fit_month


class PersonalHistory:
    """Strict rolling counts keyed by user/action, destination, and source clock hour."""

    def __init__(self, history):
        self.user_action = defaultdict(list)
        self.pair_action = defaultdict(list)
        self.clock = defaultdict(list)
        for e in history:
            key = (e.user, e.action)
            self.user_action[key].append(e.time)
            self.pair_action[key + (e.computer,)].append(e.time)
            self.clock[key + (e.time // HOUR % 24,)].append(e.time)

    def values(self, e):
        key = (e.user, e.action)
        def count(posting, days):
            return bisect_left(posting, e.time) - bisect_left(posting, e.time - days*DAY)
        times = self.user_action[key]
        n, recent = count(times, 28), count(times, 1)
        pair = count(self.pair_action[key + (e.computer,)], 28)
        hour = e.time // HOUR % 24
        near = sum(count(self.clock[key + ((hour+i) % 24,)], 28) for i in (-1, 0, 1))
        return n, recent, pair, near


def group_contributions(model, x, reference):
    """Exact line integral through the one-ReLU-layer head on encoded inputs."""
    w, b = [v.detach().numpy().astype(float) for v in (model.head[0].weight, model.head[0].bias)]
    out = -model.head[2].weight.detach().numpy().astype(float)[0]
    x = x.astype(float)
    h0, h1 = reference @ w.T + b, x @ w.T + b
    # On a straight path, the ReLU secant slope is the fraction in its active region.
    active = np.divide(h1.clip(min=0) - h0.clip(min=0), h1 - h0,
                       out=(h0 > 0).astype(float), where=h1 != h0)
    contributions = (x-reference) * ((active * out) @ w)
    expected = (h1.clip(min=0)-h0.clip(min=0)) @ out
    np.testing.assert_allclose(contributions.sum(axis=1), expected, atol=1e-9, rtol=1e-8)
    width = model.group_width
    current = x.shape[1] - 2 * (3*(width+3) + 6)
    groups = {"clock": contributions[:, :4].sum(axis=1), "attributes": contributions[:, 4:current].sum(axis=1)}
    pos = current
    for relation in model.relations:
        for scope in ("pair", "user_other", "pc_other"):
            groups[relation + "_" + scope] = contributions[:, pos:pos+width+3].sum(axis=1)
            pos += width+3
        groups[relation + "_elapsed"] = contributions[:, pos:pos+6].sum(axis=1)
        pos += 6
    assert pos == x.shape[1]
    return groups


def routine_values(counts):
    n, recent, pair, clock = counts.T
    return np.stack([np.log((n+.5)/(clock+.5)), np.log((n+.5)/(pair+.5)),
                     np.log((recent+1)/((n-recent)/27+1))], axis=1)


def action_percentiles(sample, targets, cal_actions, target_actions):
    result = np.empty_like(targets)
    for action in range(4):
        rows = target_actions == action
        for j, column in enumerate(sample.T):
            ref = np.sort(column[cal_actions == action])
            assert len(ref)
            values = targets[rows, j]
            result[rows, j] = (np.searchsorted(ref, values, "left") + np.searchsorted(ref, values, "right")) / (2*len(ref))
    return result


def path_scores(table, score_col, *, trace=False):
    """No recursive feedback. Each earlier event contributes its original frozen score."""
    opening, outward = {}, defaultdict(list)
    same, across, anchors, neighbors = [], [], [], []
    timestamps = table.timestamp.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    ids = table.event_idx.to_numpy() if "event_idx" in table else table.index.to_numpy()
    values = table[["src_id", "dst_id", "relation_id", "action_id", score_col]].to_numpy()
    for start, end in zip(np.r_[0, np.flatnonzero(np.diff(timestamps))+1],
                          np.r_[np.flatnonzero(np.diff(timestamps))+1, len(table)], strict=True):
        now = timestamps[start]
        def discounted(record):
            if record is None:
                return 0.
            t, score, _ = record
            assert t < now
            age = (now-t)/HOUR
            return score * 2**(-age/8) if age <= 8 else 0.
        for u, pc, _, _, _score in values[start:end]:
            anchor = max((opening.get((u, pc, rel)) for rel in (0, 1)), key=discounted)
            same.append(discounted(anchor))
            if trace:
                anchors.append(anchor[2] if same[-1] > 0 else -1)
            candidates = []
            for side, node, excluded in ((0, u, pc), (1, pc, u)):
                for rid in (0, 1):
                    records = outward[side, node, rid]
                    eligible = next((rec for other, rec in records if other != excluded), None)
                    candidates.append(eligible)
            neighbor = max(candidates, key=discounted)
            across.append(discounted(neighbor))
            if trace:
                neighbors.append(neighbor[2] if across[-1] > 0 else -1)
        for pos, (u, pc, r, a, score) in enumerate(values[start:end], start):
            record = (now, score, int(ids[pos]))
            opening[u, pc, r] = record if a in (0, 2) else None
            for side, node, other in ((0, u, pc), (1, pc, u)):
                key = side, node, r
                outward[key] = ([(other, record)] + [x for x in outward[key] if x[0] != other])[:2]
    return (same, across, anchors, neighbors) if trace else (same, across)


@torch.inference_mode()
def extract(root, month):
    frames, saved = frames_for(root, month)
    settings = read(SNAPSHOT / "manifest.json")
    models = {}
    for step in (5, 10):
        key = f"{saved}/checkpoint_{step}.pt"
        if month == "december":
            study_dir = OUT / "december_original"
            summary = read(study_dir / "summary.json")
            assert summary["complete"] and summary["mode"] == "preflight"
            fit, = (j for j in summary["jobs"].values() if j["stage"] == "fit")
            filename = fit["checkpoints"][str(step)]
            path = study_dir / fit["attempt"] / filename
            assert sha256(path) == fit["artifacts"][filename]
        else:
            path = SNAPSHOT / key
            assert sha256(path) == settings["checkpoints"][key]
        detector = OneHopDetector.restore(torch.load(path, map_location="cpu", weights_only=True))
        models[step] = detector.model
    replay = OneHopReplay(frames["warmup"], frames["train"], frames["val"], config=detector.history)
    assert replay.categories == detector.model.vocabularies and replay.preparation == detector.preparation
    start = len(frames["warmup"])
    stop = start + len(frames["train"])
    profile = PersonalHistory(replay._events)
    cal_ids = np.arange(start, stop, 100)
    cal = []
    for idx in cal_ids:
        e = replay._events[idx]
        replay._seek(bisect_left(replay._times, e.time))
        cal.append(replay.build(e))
    actions = np.array([replay._events[i].action for i in cal_ids])
    cal_routine = routine_values(np.array([profile.values(replay._events[i]) for i in cal_ids]))
    references = {}
    for step, model in models.items():
        x = np.concatenate([model.features(cal[i:i+64]).numpy() for i in range(0, len(cal), 64)])
        references[step] = np.array([x[actions == a].mean(axis=0, dtype=float) for a in range(4)])
    target_time = frames["val"].timestamp.iloc[0] if month != "november" else pd.Timestamp("2010-11-01")
    first = bisect_left(replay._times, target_time.value-8*HOUR)
    replay._seek(first)
    chunks = []
    while group := replay.next_group():
        examples = [replay.build(e) for e in group]
        group_actions = [e.action for e in group]
        data = {}
        for step, model in models.items():
            feature = model.features(examples)
            scores = torch.sigmoid(-model.head(feature).squeeze(1)).numpy()
            data[f"score{step}"] = scores
            if month in ("july", "october"):
                parts = group_contributions(model, feature.numpy(), references[step][group_actions])
                data.update({f"effect{step}_{k}":v for k,v in parts.items()})
        chunks.append(pd.DataFrame(data))
        replay.commit()
    work = pd.concat([frame[FIELDS] for frame in frames.values()], ignore_index=True).iloc[first:].reset_index(drop=True)
    assert np.array_equal(work.event_idx, np.arange(first, len(replay._events)))
    work = pd.concat([work, pd.concat(chunks, ignore_index=True)], axis=1)
    for step in models:
        if month == "december":
            job, = (j for j in summary["jobs"].values() if j["stage"] == "score" and j["step"] == step)
            path = study_dir / job["attempt"] / "predictions.parquet"
            assert sha256(path) == job["artifacts"][path.name]
            original = pd.read_parquet(path).set_index("event_idx").score
            assert np.array_equal(original.index, work.loc[work.event_idx.ge(stop),"event_idx"])
            np.testing.assert_allclose(work.loc[work.event_idx.ge(stop),f"score{step}"],original,atol=2e-6)
            work.loc[work.event_idx.ge(stop),f"score{step}"] = original.to_numpy()
        if month in ("july", "october"):
            registry = read(Path("verification/issue38_200k_results.json"))["periods"][month]
            _, _, original, _, _ = score_job(Path(registry["studies"]["200000"]["directory"]), step,
                                            frames["val"].set_index("event_idx"))
            mask = work.event_idx.ge(stop)
            np.testing.assert_allclose(work.loc[mask, f"score{step}"], original, atol=2e-6)
            work.loc[mask, f"score{step}"] = original.to_numpy()
        same, across, anchors, neighbors = path_scores(work, f"score{step}", trace=True)
        work[f"opening{step}"], work[f"outward{step}"] = same, across
        work[f"opening_parent{step}"], work[f"outward_parent{step}"] = anchors, neighbors
    selected = work[work.timestamp >= target_time].copy()
    counts = np.array([profile.values(replay._events[i]) for i in selected.event_idx])
    selected[["user_action28", "user_action1", "pair_action28", "clock_action28"]] = counts
    pct = action_percentiles(cal_routine, routine_values(counts), actions, selected.action_id.to_numpy())
    selected["routine"] = pct.max(axis=1)
    selected.to_parquet(OUT / f"{month}_unlabeled_evidence.parquet", index=False)
    print(month, len(selected), "unlabeled events", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared_root", type=Path)
    parser.add_argument("months", nargs="+", choices=["july", "october", "november", "december"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    for month in args.months:
        extract(args.prepared_root, month)

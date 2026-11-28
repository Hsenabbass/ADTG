"""Test an unusually short session on another user's regular computer as review evidence."""

import argparse
from collections import Counter, defaultdict, deque
from math import log
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from src.data.loaders import load_events
from src.data.pipeline import membership_sha256, sha256
from src.eval.study_splits import load_study_frames
from src.models.one_hop import OneHopReplay
from src.models.one_hop_training import OneHopDetector
from tools.compare_action_surprise import read
from tools.preservation_confirmation import uncertainty
from tools.preservation_replay import DAY, FIELDS, OUT, SNAPSHOT, extended_events
from tools.preservation_review import BUDGETS, RECORD, labeled, metric, ranks, review_order

FRESH = {
    "august": ("july", "2010-08-02", "2010-08-16", 1100185, 1175700),
    "late_november": ("october", "2010-11-15", "2010-11-29", 1650222, 1710266),
}
COLUMNS = ["duration_minutes", "prior_closes", "short_percentile", "prior_on_pc",
           "prior_other_owner_fraction", "prior_user_on_pc", "priority"]


def visit_evidence(events, first):
    """All rows at a time observe the same opening, durations and logon counts."""
    times = events.timestamp.to_numpy(dtype="datetime64[ns]").astype("int64")
    assert np.all(times[1:] >= times[:-1])
    users, pcs, actions = (events[k].to_numpy() for k in ("src_id", "dst_id", "action_id"))
    output = np.zeros((len(events)-first, len(COLUMNS)))
    opened = {}
    durations = defaultdict(deque)
    window = deque()
    by_pc = defaultdict(Counter)
    totals = Counter()
    changes = np.r_[0, np.flatnonzero(np.diff(times))+1, len(times)]
    # Only session starts within the rolling window contribute to ownership.
    for left, right in zip(changes[:-1], changes[1:], strict=True):
        now = times[left]
        cutoff = now - 28*DAY
        while window and window[0][0] < cutoff:
            _, user, pc = window.popleft()
            by_pc[pc][user] -= 1
            totals[pc] -= 1
            if by_pc[pc][user] == 0:
                del by_pc[pc][user]
        completed = {}
        for i in range(left, right):
            if actions[i] != 1:
                continue
            user, pc = users[i], pcs[i]
            pair = (user, pc)
            opening = opened.get(pair)
            if opening is None:
                continue
            assert opening < now
            duration = now-opening
            completed[pair] = duration
            history = durations[user]
            while history and history[0][0] < cutoff:
                history.popleft()
            if i < first:
                continue
            n = len(history)
            percentile = (1 + sum(d <= duration for _, d in history))/(1+n)
            total = totals[pc]
            own = by_pc[pc][user]
            largest_other = max((v for u, v in by_pc[pc].items() if u != user), default=0)
            other_fraction = largest_other/total if total else 0.
            score = 0.
            if n >= 20 and total >= 5 and percentile <= .1 and other_fraction >= .5:
                score = -log(percentile) * -log((own+.5)/(total+1))
            output[i-first] = (duration/60e9,n,percentile,total,other_fraction,own,score)
        for (user, _pc), duration in completed.items():
            durations[user].append((now, duration))
        for i in range(left, right):
            user, pc, action = users[i], pcs[i], actions[i]
            if action == 0:
                opened[user, pc] = now
                window.append((now,user,pc))
                totals[pc] += 1
                by_pc[pc][user] += 1
            elif action == 1:
                opened.pop((user,pc),None)
    return pd.DataFrame(output,index=events.event_idx.iloc[first:],columns=COLUMNS)


@torch.inference_mode()
def frozen_extension(root, month):
    origin, start, end, begin, stop = FRESH[month]
    split = "train_200k_" + origin
    frames = load_study_frames(root, "full", split, include_validation=True)
    stream = load_events(root,"train")
    assert [stream.timestamp.searchsorted(pd.Timestamp(t)) for t in (start,end)] == [begin,stop]
    frames["val"] = extended_events(root,frames,split,stop)
    checkpoints = read(SNAPSHOT / "manifest.json")["checkpoints"]
    models = {}
    for step in (5,10):
        name=f"{origin}/checkpoint_{step}.pt"
        assert sha256(SNAPSHOT/name) == checkpoints[name]
        detector = OneHopDetector.restore(torch.load(SNAPSHOT/name,map_location="cpu",weights_only=True))
        models[step] = detector.model
    replay = OneHopReplay(frames["warmup"],frames["train"],frames["val"],config=detector.history)
    assert replay.categories == detector.model.vocabularies and replay.preparation == detector.preparation
    target = stream.iloc[begin:stop][FIELDS].copy()
    replay._seek(int(target.event_idx.iloc[0]))
    scores = {s:[] for s in models}
    while group := replay.next_group():
        inputs = [replay.build(e) for e in group]
        for step, model in models.items():
            scores[step].extend(torch.sigmoid(-model.head(model.features(inputs)).squeeze(1)).tolist())
        replay.commit()
    for step, values in scores.items():
        target[f"score{step}"] = values
    target.to_parquet(OUT / f"{month}_unlabeled_evidence.parquet",index=False)


def run(root, month):
    if month in FRESH:
        development = [read(RECORD/f"{m}_brief_visits.json") for m in ("july","october")]
        cells = [v for d in development for v in d["methods"].values()]
        if not (all(v[str(k)]["lost"] == 0 for v in cells for k in BUDGETS)
                and any(v["50"]["gained"] for v in development[1]["methods"].values())):
            raise ValueError("Historical advancement rule failed")
        assert all(d["code_sha256"] == sha256(Path(__file__)) for d in development)
        frozen_extension(root,month)
    bare = pd.read_parquet(OUT/f"{month}_unlabeled_evidence.parquet").set_index("event_idx")
    cols = ["event_idx","timestamp","src_id","dst_id","action_id"]
    history = pd.concat([load_events(root,p)[cols] for p in ("warmup","train")],ignore_index=True)
    source = history.iloc[:int(bare.index[-1])+1]
    features = visit_evidence(source,int(bare.index[0]))
    assert np.array_equal(features.index,bare.index)
    # Join annotations only once the causal priorities and checkpoint scores exist.
    t = labeled(root,month)
    report = dict(code_sha256=sha256(Path(__file__)),events=len(t),membership_sha256=membership_sha256(t.index),
                  eligible=int(features.priority.gt(0).sum()),eligible_labeled=int((features.priority.gt(0)&t.label.eq(1)).sum()),
                  methods={},baseline_ap={},weeks={},uncertainty={})
    ledger = t[["raw_id","timestamp","action_id","label","incident_ids"]].join(features)
    for step in (5,10):
        old = ranks(t,t[f"score{step}"])
        new = old.copy()
        for _day,rows in t.groupby("day"):
            base = old.loc[rows.index].sort_values().index
            better = features.loc[base].sort_values("priority",ascending=False,kind="stable").index
            order = review_order(base.to_numpy(),better.to_numpy(),"one")
            new.loc[order] = np.arange(1,len(order)+1)
        report["methods"][step] = {k:metric(t,old,new,k) for k in BUDGETS}
        report["baseline_ap"][step] = float(average_precision_score(t.label,t[f"score{step}"])) if t.label.any() else None
        if month in FRESH:
            assert t.day.nunique()==14
            report["uncertainty"][step] = {k:uncertainty(t,old,new,k) for k in BUDGETS}
            week = (t.day - t.day.min()).dt.days//7
            report["weeks"][step] = {int(w):{k:metric(rows,old.loc[rows.index],new.loc[rows.index],k) for k in BUDGETS}
                                      for w,rows in t.groupby(week)}
        ledger[f"baseline_{step}"],ledger[f"brief_one_{step}"]=old,new
    ledger[ledger.label.eq(1) | ledger.filter(regex=r"_(5|10)$").le(100).any(axis=1)].to_csv(OUT/f"{month}_brief_visits.csv")
    (RECORD/f"{month}_brief_visits.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(month,report["eligible"],report["methods"],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("months",nargs="+",choices=["july","october",*FRESH])
    args=parser.parse_args()
    torch.set_num_threads(1)
    for name in args.months:
        run(args.root,name)

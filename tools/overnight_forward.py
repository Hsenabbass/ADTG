"""Evaluate every complete week between registered origins using the preceding frozen model."""
import json

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import average_precision_score
import torch

from src.data.loaders import load_events
from src.data.pipeline import membership_sha256, sha256
from src.models.base import format_predictions_table
from src.models.relation_change import uncertainty_of_increase
from src.models.relation_forecast import Postings, previous_counts, proportions, SCOPES, upper_surprise
from tools.apply_activity_review import apply
from tools.compare_partner_allocation import block_labels
from tools.overnight_followup import wait_for
from tools.overnight_horizon import score
from tools.overnight_joint import empirical_tail
from tools.overnight_study import OUT, PREPARED, RECORD
from tools.overnight_review import read
from tools.preservation_review import metric, ranks


def evaluate(spec, arm="base", seed=42):
    i, end = spec["origin"], spec["end_offset"]
    spl = read(RECORD / "split_lock.json")[f"overnight_{i}_200k"]
    first, stop, _ = spl["offsets"]
    stem = "horizon" if i==1 else f"forward_f{i}"
    if seed != 42:
        stem += f"_s{seed}"
    trajectory = OUT / f"{stem}_200_{arm}_10.parquet"
    if not trajectory.exists():
        score(arm,200,10,origin=i,end_offset=end,prefix=stem,seed=seed)
    src = read(RECORD / f"{stem}_200_{arm}_10_score.json")
    assert sha256(trajectory) == src["sha256"]
    stream = load_events(PREPARED,"train")
    fit, target = stream.iloc[first:stop], stream.iloc[stop:end].set_index("event_idx")
    raw = pd.read_parquet(trajectory).set_index("event_idx").score.iloc[:len(target)]
    assert raw.index.equals(target.index)
    history = pd.concat([load_events(PREPARED,"warmup"),stream.iloc[:end]],ignore_index=True)
    vocab, freq = np.unique(fit.relation_id,return_counts=True)
    pop = (np.r_[freq,0]+.5)/(len(fit)+.5*(len(vocab)+1))
    index = Postings(history,vocab)
    f = read(RECORD/f"forecast_f{i}_200.json")["models"]["pair"]
    params = np.array([np.log(f["endpoint_prior_weight"]),np.log(f["kappa"]),
                       np.log(f["pair_prior_weight"]),logit(f["actor_weight"])])
    q = proportions(params,previous_counts(index,target,SCOPES[2]),pop)
    recent = index.counts(target,SCOPES[2],7,0)
    marks = pd.Index(vocab).get_indexer(target.relation_id)
    marks = np.where(marks>=0,marks,len(vocab))
    loc = np.arange(len(target)), marks
    changed = upper_surprise(q[loc], f["kappa"], recent[loc],recent.sum(axis=1))
    mix = read(RECORD/f"confidence_fit_f{i}_200.json")
    uncertainty, _ = uncertainty_of_increase(recent,q,marks,mix["concentration"],mix["log_prior_odds"])
    with np.load(OUT/f"calibration_f{i}_200_{arm}_s{seed}_10.npz") as c:
        assert c["fit_sha"].item() == spl["fit_sha"] and c["checkpoint"].item()==src["checkpoint_sha256"]
        neural = empirical_tail(c["neural"],raw.to_numpy(),1-raw.to_numpy())
        p = np.exp(-changed)
        joint = -np.log(np.minimum(neural,np.maximum(p,empirical_tail(c["change"],changed,p))))
    with np.load(OUT/f"confidence_f{i}_200.npz") as c:
        shift = np.maximum(uncertainty, empirical_tail(c["cal"],-np.log(uncertainty),uncertainty))
        confidence = -np.log(np.minimum(neural,shift))
    initial = pd.read_parquet(OUT/f"joint_f{i}_200_{arm}_s{seed}.parquet").joint_10
    np.testing.assert_allclose(initial,joint[:len(initial)],atol=1e-10,rtol=0)
    initial_c = pd.read_parquet(OUT/f"confidence_ranks_f{i}_200_{arm}_s{seed}.parquet").confidence_joint_10
    np.testing.assert_allclose(initial_c,confidence[:len(initial_c)],atol=1e-10,rtol=0)
    table = target[["timestamp","relation_id","action_id"]].assign(base=raw,tail_joint=joint,confidence_joint=confidence)
    table = table.loc[table.timestamp.ge(pd.Timestamp(spec["gap_start"]))].copy()
    assert len(table) == spec["gap_rows"]
    table["day"] = table.timestamp.dt.normalize()
    queued, _ = apply(history, format_predictions_table(table.index, table.base.to_numpy()), "exchange")
    table["five_rank"] = queued.review_daily_rank
    for name in ("base","tail_joint","confidence_joint"):
        table[f"{name}_rank"] = ranks(table,table[name])
    table = table.join(block_labels(PREPARED,table.index))
    def measure(rows):
        result = {}
        for name in ("base","five","tail_joint","confidence_joint"):
            by_budget = {}
            for b in (50,100):
                m = metric(rows,rows.base_rank,rows[f"{name}_rank"],b)
                mask = rows.label.eq(1)
                m["gained_ids"] = rows.index[mask & rows.base_rank.gt(b) & rows[f"{name}_rank"].le(b)].tolist()
                m["lost_ids"] = rows.index[mask & rows.base_rank.le(b) & rows[f"{name}_rank"].gt(b)].tolist()
                by_budget[str(b)] = m
            if name!="five" and rows.label.any():
                by_budget["ap"] = float(average_precision_score(rows.label,rows[name]))
            result[name] = by_budget
        return result
    by_week = {}
    dates = (table.day-table.day.min()).dt.days//7
    for _,part in table.groupby(dates):
        assert part.day.nunique() == 7
        by_week[str(part.day.min().date())] = measure(part)
    tag = f"forward_f{i}" if arm=="base" else f"forward_f{i}_{arm}"
    if seed!=42:
        tag += f"_s{seed}"
    table.loc[table.label.eq(1)].to_parquet(OUT/f"{tag}_labeled.parquet")
    result = dict(origin=i,arm=arm,seed=seed,events=len(table),val_sha=membership_sha256(table.index),
                  all=measure(table),weeks=by_week)
    (RECORD/f"{tag}_results.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    from argparse import ArgumentParser
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=["base","older_t","peer_exercise","peer_exercise_timing"], default="base")
    parser.add_argument("--seed", type=int, choices=[42,43], default=42)
    args = parser.parse_args()
    wait_for(lambda:(RECORD/"confirmation_lock.json").exists())
    torch.set_num_threads(4)
    for item in read(RECORD/"forward_gap_lock.json")["windows"]:
        evaluate(item,arm=args.arm,seed=args.seed)
        print("Scored intervening weeks",item["origin"],flush=True)

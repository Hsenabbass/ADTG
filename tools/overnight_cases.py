"""Explain each labeled queue change using the two actual scores and earlier type counts."""
from argparse import ArgumentParser
import json

import numpy as np
import pandas as pd
from scipy.special import logit

from src.data.loaders import load_events
from src.models.base import format_predictions_table
from src.models.relation_forecast import Postings, previous_counts, proportions, SCOPES, empirical_tail
from tools.apply_activity_review import apply
from tools.compare_partner_allocation import block_labels
from tools.overnight_review import read
from tools.overnight_study import OUT, PREPARED, RECORD
from tools.preservation_review import audit_sources, ranks


def ranges(rows, difference):
    groups = sorted(set().union(*rows.incident_ids))
    totals = [int(difference[~rows.incident_ids.map(lambda ids: label in ids)].sum()) for label in groups]
    return [min(totals),max(totals)] if totals else []


def cases(origin):
    size = 200
    stream = load_events(PREPARED,"train")
    start,stop,end = read(RECORD/"split_lock.json")[f"overnight_{origin}_200k"]["offsets"]
    fit = stream.iloc[start:stop]
    target = stream.iloc[stop:end].set_index("event_idx")
    history = pd.concat([load_events(PREPARED,"warmup"),stream.iloc[:end]],ignore_index=True)
    vocab, freq = np.unique(fit.relation_id,return_counts=True)
    pop = (np.r_[freq,0]+.5)/(len(fit)+.5*(len(vocab)+1))
    posts = Postings(history,vocab)
    f = read(RECORD/f"forecast_f{origin}_200.json")["models"]["pair"]
    params = np.array([np.log(f["endpoint_prior_weight"]),np.log(f["kappa"]),
                       np.log(f["pair_prior_weight"]),logit(f["actor_weight"])])
    old = previous_counts(posts,target,SCOPES[2])
    recent = posts.counts(target,SCOPES[2],7,0)
    q = proportions(params,old,pop)
    mark = pd.Index(vocab).get_indexer(target.relation_id)
    loc = np.arange(len(target)),np.where(mark>=0,mark,len(vocab))
    raw = pd.read_parquet(OUT/f"joint_f{origin}_200_base_s42.parquet")
    confident = pd.read_parquet(OUT/f"confidence_ranks_f{origin}_200_base_s42.parquet")
    assert raw.index.equals(target.index) and confident.index.equals(target.index)
    table = target[["raw_id","timestamp","src_id","dst_id","relation_id","action_id"]].copy()
    table["expected_type_share"] = q[loc]
    table["old_typed"],table["old_all"] = old[0][loc],old[0].sum(axis=1)
    table["recent_typed"],table["recent_all"] = recent[loc],recent.sum(axis=1)
    table["day"] = target.timestamp.dt.normalize()
    table = table.join(block_labels(PREPARED,table.index))
    positive = table.label.eq(1)
    table["answer_source"] = audit_sources(PREPARED,table)
    report = {}
    for step in (5,10):
        baseline_score = raw[f"base_{step}"]
        change_score = raw[f"change_{step}"]
        with np.load(OUT/f"calibration_f{origin}_200_base_s42_{step}.npz") as c:
            neural_tail = empirical_tail(c["neural"],baseline_score,1-baseline_score)
            u = np.exp(-change_score.to_numpy())
            shift_tail = np.maximum(u,empirical_tail(c["change"],change_score,u))
        table[f"neural_tail_{step}"] = neural_tail
        table[f"shift_tail_{step}"] = shift_tail
        table[f"driven_by_change_{step}"] = shift_tail < neural_tail
        old_rank = ranks(table,baseline_score)
        mixed_rank = ranks(table,raw[f"joint_{step}"])
        other_rank = ranks(table,confident[f"confidence_joint_{step}"])
        policy,_ = apply(history,format_predictions_table(table.index,baseline_score.to_numpy()),"exchange")
        table[f"original_rank_{step}"],table[f"joint_rank_{step}"] = old_rank,mixed_rank
        table[f"confidence_rank_{step}"],table[f"five_rank_{step}"] = other_rank,policy.review_daily_rank
        for k in (50,100):
            a,b = old_rank.le(k),mixed_rank.le(k)
            gain, loss = b & ~a, a & ~b
            # The unchanged neural order and a pointwise maximum imply that every promotion needs extra evidence.
            assert table.loc[gain,f"driven_by_change_{step}"].all()
            groups = {"gained_labels":positive & gain,"lost_labels":positive & loss,"retained_labels":positive & a & b,
                      "missed_labels":positive & ~a & ~b,"new_unlabeled":~positive & gain,"top_unlabeled":~positive & b}
            details = {}
            for name,mask in groups.items():
                subset = table[mask]
                fractions = (subset.recent_typed+1)/(subset.recent_all+1)
                details[name] = dict(events=len(subset),change_driven=int(subset[f"driven_by_change_{step}"].sum()),
                                     no_old_pair=int(subset.old_all.eq(0).sum()),no_old_type=int(subset.old_typed.eq(0).sum()),
                                     median_expected_fraction=float(subset.expected_type_share.median()) if len(subset) else None,
                                     median_observed_fraction=float(fractions.median()) if len(subset) else None)
            per_ref = {}
            for name, rank in (("original",old_rank),("five",policy.review_daily_rank)):
                original = rank.le(k)
                delta = b.astype(int) - original.astype(int)
                incs = lambda mask:set().union(*table.loc[mask & positive,"incident_ids"])
                new,prev = incs(b),incs(original)
                per_ref[name] = dict(gained_ids=table.index[positive & b & ~original].tolist(),
                                     lost_ids=table.index[positive & original & ~b].tolist(),
                                     gained_incidents=sorted(new-prev),lost_incidents=sorted(prev-new),
                                     net_after_omitting_one_incident=ranges(table[positive],delta[positive]))
            report[f"{step}_{k}"] = dict(groups=details,comparisons=per_ref)
    table.loc[positive].to_csv(OUT/f"cases_f{origin}_200_s42.csv")
    (RECORD/f"cases_f{origin}_200_s42.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("origins",type=int,nargs="+")
    args=p.parse_args()
    if 4 in args.origins:
        assert (RECORD/"confirmation_lock.json").exists()
    for i in args.origins:
        cases(i)

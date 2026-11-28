"""Validate learned regime confidence on the locked training and review memberships."""
from argparse import ArgumentParser
import json
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from src.data.loaders import load_events
from src.data.pipeline import membership_sha256
from src.models.relation_change import fit_mixture, uncertainty_of_increase
from src.models.relation_forecast import Postings, previous_counts, proportions, SCOPES, weekly_cells
from tools.compare_partner_allocation import block_labels, budget_results
from tools.overnight_joint import empirical_tail
from tools.overnight_review import read
from tools.overnight_study import OUT, PREPARED, RECORD


def estimate(origin, size):
    t0 = perf_counter()
    stream = load_events(PREPARED,"train")
    first, stop, end = read(RECORD/"split_lock.json")[f"overnight_{origin}_{size}k"]["offsets"]
    train = stream.iloc[first:stop]
    both = stream.iloc[first:end]
    facts = read(RECORD/f"forecast_f{origin}_{size}.json")["models"]["pair"]
    par = np.array([np.log(facts["endpoint_prior_weight"]),np.log(facts["kappa"]),
                    np.log(facts["pair_prior_weight"]),logit(facts["actor_weight"])])
    vocab, freq = np.unique(train.relation_id, return_counts=True)
    population = (np.r_[freq,0]+.5)/(len(train)+.5*(len(vocab)+1))
    history = pd.concat([load_events(PREPARED,"warmup"),stream.iloc[:end]],ignore_index=True)
    postings = Postings(history, vocab)
    cells, counts = weekly_cells(train, SCOPES[2], vocab)
    def ordinary(frame):
        return proportions(par,previous_counts(postings, frame, SCOPES[2]),population)
    concentration, odds = fit_mixture(counts,ordinary(cells),facts["kappa"])
    recent = postings.counts(both,SCOPES[2],7,0)
    labels = pd.Index(vocab).get_indexer(both.relation_id)
    marks = np.where(labels>=0,labels,len(vocab))
    uncertainty, prediction = uncertainty_of_increase(recent, ordinary(both), marks, concentration, odds)
    cal, measured = -np.log(uncertainty[:len(train)]), -np.log(uncertainty[len(train):])
    learned = np.maximum(np.exp(-measured), empirical_tail(cal, measured, np.exp(-measured)))
    np.savez_compressed(OUT/f"confidence_f{origin}_{size}.npz",cal=cal, learned=learned, raw=measured,
                        val_sha=membership_sha256(both.event_idx.iloc[len(train):]))
    fit = dict(variation_probability=float(expit(odds)), log_prior_odds=odds, concentration=concentration,
               fit_cells=len(cells), fit_events=len(train), fit_and_score_seconds=perf_counter()-t0,
               validation_next_type_nll=float(-np.log(prediction[len(train):]).mean()))
    (RECORD/f"confidence_fit_f{origin}_{size}.json").write_text(json.dumps(fit,indent=2)+"\n")


def compare(origin, size, arm, seed):
    info = OUT/f"confidence_f{origin}_{size}.npz"
    if not info.exists():
        estimate(origin, size)
    with np.load(info) as values:
        change = values["learned"]
        measured = values["raw"]
        membership = values["val_sha"].item()
    target = pd.read_parquet(OUT/f"forecast_f{origin}_{size}.parquet")[["timestamp","relation_id","action_id","day"]]
    primary = pd.read_parquet(OUT/f"joint_f{origin}_{size}_{arm}_s{seed}.parquet")
    assert membership_sha256(target.index) == membership and target.index.equals(primary.index)
    target = target.join(block_labels(PREPARED,target.index))
    report = {}
    for step in (5,10):
        original = primary[f"base_{step}"].to_numpy()
        with np.load(OUT / f"calibration_f{origin}_{size}_{arm}_s{seed}_{step}.npz") as cal:
            neural = empirical_tail(cal["neural"], original, 1-original)
        target[f"base_{step}"] = original
        target[f"tail_joint_{step}"] = primary[f"joint_{step}"]
        target[f"confidence_only_{step}"] = measured
        target[f"confidence_joint_{step}"] = -np.log(np.minimum(neural,change))
        report[str(step)] = {a:budget_results(target,a,"base",step) for a in ("base","tail_joint","confidence_only","confidence_joint")}
        report[str(step)]["versus_tail_joint"] = budget_results(target,"confidence_joint","tail_joint",step)
    target[[c for c in target.columns if c.startswith("confidence_joint_")]].to_parquet(
        OUT/f"confidence_ranks_f{origin}_{size}_{arm}_s{seed}.parquet")
    (RECORD/f"confidence_f{origin}_{size}_{arm}_s{seed}.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("origin",type=int)
    p.add_argument("size",type=int)
    p.add_argument("--arm",default="base")
    p.add_argument("--seed",type=int,default=42)
    args=p.parse_args()
    if args.origin==4:
        assert (RECORD/"confirmation_lock.json").is_file()
    compare(args.origin,args.size,args.arm,args.seed)

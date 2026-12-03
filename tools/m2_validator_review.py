"""Compare frozen TGN calibration, conditional scores and source-day review on matched rows."""

import argparse
from bisect import bisect_left, insort
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, IsolationForest
from threadpoolctl import threadpool_limits

from file_context import DAY, sha256
from file_context_baselines import dump
from prepare_m1_splits import PAIRS
from run_m1_baselines import read_export
from run_m2_preprocessing import ROOT, require_run_path, read_manifest
from m2_validator_study import evaluate, freeze, load_cache


def calibrated(reference, values, group_ref, group_eval):
    """Finite upper-tail log score. Undersupported groups use the pooled reference."""
    out = np.empty(len(values))
    for g in np.unique(group_eval):
        selected = reference[group_ref == g]
        ordered = np.sort(selected if len(selected) >= 30 else reference)
        mask = group_eval == g
        exceed = len(ordered) - np.searchsorted(ordered, values[mask], side="left")
        out[mask] = np.log1p(len(ordered)) - np.log1p(exceed)
    return out


def review(scores, time, src, tie):
    """Count higher-priority rows per source and date, before arrival or through day close."""
    past, close = np.empty(len(src), dtype=int), np.empty(len(src), dtype=int)
    day = time // DAY
    order = np.lexsort((tie, -scores, src, day))
    breaks = np.r_[0, 1+np.flatnonzero((np.diff(day[order])!=0)|(np.diff(src[order])!=0)), len(src)]
    for a,b in zip(breaks[:-1], breaks[1:], strict=True):
        rows = order[a:b]
        close[rows] = np.arange(len(rows))
        chronological = rows[np.argsort(time[rows], kind="stable")]
        stamps = time[chronological]
        groups = np.r_[0, 1+np.flatnonzero(np.diff(stamps)), len(stamps)]
        earlier = []
        for lo,hi in zip(groups[:-1],groups[1:], strict=True):
            batch = chronological[lo:hi]
            for j in batch:
                past[j] = bisect_left(earlier, close[j])
            for j in batch:
                insort(earlier, close[j])
    return scores-np.log1p(past), scores-np.log1p(close)


def compare(cache, tie, seed):
    s = int(cache["split"])
    times = cache["time"]
    cut = int(np.searchsorted(times, times[s]-3*DAY))
    if not 0 < cut < s or times[cut-1] >= times[cut]:
        raise ValueError("Need disjoint fitting and calibration periods")
    base, rel, x = cache["tgn"], cache["relation"], cache["X"]
    ref, val = slice(cut,s), slice(s,None)
    def tail(values, groups):
        return calibrated(values[ref], values[val], groups[ref], groups[val])
    zeros = np.zeros(len(rel), dtype=np.int64)
    scores, costs, diagnostics = {"tgn":base[val]}, {}, {}
    start = perf_counter()
    scores["pooled_tgn"] = tail(base, zeros)
    anchor = scores["relation_tgn"] = tail(base, rel)
    costs["calibration"] = perf_counter()-start
    # Conditioning on the focal action subsumes the relation for the declared CERT vocabulary.
    marks = [i for i,n in enumerate(cache["names"]) if n.startswith("context:") and "/activity/value/" in n]
    marked = np.nan_to_num(x[:, marks])
    if not np.all(marked.sum(axis=1) == 1):
        raise ValueError("Action calibration needs one observed focal action per row")
    action = marked.argmax(axis=1)
    scores["action_tgn"] = tail(base, action)

    start = perf_counter()
    for name, values in zip(("arrival_review", "day_close_review"),
                            review(anchor,times[val],cache["source"][val],tie), strict=True):
        scores[name] = values
    costs["both_reviews"] = perf_counter()-start

    # Forecast TGN score conditional on genuinely observed evidence without labels.
    # Split the reference week into the earlier four and final three days.
    start = perf_counter()
    observed = np.isfinite(x[:cut]).any(axis=0)
    columns = np.flatnonzero(observed)[np.nanstd(x[:cut,observed],axis=0) > 1e-7]
    design = x[:,columns]
    conditional = []
    for q in (.5,.9):
        model = HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=100,
            max_leaf_nodes=15, min_samples_leaf=60, early_stopping=False, random_state=seed)
        model.fit(design[:cut],base[:cut])
        conditional.append(model.predict(design[cut:]))
    median, upper = conditional
    scale = np.maximum(upper-median, max(1e-4, np.std(base[:cut])*0.05))
    residual = (base[cut:]-median)/scale
    boundary = s-cut
    conditional_score = calibrated(residual[:boundary],residual[boundary:],rel[ref],rel[val])
    scores["conditional_tgn"] = conditional_score
    scores["anchor_conditional"] = (anchor+conditional_score)*.5
    costs["both_conditional_quantiles"] = perf_counter()-start
    diagnostics["upper_coverage_ref"] = float(np.mean(base[ref] <= upper[:boundary]))
    diagnostics["upper_coverage_val"] = float(np.mean(base[val] <= upper[boundary:]))

    start = perf_counter()
    forest = IsolationForest(n_estimators=256,max_samples=1024,n_jobs=1,random_state=seed)
    # Zeros fill missing cells, and a second column records availability.
    design = np.column_stack((np.nan_to_num(design), np.isfinite(design))).astype(np.float32,copy=False)
    forest.fit(design[:cut])
    forest_score = -forest.score_samples(design[cut:])
    standalone = calibrated(forest_score[:boundary],forest_score[boundary:],rel[ref],rel[val])
    scores["full_forest"] = standalone
    scores["anchor_full_forest"] = .5*(anchor+standalone)
    costs["full_forest_and_anchor"] = perf_counter()-start
    return scores,costs,diagnostics


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["prepare","evaluate"])
    p.add_argument("--cache",type=Path,default=ROOT/"runs/m2-validator-evidence-v1")
    p.add_argument("--backbone",type=Path,help="optional frozen TGN ending before reference week")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=42)
    args=p.parse_args()
    require_run_path(args.output)
    if args.action=="evaluate":
        evaluate(args.output)
    else:
        args.output.mkdir(parents=True,exist_ok=False)
        data=ROOT/"local_data/m1-development-v1"
        records,manifest_sha=read_manifest(data)
        dump(args.output/"contract.json", {"pairs":list(PAIRS),"daily_budget":50,"seed":args.seed,
             "manifest_sha256":manifest_sha,"code_sha256":sha256(Path(__file__)),
             "backbone":str(args.backbone) if args.backbone else "M1 standard frozen"})
        with threadpool_limits(limits=1):
            for pair in PAIRS:
                cache,meta=load_cache(args.cache,pair)
                if meta["manifest_sha256"] != manifest_sha:
                    raise ValueError("Evidence uses another fold manifest")
                if args.backbone:
                    path=args.backbone/pair/"scores.npy"
                    fit=json.loads((path.parent/"fit.json").read_text())
                    if (fit["scores_sha256"]!=sha256(path) or fit["manifest_sha256"]!=manifest_sha
                            or fit["pair"]!=pair or fit["reference_rows"]!=int(cache["split"])):
                        raise ValueError("Backbone scores or boundary changed")
                    cache["tgn"]=np.load(path)
                    if cache["tgn"].shape!=cache["time"].shape:
                        raise ValueError("Backbone scores changed shape")
                obs=read_export(data,records[pair]["validation"]["observations"], usecols=["relation","id"],dtype=str)
                tie=(obs.relation+":"+obs.id).to_numpy()
                scores,costs,diagnostics=compare(cache,tie,args.seed)
                freeze(args.output,pair,meta,scores,costs)
                dump(args.output/pair/"diagnostics.json", diagnostics)
                print(pair,"frozen",flush=True)

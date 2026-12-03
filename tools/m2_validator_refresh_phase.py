"""Rotate the weekly refresh weekday on a common CERT archive and compare with daily refresh."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from evaluate_three_relation import metric_slice
from file_context import DAY, sha256
from file_context_baselines import dump
from m2_validator_endpoint_review import lanes
from m2_validator_finalists import local_distance
from m2_validator_graph_audit import archive_observations, open_archive
from m2_validator_graph_review import review
from m2_validator_longitudinal import DATA as CERT
from m2_validator_review import calibrated
from prepare_m1_splits import read_answers
from run_m2_preprocessing import ROOT, require_run_path

ARMS=("arrival","original","any-10","same-10","future-10","marginal-10")


def freeze(out):
    cache=ROOT/"runs/m2-validator-archive-cache-v1"
    spec=json.loads((cache/"cache.json").read_text())
    if sha256(cache/"stream.npz")!=spec["stream_sha256"]:
        raise ValueError("Archive stream changed")
    with np.load(cache/"stream.npz") as data:
        time, rel, source, target = (data[k] for k in ("time","relation","source","target"))
        relations = data["relations"]
        ties = np.char.add(np.char.add(relations[rel],":"),data["tie"])
    first=spec["validation_offset"]
    days=time//DAY
    low,high=int(days[first]),int(days[-1])
    @lru_cache(maxsize=15)
    def features(day):
        path=cache/f"day-{day}.npz"
        if sha256(path)!=spec["daily_files"][path.name]:
            raise ValueError("A daily evidence block changed")
        with np.load(path) as saved:
            return saved["X"]
    destinations={}
    week_cost={}
    for day in range(low-6,high+1):
        begin=perf_counter()
        last=min(day+7,high+1)
        a,c,s,b=np.searchsorted(days,[day-7,day-3,day,last])
        x=np.concatenate([features(j) for j in range(day-7,last)])
        if len(x)!=b-a:
            raise ValueError("Day-partition rows and source clock differ")
        block={"X":x,"names":spec["columns"],"relations":relations,"relation":rel[a:b],
               "source":source[a:b],"target":target[a:b],"time":time[a:b],"cut":int(c-a),"split":int(s-a)}
        distance=local_distance(x,rel[a:b],int(c-a),0,42)
        base=calibrated(distance[:s-c],distance[s-c:],rel[c:s],rel[s:b])
        graph=lanes(block,42)
        skip=max(first-int(s),0)
        start=int(s)+skip
        active={k:v[skip:] for k,v in graph.items() if k in ("any","same","future","marginal")}
        rank,_=review(base[skip:],active,time[start:b],ties[start:b])
        available={**rank,"arrival":base[skip:]}
        for schedule,stop in ((str(day%7),b),("daily",min(b,np.searchsorted(days,day+1)))):
            if stop<=start:
                continue
            if schedule not in destinations:
                destinations[schedule]={k:np.full(len(time)-first,np.nan if k=="arrival" else 0,
                                          dtype=np.float64 if k=="arrival" else np.int16) for k in ARMS}
            group=destinations[schedule]
            dest=slice(start-first,stop-first)
            if np.isfinite(group["arrival"][dest]).any():
                raise ValueError("Two fits tried to score the same date under one schedule")
            for k in ARMS:
                v=available[k][:stop-start]
                if k!="arrival" and v.min()<np.iinfo(np.int16).min:
                    raise ValueError("Daily rank exceeds stored range")
                group[k][dest]=v
        week_cost[str(day)]={"fit_rows":int(c-a),"calibration_rows":int(s-c),"seconds":perf_counter()-begin}
        if len(week_cost)%7==0:
            print(len(week_cost),"daily model fits and seven-day projections",flush=True)
    baseline=open_archive(ROOT/"runs/m2-validator-finalists-archive-v1",("neighbor",))["neighbor"]
    np.testing.assert_array_equal(destinations[str(low%7)]["arrival"],baseline)
    hashes={}
    for key,values in destinations.items():
        if not np.isfinite(values["arrival"]).all() or any((values[k]>=0).any() for k in ARMS if k!="arrival"):
            raise ValueError("Incomplete phase projection")
        path=out/f"schedule-{key}.npz"
        np.savez_compressed(path,**values)
        hashes[key]=sha256(path)
    dump(out/"freeze.json",{"schedules":hashes,"original_phase":low%7,"cost":week_cost,
                            "cache_sha256":sha256(cache/"cache.json"),"code_sha256":sha256(Path(__file__))})


def evaluate(out):
    record=json.loads((out/"freeze.json").read_text())
    if any(sha256(out/f"schedule-{k}.npz")!=v for k,v in record["schedules"].items()):
        raise ValueError("Frozen refresh rankings changed")
    obs,(start,end)=archive_observations()
    truths=read_answers(CERT/"answers",start,end,obs)
    lookup=obs.reset_index(names="row").set_index(["relation","id"])
    joined=truths.join(lookup[["row"]],on=["relation","id"],validate="many_to_one")
    labels=np.zeros(len(obs),bool)
    labels[joined.row.to_numpy()]=True
    members={row:set(v) for row,v in joined.groupby("row").case_id}
    report={}
    mask=np.ones(len(obs),bool)
    for schedule in record["schedules"]:
        with np.load(out/f"schedule-{schedule}.npz") as values:
            results={}
            for name in ARMS:
                scores=values[name]
                selected=np.flatnonzero((values["original"] if name=="arrival" else scores)>=-50)
                summary=metric_slice(mask,scores,labels,members,selected)
                summary.pop("detected_cases")
                results[name]=summary
            report[schedule]=results
    dump(out/"results.json",report)


def convergence(out):
    from warnings import catch_warnings, simplefilter
    from sklearn.exceptions import ConvergenceWarning
    from m2_validator_neighbors import fit_coordinates,transform_coordinates
    from m2_validator_transitions import fit_profile
    cache=ROOT/"runs/m2-validator-archive-cache-v1"
    parent=ROOT/"runs/m2-validator-refresh-phases-v1"
    frozen=json.loads((parent/"freeze.json").read_text())
    info=json.loads((cache/"cache.json").read_text())
    if sha256(cache/"cache.json")!=frozen["cache_sha256"] or sha256(cache/"stream.npz")!=info["stream_sha256"]:
        raise ValueError("Observation source or frozen phase population changed")
    with np.load(cache/"stream.npz") as data:
        days=data["time"]//DAY
        rel=data["relation"]
    @lru_cache(maxsize=15)
    def xday(j):
        path=cache/f"day-{j}.npz"
        if sha256(path)!=info["daily_files"][path.name]:
            raise ValueError("Evidence block changed")
        with np.load(path) as src:
            return src["X"]
    details=[]
    total=0
    for day in sorted(map(int,frozen["cost"])):
        begin,cut=np.searchsorted(days,(day-7,day-3))
        x=np.concatenate([xday(j) for j in range(day-7,day-3)])
        for group in np.unique(rel[begin:cut]):
            keep=rel[begin:cut]==group
            if keep.sum()<128:
                keep=np.ones(len(x),bool)
            bank=x[keep]
            transform=fit_coordinates(bank)
            points=transform_coordinates(bank,transform)
            with catch_warnings():
                simplefilter("ignore",ConvergenceWarning)
                model=fit_profile(points,8,42)
            total+=1
            if model.converged_:
                continue
            last=min(day+7,int(days[-1])+1)
            lo,hi=np.searchsorted(days,(day,last))
            review=np.concatenate([xday(j) for j in range(day,last)])[rel[lo:hi]==group]
            v=transform_coordinates(review,transform)
            original=model.predict(v)
            original_bound=float(model.lower_bound_)
            model.set_params(warm_start=True,max_iter=160)
            model.fit(points)
            final=model.predict(v)
            details.append({"source_day":day,"relation_index":int(group),"fit_rows":len(points),
               "subsequent_rows":len(v),"changed_profile_assignments":int(np.count_nonzero(original!=final)),
               "converged_after_continuation":bool(model.converged_),"additional_iterations":int(model.n_iter_),
               "log_likelihood_bound_gain":float(model.lower_bound_)-original_bound})
    dump(out/"convergence.json",{"fits":total,"initial_max_iterations":80,"failed_at_limit":details,
                               "code_sha256":sha256(Path(__file__))})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("freeze","evaluate","convergence"))
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    require_run_path(args.output)
    if args.action=="freeze":
        args.output.mkdir(parents=True,exist_ok=False)
        dump(args.output/"contract.json",{"schedules":"all seven weekly offsets and daily",
             "common_fit_days":4,"common_calibration_days":3,"seed":42,"reserve":10,"budget":50})
        with threadpool_limits(1):
            freeze(args.output)
    elif args.action=="convergence":
        args.output.mkdir(parents=True,exist_ok=False)
        with threadpool_limits(1):
            convergence(args.output)
    else:
        evaluate(args.output)

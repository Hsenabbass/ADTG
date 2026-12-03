"""Retrain evidence forests with controlled feature families and reference refresh."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.ensemble import IsolationForest
from threadpoolctl import threadpool_limits

from file_context import DAY, sha256
from file_context_baselines import dump
from m2_preprocessing import FAMILIES
from m2_validator_review import calibrated
from m2_validator_study import evaluate, freeze, load_cache
from m2_validator_longitudinal import evaluate_long
from prepare_m1_splits import PAIRS
from run_m2_preprocessing import ROOT, require_run_path


def columns_for(names, arm):
    families=np.array([n.split(":",1)[0] for n in names])
    if arm in ("all","value","mask"):
        return np.arange(len(names))
    if arm.startswith("omit-"):
        return np.flatnonzero(families!=arm[5:])
    return np.flatnonzero(families==arm)


def forest_scores(x,cal,test,names,arm,seed):
    ix=columns_for(names,arm)
    fit=x[:,ix]
    # Keep an independently varying mask even when every observed value is equal.
    present=np.isfinite(fit)
    usable=np.flatnonzero(present.any(axis=0))
    value_ix=ix[usable[np.nanstd(fit[:,usable],axis=0)>1e-7]]
    mask_ix=ix[present.any(axis=0)&~present.all(axis=0)]
    def design(values):
        parts=[]
        if arm!="mask" and len(value_ix):
            parts.append(np.nan_to_num(values[:,value_ix]))
        if arm!="value" and len(mask_ix):
            parts.append(np.isfinite(values[:,mask_ix]))
        return np.column_stack(parts).astype(np.float32,copy=False) if parts else None
    design_fit=design(x)
    if design_fit is None:
        return np.zeros(len(cal)),np.zeros(len(test))
    forest=IsolationForest(n_estimators=256,max_samples=1024,n_jobs=1,random_state=seed)
    forest.fit(design_fit)
    return -forest.score_samples(design(cal)), -forest.score_samples(design(test))


def score_block(x,y,z,tgn_cal,tgn_test,r_cal,r_test,names,seed,arms):
    scores={}
    anchor=calibrated(tgn_cal,tgn_test,r_cal,r_test)
    for arm in arms:
        a,b=forest_scores(x,y,z,names,arm,seed)
        single=calibrated(a,b,r_cal,r_test)
        scores["forest-"+arm]=single
        scores["joint-"+arm]=(anchor+single)*.5
    scores["relation_tgn"]=anchor
    return scores


def short(cache,out,args):
    out.mkdir(parents=True,exist_ok=False)
    dump(out/"contract.json",{"seed":args.seed,"arms":args.arms,"code_sha256":sha256(Path(__file__))})
    for pair in PAIRS:
        data,meta=load_cache(cache,pair)
        s=int(data["split"])
        t=data["time"]
        cut=int(np.searchsorted(t,t[s]-3*DAY))
        r=data["relation"]
        base=data["tgn"]
        x=data["X"]
        began=perf_counter()
        scores=score_block(x[:cut],x[cut:s],x[s:],base[cut:s],base[s:],r[cut:s],r[s:],
                           data["names"],args.seed,args.arms)
        freeze(out,pair,meta,scores,{"all_refits":perf_counter()-began})
    evaluate(out)


def longitudinal(cache,out,args):
    out.mkdir(parents=True,exist_ok=False)
    spec=json.loads((cache/"cache.json").read_text())
    if sha256(cache/"stream.npz")!=spec["stream_sha256"]:
        raise ValueError("Upstream stream changed")
    with np.load(cache/"stream.npz") as d:
        r,base,days=d["relation"],d["r_tgn"],d["time"]//DAY
    origin=int(days[0])+8
    start=int(np.searchsorted(days,origin))
    names=spec["columns"]
    def blocks(lo,hi):
        items=[]
        for day in range(lo,hi):
            path=cache/f"day-{day}.npz"
            if sha256(path)!=spec["daily_files"][path.name]:
                raise ValueError("Preprocessing changed")
            with np.load(path) as data:
                items.append(data["X"])
        return np.concatenate(items)
    dump(out/"contract.json",{"seed":args.seed,"arms":args.arms,"cache_sha256":sha256(cache/"cache.json"),
        "refit_every_days":7,"code_sha256":sha256(Path(__file__))})
    collected={}
    elapsed=[]
    for day in range(origin,int(days[-1])+1,7):
        began=perf_counter()
        stop=min(day+7,int(days[-1])+1)
        lo,s,hi=np.searchsorted(days,[day-3,day,stop])
        scores=score_block(blocks(day-7,day-3),blocks(day-3,day),blocks(day,stop),
                           base[lo:s],base[s:hi],r[lo:s],r[s:hi],names,args.seed,args.arms)
        for name,values in scores.items():
            collected.setdefault(name,[]).append(values)
        elapsed.append(perf_counter()-began)
        print("week",len(elapsed),"seconds",round(elapsed[-1],1),flush=True)
    hashes={}
    for name,parts in collected.items():
        path=out/f"{name}.npy"
        np.save(path,np.concatenate(parts))
        hashes[name]=sha256(path)
    dump(out/"freeze.json",{"cache_sha256":sha256(cache/"cache.json"),"start":start,"scores":hashes,
         "week_seconds":elapsed})
    evaluate_long(cache,out)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset",choices=["short","long"])
    cli.add_argument("--seed",type=int,default=42)
    cli.add_argument("--output",type=Path,required=True)
    choices=["all","value","mask",*FAMILIES,*["omit-"+f for f in FAMILIES]]
    cli.add_argument("--arms",nargs="+",choices=choices,default=choices)
    args=cli.parse_args()
    require_run_path(args.output)
    with threadpool_limits(1):
        if args.dataset=="short":
            short(ROOT/"runs/m2-validator-evidence-v1",args.output,args)
        else:
            longitudinal(ROOT/"runs/m2-validator-long-cache-v1",args.output,args)

"""Yield matched preparation and scoring blocks for the fixed folds and later CERT stream."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np

from file_context import DAY,sha256
from file_context_baselines import dump
from m2_validator_longitudinal import evaluate_long
from m2_validator_study import evaluate,freeze,load_cache
from prepare_m1_splits import PAIRS
from run_m1_baselines import read_export
from run_m2_preprocessing import ROOT,read_manifest


def fixed_periods():
    data=ROOT/"local_data/m1-development-v1"
    records,manifest_sha=read_manifest(data)
    for pair in PAIRS:
        cache,meta=load_cache(ROOT/"runs/m2-validator-evidence-v1",pair)
        if meta["manifest_sha256"]!=manifest_sha:
            raise ValueError("Cached population changed")
        meta=dict(meta)
        obs=read_export(data,records[pair]["validation"]["observations"],usecols=["relation","id"],dtype=str)
        cache["tie"]=(obs.relation+":"+obs.id).to_numpy(dtype=str)
        s=int(cache["split"])
        cache["cut"]=int(np.searchsorted(cache["time"],cache["time"][s]-3*DAY))
        yield pair,cache,meta


def later_periods(cache, refresh=7, fit_days=4, continuous=False):
    info=json.loads((cache/"cache.json").read_text())
    if sha256(cache/"stream.npz")!=info["stream_sha256"]:
        raise ValueError("Longitudinal stream changed")
    with np.load(cache/"stream.npz") as d:
        t,r,b,src,dst=d["time"],d["relation"],d["r_tgn"],d["source"],d["target"]
        relations=d["relations"]
        tie=np.char.add(np.char.add(relations[r],":"),d["tie"])
    days=t//DAY
    validation_offset=int(info.get("validation_offset",0))
    origin=int(days[validation_offset]) if validation_offset else int(days[0])+8
    first_scored=validation_offset or int(np.searchsorted(days,origin))
    for day in range(origin,int(days[-1])+1,refresh):
        end=min(day+refresh,int(days[-1])+1)
        parts=[]
        for j in range(day-3-fit_days,end):
            path=cache/f"day-{j}.npz"
            if sha256(path)!=info["daily_files"][path.name]:
                raise ValueError("Longitudinal feature block changed")
            with np.load(path) as f:
                parts.append(f["X"])
        first,cut,s,stop=np.searchsorted(days,[day-3-fit_days,day-3,day,end])
        # The archive starts validation within a source date. Exclude that date's earlier rows.
        begin_review=max(first_scored,int(s))
        selection_start=int(s) if continuous else begin_review
        section=np.r_[first:s,selection_start:stop]
        yield str(day),{"X":np.concatenate(parts)[section-first],"tgn":b[section],"time":t[section],"relation":r[section],
             "source":src[section],"target":dst[section],"relations":relations,"names":np.array(info["columns"]),
             "cut":int(cut-first),"split":int(s-first),"tie":tie[selection_start:stop]}, {
                 "start":first_scored-validation_offset,"skip":begin_review-selection_start}


def experiment(dataset,out,callback,refresh=7,fit_days=4,continuous=False):
    later=ROOT/("runs/m2-validator-archive-cache-v1" if dataset=="archive" else "runs/m2-validator-long-cache-v1")
    stream=fixed_periods() if dataset=="short" else later_periods(later,refresh,fit_days,continuous)
    collected={}
    audit={}
    for period,block,meta in stream:
        begin=perf_counter()
        scores,diagnostics=callback(block)
        n=len(block["time"])-int(block["split"])
        if any(np.asarray(v).shape!=(n,) or not np.isfinite(v).all() for v in scores.values()):
            raise ValueError("Incomplete score block")
        seconds=perf_counter()-begin
        audit[period]={"seconds":seconds,**diagnostics}
        if dataset=="short":
            freeze(out,period,meta,scores,{"all":seconds})
        else:
            start=meta["start"]
            for k,values in scores.items():
                collected.setdefault(k,[]).append(values[meta.get("skip",0):])
        dump(out/"progress.json",audit)
        print(period,"frozen",round(seconds,1),flush=True)
    if dataset=="short":
        evaluate(out)
    else:
        hashes={}
        for k,parts in collected.items():
            path=out/f"{k}.npy"
            np.save(path,np.concatenate(parts))
            hashes[k]=sha256(path)
        dump(out/"freeze.json",{"start":start,"scores":hashes,"cache_sha256":sha256(later/"cache.json")})
        evaluate_long(later,out)

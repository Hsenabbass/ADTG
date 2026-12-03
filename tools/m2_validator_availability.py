"""Stress the fitted validator with missing historical updates while keeping every focal query."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from file_context import DAY, HOUR, sha256
from file_context_baselines import dump
from m2_preprocessing import FAMILIES,Settings,TypedPreprocessing
from m2_validator_arrival import NeighborValidator
from m2_validator_study import evaluate,freeze,load_cache
from prepare_m1_splits import PAIRS,timestamp
from run_m1_baselines import load_fold
from run_m1_tgn import prepare_adtg_observations
from run_m2_preprocessing import ROOT,FEATURE_BATCH,cert_marks,focal_marks,read_manifest,require_run_path


def outage(time,relation,groups,mode,phase):
    """A clock schedule or a named lost sensor determines which observed rows update history."""
    if mode.startswith("absent-"):
        return relation==int(mode.removeprefix("absent-"))
    epoch=time//(6*HOUR)
    designated=(epoch+phase)%groups
    missing=relation==designated
    if mode=="hour":
        missing &= time%(6*HOUR)<HOUR
    return missing


def changed(index,events,q,fields,settings,lo,order,drop):
    filtered=tuple(v[~drop] for v in events)
    prep=TypedPreprocessing(index,filtered,settings,cert_marks(index,filtered,fields[~drop]))
    parts=[]
    for start in range(lo,len(q.time),FEATURE_BATCH):
        sl=slice(start,min(start+FEATURE_BATCH,len(q.time)))
        schema,matrix=prep.summarize(q.take(sl),events[1][sl],focal_marks(fields[sl]))
        parts.append(np.column_stack([v for f,v in zip(FAMILIES,matrix,strict=True) if f in ("temporal","context")]))
    names=[f"{f}:{n}" for f,cols in zip(FAMILIES,schema,strict=True) if f in ("temporal","context") for n in cols]
    return tuple(names),np.concatenate(parts)[np.argsort(order[lo:])]


def study(pair,rec,manifest,out,modes,phase):
    observed,t,_,s=load_fold(ROOT/"local_data/m1-development-v1",rec)
    cache,metadata=load_cache(ROOT/"runs/m2-validator-evidence-v1",pair)
    if metadata["manifest_sha256"]!=manifest:
        raise ValueError("Preprocessing population changed")
    lo=int(np.searchsorted(t,metadata["reference_start"]))
    split=int(cache["split"])
    cut=int(np.searchsorted(cache["time"],t[s]-3*DAY))
    if s-lo!=split:
        raise ValueError("Reference positions disagree")
    names=tuple(k for k in cache["names"] if k.split(":",1)[0] in ("temporal","context"))
    cols=np.isin(cache["names"],names)
    clean=cache["X"][:,cols]
    rs=cache["relation"]
    ts=cache["time"]
    model=NeighborValidator(names,clean[:split],rs[:split],ts[:split],cut)
    original=model.score(names,clean[split:],rs[split:],ts[split:])
    idx,events,q,fields,order=prepare_adtg_observations(observed,t)
    settings=Settings(timestamp(rec["warmup"]["start_inclusive"]))
    result={"clean":original}
    facts={}
    for mode in modes:
        begin=perf_counter()
        missing=outage(events[0],events[1],len(idx.names),mode,phase)
        for kind in ("abrupt","chronic"):
            drop=missing.copy()
            if kind=="abrupt":
                drop[:s]=False
            keys,x=changed(idx,events,q,fields,settings,lo,order,drop)
            if keys!=names:
                raise ValueError("Losing a relation changed the output schema")
            if kind=="abrupt":
                np.testing.assert_array_equal(x[:split],clean[:split])
            key=f"{kind}-{mode}"
            result[key]=model.score(names,x[split:],rs[split:],ts[split:])
            if kind=="chronic":
                refit=NeighborValidator(names,x[:split],rs[:split],ts[:split],cut)
                result[key+"-refit"]=refit.score(names,x[split:],rs[split:],ts[split:])
            facts[key]={"removed_history_rows":int(drop.sum()),"review_rows":len(ts)-split,
                        "unchanged_focal_queries":int((np.isclose(x[split:],clean[split:],equal_nan=True)).all(axis=1).sum())}
        facts[mode+"_seconds"]=perf_counter()-begin
        print(pair,mode,round(facts[mode+"_seconds"],1),flush=True)
    freeze(out,pair,metadata,result,{k:v for k,v in facts.items() if k.endswith("_seconds")})
    dump(out/pair/"coverage.json",facts)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--phase",type=int,default=0)
    cli.add_argument("--modes",nargs="+",choices=["hour","six-hours","absent-0","absent-1","absent-2"],
                     default=["hour","six-hours","absent-0","absent-1","absent-2"])
    opts=cli.parse_args()
    require_run_path(opts.output)
    opts.output.mkdir(parents=True,exist_ok=False)
    records,digest=read_manifest(ROOT/"local_data/m1-development-v1")
    dump(opts.output/"contract.json",{"phase":opts.phase,"modes":opts.modes,"code_sha256":sha256(Path(__file__)),
         "focal_rows":"full original validation population","intervention":"omit historical writes only"})
    with threadpool_limits(1):
        for pair in PAIRS:
            study(pair,records[pair],digest,opts.output,opts.modes,opts.phase)
        evaluate(opts.output)

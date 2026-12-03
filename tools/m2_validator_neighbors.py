"""Compare local evidence density with marginal and forest validator controls."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

from file_context import DAY, sha256
from file_context_baselines import dump
from m2_validator_arrival import fit_coordinates, transform_coordinates
from m2_validator_review import calibrated
from m2_validator_study import load_cache, freeze, evaluate
from m2_validator_longitudinal import evaluate_long
from prepare_m1_splits import PAIRS
from run_m2_preprocessing import ROOT, require_run_path


def coordinates(train,query):
    columns=fit_coordinates(train)
    return transform_coordinates(train,columns),transform_coordinates(query,columns)


def distances(train,query,ks):
    index=NearestNeighbors(algorithm="brute",metric="euclidean",n_jobs=1).fit(train)
    kmax=max(ks)
    if len(train)<=kmax:
        raise ValueError("Reference too small for declared neighborhoods")
    # Own row counts only in the reference query; remove exactly one matching distance there.
    ref=index.kneighbors(train,n_neighbors=kmax+1,return_distance=True)[0][:,1:]
    dist,idx=index.kneighbors(query,n_neighbors=kmax,return_distance=True)
    result={}
    for k in ks:
        local=ref[:,k-1]
        neighbor_scale=np.mean(local[idx[:,:k]],axis=1)
        # The additive constant is in copula-coordinate distance units.
        result[f"knn{k}"]=np.mean(dist[:,:k],axis=1)
        result[f"local{k}"]=np.log1p(result[f"knn{k}"]/.1)-np.log1p(neighbor_scale/.1)
    return result


def fit_score(x,cut,split,r,logits,names,views):
    results={}
    rc,rv=r[cut:split],r[split:]
    anchor=calibrated(logits[cut:split],logits[split:],rc,rv)
    for view in views:
        selected=np.array([col.split(":",1)[0] in view.split("+") for col in names])
        X=x[:,selected]
        buf={}
        for group in np.unique(r[cut:]):
            fit=r[:cut]==group
            if fit.sum()<128:
                fit=np.ones(cut,bool)
            mask=r[cut:]==group
            a,b=coordinates(X[:cut][fit],X[cut:][mask])
            # The diagonal rank-Gaussian norm controls for each marginal score.
            marginal=b.var(axis=1)+b.mean(axis=1)**2
            arms=distances(a,b,(8,32,96))
            arms["marginal"]=marginal
            for name,arr in arms.items():
                buf.setdefault(name,np.zeros(len(r)-cut))[mask]=arr
        for name,arr in buf.items():
            scores=calibrated(arr[:split-cut],arr[split-cut:],rc,rv)
            results[f"{view}-{name}"]=scores
            if name in ("knn32","local32"):
                results[f"anchor-{view}-{name}"]=.5*(scores+anchor)
    results["relation_tgn"]=anchor
    return results


def short(out,views):
    for p in PAIRS:
        data,meta=load_cache(ROOT/"runs/m2-validator-evidence-v1",p)
        s=int(data["split"])
        cut=int(np.searchsorted(data["time"],data["time"][s]-3*DAY))
        began=perf_counter()
        scores=fit_score(data["X"],cut,s,data["relation"],data["tgn"],data["names"],views)
        freeze(out,p,meta,scores,{"fit_and_score":perf_counter()-began})
        print(p,"frozen",flush=True)
    evaluate(out)


def long(out,views):
    cache=ROOT/"runs/m2-validator-long-cache-v1"
    spec=json.loads((cache/"cache.json").read_text())
    if sha256(cache/"stream.npz")!=spec["stream_sha256"]:
        raise ValueError("Stream changed")
    with np.load(cache/"stream.npz") as f:
        t,r,b=f["time"],f["relation"],f["r_tgn"]
    days=t//DAY
    origin=int(days[0])+8
    start=int(np.searchsorted(days,origin))
    collected={}
    times=[]
    for day in range(origin,int(days[-1])+1,7):
        began=perf_counter()
        end=min(day+7,int(days[-1])+1)
        first,cut,s,stop=np.searchsorted(days,[day-7,day-3,day,end])
        parts=[]
        for d in range(day-7,end):
            path=cache/f"day-{d}.npz"
            if sha256(path)!=spec["daily_files"][path.name]:
                raise ValueError("Cached features changed")
            with np.load(path) as src:
                parts.append(src["X"])
        scores=fit_score(np.concatenate(parts),cut-first,s-first,r[first:stop],b[first:stop],spec["columns"],views)
        for k,v in scores.items():
            collected.setdefault(k,[]).append(v)
        times.append(perf_counter()-began)
        print("week",len(times),"seconds",round(times[-1],1),flush=True)
    hashes={}
    for k,parts in collected.items():
        path=out/f"{k}.npy"
        np.save(path,np.concatenate(parts))
        hashes[k]=sha256(path)
    dump(out/"freeze.json",{"scores":hashes,"start":start,"cache_sha256":sha256(cache/"cache.json"),
         "week_seconds":times})
    evaluate_long(cache,out)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset",choices=["short","long"])
    cli.add_argument("--views",nargs="+",choices=["context","temporal","context+temporal","structural","graph"],
                     default=["context","temporal","context+temporal"])
    cli.add_argument("--output",required=True,type=Path)
    args=cli.parse_args()
    require_run_path(args.output)
    args.output.mkdir(parents=True,exist_ok=False)
    dump(args.output/"contract.json",{"views":args.views,"k":[8,32,96],"primary_k":32,
         "distance":"Euclidean within relation","code_sha256":sha256(Path(__file__))})
    with threadpool_limits(1):
        (short if args.dataset=="short" else long)(args.output,args.views)

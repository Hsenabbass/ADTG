"""Vary reference duration and population for local-density and conditional TGN priorities."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

from file_context import DAY,sha256
from file_context_baselines import dump
from m2_validator_longitudinal import evaluate_long
from m2_validator_neighbors import coordinates
from m2_validator_review import calibrated
from m2_validator_study import evaluate,freeze,load_cache
from prepare_m1_splits import PAIRS
from run_m2_preprocessing import ROOT,require_run_path

DESIGNS=((4,8192),(14,8192),(28,8192),(4,0),(28,0))


def measured(x,t,r,base,split,names,seed,views):
    start=t[split]
    cut=int(np.searchsorted(t,start-3*DAY))
    output={}
    costs={}
    anchor=calibrated(base[cut:split],base[split:],r[cut:split],r[split:])
    output["relation_tgn"]=anchor
    for family in views:
        use=np.array([col.split(":",1)[0] in family.split("+") for col in names])
        selected=np.ascontiguousarray(x[:,use])
        for days,cap in DESIGNS:
            began=perf_counter()
            lower=int(np.searchsorted(t,start-(days+3)*DAY))
            rng=np.random.default_rng(seed)
            distances=np.zeros(len(t)-cut)
            conditional=distances.copy()
            for g in np.unique(r[cut:]):
                rows=lower+np.flatnonzero(r[lower:cut]==g)
                if len(rows)<96:
                    rows=np.arange(lower,cut)
                if cap and len(rows)>cap:
                    rows=np.sort(rng.choice(rows,cap,replace=False))
                qrows=cut+np.flatnonzero(r[cut:]==g)
                a,b=coordinates(selected[rows],selected[qrows])
                knn=NearestNeighbors(algorithm="brute",n_neighbors=32,n_jobs=1).fit(a)
                train_logits=base[rows]
                ref=np.sort(train_logits)
                for ix in range(0,len(qrows),2048):
                    section=slice(ix,ix+2048)
                    jj=qrows[section]
                    d,idx=knn.kneighbors(b[section])
                    # Every selected index belongs to the earlier reference, including at exact ties.
                    distances[jj-cut]=d.mean(axis=1)
                    population=(1+len(ref)-np.searchsorted(ref,base[jj]))/(1+len(ref))
                    exceed=(train_logits[idx]>=base[jj,None]).sum(axis=1)
                    conditional[jj-cut]=-np.log((1+exceed+16*population)/(49.))
            key=f"{family}-{days}d-"+(str(cap) if cap else "all")
            count=split-cut
            d=calibrated(distances[:count],distances[count:],r[cut:split],r[split:])
            c=calibrated(conditional[:count],conditional[count:],r[cut:split],r[split:])
            output[key]=d
            output[key+"-anchor"]=(d+anchor)/2
            output[key+"-conditional"]=(d+c)/2
            costs[key]=perf_counter()-began
            print(key,round(costs[key],1),flush=True)
    return output,costs


def short(out,seed,views):
    for pair in PAIRS:
        data,meta=load_cache(ROOT/"runs/m2-validator-history-v1",pair)
        orig,_=load_cache(ROOT/"runs/m2-validator-evidence-v1",pair)
        m=np.isin(orig["names"],data["names"])
        np.testing.assert_array_equal(orig["names"][m],data["names"])
        n=len(orig["time"])
        np.testing.assert_array_equal(orig["time"],data["time"][-n:])
        np.testing.assert_array_equal(orig["X"][:,m],data["X"][-n:])
        # Enlarging the scoring batch can change a few last-place bits in reference logits.
        # Validation still must replay byte-for-byte. Reuse the canonical shared reference.
        old_split=int(orig["split"])
        np.testing.assert_array_equal(orig["tgn"][old_split:],data["tgn"][-n:][old_split:])
        np.testing.assert_allclose(orig["tgn"][:old_split],data["tgn"][-n:][:old_split],rtol=0,atol=2e-6)
        data["tgn"][-n:]=orig["tgn"]
        del orig
        result,cost=measured(data["X"],data["time"],data["relation"],data["tgn"],
                             int(data["split"]),data["names"],seed,views)
        freeze(out,pair,meta,result,cost)
    evaluate(out)


def long(out,seed,views):
    cache=ROOT/"runs/m2-validator-long-cache-v1"
    spec=json.loads((cache/"cache.json").read_text())
    if sha256(cache/"stream.npz")!=spec["stream_sha256"]:
        raise ValueError("Stream changed")
    with np.load(cache/"stream.npz") as f:
        t,r,b=f["time"],f["relation"],f["r_tgn"]
    days=t//DAY
    origin=int(days[0])+32
    start=int(np.searchsorted(days,origin))
    collected={}
    costs=[]
    all_names=np.array(spec["columns"])
    keep=np.array([n.split(":",1)[0] in {item for view in views for item in view.split("+")} for n in all_names])
    for d in range(origin,int(days[-1])+1,7):
        end=min(d+7,int(days[-1])+1)
        parts=[]
        for day in range(d-31,end):
            path=cache/f"day-{day}.npz"
            if sha256(path)!=spec["daily_files"][path.name]:
                raise ValueError("Longitudinal features changed")
            with np.load(path) as item:
                parts.append(np.ascontiguousarray(item["X"][:,keep]))
        a,s,z=np.searchsorted(days,[d-31,d,end])
        scores,cost=measured(np.concatenate(parts),t[a:z],r[a:z],b[a:z],s-a,all_names[keep],seed,views)
        costs.append(cost)
        for k,v in scores.items():
            collected.setdefault(k,[]).append(v)
    hashes={}
    for k,parts in collected.items():
        path=out/f"{k}.npy"
        np.save(path,np.concatenate(parts))
        hashes[k]=sha256(path)
    dump(out/"freeze.json",{"scores":hashes,"start":start,"cache_sha256":sha256(cache/"cache.json"),"seconds":costs})
    evaluate_long(cache,out)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset",choices=["short","long"])
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--seed",type=int,default=42)
    cli.add_argument("--views",nargs="+",choices=["temporal","context","context+temporal"],default=["context+temporal"])
    args=cli.parse_args()
    require_run_path(args.output)
    args.output.mkdir(parents=True,exist_ok=False)
    dump(args.output/"contract.json",{"seed":args.seed,"population_designs":DESIGNS,"k":32,"views":args.views,
         "code_sha256":sha256(Path(__file__))})
    with threadpool_limits(1):
        (short if args.dataset=="short" else long)(args.output,args.seed,args.views)

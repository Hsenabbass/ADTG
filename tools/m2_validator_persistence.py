"""Look for sustained excesses of moderately high evidence scores in an endpoint's own history."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from file_context import DAY,HOUR,sha256
from file_context_baselines import dump
from m2_validator_finalists import local_distance
from m2_validator_graph_review import review
from m2_validator_longitudinal import evaluate_long
from m2_validator_review import calibrated
from m2_validator_study import evaluate,freeze,load_cache
from prepare_m1_splits import PAIRS
from run_m1_baselines import read_export
from run_m2_preprocessing import ROOT,read_manifest,require_run_path


def personal_excess(t,key,priority,recent,background):
    """Count one vote per distinct timestamp and compare it with the same group's preceding reference."""
    order=np.lexsort((t,key))
    kt,kk,score=t[order],key[order],priority[order]
    starts=np.r_[0,np.flatnonzero((kt[1:]!=kt[:-1])|(kk[1:]!=kk[:-1]))+1]
    # A tied burst gets a single vote. A group's focal timestamp never appears in its earlier counts.
    stamp,entity=kt[starts],kk[starts]
    vote=np.maximum.reduceat(score,starts)>=np.log(10)
    record=np.rec.fromarrays((entity,stamp),names="entity,time")
    def boundary(age):
        return np.searchsorted(record,np.rec.fromarrays((key,t-age),names="entity,time"),side="left")
    lo,cut,end=boundary(background+recent),boundary(recent),boundary(0)
    prefix=np.r_[0,vote.cumsum()]
    n0,n=cut-lo,end-cut
    h0,h=prefix[cut]-prefix[lo],prefix[end]-prefix[cut]
    strength=n0+20
    p=(h0+2)/strength
    variance=n*p*(1-p)*(strength+n)/(strength+1)
    z=(h-n*p)/np.sqrt(.25+variance)
    return z,n,n0


def measure(block,origin,first_review,priority,tie):
    x,t,r,src,dst=(block[k] for k in ("X","time","relation","source","target"))
    # Earlier scores use exactly the information available when their own weekly bank was fitted.
    initial=int(np.searchsorted(t,origin-28*DAY))
    previous=[]
    for start in range(origin-28*DAY,origin,7*DAY):
        lo,cut,s,hi=np.searchsorted(t,[start-7*DAY,start-3*DAY,start,start+7*DAY])
        raw=local_distance(x[lo:hi],r[lo:hi],int(cut-lo),0,42)
        previous.append(calibrated(raw[:s-cut],raw[s-cut:],r[cut:s],r[s:hi]))
    middle=int(np.searchsorted(t,origin))
    if middle<first_review:
        lo,cut=np.searchsorted(t,[origin-7*DAY,origin-3*DAY])
        raw=local_distance(x[lo:first_review],r[lo:first_review],int(cut-lo),0,42)
        previous.append(calibrated(raw[:middle-cut],raw[middle-cut:],r[cut:middle],r[middle:first_review]))
    stream=np.concatenate((*previous,priority))
    t,r,src,dst=(v[initial:] for v in (t,r,src,dst))
    s=first_review-initial
    if len(t)!=len(stream):
        raise ValueError("Historical scores and events differ")
    count=len(block["relations"])
    result={"neighbor":priority}
    stats={}
    for key_name,key in (("source",src),("source_relation",src*count+r),("target_relation",dst*count+r)):
        for window,background in ((HOUR,DAY),(DAY,7*DAY)):
            z,n,n0=personal_excess(t,key,stream,window,background)
            out=np.zeros(len(priority))
            for start in range(origin,int(t[-1])+1,7*DAY):
                a,c,b=np.searchsorted(t,[start-3*DAY,start,start+7*DAY])
                v=max(c,s)
                if v<b:
                    out[v-s:b-s]=calibrated(z[a:c],z[v:b],r[a:c],r[v:b])
            tag=f"{key_name}-{window//HOUR}h"
            result[tag]=out
            result[tag+"-joint"]=(out+priority)/2
            stats[tag]={"no_recent_history":int((n[s:]==0).sum()),"no_background_history":int((n0[s:]==0).sum())}
    second=(result["source_relation-24h"]+result["target_relation-24h"])/2
    rank,_=review(priority,{"persistence":second},t[s:],tie)
    result["reserved-10"]=rank["persistence-10"]
    return result,stats


def short(out):
    data=ROOT/"local_data/m1-development-v1"
    manifest,digest=read_manifest(data)
    for p in PAIRS:
        start=perf_counter()
        block,meta=load_cache(ROOT/"runs/m2-validator-history-v1",p)
        folder=ROOT/f"runs/m2-validator-finalists-short-v1/{p}"
        check=json.loads((folder/"freeze.json").read_text())
        if check["manifest_sha256"]!=digest or sha256(folder/"scores.npz")!=check["score_sha256"]:
            raise ValueError("Primary score changed")
        with np.load(folder/"scores.npz") as f:
            raw=f["neighbor"]
        origin=meta["reference_start"]+35*DAY
        obs=read_export(data,manifest[p]["validation"]["observations"],dtype={"id":str},usecols=["relation","id"])
        ids=(obs.relation+":"+obs.id).to_numpy(dtype=str)
        scores,stats=measure(block,origin,int(block["split"]),raw,ids)
        freeze(out,p,meta,scores,{"all":perf_counter()-start})
        dump(out/p/"support.json",stats)
    evaluate(out)


def archive(out):
    cache=ROOT/"runs/m2-validator-archive-cache-v1"
    spec=json.loads((cache/"cache.json").read_text())
    src=ROOT/"runs/m2-validator-finalists-archive-v1"
    freeze_info=json.loads((src/"freeze.json").read_text())
    if (sha256(cache/"cache.json")!=freeze_info["cache_sha256"] or sha256(cache/"stream.npz")!=spec["stream_sha256"]
            or sha256(src/"neighbor.npy")!=freeze_info["scores"]["neighbor"]):
        raise ValueError("Primary score or archive changed")
    with np.load(cache/"stream.npz") as f:
        block={k:f[k] for k in ("time","relation","source","target","relations")}
        ids=np.char.add(np.char.add(block["relations"][block["relation"]],":"),f["tie"])
    t=block["time"]
    s=spec["validation_offset"]
    parts=[]
    for day in np.unique(t//DAY):
        path=cache/f"day-{day}.npz"
        if sha256(path)!=spec["daily_files"][path.name]:
            raise ValueError("Archive feature matrix changed")
        with np.load(path) as f:
            parts.append(f["X"])
    block["X"]=np.concatenate(parts)
    del parts
    begin=perf_counter()
    scores,stats=measure(block,int(t[s]//DAY*DAY),s,np.load(src/"neighbor.npy"),ids[s:])
    hashes={}
    for k,values in scores.items():
        path=out/f"{k}.npy"
        np.save(path,values)
        hashes[k]=sha256(path)
    dump(out/"freeze.json",{"start":0,"cache_sha256":sha256(cache/"cache.json"),"scores":hashes,
                            "seconds":perf_counter()-begin})
    dump(out/"support.json",stats)
    evaluate_long(cache,out)


def probe():
    t=np.array([1,1,2,10,11,12,15])
    k=np.array([0,0,0,0,1,0,0])
    score=np.array([0,3,4,0,3,3,1.])
    z,n,n0=personal_excess(t,k,score,4,8)
    np.testing.assert_array_equal(n,[0,0,1,0,0,1,1])
    for i in range(1,len(t)+1):
        p,_,_=personal_excess(t[:i],k[:i],score[:i],4,8)
        np.testing.assert_array_equal(p,z[:i])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset",choices=["short","archive"])
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    require_run_path(args.output)
    probe()
    args.output.mkdir(parents=True,exist_ok=False)
    dump(args.output/"contract.json",{"tail":.1,"prior_counts":[2,18],"code_sha256":sha256(Path(__file__))})
    with threadpool_limits(1):
        (short if args.dataset=="short" else archive)(args.output)

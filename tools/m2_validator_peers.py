"""Compare whole-relation, other-source, and self-history reference neighborhoods."""

import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

from file_context import sha256
from file_context_baselines import dump
from m2_validator_neighbors import coordinates
from m2_validator_periods import experiment
from m2_validator_review import calibrated
from run_m2_preprocessing import require_run_path


def compare_sources(a, b, source_fit, source_query):
    model=NearestNeighbors(algorithm="brute",n_jobs=1).fit(a)
    scores={key:np.empty(len(b)) for key in ("all32","others32","self8","all8","departure")}
    by_source=defaultdict(list)
    for i,src in enumerate(source_fit):
        by_source[src].append(i)
    fallback=0
    for start in range(0,len(b),1024):
        end=min(len(b),start+1024)
        distances,idx=model.kneighbors(b[start:end],n_neighbors=min(96,len(a)))
        scores["all32"][start:end]=distances[:,:32].mean(axis=1)
        scores["all8"][start:end]=distances[:,:8].mean(axis=1)
        other=source_fit[idx]!=source_query[start:end,None]
        # Use the exact 32 nearest other-source rows. Expand rows where the 96-neighbor probe is insufficient.
        mask=other & (np.cumsum(other,axis=1)<=32)
        enough=other.sum(axis=1)>=32
        scores["others32"][start:end]=np.sum(mask*distances,axis=1)/np.maximum(1,mask.sum(axis=1))
        for j in np.flatnonzero(~enough):
            pool=np.flatnonzero(source_fit!=source_query[start+j])
            if len(pool)>=32:
                delta=np.linalg.norm(a[pool]-b[start+j],axis=1)
                scores["others32"][start+j]=np.partition(delta,31)[:32].mean()
            else:
                scores["others32"][start+j]=scores["all32"][start+j]
    for src in np.unique(source_query):
        subset=np.asarray(by_source[src],dtype=int)
        query=np.flatnonzero(source_query==src)
        if len(subset)<8:
            scores["self8"][query]=scores["all8"][query]
            fallback+=len(query)
        else:
            index=NearestNeighbors(n_neighbors=8,algorithm="brute",n_jobs=1).fit(a[subset])
            scores["self8"][query]=index.kneighbors(b[query])[0].mean(axis=1)
    # Local distance is large when an event departs from personal history. Scale by separation among other actors.
    scores["departure"]=np.log1p(scores["self8"])-np.log1p(scores["others32"])
    return scores,fallback


def study(block):
    x,r,src,t=block["X"],block["relation"],block["source"],block["time"]
    cut,s=block["cut"],int(block["split"])
    cols=[i for i,k in enumerate(block["names"]) if k.split(":",1)[0] in ("temporal","context")]
    selected=x[:,cols]
    buffer={}
    support={}
    for g in np.unique(r[cut:]):
        train=np.flatnonzero(r[:cut]==g)
        if len(train)<128:
            train=np.arange(cut)
        query=np.flatnonzero(r[cut:]==g)
        a,b=coordinates(selected[train],selected[cut+query])
        scores,fallback=compare_sources(a,b,src[train],src[cut+query])
        support[str(int(g))]={"rows":len(query),"fallback":fallback}
        for k,v in scores.items():
            buffer.setdefault(k,np.empty(len(t)-cut))[query]=v
    scores={k:calibrated(v[:s-cut],v[s-cut:],r[cut:s],r[s:]) for k,v in buffer.items()}
    scores["personal_and_peer"]=(scores["self8"]+scores["others32"])/2
    scores["personal_and_population"]=(scores["departure"]+scores["all32"])/2
    return scores,{"support":support}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset",choices=["short","archive"])
    cli.add_argument("--output",type=Path,required=True)
    opts=cli.parse_args()
    require_run_path(opts.output)
    opts.output.mkdir(parents=True,exist_ok=False)
    dump(opts.output/"contract.json",{"neighbor_counts":[8,32],"probe_depth":96,"code_sha256":sha256(Path(__file__))})
    with threadpool_limits(1):
        experiment(opts.dataset,opts.output,study)

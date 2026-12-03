"""Compare nearest events with equally weighted nearest actors in an unlabeled reference."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics.pairwise import euclidean_distances
from threadpoolctl import threadpool_limits

from file_context import sha256
from file_context_baselines import dump
from m2_validator_neighbors import coordinates
from m2_validator_periods import experiment
from m2_validator_review import calibrated
from run_m2_preprocessing import require_run_path


def nearest(values,k):
    return np.partition(values,k-1,axis=1)[:,:k].mean(axis=1)


def grouped_distances(a,b,source_fit,source_query):
    order=np.argsort(source_fit,kind="stable")
    a=a[order]
    ids,first=np.unique(source_fit[order],return_index=True)
    result={k:np.empty(len(b)) for k in ("all32","other32","actors8","actors32")}
    for begin in range(0,len(b),128):
        sl=slice(begin,min(len(b),begin+128))
        distance=euclidean_distances(b[sl],a)
        result["all32"][sl]=nearest(distance,32)
        # A cohort may contain many rows from the scoring actor. Ignore those dependencies.
        own=source_fit[order][None,:]==source_query[sl,None]
        enough=(~own).sum(axis=1)>=32
        distance[np.logical_and(own,enough[:,None])]=np.inf
        result["other32"][sl]=nearest(distance,32)
        closest=np.minimum.reduceat(distance,first,axis=1)
        unique=(ids[None,:]!=source_query[sl,None]).sum(axis=1)
        for k in (8,32):
            scores=result[f"actors{k}"][sl]
            scores[:]=result["other32"][sl]
            use=unique>=k
            if use.any():
                scores[use]=nearest(closest[use],k)
    return result


def study(block):
    x,r,src=block["X"],block["relation"],block["source"]
    cut,s=block["cut"],int(block["split"])
    cols=[i for i,k in enumerate(block["names"]) if k.split(":",1)[0] in ("temporal","context")]
    x=x[:,cols]
    collected={}
    for group in np.unique(r[cut:]):
        train=np.flatnonzero(r[:cut]==group)
        if len(train)<128:
            train=np.arange(cut)
        query=np.flatnonzero(r[cut:]==group)
        a,b=coordinates(x[train],x[cut+query])
        for name,val in grouped_distances(a,b,src[train],src[cut+query]).items():
            collected.setdefault(name,np.empty(len(r)-cut))[query]=val
    scores={k:calibrated(v[:s-cut],v[s-cut:],r[cut:s],r[s:]) for k,v in collected.items()}
    return scores,{}


def probe():
    a=np.arange(96,dtype=np.float32)[:,None]
    query=np.array([[0.]],np.float32)
    source=np.r_[np.zeros(48,int),np.arange(1,49)]
    result=grouped_distances(a,query,source,np.array([0]))
    np.testing.assert_allclose(result["all32"],15.5)
    np.testing.assert_allclose(result["other32"],63.5)
    np.testing.assert_allclose(result["actors8"],51.5)
    np.testing.assert_allclose(result["actors32"],63.5)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset",choices=["short","archive"])
    cli.add_argument("--output",type=Path,required=True)
    opts=cli.parse_args()
    require_run_path(opts.output)
    probe()
    opts.output.mkdir(parents=True,exist_ok=False)
    dump(opts.output/"contract.json",{"actors":[8,32],"distance":"nearest event per other source",
                                      "code_sha256":sha256(Path(__file__))})
    with threadpool_limits(1):
        experiment(opts.dataset,opts.output,study)

"""Check duplication, correlated evidence, and training support in neighbor geometry."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

from file_context import sha256
from file_context_baselines import dump
from m2_validator_neighbors import fit_coordinates, transform_coordinates
from m2_validator_periods import experiment
from m2_validator_review import calibrated
from run_m2_preprocessing import require_run_path


def collapse(train,query):
    """One mean and a disagreement residual for duplicate reference coordinates."""
    _,inv=np.unique(np.ascontiguousarray(train.T),axis=0,return_inverse=True)
    a,b=[],[]
    for group in range(inv.max()+1):
        indices=np.flatnonzero(inv==group)
        a.append(train[:,indices[0]])
        if len(indices)==1:
            b.append(query[:,indices[0]])
            continue
        values=query[:,indices]
        center=values.mean(axis=1,dtype=np.float64)
        b.append(center)
        # Distinct scoring-time values from formerly identical coordinates retain distance to reference.
        a.append(np.zeros(len(train),np.float32))
        b.append(np.sqrt(np.mean((values-center[:,None])**2,axis=1)))
    return np.ascontiguousarray(np.column_stack(a),np.float32),np.ascontiguousarray(np.column_stack(b),np.float32)


def whiten(a,b):
    center=a.mean(axis=0,dtype=np.float64)
    cov=np.atleast_2d(np.cov(a,rowvar=False))
    val,vec=np.linalg.eigh(cov)
    # A fixed identity contribution limits amplification along weak and unsupported directions.
    weights=(.5*np.maximum(val,0)+.5)**-.5
    transform=(vec*weights)@vec.T
    return np.ascontiguousarray((a-center)@transform,np.float32),np.ascontiguousarray((b-center)@transform,np.float32)


def distance(a,b):
    nn=NearestNeighbors(algorithm="brute",n_neighbors=min(32,len(a)),n_jobs=1).fit(a)
    return nn.kneighbors(b)[0].mean(axis=1)


def study(block):
    x,r,names=block["X"],block["relation"],np.asarray(block["names"])
    cut,s=block["cut"],int(block["split"])
    chosen=np.array([n.split(":",1)[0] in ("context","temporal") for n in names])
    x,names=x[:,chosen],names[chosen]
    saved={}
    info={}
    for g in np.unique(r[cut:]):
        fit=np.flatnonzero(r[:cut]==g)
        if len(fit)<128:
            fit=np.arange(cut)
        query=cut+np.flatnonzero(r[cut:]==g)
        coords=fit_coordinates(x[fit])
        a,b=transform_coordinates(x[fit],coords),transform_coordinates(x[query],coords)
        indices=np.array([j for j,_ in coords],dtype=int)
        family=np.array([n.startswith("context:") for n in names[indices]])
        copies=np.r_[np.arange(a.shape[1]),np.tile(np.flatnonzero(family),3)]
        raw_inputs=[("original",a,b),("four_context_copies",a[:,copies],b[:,copies])]
        # Give the two families equal total coordinate weight; when one is absent, retain the other.
        count=np.maximum(np.bincount(family.astype(int),minlength=2),1)
        w=np.sqrt(len(family)/(2*count[family.astype(int)]))
        raw_inputs.append(("equal_families",a*w,b*w))
        support=np.isfinite(x[fit]).sum(axis=0)[indices]
        weight=np.sqrt(support/(support+32.))
        raw_inputs.append(("support",a*weight,b*weight))
        natural,query_natural=collapse(a,b)
        duplicate,query_duplicate=collapse(a[:,copies],b[:,copies])
        raw_inputs.extend((("collapsed",natural,query_natural),("collapsed_copies",duplicate,query_duplicate),
                           ("shrunken_covariance",*whiten(natural,query_natural))))
        times={}
        for key,p,q in raw_inputs:
            begin=perf_counter()
            val=distance(np.asarray(p,np.float32),np.asarray(q,np.float32))
            saved.setdefault(key,np.zeros(len(r)-cut))[query-cut]=val
            times[key]=perf_counter()-begin
        info[str(g)]={"coordinates":len(coords),"natural_collapsed_dimensions":natural.shape[1],"seconds":times}
    scores={k:calibrated(v[:s-cut],v[s-cut:],r[cut:s],r[s:]) for k,v in saved.items()}
    return scores,info


def probe():
    x=np.array([[0,1],[1,0],[2,1],[3,2]],np.float32)
    q=np.array([[3,4],[.5,1]],np.float32)
    a,b=collapse(x,q)
    c,d=collapse(x[:,[0,1,1,1]],q[:,[0,1,1,1]])
    np.testing.assert_allclose(distance(a,b),distance(c,d),rtol=1e-6)
    # Disagreement on a later row is detectable even if the reference columns coincided.
    c,d=collapse(x[:,[1,1]],np.array([[0,2],[1,1]],np.float32))
    assert distance(c,d)[0]>distance(c,d)[1]


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset",choices=["short","archive"])
    cli.add_argument("--output",type=Path,required=True)
    opts=cli.parse_args()
    require_run_path(opts.output)
    probe()
    opts.output.mkdir(parents=True,exist_ok=False)
    dump(opts.output/"contract.json",{"context_copies":4,"covariance_identity_weight":.5,
                                      "support_prior":32,"code_sha256":sha256(Path(__file__))})
    with threadpool_limits(1):
        experiment(opts.dataset,opts.output,study)

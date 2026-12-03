"""Fit a graph of transitions between empirical evidence profiles on earlier observations."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

from file_context import DAY, sha256
from file_context_baselines import dump
from m2_validator_finalists import local_distance
from m2_validator_neighbors import coordinates
from m2_validator_periods import experiment
from m2_validator_review import calibrated
from run_m2_preprocessing import require_run_path


def fit_profile(coordinates_fit,components,seed):
    return GaussianMixture(n_components=components,covariance_type="diag",reg_covar=.25,
                           max_iter=80,n_init=1,random_state=seed).fit(coordinates_fit)


def predecessor(time, key, profile):
    """One state per strictly earlier timestamp group. Conflicting states share an ambiguity code."""
    order=np.lexsort((time,key))
    k,t,p=key[order],time[order],profile[order]
    begin=np.r_[0,np.flatnonzero((k[1:]!=k[:-1])|(t[1:]!=t[:-1]))+1]
    end=np.r_[begin[1:],len(p)]
    low=np.minimum.reduceat(p,begin)
    high=np.maximum.reduceat(p,begin)
    # Fixed negative codes keep an unseen group distinct from a conflicting predecessor.
    state=np.where(low==high,low,-2)
    same=np.r_[False,k[begin][1:]==k[begin][:-1]]
    prev=np.where(same,np.roll(state,1),-1)
    age=np.where(same,t[begin]-np.roll(t[begin],1),0)
    positions=np.empty(len(k),dtype=int)
    positions[order]=np.repeat(np.arange(len(begin)),end-begin)
    return prev[positions],age[positions]


def conditional(fit_end,relation,state,previous,age,components,n_relations):
    # Gap bucket boundaries are fixed before fitting; strict predecessors always have positive age.
    gap=np.searchsorted([300,3600,DAY],age,side="right")
    word=state % components
    context=(relation*(n_relations*components+2)+previous+2)*4+gap
    ncontexts=n_relations*(n_relations*components+2)*4
    counts=np.bincount(context[:fit_end]*components+word[:fit_end],
                       minlength=ncontexts*components).reshape(ncontexts,components)
    marginal=np.bincount(relation[:fit_end]*components+word[:fit_end],
                         minlength=n_relations*components).reshape(n_relations,components)
    prior=(marginal[relation,word]+.5)/(marginal.sum(axis=1)[relation]+.5*components)
    n=counts.sum(axis=1)[context]
    p=(counts[context,word]+32*prior)/(n+32)
    return -np.log(p),-np.log(prior),n


def study(block,components,seed):
    x,r,t=block["X"],block["relation"],block["time"]
    names=block["names"]
    cut,split=block["cut"],int(block["split"])
    cols=[i for i,n in enumerate(names) if n.split(":",1)[0] in ("context","temporal")]
    features=x[:,cols]
    groups=len(block["relations"])
    state=np.empty(len(r),dtype=int)
    nll=np.empty(len(r))
    diag={}
    for g in np.unique(r):
        fit=np.flatnonzero(r[:cut]==g)
        if len(fit)<128:
            fit=np.arange(cut)
        rows=np.flatnonzero(r==g)
        a,b=coordinates(features[fit],features[rows])
        m=fit_profile(a,components,seed)
        state[rows]=g*components+m.predict(b)
        nll[rows]=-m.score_samples(b)/a.shape[1]
        diag[str(int(g))]={"fit_rows":len(fit),"iterations":int(m.n_iter_),"converged":bool(m.converged_)}
    def tail(v):
        return calibrated(v[cut:split],v[split:],r[cut:split],r[split:])
    scores={"emission":tail(nll)}
    for name,key in (("source",block["source"]),("target",block["target"])):
        prev,age=predecessor(t,key,state)
        transition,base,n=conditional(cut,r,state,prev,age,components,groups)
        scores[name]=tail(transition)
        scores[name+"-excess"]=tail(transition-base)
        scores["profile_frequency"]=tail(base)
        diag[name+"_no_fit_support"]=int((n[split:]==0).sum())
    d=local_distance(features,r,cut,0,42)
    neighbor=calibrated(d[:split-cut],d[split-cut:],r[cut:split],r[split:])
    graph=(scores["source-excess"]+scores["target-excess"])/2
    scores.update({"neighbor":neighbor,"transition":graph,"joint_emission":(scores["emission"]+graph)/2,
                   "joint_neighbor":(neighbor+graph)/2})
    return scores,diag


def probe():
    t=np.array([1,1,2,3,3,4,4,5])
    k=np.array([0,0,0,0,0,0,1,0])
    z=np.array([0,1,2,2,2,1,1,0])
    prev,age=predecessor(t,k,z)
    np.testing.assert_array_equal(prev,[-1,-1,-2,2,2,2,-1,1])
    np.testing.assert_array_equal(age,[0,0,1,1,1,1,0,1])
    order=np.array([1,0,2,4,3,6,5,7])
    v,_=predecessor(t[order],k[order],z[order])
    np.testing.assert_array_equal(v,prev[order])
    first=conditional(5,np.zeros(len(t),int),z,prev,age,3,1)
    changed=z.copy()
    changed[-1]=1
    second=conditional(5,np.zeros(len(t),int),changed,prev,age,3,1)
    np.testing.assert_array_equal(first[0][:-1],second[0][:-1])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset",choices=["short","archive"])
    cli.add_argument("--components",type=int,default=8)
    cli.add_argument("--seed",type=int,default=42)
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    if args.components<2:
        cli.error("Need two or more observable profiles per relation")
    require_run_path(args.output)
    probe()
    args.output.mkdir(parents=True,exist_ok=False)
    dump(args.output/"contract.json",{"profiles_per_relation":args.components,"seed":args.seed,
         "prior_strength":32,"code_sha256":sha256(Path(__file__))})
    with threadpool_limits(1):
        experiment(args.dataset,args.output,partial(study,components=args.components,seed=args.seed))

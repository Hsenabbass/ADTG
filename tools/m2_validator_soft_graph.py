"""Estimate conditional transitions with uncertain evidence profiles and tied predecessor events."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from file_context import DAY, sha256
from file_context_baselines import dump
from m2_validator_neighbors import coordinates
from m2_validator_periods import experiment
from m2_validator_review import calibrated
from m2_validator_transitions import fit_profile,predecessor,conditional
from run_m2_preprocessing import require_run_path


def history(time, key, relation, probabilities, groups):
    """Average profiles at the preceding distinct timestamp, including simultaneous different relations."""
    order = np.lexsort((time, key))
    t,k = time[order],key[order]
    begin = np.r_[0,np.flatnonzero((k[1:] != k[:-1]) | (t[1:] != t[:-1])) + 1]
    length = np.diff(np.r_[begin,len(t)])
    bucket = np.repeat(np.arange(len(begin)),length)
    shared = np.zeros((len(begin),groups*probabilities.shape[1]+1))
    for g in range(groups):
        mask = relation[order] == g
        sl = slice(g*probabilities.shape[1],(g+1)*probabilities.shape[1])
        np.add.at(shared[:,sl],bucket[mask],probabilities[order[mask]])
    shared /= length[:,None]
    same = np.r_[False,k[begin][1:] == k[begin][:-1]]
    prev = np.roll(shared,1,axis=0)
    prev[~same] = 0
    prev[~same,-1] = 1
    age = np.where(same,t[begin]-np.roll(t[begin],1),0)
    out = np.empty(len(t),dtype=int)
    out[order] = bucket
    return prev[out],age[out]


def conditional_soft(relation,posterior,previous,age,fit,groups,strength):
    gap = np.searchsorted([300,3600,DAY],age,side="right")
    raw = np.empty(len(relation))
    base = np.empty(len(relation))
    for g in range(groups):
        mask = relation == g
        prior = posterior[fit & mask].sum(axis=0) + .5
        prior /= prior.sum()
        base[mask] = -np.log(posterior[mask] @ prior)
        for j in range(4):
            section = mask & (gap == j)
            training = section & fit
            counts = previous[training].T @ posterior[training]
            table = counts + strength*prior
            table /= table.sum(axis=1,keepdims=True)
            prediction = previous[section] @ table
            raw[section] = -np.log(np.sum(posterior[section]*prediction,axis=1))
    return raw,base


def study(block,options):
    x,r,t = block["X"],block["relation"],block["time"]
    names = block["names"]
    cut,split = block["cut"],int(block["split"])
    n = len(block["relations"])
    k = options.components
    cols = [i for i, name in enumerate(names) if name.split(":",1)[0] in ("temporal","context")]
    x = x[:,cols]
    start = 0 if options.profile_days == options.fit_days else int(np.searchsorted(t,(t[cut]//DAY-options.profile_days)*DAY))
    post = np.zeros((len(t),k))
    fits = {}
    for g in np.unique(r):
        rows = np.arange(start,cut)
        fit = rows[r[rows]==g]
        if len(fit)<128:
            fit = rows
        q = np.flatnonzero(r==g)
        a,b = coordinates(x[fit],x[q])
        model = fit_profile(a,k,options.seed)
        post[q] = model.predict_proba(b)
        fits[str(g)] = {"fit_rows":len(fit),"iterations":int(model.n_iter_),
                        "ambiguous_fraction":float((post[q].max(axis=1)<.8).mean())}
    def tail(raw):
        return calibrated(raw[cut:split],raw[split:],r[cut:split],r[split:])
    out = {}
    fit = np.arange(len(t)) < cut
    for name,key in (("source",block["source"]),("target",block["target"])):
        if options.hard:
            z = r*k+np.argmax(post,axis=1)
            prev,age = predecessor(t,key,z)
            v,base,_ = conditional(cut,r,z,prev,age,k,n)
        else:
            prev,age = history(t,key,r,post,n)
            v,base = conditional_soft(r,post,prev,age,fit,n,options.strength)
        out[name] = tail(v)
        out["profile_frequency"] = tail(base)
    return out,fits


def probe():
    t = np.array([1,1,2,3,4])
    key = np.zeros(len(t),int)
    r = np.array([0,1,0,0,1])
    p = np.array([[.25,.75],[.8,.2],[0,1.],[1.,0],[.1,.9]])
    h,age = history(t,key,r,p,2)
    np.testing.assert_allclose(h[2],[.125,.375,.4,.1,0])
    np.testing.assert_allclose(h.sum(axis=1),1.)
    np.testing.assert_array_equal(age,[0,0,1,1,1])
    for end in (2,3,4):
        short,_ = history(t[:end],key[:end],r[:end],p[:end],2)
        np.testing.assert_allclose(h[:end],short)
    no_train = np.zeros(5,bool)
    conditional_values,prior = conditional_soft(r,p,h,age,no_train,2,32)
    np.testing.assert_allclose(conditional_values,prior)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset",choices=["short","archive"])
    cli.add_argument("--components",type=int,default=8)
    cli.add_argument("--seed",type=int,default=42)
    cli.add_argument("--fit-days",type=int,default=4)
    cli.add_argument("--profile-days",type=int,default=4)
    cli.add_argument("--strength",type=float,default=32.)
    cli.add_argument("--hard",action="store_true")
    cli.add_argument("--output",type=Path,required=True)
    opts = cli.parse_args()
    if not 1 <= opts.profile_days <= opts.fit_days <= 28 or opts.dataset=="short" and opts.fit_days!=4:
        cli.error("The profile fitting window must fit within the available reference")
    if opts.strength<=0 or opts.hard and opts.strength!=32 or opts.components<2:
        cli.error("Use a positive prior and at least two profiles; the hard reference uses strength 32")
    probe()
    require_run_path(opts.output)
    opts.output.mkdir(parents=True,exist_ok=False)
    dump(opts.output/"contract.json",{**{k:v for k,v in vars(opts).items() if k!="output"},"code_sha256":sha256(Path(__file__))})
    with threadpool_limits(1):
        experiment(opts.dataset,opts.output,partial(study,options=opts),fit_days=opts.fit_days)

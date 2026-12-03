"""Separate timing, previous relation, observed marks, and learned profile transitions."""

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from file_context import DAY,sha256
from file_context_baselines import dump
from m2_validator_finalists import local_distance
from m2_validator_graph_review import review
from m2_validator_neighbors import coordinates
from m2_validator_periods import experiment
from m2_validator_replication import compare_frozen_periods
from m2_validator_review import calibrated
from m2_validator_transitions import conditional,fit_profile,predecessor
from run_m2_preprocessing import require_run_path


def mark_codes(x,names,r,cut):
    cols=[i for i,n in enumerate(names) if n.startswith("context:") and ("/value/" in n or n.endswith("/available"))]
    # Codes are learnt from earlier rows. An unseen joint mark has an explicit additional state.
    symbols=np.packbits(np.nan_to_num(x[:,cols])>.5,axis=1)
    packed=np.ascontiguousarray(symbols).view(np.dtype((np.void,symbols.shape[1]))).ravel()
    word=np.zeros(len(x),int)
    width=1
    for g in np.unique(r):
        vocab=np.unique(packed[:cut][r[:cut]==g])
        mask=r==g
        rows=packed[mask]
        idx=np.searchsorted(vocab,rows)
        if len(vocab):
            different=(idx>=len(vocab))|(vocab[np.minimum(idx,len(vocab)-1)]!=rows)
            idx[different]=len(vocab)
        word[mask]=idx
        width=max(width,len(vocab)+1)
    return r*width+word,width


def study(block,seed):
    t,r,names=block["time"],block["relation"],block["names"]
    cut,s=block["cut"],int(block["split"])
    n=len(block["relations"])
    cols=[i for i,k in enumerate(names) if k.split(":",1)[0] in ("temporal","context")]
    x=block["X"][:,cols]
    k=8
    z=np.empty(len(r),int)
    for g in np.unique(r):
        fit=np.flatnonzero(r[:cut]==g)
        if len(fit)<128:
            fit=np.arange(cut)
        q=np.flatnonzero(r==g)
        a,b=coordinates(x[fit],x[q])
        z[q]=g*k+fit_profile(a,k,seed).predict(b)
    marked,width=mark_codes(block["X"],names,r,cut)
    d=local_distance(x,r,cut,0,42)
    base=calibrated(d[:s-cut],d[s-cut:],r[cut:s],r[s:])
    lanes={}
    def add(key,raw):
        value=calibrated(raw[cut:s],raw[s:],r[cut:s],r[s:])/2
        lanes[key]=lanes.get(key,0)+value
    position=np.arange(len(r))
    rng=np.random.default_rng(817)
    for key in (block["source"],block["target"]):
        prev,age=predecessor(t,key,z)
        rel_prev,_=predecessor(t,key,r)
        marked_prev,_=predecessor(t,key,marked)
        gap=np.searchsorted([300,3600,DAY],age,side="right")
        shuffled=prev.copy()
        for group in np.unique(r[:cut]):
            for j in np.unique(gap[:cut]):
                ix=np.flatnonzero((position<cut)&(r==group)&(gap==j))
                shuffled[ix]=rng.permutation(prev[ix])
        for arm,p,h in (("full",prev,age),("only_gap",np.zeros(len(r),int),age),
                        ("previous_relation_and_gap",rel_prev,age),("previous_profile",prev,np.zeros(len(r))),
                        ("shuffled_fit",shuffled,age)):
            value,prior,_=conditional(cut,r,z,p,h,k,n)
            add(arm,value)
        add("marginal",prior)
        observable,_,_=conditional(cut,r,marked,marked_prev,age,width,n)
        add("observed_marks",observable)
        changes,_,_=conditional(cut,np.zeros(len(r),int),r,rel_prev,age,n,1)
        add("relation_transition",changes)
    scores,_=review(base,lanes,t[s:],block["tie"])
    return {key:value for key,value in scores.items() if key=="original" or key.endswith("-10")},{"mark_states_per_relation":width}


def profile_controls(block, seed, centroid_only=False, frozen_base=None):
    """Hold the transition model and review budget fixed while changing the definition of a profile."""
    from sklearn.cluster import KMeans

    r,t = block["relation"],block["time"]
    cut,s = block["cut"],int(block["split"])
    columns = [i for i,n in enumerate(block["names"]) if n.partition(":")[0] in ("temporal","context")]
    features = block["X"][:,columns]
    encodings = ("centroid",) if centroid_only else ("mixture","centroid","radius")
    states = {name:np.empty(len(t),np.int32) for name in encodings}
    occupied = {}
    k = 8
    for group in np.unique(r):
        fit = np.flatnonzero(r[:cut]==group)
        if len(fit)<128:
            fit=np.arange(cut)
        rows = np.flatnonzero(r==group)
        train,query = coordinates(features[fit],features[rows])
        distinct = set()
        for point in train:
            distinct.add(point.tobytes())
            if len(distinct)==k:
                break
        count = len(distinct)
        centroid = KMeans(n_clusters=count,random_state=seed,n_init=1).fit(train).predict(query) if count>1 else np.zeros(len(query),int)
        states["centroid"][rows] = group*k+centroid
        if not centroid_only:
            mixture = fit_profile(train,count,seed).predict(query) if count>1 else centroid
            radius = np.mean(train**2,axis=1)
            boundaries = np.quantile(radius,np.arange(1,k)/k)
            bins = np.searchsorted(boundaries,np.mean(query**2,axis=1),side="left")
            states["mixture"][rows] = group*k+mixture
            states["radius"][rows] = group*k+bins
        occupied[str(int(group))] = {name:len(np.unique(z[:cut][r[:cut]==group])) for name,z in states.items()}
    def calibrate(v):
        return calibrated(v[:s-cut],v[s-cut:],r[cut:s],r[s:])
    if frozen_base is None:
        base = calibrate(local_distance(features, r, cut, 0, 42))
    else:
        base = frozen_base
    lanes = {}
    for name,state in states.items():
        for role in ("source","target"):
            previous,age=predecessor(t,block[role],state)
            surprise,marginal,_=conditional(cut,r,state,previous,age,k,len(block["relations"]))
            lanes[name]=lanes.get(name,0)+.5*calibrate(surprise[cut:])
        lanes[name+"-marginal"]=calibrate(marginal[cut:])
    ranks,_=review(base,lanes,t[s:],block["tie"])
    return {name:v for name,v in ranks.items() if name=="original" or name.endswith("-10")},{"occupied_fit_profiles":occupied}


def compare_later_profiles(out, seed, early_only=False, centroid_only=False):
    from collections import defaultdict
    from time import perf_counter
    from m2_preprocessing import TypedPreprocessing, Settings
    from m2_validator_earlier_period import temporal_context, evaluate
    from m2_validator_longitudinal import DATA as CERT
    from prepare_m1_splits import PAIRS, read_observations
    from run_m1_tgn import prepare_adtg_observations
    from run_m2_preprocessing import ROOT, cert_marks

    if seed!=42 and not centroid_only:
        raise ValueError("The common mixture replay in both locked populations uses seed 42")
    freezes = {}
    periods = []
    if early_only:
        source = ROOT/"runs/m2-validator-earlier-period-v1"
        periods.append(("early56",source,sha256(source/"freeze.json")))
    else:
        for suite in ("endpoint","reserve"):
            parent = ROOT/f"runs/m2-validator-{suite}-confirmation-v1"
            registered = json.loads((parent/"freeze.json").read_text())["folds"]
            periods.extend((f"{suite}-{fold}",parent/fold,registered[fold]) for fold in PAIRS)
    for label,source,parent_digest in periods:
        begin = perf_counter()
        spec = json.loads((source/"contract.json").read_text())
        frozen = json.loads((source/"freeze.json").read_text())
        if (sha256(source/"freeze.json")!=parent_digest or sha256(source/"scores.npz")!=frozen["scores_sha256"]
                or sha256(source/"contract.json")!=frozen["contract_sha256"]):
            raise ValueError("Parent confirmation changed")
        origin,_,_,start,end = spec["bounds"]
        obs = read_observations(CERT/"r5.2",origin,end)
        time = obs.timestamp.to_numpy()
        index,events,query,fields,order = prepare_adtg_observations(obs,time)
        prepare = TypedPreprocessing(index,events,Settings(origin),cert_marks(index,events,fields))
        evidence = partial(temporal_context,prepare,events,query,fields,order)
        ref,test = np.searchsorted(time,(start-7*DAY,start))
        prior,names = evidence(ref,test)
        tie = (obs.relation+":"+obs.id).to_numpy()
        scored = defaultdict(list)
        if centroid_only:
            parent_name = "early56" if early_only else "confirmation"
            control = ROOT/f"runs/m2-validator-profile-controls-{parent_name}-v1"/label
            control_meta = json.loads((control/"freeze.json").read_text())
            if (sha256(control/"scores.npz") != control_meta["scores_sha256"]
                    or control_meta["parent_freeze_sha256"] != parent_digest):
                raise ValueError("The matched profile control or its parent changed")
            with np.load(control/"scores.npz") as control_scores:
                base = control_scores["original"]
        for week in range(spec["weeks"]):
            today = start+week*7*DAY
            lo,cut,split,stop = np.searchsorted(time,(today-7*DAY,today-3*DAY,today,today+7*DAY))
            future,schema = evidence(split,stop)
            if names!=schema:
                raise ValueError("Feature schema changed within the observation period")
            ordered = np.argsort(order[lo:stop])+lo
            block = {"X":np.concatenate((prior,future)), "names":names,"time":time[lo:stop],"relation":events[1][ordered],
                     "relations":index.names,"source":query.user[ordered],"target":query.computer[ordered],
                     "cut":cut-lo,"split":split-lo,"tie":tie[split:stop]}
            values,_ = profile_controls(block, seed, centroid_only,
                                        base[split-test:stop-test] if centroid_only else None)
            for name,v in values.items():
                scored[name].append(v)
            prior = future
        arrays = {k:np.concatenate(v) for k,v in scored.items()}
        if centroid_only:
            np.testing.assert_array_equal(arrays["original"], base)
            if all(np.min(v) >= -np.iinfo(np.int16).max and np.max(v) <= 0 for v in arrays.values()):
                arrays = {k: v.astype(np.int16) for k, v in arrays.items()}
        else:
            with np.load(source/"scores.npz") as previous:
                np.testing.assert_array_equal(arrays["mixture-10"],previous["neighbor_graph"])
                np.testing.assert_array_equal(arrays["mixture-marginal-10"],previous["neighbor_marginal"])
        dest = out/label
        dest.mkdir()
        dump(dest/"contract.json",spec)
        np.savez_compressed(dest/"scores.npz",**arrays)
        dump(dest/"freeze.json",{"rows":len(arrays["original"]), "scores_sha256":sha256(dest/"scores.npz"),
             "contract_sha256":sha256(dest/"contract.json"), "parent_freeze_sha256":parent_digest,
             "seconds":perf_counter()-begin})
        freezes[dest.name] = sha256(dest/"freeze.json")
        print(dest.name,"replayed and frozen", flush=True)
    dump(out/"freeze.json",{"folds":freezes,"contract_sha256":sha256(out/"contract.json")})
    for name,digest in freezes.items():
        if sha256(out/name/"freeze.json")!=digest:
            raise ValueError("Post-freeze confirmation changed")
        evaluate(out/name)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset",choices=["short","archive","replication","confirmation","early56"])
    cli.add_argument("--seed",type=int,default=42)
    cli.add_argument("--profile-controls",action="store_true",help="Compare Gaussian profiles with centroid and one-dimensional radius profiles")
    cli.add_argument("--centroid-repeat",action="store_true",help="Repeat the centroid graph and its marginal control alone")
    cli.add_argument("--output",type=Path,required=True)
    opts=cli.parse_args()
    if opts.dataset in ("confirmation","early56") and not opts.profile_controls:
        cli.error("The additional confirmation comparison is available for profile controls")
    if opts.centroid_repeat and not opts.profile_controls:
        cli.error("Centroid-only repeats require profile controls")
    require_run_path(opts.output)
    opts.output.mkdir(parents=True,exist_ok=False)
    dump(opts.output/"contract.json",{"seed":opts.seed,"shuffle_seed":817,"reserved_slots":10,"components":8,
                                      "profile_controls":opts.profile_controls, "centroid_only":opts.centroid_repeat,
                                      "code_sha256":sha256(Path(__file__))})
    callback=(partial(profile_controls,seed=opts.seed,centroid_only=opts.centroid_repeat) if opts.profile_controls
              else partial(study,seed=opts.seed))
    with threadpool_limits(1):
        if opts.dataset in ("confirmation","early56"):
            compare_later_profiles(opts.output,opts.seed,early_only=opts.dataset=="early56",centroid_only=opts.centroid_repeat)
        elif opts.dataset=="replication":
            compare_frozen_periods(opts.output,callback)
        else:
            experiment(opts.dataset,opts.output,callback)

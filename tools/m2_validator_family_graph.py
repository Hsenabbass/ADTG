"""Model dependence between family-specific novelty scores and the frozen TGN."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from file_context import DAY, sha256
from file_context_baselines import dump
from m2_preprocessing import FAMILIES
from m2_validator_forest_ablation import forest_scores
from m2_validator_longitudinal import evaluate_long
from m2_validator_review import calibrated
from m2_validator_study import load_reference, load_cache, freeze, evaluate
from prepare_m1_splits import PAIRS
from run_m2_preprocessing import ROOT, require_run_path


def family_inputs(x,cal,test,names,seed):
    reference,scoring=[],[]
    for family in FAMILIES:
        a,b=forest_scores(x,cal,test,names,family,seed)
        reference.append(a)
        scoring.append(b)
    return np.column_stack(reference),np.column_stack(scoring)


def combine(raw_ref,raw_test,t_cal,t_test,r_cal,r_test):
    from validator_contract import EvidenceBundle,EvidenceNodeSpec
    from validator_models import VALIDATOR_REGISTRY
    from validator_calibration import EvidenceCalibrator
    nodes=tuple(EvidenceNodeSpec(k,"event","relation_global") for k in ("tgn",*FAMILIES))
    def bundle(raw,t,r):
        return EvidenceBundle.create(nodes,np.arange(len(raw)),t,r,raw,np.ones_like(raw,dtype=bool),
                                     np.broadcast_to(t[:,None],raw.shape))
    train=bundle(raw_ref,t_cal,r_cal)
    test=bundle(raw_test,t_test,r_test)
    calibrator=EvidenceCalibrator(m0=0).fit(train)
    a,b=calibrator.transform(train),calibrator.transform(test)
    s={}
    for k in ("calibrated_mean","fisher","fisher_brown","cauchy_cct","chow_liu_sym_per_rel"):
        cfg={"mi_threshold":.02} if k=="chow_liu_sym_per_rel" else {}
        model=VALIDATOR_REGISTRY[k](**cfg).fit(a)
        s[k]=model.score(b)
    for j,name in enumerate(("tgn",*FAMILIES)):
        s[name]=b.u[:,j]
    # Cap the effect of correlated families by allowing only the strongest one to vote with the backbone.
    s["anchor_strongest"]=.5*(b.u[:,0]+b.u[:,1:].max(axis=1))
    s["context_temporal"]=.5*(s["context"]+s["temporal"])
    s["anchor_context_temporal"]=(s["tgn"]+s["temporal"]+s["context"])/3
    return s


def empirical_combinations(raw_ref,raw_test,r_cal,r_test):
    from m2_validator_dependency import empirical_tree
    scores={}
    for name,cols in (("all",(0,1,2,3,4)),("content_time",(2,3)),("tgn_content_time",(0,2,3))):
        flat=np.empty(len(r_test))
        graph=flat.copy()
        for r in np.unique(r_test):
            ref=raw_ref[r_cal==r]
            if len(ref)<30:
                ref=raw_ref
            mask=r_test==r
            flat[mask],graph[mask],_=empirical_tree(ref[:,cols],raw_test[mask][:,cols])
        scores[name+"-additive"]=flat
        scores[name+"-empirical-tree"]=graph
    return scores


def score(data,seed,cut,s,empirical):
    x,t,r,b=data["X"],data["time"],data["relation"],data["tgn"]
    a,v=family_inputs(x[:cut],x[cut:s],x[s:],data["names"],seed)
    ref,test=np.column_stack((b[cut:s],a)),np.column_stack((b[s:],v))
    if empirical:
        return empirical_combinations(ref,test,r[cut:s],r[s:])
    return combine(ref,test,t[cut:s],t[s:],r[cut:s],r[s:])


def short(out,seed,empirical):
    for pair in PAIRS:
        data,meta=load_cache(ROOT/"runs/m2-validator-evidence-v1",pair)
        s=int(data["split"])
        cut=int(np.searchsorted(data["time"],data["time"][s]-3*DAY))
        began=perf_counter()
        scores=score(data,seed,cut,s,empirical)
        freeze(out,pair,meta,scores,{"complete_seconds":perf_counter()-began})
    evaluate(out)


def long(out,seed,empirical):
    cache=ROOT/"runs/m2-validator-long-cache-v1"
    spec=json.loads((cache/"cache.json").read_text())
    if sha256(cache/"stream.npz")!=spec["stream_sha256"]:
        raise ValueError("Stream hash changed")
    with np.load(cache/"stream.npz") as inp:
        t,r,b=inp["time"],inp["relation"],inp["r_tgn"]
    days=t//DAY
    origin=int(days[0])+8
    start=int(np.searchsorted(days,origin))
    collected={}
    costs=[]
    for d in range(origin,int(days[-1])+1,7):
        began=perf_counter()
        until=min(d+7,int(days[-1])+1)
        x=[]
        for j in range(d-7,until):
            path=cache/f"day-{j}.npz"
            if sha256(path)!=spec["daily_files"][path.name]:
                raise ValueError("Evidence hash changed")
            with np.load(path) as inp:
                x.append(inp["X"])
        first,cut,s,stop=np.searchsorted(days,[d-7,d-3,d,until])
        data={"X":np.concatenate(x),"names":spec["columns"],"time":t[first:stop],
              "relation":r[first:stop],"tgn":b[first:stop]}
        for name,values in score(data,seed,cut-first,s-first,empirical).items():
            collected.setdefault(name,[]).append(values)
        costs.append(perf_counter()-began)
    hashes={}
    for name,parts in collected.items():
        path=out/f"{name}.npy"
        np.save(path,np.concatenate(parts))
        hashes[name]=sha256(path)
    dump(out/"freeze.json",{"scores":hashes,"cache_sha256":sha256(cache/"cache.json"),"start":start,
         "week_seconds":costs})
    evaluate_long(cache,out)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset",choices=["short","long"])
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--seed",type=int,default=42)
    cli.add_argument("--empirical",action="store_true")
    args=cli.parse_args()
    require_run_path(args.output)
    load_reference(ROOT/"runs/m2-validator-reference-v1/tools")
    args.output.mkdir(parents=True,exist_ok=False)
    dump(args.output/"contract.json",{"forest_seed":args.seed,"code_sha256":sha256(Path(__file__)),
         "empirical_tree":args.empirical,"refit_days":7,"fit_days":4,"calibration_days":3,"families":FAMILIES})
    with threadpool_limits(1):
        (short if args.dataset=="short" else long)(args.output,args.seed,args.empirical)

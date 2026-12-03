"""Compare fixed, weekly and daily unlabeled validator refresh on recorded CERT validation."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.ensemble import IsolationForest
from threadpoolctl import threadpool_limits

from file_context import DAY, sha256
from file_context_baselines import dump
from m2_validator_review import calibrated, review
from m2_validator_study import load_reference, make_bundle
from run_m2_preprocessing import ROOT, require_run_path


def forest_design(x,cols):
    values=x[:,cols]
    return np.column_stack((np.nan_to_num(values),np.isfinite(values))).astype(np.float32,copy=False)


def score(cache, output, seed, cadences, reference):
    from validator_calibration import EvidenceCalibrator
    from validator_models import ChowLiuSymmetricPerRelValidator, CauchyCCTValidator
    info=json.loads((cache/"cache.json").read_text())
    if sha256(cache/"stream.npz") != info["stream_sha256"]:
        raise ValueError("Longitudinal stream changed")
    for name,digest in info["daily_files"].items():
        if sha256(cache/name)!=digest:
            raise ValueError("Longitudinal preprocessing changed")
    with np.load(cache/"stream.npz") as s:
        stream={k:s[k] for k in s.files}
    time=stream["time"]
    days=time//DAY
    origin=int(days[0])+8
    start=int(np.searchsorted(days,origin))
    names=np.asarray(info["columns"])
    output.mkdir(parents=True,exist_ok=False)
    dump(output/"contract.json",{"seed":seed,"first_reviewed_day":origin,"cadences":cadences,
         "time_unit":"source days","coverage":"all subsequent scored rows including partial final day",
         "training_days":4,"calibration_days":3,"daily_budget":50,"code_sha256":sha256(Path(__file__)),
         "cache_sha256":sha256(cache/"cache.json")})
    def read_days(selected):
        return np.concatenate([np.load(cache/f"day-{d}.npz")["X"] for d in selected])
    def bundle_parts(x,lo,hi):
        section=slice(lo,hi)
        return {"X":x,"names":names,"time":time[section],"tgn":stream["r_tgn"][section],
            "relation":stream["relation"][section],"relations":stream["relations"],"split":0}
    all_scores={"baseline":stream["r_tgn"][start:],"baseline_off":stream["plain_tgn"][start:]}
    timing={}
    for cadence in cadences:
        began=perf_counter()
        predictions={}
        for day in range(origin,int(days[-1])+1):
            lo,hi=np.searchsorted(days,[day,day+1])
            x=read_days([day])
            query=bundle_parts(x,lo,hi)
            _,test_bundle=make_bundle(query)
            refresh=day==origin or (cadence!="fixed" and (day-origin) % int(cadence)==0)
            if refresh:
                ref_lo,cal_lo=np.searchsorted(days,[day-7,day-3])
                xref=read_days(range(day-7,day))
                ref_rel=stream["relation"][cal_lo:lo]
                reference_scores={name:stream[name][cal_lo:lo] for name in ("r_tgn","plain_tgn")}
                prior=xref[:cal_lo-ref_lo]
                present=np.isfinite(prior).any(axis=0)
                cols=np.flatnonzero(present)[np.nanstd(prior[:,present],axis=0)>1e-7]
                forest=IsolationForest(n_estimators=256,max_samples=1024,n_jobs=1,random_state=seed)
                forest.fit(forest_design(prior,cols))
                f_ref=-forest.score_samples(forest_design(xref[cal_lo-ref_lo:],cols))
                bundle=bundle_parts(xref,ref_lo,lo)
                bundle["split"]=len(xref)
                fit_bundle,_=make_bundle(bundle)
                scaler=EvidenceCalibrator(m0=5).fit(fit_bundle)
                ctrain=scaler.transform(fit_bundle)
                graph=ChowLiuSymmetricPerRelValidator(mi_threshold=.02).fit(ctrain,seed=seed)
                cauchy=CauchyCCTValidator().fit(ctrain,seed=seed)
            test_rel=stream["relation"][lo:hi]
            forest_score=calibrated(f_ref,-forest.score_samples(forest_design(x,cols)),ref_rel,test_rel)
            result={"forest":forest_score}
            for arm,ref_scores in reference_scores.items():
                a=calibrated(ref_scores,stream[arm][lo:hi],ref_rel,test_rel)
                result[arm]=a
                result[arm+"_forest"]=.5*(a+forest_score)
            ct=scaler.transform(test_bundle)
            result["graph"]=graph.score(ct)
            result["cauchy"]=cauchy.score(ct)
            tie=np.char.add(np.char.add(stream["relations"][test_rel],":"),stream["tie"][lo:hi])
            result["arrival_review"],result["close_review"]=review(result["r_tgn"],time[lo:hi],
                                                                    stream["source"][lo:hi],tie)
            for name,values in result.items():
                predictions.setdefault(name,[]).append(values)
            if (day-origin)%14==0:
                print("cadence",cadence,"elapsed source days",day-origin,flush=True)
        for name,parts in predictions.items():
            all_scores[f"{cadence}-{name}"]=np.concatenate(parts)
        timing[cadence]=perf_counter()-began
    hashes={}
    for name,values in all_scores.items():
        if len(values)!=len(time)-start or not np.isfinite(values).all():
            raise ValueError(f"Invalid longitudinal scores for {name}")
        path=output/f"{name}.npy"
        np.save(path,values)
        hashes[name]=sha256(path)
    dump(output/"freeze.json",{"cache_sha256":sha256(cache/"cache.json"),"start":start,"scores":hashes,
         "seconds_by_cadence":timing,"contract_sha256":sha256(output/"contract.json")})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache",type=Path,default=ROOT/"runs/m2-validator-long-cache-v1")
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--cadences",choices=["fixed","7","1"],nargs="+",default=["fixed","7","1"])
    cli.add_argument("--seed",type=int,default=42)
    opts=cli.parse_args()
    require_run_path(opts.output)
    ref=ROOT/"runs/m2-validator-reference-v1/tools"
    load_reference(ref)
    with threadpool_limits(1):
        score(opts.cache,opts.output,opts.seed,opts.cadences,ref)

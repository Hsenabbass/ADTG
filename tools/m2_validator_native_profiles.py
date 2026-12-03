"""Compare endpoint graph definitions with identical native profiles, anchors and source clocks."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from file_context import sha256
from file_context_baselines import dump
from m2_validator_endpoint_review import profile_priorities
from m2_validator_graph_review import available_review, review
import m2_validator_provenance as native
from run_m2_preprocessing import ROOT, require_run_path


def build(parent,out,profile_seed=None,check_support=False):
    info=json.loads((parent/"freeze.json").read_text())
    if not info["profiles"] or sha256(parent/"scores.npz")!=info["scores_sha256"]:
        raise ValueError("The native source does not contain verified profile scores")
    dataset=info["dataset"]
    data=ROOT/("Data/ATLASv2/EDR" if dataset=="atlas" else "Data/THEIA/E3/darpa_theia_0to24")
    original_seed=info.get("profile_seed",42)
    seed=original_seed if profile_seed is None else profile_seed
    begin=perf_counter()
    replay=native.build(data,None,dataset,neighbors=True,profiles=True,
                        reference_rows=info.get("reference_rows_requested",400_000),
                        extend_fit=info.get("extended_fit",False),profile_seed=seed,
                        return_profile_stream=True)
    if info["source_rows"]!=replay["source_rows"] or info["data_sha256"]!=replay["data_sha256"]:
        raise ValueError("Native feature comparison changed the observation population")
    actual=replay.pop("scores")
    with np.load(parent/"scores.npz") as expected:
        verified=tuple(actual) if seed==original_seed else ("baseline","neighbor","temporal")
        for k in verified:
            np.testing.assert_array_equal(actual[k],expected[k])
    anchors={k:actual[k] for k in ("neighbor","temporal")}
    any_ref=(actual["source"]+actual["target"])/2
    marginal=actual["profile_frequency"]
    time,src,dst,z=(replay[k] for k in ("time","source","target","state"))
    _,first,cut,test,end=info["source_rows"]
    if len(time)!=end-first:
        raise ValueError("Incomplete native profile trajectory")
    r=replay["relation"]
    np.testing.assert_array_equal(r,z//8)
    n=len(json.loads((ROOT/f"runs/m1-{dataset}-v1/contract.json").read_text())[
          "operations" if dataset=="atlas" else "syscalls"])
    heads=profile_priorities(time,r,src,dst,z,cut-first,test-first,n,ticks_per_second=1000)
    np.testing.assert_array_equal(heads["any"],any_ref)
    np.testing.assert_array_equal(heads["marginal"],marginal)
    times=time[test-first:]
    tie=np.arange(len(times))
    occupied = np.array([len(np.unique(z[:cut-first][r[:cut-first]==g])) for g in range(n)])
    supported = occupied[r[test-first:]] >= 2
    scores={}
    for name,anchor in anchors.items():
        ranks,_=review(anchor,heads,times//1000,tie)
        scores.update({f"{name}-{k}":v for k,v in ranks.items() if k=="original" or k.endswith("-10")})
        if check_support:
            for head in ("any","cross"):
                scores[f"{name}-{head}-supported"] = available_review(anchor,heads[head],supported,times//86_400_000,tie)
    # Daily ranks select the full review population. Keep each full digest and the exact delivered rows.
    # Evaluation reads these same immutable arrays after the on-disk freeze, avoiding duplicate large exports.
    path=out/"queues.npz"
    np.savez_compressed(path,**{k:np.flatnonzero(v>=-50) for k,v in scores.items()})
    hashes={}
    for name,values in scores.items():
        values.flags.writeable=False
        hashes[name]=hashlib.sha256(values.tobytes()).hexdigest()
    dump(out/"freeze.json",{"dataset":dataset,"data_sha256":info["data_sha256"],"source_rows":info["source_rows"],
         "parent":str(parent),"parent_freeze_sha256":sha256(parent/"freeze.json"),"queues_sha256":sha256(path),
         "rank_sha256":hashes,"seed":seed,"seconds":perf_counter()-begin,
         "code_sha256":sha256(Path(__file__)),"verified_original_heads":list(verified),"ticks_per_second":1000,
         "occupied_profiles_by_relation":occupied.tolist(),"review_rows_without_competing_fit_profiles":int((~supported).sum())})
    if any(hashlib.sha256(values.tobytes()).hexdigest()!=hashes[k] for k,values in scores.items()):
        raise ValueError("Full rankings changed after the native freeze")
    if dataset=="atlas":
        from run_m1_atlas import read_export,atlas_metrics
        observed,split,labels,_,source_hashes=read_export(data)
        contract=ROOT/"runs/m1-atlas-v1/contract.json"
        if sha256(contract)!=info["data_sha256"] or source_hashes!=json.loads(contract.read_text())["dataset_sha256"]:
            raise ValueError("ATLAS evaluation sources changed")
        results={k:atlas_metrics(observed,split.boundaries[2],labels,v) for k,v in scores.items()}
    else:
        if sha256(data/"edges.csv")!=info["data_sha256"]:
            raise ValueError("THEIA evaluation sources changed")
        observed=pd.read_csv(data/"edges.csv",usecols=["malicious","time"],dtype={"malicious":bool}).iloc[native.TEST:]
        results={k:native.metrics(observed.malicious.to_numpy(),v,observed.time.to_numpy()) for k,v in scores.items()}
    dump(out/"results.json",results)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--parent",type=Path,required=True)
    cli.add_argument("--profile-seed",type=int,help="Change only the profile initialization while preserving both frozen arrival heads")
    cli.add_argument("--check-profile-support",action="store_true",help="Defer graph nominations for relations with fewer than two occupied fitting profiles")
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    require_run_path(args.output)
    args.output.mkdir(parents=True,exist_ok=False)
    with threadpool_limits(1):
        build(args.parent,args.output,args.profile_seed,args.check_profile_support)

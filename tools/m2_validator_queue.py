"""Test source-day shortlist review with fixed alert reservations and reciprocal ranks."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from file_context import DAY,sha256
from file_context_baselines import dump
from m2_validator_longitudinal import evaluate_long
from m2_validator_study import evaluate,freeze
from prepare_m1_splits import PAIRS
from run_m1_baselines import read_export
from run_m2_preprocessing import ROOT,read_manifest,require_run_path


def daily_rank(score,tie):
    order=np.lexsort((tie,-score))
    return np.argsort(order)+1


def review(scores,time,tie):
    out={}
    def put(name,ix,ranks):
        out.setdefault(name,np.zeros(len(time),np.float64))[ix]=-ranks
    for d in np.unique(time//DAY):
        ix=np.flatnonzero(time//DAY==d)
        ids=tie[ix]
        ranks={k:daily_rank(v[ix],ids) for k,v in scores.items()}
        for name,v in ranks.items():
            put(name,ix,v)
        for lanes in (("context","temporal"),("context","temporal","tgn")):
            tag="-".join(lanes)
            base=ranks["context_temporal"]
            for limit in (200,len(ix)):
                eligible=base<=limit
                label="short" if limit==200 else "full"
                reserved=np.zeros(len(ix),bool)
                rr=np.zeros(len(ix))
                for k in lanes:
                    lane=ranks[k]
                    available=np.flatnonzero(eligible)
                    selected=available[np.argsort(lane[available])[:10]]
                    reserved[selected]=True
                    rr+=1./(50+lane)
                # Rank all eligible candidates before the rest, which keep their original order.
                order=np.lexsort((base,~reserved,~eligible))
                put(tag+"-reserve-"+label,ix,np.argsort(order)+1)
                order=np.lexsort((base,np.where(eligible,-rr,0.),~eligible))
                put(tag+"-rrf-"+label,ix,np.argsort(order)+1)
    return out


def short(out):
    records,man=read_manifest(ROOT/"local_data/m1-development-v1")
    for p in PAIRS:
        source=ROOT/"runs/m2-validator-family-graph-v1"/p
        meta=json.loads((source/"freeze.json").read_text())
        if meta["manifest_sha256"]!=man or sha256(source/"scores.npz")!=meta["score_sha256"]:
            raise ValueError("Input rankings changed")
        with np.load(source/"scores.npz") as inp:
            scores={k:inp[k] for k in ("context","temporal","tgn","context_temporal")}
        rows=read_export(ROOT/"local_data/m1-development-v1",records[p]["validation"]["observations"],
                         usecols=["relation","id","timestamp"],dtype={"id":str})
        begin=perf_counter()
        vals=review(scores,rows.timestamp.to_numpy(),(rows.relation+":"+rows.id).to_numpy())
        freeze(out,p,{"validation_rows":len(rows),"manifest_sha256":man,"sha256":meta["score_sha256"]},
               vals,{"all_reviews":perf_counter()-begin})
    evaluate(out)


def long(out):
    cache=ROOT/"runs/m2-validator-long-cache-v1"
    src=ROOT/"runs/m2-validator-long-family-graph-v1"
    record=json.loads((src/"freeze.json").read_text())
    spec=json.loads((cache/"cache.json").read_text())
    if record["cache_sha256"]!=sha256(cache/"cache.json") or sha256(cache/"stream.npz")!=spec["stream_sha256"]:
        raise ValueError("Source population changed")
    scores={}
    for k in ("context","temporal","tgn","context_temporal"):
        path=src/f"{k}.npy"
        if sha256(path)!=record["scores"][k]:
            raise ValueError("Frozen family scores changed")
        scores[k]=np.load(path)
    start=record["start"]
    with np.load(cache/"stream.npz") as d:
        tie=np.char.add(np.char.add(d["relations"][d["relation"][start:]],":"),d["tie"][start:])
        times=d["time"][start:]
    begin=perf_counter()
    vals=review(scores,times,tie)
    hashes={}
    for k,v in vals.items():
        path=out/f"{k}.npy"
        np.save(path,v)
        hashes[k]=sha256(path)
    dump(out/"freeze.json",{"scores":hashes,"cache_sha256":record["cache_sha256"],"start":start,
         "seconds":perf_counter()-begin,"upstream_sha256":sha256(src/"freeze.json")})
    evaluate_long(cache,out)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset",choices=["short","long"])
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    require_run_path(args.output)
    args.output.mkdir(parents=True,exist_ok=False)
    dump(args.output/"contract.json",{"deadline":"source-day close","shortlist":200,"reserved_per_lane":10,
         "daily_budget":50,"reciprocal_rank_constant":50,"code_sha256":sha256(Path(__file__))})
    (short if args.dataset=="short" else long)(args.output)

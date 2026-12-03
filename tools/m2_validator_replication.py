"""Lock finalists and test 21 earlier complete dates inside each original CERT training partition."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from evaluate_three_relation import metric_slice,read_labels
from file_context import DATE_FORMAT,DAY,sha256
from file_context_baselines import dump, selected_queue
from m2_tgn_forest_head import TGNForestCandidate
from m2_validator_finalists import score as score_finalists
from m2_validator_graph_review import review
from m2_validator_review import calibrated
from m2_validator_study import load_cache
from m2_validator_transitions import study as score_graph
from prepare_m1_splits import PAIRS,timestamp
from run_m1_baselines import load_fold,midas,read_export
from run_m2_preprocessing import ROOT,read_manifest,require_run_path
import three_relation_study as upstream

SEEDS=(42,43,44)
DATA=ROOT/"local_data/m1-development-v1"


def boundaries(record):
    end=timestamp(record["validation"]["start_inclusive"])//DAY*DAY
    return end-28*DAY,end-21*DAY,end


def fit_upstream(obs,t,first,fit_stop,stage):
    result={}
    for enabled in (True,False):
        recipe=TGNForestCandidate(r_on=enabled)
        name=recipe.tgn_method
        folder=stage/name
        folder.mkdir()
        begin=perf_counter()
        prepared=recipe.prepare(obs,t,first,fit_stop)
        values,details=upstream.fit_tgn(name,folder,prepared.work)
        order=prepared.export_rows[fit_stop:]-fit_stop
        np.testing.assert_array_equal(np.sort(order),np.arange(len(t)-fit_stop))
        output=np.empty_like(values)
        output[order]=values
        np.save(folder/"reference-and-review.npy",output)
        dump(folder/"fit.json",{**details,"fit_rows":int(fit_stop-first),"review_and_reference_rows":len(output),
             "fit_and_replay_seconds":perf_counter()-begin,"checkpoint_sha256":sha256(folder/"checkpoint.pt"),
             "score_sha256":sha256(folder/"reference-and-review.npy")})
        result[name]=output
        del prepared
    return result


def freeze_fold(pair,record,digest,stage):
    obs,t,first,val=load_fold(DATA,record)
    start,review_start,end=boundaries(record)
    fit_stop,review_row,stop=np.searchsorted(t,(start,review_start,end))
    if not first<fit_stop<review_row<stop<=val:
        raise ValueError("Requested replication must fit entirely inside earlier development training")
    obs=obs.iloc[:stop]
    t=t[:stop]
    logits=fit_upstream(obs,t,first,int(fit_stop),stage)
    count,details=midas(obs,t,fit_stop)
    ck,meta=load_cache(ROOT/"runs/m2-validator-history-v1",pair)
    if meta["manifest_sha256"]!=digest:
        raise ValueError("Preprocessing belongs to a different fold")
    begin,finish=np.searchsorted(ck["time"],(start,end))
    q=slice(begin,finish)
    times=t[fit_stop:]
    np.testing.assert_array_equal(ck["time"][q],times)
    r=ck["relation"][q]
    np.testing.assert_array_equal(ck["relations"][r],obs.relation.iloc[fit_stop:].to_numpy())
    data={k:ck[k][q] for k in ("X","source","target")}
    keys=(obs.relation+":"+obs.id).iloc[fit_stop:].to_numpy(dtype=str)
    all_scores={}
    costs={}
    def collect(key,values):
        all_scores.setdefault(key,[]).append(values)
    for w in range(3):
        day=review_start+w*7*DAY
        lo,cut,s,hi=np.searchsorted(times,(day-7*DAY,day-3*DAY,day,day+7*DAY))
        section=slice(lo,hi)
        block={**{k:v[section] for k,v in data.items()},"names":ck["names"],"relations":ck["relations"],
               "tgn":logits["r_tgn"][section],"relation":r[section],"time":times[section],
               "cut":int(cut-lo),"split":int(s-lo),"tie":keys[s:hi]}
        base,cost=score_finalists(block)
        for k in ("tgn","relation_tgn","context","temporal","context_temporal","neighbor","mark-maximum"):
            collect(k,base[k])
        collect("midas",count[s:hi])
        off=logits["plain_tgn"]
        collect("r_off",off[s:hi])
        collect("relation_r_off",calibrated(off[cut:s],off[s:hi],r[cut:s],r[s:hi]))
        for seed in SEEDS:
            begin_graph=perf_counter()
            graph,_=score_graph(block,8,seed)
            np.testing.assert_array_equal(base["neighbor"],graph["neighbor"])
            # Use one locked quota across every date and initialization.
            lanes={"both":(graph["source"]+graph["target"])/2,"frequency":graph["profile_frequency"]}
            rank,_=review(base["neighbor"],lanes,times[s:hi],keys[s:hi])
            for k in ("both-10","frequency-10"):
                collect(f"{k}-{seed}",rank[k])
            cost[f"graph_and_review_{seed}"]=perf_counter()-begin_graph
        costs[str(w)]=cost
    path=stage/"scores.npz"
    arrays={k:np.concatenate(v) for k,v in all_scores.items()}
    if any(len(v)!=stop-review_row or not np.isfinite(v).all() for v in arrays.values()):
        raise ValueError("Incomplete earlier-date rankings")
    np.savez_compressed(path,**arrays)
    dump(stage/"freeze.json",{"pair":pair,"time_range":[int(review_start),int(end)],"scores_sha256":sha256(path),
         "reference_start":int(start),"rows":int(stop-review_row),"reference_rows":int(review_row-fit_stop),
         "upstream_fit_rows":int(fit_stop-first),"evidence_sha256":meta["sha256"],"manifest_sha256":digest,
         "week_seconds":costs,"midas":details})


def prepare(out):
    records,digest=read_manifest(DATA)
    contract=out/"contract.json"
    sources={f:sha256(Path(__file__).with_name(f)) for f in (Path(__file__).name,"m2_validator_finalists.py",
            "m2_validator_transitions.py","m2_validator_graph_review.py","matched_r_training.py","three_relation_study.py")}
    lock={"m1_manifest_sha256":digest,"source_sha256":sources,"seeds":SEEDS,"review_quota":10,"profiles":8,
          "selection_rule":"Last 21 complete source dates strictly before each original validation start date",
          "periods":{p:boundaries(records[p]) for p in PAIRS},"annotation_use":"evaluation after all nine weekly arrays freeze"}
    if contract.exists():
        if json.loads(contract.read_text())!=json.loads(json.dumps(lock)):
            raise ValueError("Replication contract changed since the first fit")
    else:
        dump(contract,lock)
    for pair in PAIRS:
        folder=out/pair
        if folder.exists():
            record=json.loads((folder/"freeze.json").read_text())
            if sha256(folder/"scores.npz")!=record["scores_sha256"]:
                raise ValueError("Previously frozen fold changed")
            continue
        with TemporaryDirectory(dir=out) as temp:
            stage=Path(temp)/pair
            stage.mkdir()
            freeze_fold(pair,records[pair],digest,stage)
            stage.rename(folder)
            print(pair,"all three weeks frozen",flush=True)
    dump(out/"freeze.json",{"contract_sha256":sha256(contract),"folds":{p:sha256(out/p/"freeze.json") for p in PAIRS}})


def evaluate(out):
    records,digest=read_manifest(DATA)
    top=json.loads((out/"freeze.json").read_text())
    if sha256(out/"contract.json")!=top["contract_sha256"]:
        raise ValueError("Replication contract changed")
    predictions={}
    for pair in PAIRS:
        folder=out/pair
        freeze=json.loads((folder/"freeze.json").read_text())
        path=folder/"scores.npz"
        if (sha256(folder/"freeze.json")!=top["folds"][pair] or sha256(path)!=freeze["scores_sha256"]
                or freeze["manifest_sha256"]!=digest):
            raise ValueError("Replication input changed after scoring")
        with np.load(path) as vv:
            predictions[pair]={k:vv[k] for k in vv.files}
    details={}
    for pair,arms in predictions.items():
        spec=records[pair]["train"]
        obs=read_export(DATA,spec["observations"],usecols=["timestamp","relation","id","user","pc"],dtype={"id":str})
        _,a,b=boundaries(records[pair])
        obs=obs[(obs.timestamp>=a)&(obs.timestamp<b)].reset_index(drop=True)
        # The published training export deliberately omits labels. Match the source answer archive
        # with the established event identity and timestamp/endpoint checks, after the global freeze.
        raw=defaultdict(dict)
        stamp=pd.to_datetime(obs.timestamp,unit="s").dt.strftime(DATE_FORMAT)
        for pos,(r,i,when,user,pc) in enumerate(zip(obs.relation,obs.id,stamp,obs.user,obs.pc,strict=True)):
            raw[r][i]=(pos,when,user,pc)
        y,memberships,_=read_labels(ROOT/"Data/CERT/answers",raw,a,b,len(obs))
        days=obs.timestamp.to_numpy()//DAY
        rel=obs.relation.to_numpy()
        keys=(obs.relation+":"+obs.id).to_numpy()
        if len(np.unique(days))!=21:
            raise ValueError("Every declared date must have observed events")
        for name,score in arms.items():
            if len(score)!=len(y):
                raise ValueError("Scoring rows differ from evaluation")
            selected=selected_queue(score,days,keys,50)
            assert len(selected)==21*50
            def measure(mask):
                return metric_slice(mask,score,y,memberships,selected)
            details.setdefault(name,{})[pair]={"overall":measure(np.ones(len(y),bool)),
                "relations":{r:measure(rel==r) for r in np.unique(rel)},
                "weeks":[measure((days-days[0])//7==w) for w in range(3)]}
    dump(out/"results.json",details)
    for k,r in details.items():
        print(k,[d["overall"]["case_hits"] for d in r.values()],sum(d["overall"]["event_hits"] for d in r.values()),flush=True)


def compare_frozen_periods(out,callback):
    """Run a subsequent ablation on the exact nine locked weekly blocks and checkpoint scores."""
    source=ROOT/"runs/m2-validator-replication-v1"
    records,digest=read_manifest(DATA)
    top=json.loads((source/"freeze.json").read_text())
    for pair in PAIRS:
        specs=json.loads((source/pair/"freeze.json").read_text())
        if sha256(source/pair/"freeze.json")!=top["folds"][pair] or specs["manifest_sha256"]!=digest:
            raise ValueError("Replication population changed")
        info=records[pair]["train"]
        raw=read_export(DATA,info["observations"],usecols=["timestamp","relation","id"],dtype={"id":str})
        first,start,end=boundaries(records[pair])
        obs=raw[(raw.timestamp>=first)&(raw.timestamp<end)]
        cache,metadata=load_cache(ROOT/"runs/m2-validator-history-v1",pair)
        lo,hi=np.searchsorted(cache["time"],(first,end))
        t=cache["time"][lo:hi]
        np.testing.assert_array_equal(t,obs.timestamp.to_numpy())
        keys=(obs.relation+":"+obs.id).to_numpy(dtype=str)
        fit=source/pair/"r_tgn"
        file=fit/"reference-and-review.npy"
        if sha256(file)!=json.loads((fit/"fit.json").read_text())["score_sha256"] or metadata["sha256"]!=specs["evidence_sha256"]:
            raise ValueError("Replication backbone or evidence changed")
        tgn=np.load(file)
        collected={}
        costs=[]
        for w in range(3):
            day=start+w*7*DAY
            begin,cut,s,stop=np.searchsorted(t,(day-7*DAY,day-3*DAY,day,day+7*DAY))
            section=slice(begin+lo,stop+lo)
            block={k:cache[k][section] for k in ("X","relation","time","source","target")}
            block.update({"tgn":tgn[begin:stop],"names":cache["names"],"relations":cache["relations"],
                          "cut":int(cut-begin),"split":int(s-begin),"tie":keys[s:stop]})
            tick=perf_counter()
            scores,detail=callback(block)
            costs.append({"seconds":perf_counter()-tick,**detail})
            for k,v in scores.items():
                if len(v)!=stop-s or not np.isfinite(v).all():
                    raise ValueError("A weekly ablation omitted scoring rows")
                collected.setdefault(k,[]).append(v)
        folder=out/pair
        folder.mkdir()
        np.savez_compressed(folder/"scores.npz",**{k:np.concatenate(v) for k,v in collected.items()})
        dump(folder/"freeze.json",{"pair":pair,"scores_sha256":sha256(folder/"scores.npz"),"manifest_sha256":digest,
             "parent_sha256":top["folds"][pair],"week_cost":costs})
        print(pair,"additional scores frozen",flush=True)
    dump(out/"freeze.json",{"contract_sha256":sha256(out/"contract.json"),"folds":{p:sha256(out/p/"freeze.json") for p in PAIRS}})
    evaluate(out)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=["freeze","evaluate"])
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    require_run_path(args.output)
    if args.action=="freeze":
        args.output.mkdir(parents=True,exist_ok=True)
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        with threadpool_limits(1):
            prepare(args.output)
    else:
        evaluate(args.output)

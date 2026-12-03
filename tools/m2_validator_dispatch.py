"""Compare irrevocable intraday alerts and day-close completion at the same final workload."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from file_context import DAY,HOUR,sha256
from file_context_baselines import dump
from evaluate_three_relation import read_labels,read_validation
from m2_validator_graph_review import load_long,load_short
from m2_validator_longitudinal import DATA,STUDY,evaluate_long
from m2_validator_periods import fixed_periods
from m2_validator_queue import daily_rank
from m2_validator_study import evaluate,freeze
from prepare_m1_splits import PAIRS
from run_m1_baselines import read_export
from run_m2_preprocessing import ROOT,read_manifest,require_run_path


def dispatch(time,keys,base,second):
    """Both input priorities are already usable at arrival. Each dispatched alert stays in the queue."""
    results={}
    summary=[]
    schedules={}
    for day in np.unique(time//DAY):
        rows=np.flatnonzero(time//DAY==day)
        t,ids,original,graph=time[rows],keys[rows],base[rows],second[rows]
        rank=daily_rank(original,ids)
        graph_rank=daily_rank(graph,ids)
        day_close=(day+1)*DAY
        for mode in ("close","hour","arrival"):
            for lane in ("density","graph"):
                key=f"{mode}-{lane}"
                delivered=np.zeros(len(rows),bool)
                when=np.full(len(rows),day_close,dtype=np.int64)
                priority=original if lane=="density" else graph
                order=np.lexsort((ids,-priority))
                if mode=="close" and lane=="graph":
                    delivered[order[:10]]=True
                elif mode=="hour":
                    # At most one irrevocable alert per completed hour, up to ten during the date.
                    hour=t//HOUR
                    for h in np.unique(hour):
                        if delivered.sum()>=10 or (h+1)*HOUR>=day_close:
                            break
                        candidates=order[hour[order]==h]
                        j=candidates[0]
                        delivered[j]=True
                        when[j]=(h+1)*HOUR
                elif mode=="arrival":
                    # Cutoff is fixed before scoring, on the relation-calibrated negative log tail scale.
                    eligible=np.flatnonzero(priority>=-np.log(.001))
                    early=eligible[np.lexsort((ids[eligible],-priority[eligible],t[eligible]))[:10]]
                    delivered[early]=True
                    when[early]=t[early]
                early=(when<day_close)&delivered
                remaining=max(0,min(50,len(rows))-int(delivered.sum()))
                rest=np.flatnonzero(~delivered)
                delivered[rest[np.argsort(rank[rest])[:remaining]]]=True
                assert delivered.sum()==min(len(rows),50)
                # The queue is the claim; ordering within the remainder only makes the shared evaluator callable.
                final_order=np.lexsort((rank,~delivered))
                scores=results.setdefault(key,np.empty(len(time),dtype=np.int32))
                scores[rows[final_order]]=-np.arange(1,len(rows)+1)
                part=schedules.setdefault(key,[])
                part.append(np.column_stack((rows[delivered],when[delivered])))
                waits=when[delivered]-t[delivered]
                summary.append({"day":int(day),"policy":key,"early":int(early.sum()),"selected":int(delivered.sum()),
                               "mean_event_to_dispatch_hours":float(np.mean(waits)/3600),
                               "early_hours_gained":float(np.sum(day_close-when[early])/3600)})
    return results,{k:np.vstack(v) for k,v in schedules.items()},summary


def record_schedule(folder,parts,info):
    path=folder/"dispatch.npz"
    np.savez_compressed(path,**parts)
    dump(folder/"dispatch.json",{"sha256":sha256(path),"daily":info})


def evaluate_delays(folder,time,member):
    """Evaluate identical selections under their actual issue time and an end-of-day hold."""
    record=json.loads((folder/"dispatch.json").read_text())
    path=folder/"dispatch.npz"
    if sha256(path)!=record["sha256"]:
        raise ValueError("Dispatch schedule changed")
    output={}
    with np.load(path) as scheduled:
        for policy in scheduled.files:
            rows,issue=scheduled[policy].T
            by_row={int(i):int(h) for i,h in zip(rows,issue,strict=True)}
            close=(time[rows]//DAY+1)*DAY
            if np.any((issue<time[rows])|(issue>close)) or len(by_row)!=len(rows):
                raise ValueError("Invalid dispatch timestamp or duplicate alert")
            waits=[]
            held=[]
            for positions in member.values():
                start=min(time[i] for i in positions)
                accepted=[i for i in positions if i in by_row]
                if accepted:
                    waits.append((min(by_row[i] for i in accepted)-start)/HOUR)
                    held.append((min((time[i]//DAY+1)*DAY for i in accepted)-start)/HOUR)
            waits,held=np.asarray(waits),np.asarray(held)
            output[policy]={"cases":len(member),"case_hits":len(waits),"early_alerts":int((issue<close).sum()),
                            "positive_early_alerts":int(sum(i in by_row and by_row[i]<(time[i]//DAY+1)*DAY
                                 for i in set().union(*member.values()))),
                            "detected_earlier_than_hold":int((waits<held).sum()),
                            "hours_gained_across_reached_cases":float((held-waits).sum()),
                            "cases_by_elapsed_hours":{str(h):int((waits<=h).sum()) for h in (0,1,6,12,24,72)},
                            "same_selections_held_until_day_close":{str(h):int((held<=h).sum()) for h in (0,1,6,12,24,72)}}
    return output


def timings(dataset,out):
    results={}
    if dataset=="archive":
        info=json.loads((STUDY/"manifest.json").read_text())
        with np.load(STUDY/"validation-targets.npz") as f:
            keys,_,_=read_validation(DATA,f,info)
            t=f["time"]
        _,members,_=read_labels(DATA/"answers",keys,*info["cutoffs"][1:],len(t))
        cases=defaultdict(set)
        for i,ids in members.items():
            for k in ids:
                cases[k].add(i)
        results["archive"]=evaluate_delays(out,t,cases)
    else:
        root=ROOT/"local_data/m1-development-v1"
        records,_=read_manifest(root)
        for pair in PAIRS:
            rec=records[pair]["validation"]
            obs=read_export(root,rec["observations"],usecols=["timestamp","relation","id"],dtype={"id":str})
            ans=read_export(root,rec["labels"],usecols=["case_id","relation","id"],dtype=str)
            positions={(r,k):i for i,(r,k) in enumerate(zip(obs.relation,obs.id))}
            cases=defaultdict(set)
            for case,r,k in ans[["case_id","relation","id"]].itertuples(index=False,name=None):
                cases[case].add(positions[r,k])
            results[pair]=evaluate_delays(out/pair,obs.timestamp.to_numpy(),cases)
    dump(out/"timing.json",results)


def study(dataset,out):
    graph=ROOT/f"runs/m2-validator-transitions-{dataset}-v1"
    if dataset=="short":
        for pair,block,meta in fixed_periods():
            began=perf_counter()
            scores=load_short(graph,pair,meta["sha256"],("neighbor","source","target"))
            s=int(block["split"])
            values,schedule,info=dispatch(block["time"][s:],block["tie"],scores["neighbor"],
                                          (scores["source"]+scores["target"])/2)
            freeze(out,pair,meta,values,{"all_policies":perf_counter()-began})
            record_schedule(out/pair,schedule,info)
        evaluate(out)
    else:
        cache=ROOT/"runs/m2-validator-archive-cache-v1"
        spec=json.loads((cache/"cache.json").read_text())
        if sha256(cache/"stream.npz")!=spec["stream_sha256"]:
            raise ValueError("Archived population changed")
        with np.load(cache/"stream.npz") as d:
            s=spec["validation_offset"]
            t=d["time"][s:]
            tie=np.char.add(np.char.add(d["relations"][d["relation"][s:]],":"),d["tie"][s:])
        scores=load_long(graph,cache,("neighbor","source","target"))
        began=perf_counter()
        values,schedule,info=dispatch(t,tie,scores["neighbor"],(scores["source"]+scores["target"])/2)
        hashes={}
        for k,v in values.items():
            path=out/f"{k}.npy"
            np.save(path,v)
            hashes[k]=sha256(path)
        record_schedule(out,schedule,info)
        dump(out/"freeze.json",{"start":0,"cache_sha256":sha256(cache/"cache.json"),"scores":hashes,
                                "seconds":perf_counter()-began,"graph_sha256":sha256(graph/"freeze.json")})
        evaluate_long(cache,out)


def locked_dispatch(out, evaluate_only):
    from m2_validator_graph_audit import locked_periods
    from prepare_m1_splits import read_answers, read_observations

    methods = ("close-neighbor","close-graph","early-neighbor","early-graph")
    periods = locked_periods()
    if not evaluate_only:
        evidence = {}
        for start,end,folder,parent in periods:
            obs = read_observations(DATA/"r5.2",start,end)
            t = obs.timestamp.to_numpy()
            days = t//DAY
            keys = (obs.relation+":"+obs.id).to_numpy()
            with np.load(folder/"scores.npz") as source:
                neighbor = source["neighbor"]
                graph = source["both-10-42" if "both-10-42" in source else "neighbor_graph"]
            schedules = defaultdict(list)
            for day in np.unique(days):
                rows = np.flatnonzero(days==day)
                close = (day+1)*DAY
                qualified = rows[neighbor[rows]>=-np.log(.001)]
                early = qualified[np.lexsort((keys[qualified],-neighbor[qualified],t[qualified]))[:10]]
                for label,priority in (("neighbor",neighbor),("graph",graph)):
                    order = rows[np.lexsort((keys[rows],-priority[rows]))]
                    original = order[:50]
                    rest = order[~np.isin(order,early)][:50-len(early)]
                    new = np.r_[early,rest]
                    if len(np.unique(new))!=50:
                        raise ValueError("Dispatch changed the daily budget")
                    schedules["close-"+label].append(np.column_stack((original,np.full(50,close))))
                    schedules["early-"+label].append(np.column_stack((new,np.r_[t[early],np.full(len(rest),close)])))
            path = out/f"dispatch-{start}.npz"
            np.savez_compressed(path, **{k:np.concatenate(v) for k,v in schedules.items()})
            evidence[str(start)] = {"parent":parent["scores_sha256"],"schedule_sha256":sha256(path),"rows":len(t)}
        dump(out/"freeze.json", {"periods":evidence,"code_sha256":sha256(Path(__file__))})
    frozen = json.loads((out/"freeze.json").read_text())["periods"]
    actual = {m:{} for m in methods}
    held = {m:{} for m in methods}
    counts = {m:defaultdict(int) for m in methods}
    cases = set()
    for start,end,folder,parent in periods:
        spec = frozen[str(start)]
        path = out/f"dispatch-{start}.npz"
        if sha256(path)!=spec["schedule_sha256"] or parent["scores_sha256"]!=spec["parent"]:
            raise ValueError("Frozen delivery schedule changed")
        obs = read_observations(DATA/"r5.2",start,end)
        t = obs.timestamp.to_numpy()
        if len(t)!=spec["rows"]:
            raise ValueError("Dispatch observation rows changed")
        ans = read_answers(DATA/"answers",start,end,obs)
        lookup = obs.reset_index(names="row").set_index(["relation","id"])
        joined = ans.join(lookup[["row"]],on=["relation","id"],validate="many_to_one")
        membership = {c:v.to_numpy() for c,v in joined.groupby("case_id").row}
        cases.update(membership)
        with np.load(path) as schedules:
            for m in methods:
                rows,when = schedules[m].T
                local_close = (t[rows]//DAY+1)*DAY
                if np.any(when<t[rows]) or np.any(when>local_close):
                    raise ValueError("Invalid irrevocable delivery time")
                selected = np.zeros(len(t),bool)
                selected[rows] = True
                issued = np.zeros(len(t),np.int64)
                issued[rows] = when
                counts[m]["early_alerts"] += int((when<local_close).sum())
                counts[m]["hits"] += int(selected[np.unique(joined.row)].sum())
                counts[m]["slots"] += len(rows)
                counts[m]["turnover_from_corresponding_close"] += len(np.setdiff1d(rows,schedules["close-"+m.split("-")[1]][:,0]))
                for case,positions in membership.items():
                    matched = positions[selected[positions]]
                    if len(matched):
                        first = int(issued[matched].min())
                        close = int((t[matched].min()//DAY+1)*DAY)
                        actual[m][case] = min(actual[m].get(case,first),first)
                        held[m][case] = min(held[m].get(case,close),close)
    for m in methods:
        delta = [held[m][case]-when for case,when in actual[m].items()]
        counts[m].update(cases=len(delta), cases_earlier_on_same_selection=sum(q>0 for q in delta),
                         same_selection_hours_saved=sum(delta)/3600)
    dump(out/"timing.json", {"eligible_cases":len(cases),"methods":counts, "distinct_source_dates":counts["close-neighbor"]["slots"]//50})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset",choices=["short","archive","locked"])
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--timing-only",action="store_true")
    args=cli.parse_args()
    require_run_path(args.output)
    if not args.timing_only:
        args.output.mkdir(parents=True,exist_ok=False)
        dump(args.output/"contract.json",{"source_day_budget":50,"early_budget":10,"tail_cutoff":.001,
             "hourly_maximum":1,"code_sha256":sha256(Path(__file__))})
        if args.dataset != "locked":
            study(args.dataset,args.output)
    if args.dataset == "locked":
        locked_dispatch(args.output,args.timing_only)
    else:
        timings(args.dataset,args.output)

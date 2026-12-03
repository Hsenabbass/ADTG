"""Freeze bounded review policies on existing M2 ranks before evaluating their added coverage."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from file_context import DAY, sha256
from file_context_baselines import dump
from m2_validator_audit import ranks_by_day
from m2_validator_graph_audit import CERT, locked_periods, open_fold
from m2_validator_replicates import load_upstream
from m2_validator_review import calibrated
from m2_validator_review_ties import observe
from prepare_m1_splits import PAIRS, read_answers, read_observations
from run_m2_preprocessing import ROOT, require_run_path

RUNS = ROOT/"runs"
TAIL = np.log(100)


def votes(nominations, base, groups, quorum):
    # An initialization has one vote per group even if many of its events were nominated.
    counts = Counter()
    for slate in nominations:
        counts.update(set(groups[slate]))
    nominees = np.unique(np.concatenate(nominations))
    ranked = sorted(nominees, key=lambda i: (-counts[groups[i]],base[i]))
    selected = {}
    for row in ranked:
        group = groups[row]
        if counts[group] >= quorum:
            selected.setdefault(group,row)
    return np.array(list(selected.values())[:10],dtype=int)


def insert(order, picks, position):
    others = order[~np.isin(order,picks)]
    ordered = np.r_[others[:position],picks,others[position:]]
    ranks = np.empty(len(order),np.int32)
    ranks[ordered] = -np.arange(1,len(order)+1)
    return ranks


def policies(neighbor, graphs, marginals, groups, relation, heads):
    order = np.argsort(neighbor)
    ids = np.arange(len(order))
    nominations = [np.flatnonzero(x<=10) for x in graphs]
    marg = [np.flatnonzero(x<=10) for x in marginals]
    endpoints = votes(nominations,neighbor,groups,2)
    def slate(items):
        return insert(order,items[np.argsort(neighbor[items])],0)
    results = {"neighbor":-neighbor,"centroid42":-graphs[0],"endpoint_vote":slate(endpoints),
               "row_vote":slate(votes(nominations,neighbor,ids,2)),
               "marginal_vote":slate(votes(marg,neighbor,groups,2)),
               "single_endpoint":slate(votes(nominations[:1],neighbor,groups,1)),
               "single_matched_count":slate(nominations[0][np.argsort(neighbor[nominations[0]])[:len(endpoints)]])}
    for base in ("neighbor","endpoint_vote"):
        current = results[base]
        near = (neighbor>50)&(neighbor<=100)&(current < -50)
        for name, head in heads.items():
            candidates = np.flatnonzero(near & np.isfinite(head) & (head>=TAIL))
            picks = candidates[np.lexsort((neighbor[candidates],-head[candidates]))[:5]]
            current_order = np.argsort(-current)
            def place(items):
                return insert(current_order,items,min(50,len(order))-len(items))
            results[f"{base}/{name}"] = place(picks)
            matched = []
            for g,n in Counter(relation[picks]).items():
                pool = np.flatnonzero(near & (relation==g))
                matched.extend(pool[np.argsort(neighbor[pool])[:n]])
            results[f"{base}/{name}/quota"] = place(np.asarray(matched,dtype=int))
    return results


def profiles(population,label):
    fields = ("original","centroid-10","centroid-marginal-10")
    parents = [RUNS/f"m2-validator-profile-controls-{population}-v1"]
    parents.extend(RUNS/f"m2-validator-centroid-{population}-{seed}-v1" for seed in (43,44))
    data = [open_fold(p,label,fields) for p in parents]
    for rep in data[1:]:
        np.testing.assert_array_equal(rep["original"],data[0]["original"])
    return [-d["centroid-10"].astype(np.int32) for d in data], [-d["centroid-marginal-10"].astype(np.int32) for d in data], -data[0]["original"].astype(np.int32)


def short_heads(label):
    folder = RUNS/"m2-validator-evidence-v1"/label
    meta = json.loads((folder/"metadata.json").read_text())
    assert sha256(folder/"evidence.npz") == meta["sha256"]
    with np.load(folder/"evidence.npz") as data:
        t,r,names,rel,x = (data[k] for k in ("time","relation","names","relations","X"))
        s = int(data["split"])
    cut = t.searchsorted(t[s]-3*DAY)
    heads = {}
    for seed in (42,43,44):
        for held in ((False,True) if seed==42 else (False,)):
            suite = "held" if held else "reference"
            arms = ("standard-r","r-rank","anchored-r-interaction") if held else ("ordinary","standard-r","r-rank","anchored-r-interaction")
            for arm in arms:
                z,info = load_upstream(RUNS/f"m2-training-validator-{suite}-v1"/f"seed{seed}"/arm,label,meta,s)
                assert info["reference_used_for_backbone_fit"] == (not held) and info["initialization_seed"] == seed
                heads[f"{suite}-{seed}-{arm}"] = calibrated(z[cut:s],z[s:],r[cut:s],r[s:])
    shares = np.full(len(t),np.nan)
    for i,g in enumerate(rel):
        use = r==i
        shares[use] = -x[use,np.flatnonzero(names==f"structural:{g}/pair/cumulative_share_of_source")[0]]
    clues = {"pair_share":shares,"affinity":-x[:,np.flatnonzero(names=="graph:pair_log_affinity")[0]]}
    for name,raw in clues.items():
        tail = np.full(len(t)-s,np.nan)
        for g in np.unique(r[s:]):
            ref = raw[cut:s][(r[cut:s]==g)&np.isfinite(raw[cut:s])]
            ok = (r[s:]==g)&np.isfinite(raw[s:])
            if len(ref)>=100 and ok.any():
                tail[ok] = np.log1p(len(ref))-np.log1p(len(ref)-np.searchsorted(np.sort(ref),raw[s:][ok]))
        heads[name]=tail
    heads["pair_and_affinity"] = np.minimum(heads["pair_share"],heads["affinity"])
    forest = open_fold(RUNS/"m2-validator-finalists-short-v1",label,("context_temporal",))["context_temporal"]
    heads["temporal_context_forests"] = forest
    for arm in ("standard-r","r-rank","anchored-r-interaction"):
        heads["forest_and_"+arm] = np.minimum(forest,heads["held-42-"+arm])
    return heads


def populations(dataset):
    if dataset=="short":
        for fold in PAIRS:
            obs,bounds=observe("short",fold)
            yield fold,bounds,obs,*profiles("short",fold),short_heads(fold)
    else:
        for start,end,folder,meta in locked_periods():
            if "time_range" in meta:
                pop,label="replication",folder.name
            elif folder.name=="m2-validator-earlier-period-v1":
                pop,label="early56","early56"
            else:
                pop,label="confirmation",folder.parent.name.split("-")[2]+"-"+folder.name
            obs=read_observations(CERT/"r5.2",start,end)
            with np.load(folder/"scores.npz") as s:
                heads = {"binary_r":s["relation_tgn"],"temporal_context_forests":s["context_temporal"]}
                base = ranks_by_day(s["neighbor"],obs.timestamp.to_numpy()//DAY,(obs.relation+":"+obs.id).to_numpy())
            graph,marg,neighbor=profiles(pop,label)
            np.testing.assert_array_equal(neighbor,base)
            yield label,(start,end),obs,graph,marg,neighbor,heads


def recovery_scores(mode):
    parent = RUNS/"m2-validator-observer-recovery-v1"
    freeze = json.loads((parent/"freeze.json").read_text())
    for pair in PAIRS:
        folder = parent/pair
        cfg = json.loads((folder/"contract.json").read_text())
        meta = json.loads((folder/"freeze.json").read_text())
        if (sha256(folder/"freeze.json") != freeze["folds"][pair] or
                sha256(folder/"scores.npz") != meta["scores_sha256"] or
                sha256(folder/"contract.json") != meta["contract_sha256"]):
            raise ValueError("Restart trajectory changed")
        origin, _, _, start, end = cfg["bounds"]
        capture = start-7*DAY if mode=="cold" else origin
        obs = read_observations(CERT/"r5.2",capture,end)
        obs["day"] = obs.timestamp//DAY
        # Distinct active dates strictly before the focal date. Timestamp siblings cannot add support.
        def earlier_dates(columns):
            keys = columns+["day"]
            unique = obs[keys].drop_duplicates()
            unique["support"] = unique.groupby(columns,sort=False).cumcount()
            return obs[keys].merge(unique,on=keys,how="left",sort=False,validate="many_to_one").support.to_numpy()
        begin = obs.timestamp.searchsorted(start)
        pair_days = earlier_dates(["relation","user","pc"])[begin:]
        endpoint_days = np.minimum(earlier_dates(["relation","user"])[begin:],earlier_dates(["relation","pc"])[begin:])
        weight = .5*np.minimum(1,endpoint_days/7)*7/(7+pair_days)
        obs = obs.iloc[begin:]
        days=obs.day.to_numpy()
        tie=(obs.relation+":"+obs.id).to_numpy()
        with np.load(folder/"scores.npz") as z:
            base=z[mode+"-neighbor"]
            tgn=z[mode+"-r_tgn-calibrated"]
            ordinary=z[mode+"-plain_tgn-calibrated"]
        shift=tgn-base
        recent=(days-capture//DAY<14)
        values={"neighbor":base,"calibrated_tgn":tgn,"always_blend":base+.5*shift,
                "restart_week_blend":base+.5*recent*shift,"support_blend":base+weight*shift,
                "support_bonus":base+weight*np.maximum(shift,0),
                "constant_bonus":base+.5*np.maximum(shift,0),
                "exposure_decay":base+.5*np.clip((21-(days-capture//DAY))/14,0,1)*shift}
        values["support_bonus_r_off"]=base+weight*np.maximum(ordinary-base,0)
        yield pair,(start,end),obs,{k:-ranks_by_day(v,days,tie) for k,v in values.items()}


def forward_scores(dataset, out):
    from m2_preprocessing import Settings, TypedPreprocessing
    from m2_validator_earlier_period import temporal_context
    from m2_validator_finalists import score as finalist_scores
    from m2_validator_graph_ablation import profile_controls
    from m2_validator_replication import fit_upstream
    from prepare_m1_splits import timestamp
    from run_m1_tgn import prepare_adtg_observations
    from run_m2_preprocessing import cert_marks
    import torch

    torch.set_num_threads(1)
    if dataset=="march":
        from run_m2_training_objectives import observations, population
        contract, digest = population("march")
        obs,t,_,ref,origin = observations("march",contract)
        start = (int(t[ref])//DAY+7)*DAY
        end = int(t[-1])+1
        logits = {}
        for arm in ("ordinary","standard-r","r-rank","anchored-r-interaction"):
            parent = "m2-training-march-anchor-v1" if arm=="anchored-r-interaction" else "m2-training-march-v1"
            folder = RUNS/parent/"seed42/march"
            cfg=json.loads((folder/"contract.json").read_text())
            freeze=json.loads((folder/"freeze.json").read_text())
            assert cfg["manifest_sha256"]==digest and sha256(folder/"contract.json")==freeze["contract_sha256"]
            artifact=freeze["arms"][arm]
            assert sha256(folder/arm/"scores.npy")==artifact["score_sha256"] and sha256(folder/arm/"checkpoint.pt")==artifact["checkpoint_sha256"]
            logits[arm]=np.load(folder/arm/"scores.npy")
            assert len(logits[arm])==len(t)-ref
    else:
        start=timestamp("2011-04-05")
        end=start+21*DAY
        origin=start-35*DAY
        obs=read_observations(CERT/"r5.2",origin,end)
        t=obs.timestamp.to_numpy()
        first,ref=t.searchsorted([origin+7*DAY,start-7*DAY])
        original=fit_upstream(obs,t,first,ref,out)
        logits={"standard-r":original["r_tgn"],"ordinary":original["plain_tgn"]}
    index,events,query,fields,order=prepare_adtg_observations(obs,t)
    prep=TypedPreprocessing(index,events,Settings(origin),cert_marks(index,events,fields))
    collected=defaultdict(list)
    window=[]
    tie=(obs.relation+":"+obs.id).to_numpy()
    for today in range(start,end,7*DAY):
        lo,cut,split,stop=np.searchsorted(t,[today-7*DAY,today-3*DAY,today,min(end,today+7*DAY)])
        if split==stop:
            continue
        assert cut>=ref and lo<cut<split
        x,names=temporal_context(prep,events,query,fields,order,lo,stop)
        ix=np.argsort(order[lo:stop])+lo
        r=events[1][ix]
        np.testing.assert_array_equal(np.asarray(index.names)[r],obs.relation.iloc[lo:stop].to_numpy())
        block=dict(X=x,names=names,time=t[lo:stop],relation=r,relations=index.names,source=query.user[ix],
                   target=query.computer[ix],cut=cut-lo,split=split-lo,tie=tie[split:stop],
                   tgn=np.r_[np.zeros(cut-lo),logits["standard-r"][cut-ref:stop-ref]])
        base,_=finalist_scores(block)
        heads={"temporal_context_forests":base["context_temporal"]}
        for arm,z in logits.items():
            heads[arm]=calibrated(z[cut-ref:split-ref],z[split-ref:stop-ref],r[cut-lo:split-lo],r[split-lo:])
            heads["forest_and_"+arm]=np.minimum(heads[arm],heads["temporal_context_forests"])
        gs,ms=[],[]
        for seed in (42,43,44):
            ranks,_=profile_controls(block,seed,centroid_only=True,frozen_base=base["neighbor"])
            gs.append(-ranks["centroid-10"])
            ms.append(-ranks["centroid-marginal-10"])
        base_rank=-ranks["original"]
        sub=obs.iloc[split:stop]
        days=sub.timestamp.to_numpy()//DAY
        groups=(sub.user+":"+sub.relation).to_numpy()
        for day in np.unique(days):
            rows=np.flatnonzero(days==day)
            vals=policies(base_rank[rows],[g[rows] for g in gs],[m[rows] for m in ms],groups[rows],
                          r[split-lo:][rows],{k:z[rows] for k,z in heads.items()})
            for k,v in vals.items():
                collected[k].append(v)
        window.append(sub)
    import pandas as pd
    yield dataset,(start,end),pd.concat(window),{k:np.concatenate(v) for k,v in collected.items()}


def combined_scores(dataset):
    for key,bounds,obs,graphs,marginals,neighbor,heads in populations(dataset):
        days=obs.timestamp.to_numpy()//DAY
        groups=(obs.user+":"+obs.relation).to_numpy()
        rel=obs.relation.to_numpy()
        scores={}
        for day in np.unique(days):
            ix=np.flatnonzero(days==day)
            vals=policies(neighbor[ix],[g[ix] for g in graphs],[m[ix] for m in marginals],
                          groups[ix],rel[ix],{name:z[ix] for name,z in heads.items()})
            for name,v in vals.items():
                scores.setdefault(name,np.empty(len(days),np.int32))[ix]=v
        yield key,bounds,obs,scores


def run(dataset,out):
    manifests={}
    start_time=perf_counter()
    blocks = recovery_scores(dataset) if dataset in ("warm","cold") else combined_scores(dataset)
    if dataset in ("march","april"):
        blocks=forward_scores(dataset,out)
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        freeze_blocks(blocks,out,manifests)
    dump(out/"freeze.json",{"dataset":dataset,"periods":manifests,"code_sha256":sha256(Path(__file__)),
                            "scoring_seconds":perf_counter()-start_time,"reserve":10,"near_miss_cap":5,"tail":0.01})
    evaluate(dataset,out,manifests)


def freeze_blocks(blocks,out,manifests):
    for key,bounds,obs,scores in blocks:
        days=obs.timestamp.to_numpy()//DAY
        path=out/f"{key}.npz"
        np.savez_compressed(path,**scores)
        manifests[key]={"bounds":list(map(int,bounds)),"sha256":sha256(path),"dates":len(np.unique(days))}


def evaluate(dataset,out,manifests):
    totals=defaultdict(lambda:{"reached":set(),"event_hits":0,"memberships":[],"slots":0,"by_relation":Counter(),
                               "promotions":0,"hist":[]})
    positive_count=rows=0
    hist=[]
    all_cases=set()
    for key,meta in manifests.items():
        a,b=meta["bounds"]
        obs=observe("short",key)[0] if dataset=="short" else read_observations(CERT/"r5.2",a,b)
        answers=read_answers(CERT/"answers",a,b,obs)
        frame=obs.reset_index(names="row").set_index(["relation","id"])
        joined=answers.join(frame[["row"]],on=["relation","id"],validate="many_to_one")
        loc=joined.row.to_numpy(dtype=int)
        cases=joined.case_id.to_numpy()
        all_cases.update(cases)
        labeled=np.unique(loc)
        rows+=len(obs)
        positive_count+=len(labeled)
        path=out/f"{key}.npz"
        assert sha256(path)==meta["sha256"]
        with np.load(path) as scores:
            base=scores["neighbor"]>=-50
            hist.append(np.bincount(-scores["neighbor"]))
            for name in scores.files:
                ranks=-scores[name]
                mask=ranks<=50
                assert mask.sum()==meta["dates"]*50
                hit=set(cases[mask[loc]])
                rec=totals[name]
                rec["reached"].update(hit)
                rec["memberships"].append(len(hit))
                rec["event_hits"]+=int(mask[labeled].sum())
                rec["slots"]+=int(mask.sum())
                rec["by_relation"].update(obs.relation.to_numpy()[mask])
                rec["promotions"]+=int((mask&~base).sum())
                rec["hist"].append(np.bincount(ranks[labeled]))
    depth=max(map(len,hist))
    def combine(items):
        return sum(np.pad(v,(0,depth-len(v))) for v in items)[1:]
    den=np.cumsum(combine(hist))
    base_cases=totals["neighbor"]["reached"].copy()
    for rec in totals.values():
        found=rec.pop("reached")
        pos=combine(rec.pop("hist"))
        rec.update(cases=len(found),gained=len(found-base_cases),lost=len(base_cases-found),
                   daily_rank_ap=float((np.cumsum(pos)/den)@pos/positive_count))
    dump(out/"results.json",{"rows":rows,"positives":positive_count,"cases":len(all_cases),"methods":totals})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset",choices=("locked","short","warm","cold","march","april"))
    cli.add_argument("--output",type=Path,required=True)
    opt=cli.parse_args()
    require_run_path(opt.output)
    opt.output.mkdir(parents=True,exist_ok=False)
    run(opt.dataset,opt.output)

"""Separate operation allocation from within-operation evidence on the native provenance queues."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from sklearn.metrics import average_precision_score

from file_context import sha256
from file_context_baselines import dump
from m2_validator_native_audit import DAY_MS, measure, population
from run_m1_theia import TEST
from run_m2_preprocessing import ROOT, require_run_path

METHODS=("baseline","tgn","temporal","context","neighbor","emission")
POLICIES=("global","one_each","equal","sqrt")


def clocks(dataset):
    if dataset=="theia":
        f=ROOT/"Data/THEIA/E3/darpa_theia_0to24/edges.csv"
        rows=pd.read_csv(f,usecols=["syscall","time"]).iloc[TEST:]
        return rows.time.to_numpy(), rows.syscall.to_numpy()
    import duckdb
    root=ROOT/"Data/ATLASv2/EDR/event_table"
    contract=json.loads((ROOT/"runs/m1-atlas-v1/contract.json").read_text())
    with duckdb.connect(config={"threads":1}) as db:
        db.read_parquet([str(p) for p in sorted(root.glob("*.parquet"))]).create_view("observations")
        rows=db.execute("SELECT timestamp_rec // 1000000 AS t, operation AS r FROM observations "
                        "ORDER BY timestamp_rec, lower(event_uuid), event_uuid").fetchdf()
    s=contract["split"]["boundaries"][2]
    return rows.t.to_numpy()[s:],rows.r.to_numpy()[s:]


def rankings(score,relation,days,ties=None):
    result={k:np.empty(len(score),np.int32) for k in POLICIES}
    for day in np.unique(days):
        rows=np.flatnonzero(days==day)
        order=(np.argsort(-score[rows],kind="stable") if ties is None else np.lexsort((ties[rows],-score[rows])))
        local=np.empty(len(rows),int)
        count=np.empty(len(rows),int)
        groups=relation[rows][order]
        for r in np.unique(groups):
            use=np.flatnonzero(groups==r)
            local[use]=np.arange(1,len(use)+1)
            count[use]=len(use)
        original=np.arange(len(rows))
        for policy,priority in (("global",original),("one_each",local>1),
                                ("equal",local),("sqrt",(local-.5)/np.sqrt(count))):
            ranked=order[np.argsort(priority,kind="stable")]
            result[policy][rows[ranked]]=-np.arange(1,len(ranked)+1)
    return result


def freeze(run,out):
    p=run/"scores.npz"
    spec=json.loads((run/"freeze.json").read_text())
    if sha256(p)!=spec["scores_sha256"]:
        raise ValueError("Frozen native scores changed")
    time,relation=clocks(spec["dataset"])
    days=time//DAY_MS
    checks={}
    chosen={}
    with np.load(p) as inputs:
        for method in METHODS:
            for policy,rank in rankings(inputs[method],relation,days).items():
                key=method+"-"+policy
                checks[key]=hashlib.sha256(rank.tobytes()).hexdigest()
                chosen[key]=np.flatnonzero(rank>=-50)
    path=out/"queues.npz"
    np.savez_compressed(path,**chosen)
    dump(out/"freeze.json",{"dataset":spec["dataset"],"parent":str(run),"source_sha256":spec["data_sha256"],
         "parent_sha256":sha256(run/"freeze.json"),"queues_sha256":sha256(path),"ranks_sha256":checks,
         "code_sha256":sha256(Path(__file__))})


def random_expectation(days,relation,hits,nodes,chosen):
    if nodes is not None:
        src,dst,labels=nodes
        targets={k:np.isin(src,list(v))|np.isin(dst,list(v)) for k,v in labels.items()}
        missed={k:1. for k in targets}
    expected=0.
    for day in np.unique(days):
        within=days==day
        for r in np.unique(relation[within]):
            rows=np.flatnonzero(within&(relation==r))
            n=len(rows)
            q=int(((days[chosen]==day)&(relation[chosen]==r)).sum())
            if q:
                expected+=q*hits[rows].mean()
                if nodes is not None:
                    for case,positive in targets.items():
                        m=int(positive[rows].sum())
                        if m:
                            missed[case]*=float(hypergeom.pmf(0,n,m,q))
    return {"expected_positive_incident_events":expected,"expected_cases":sum(1-v for v in missed.values()) if nodes is not None else None}


def evaluate(run,out):
    spec=json.loads((out/"freeze.json").read_text())
    if sha256(out/"queues.npz")!=spec["queues_sha256"] or sha256(run/"freeze.json")!=spec["parent_sha256"]:
        raise ValueError("Queue registration changed")
    t,r,hits,nodes=population(spec["dataset"],spec["source_sha256"])
    days=t//DAY_MS
    results={}
    with np.load(out/"queues.npz") as queues:
        for key in queues.files:
            chosen=queues[key]
            v=measure(chosen,r,hits,nodes)
            v.update(random_expectation(days,r,hits,nodes,chosen))
            results[key]=v
    with np.load(run/"scores.npz") as inputs:
        for method in METHODS:
            for policy, rank in rankings(inputs[method],r,days).items():
                key = method+"-"+policy
                if hashlib.sha256(rank.tobytes()).hexdigest()!=spec["ranks_sha256"][key]:
                    raise ValueError("Frozen full ranking changed")
                if nodes is None:
                    ap=average_precision_score(hits,rank)
                else:
                    src,dst,labels=nodes
                    score=np.full(1+max(int(src.max()),int(dst.max())),-np.inf)
                    np.maximum.at(score,src,rank)
                    np.maximum.at(score,dst,rank)
                    seen=np.flatnonzero(np.isfinite(score))
                    ap=average_precision_score(np.isin(seen,list(set.union(*map(set,labels.values())))),score[seen])
                results[key]["daily_rank_native_average_precision"]=float(ap)
    dump(out/"results.json",results)


def cert(dataset,out):
    from m2_validator_graph_audit import open_archive,open_fold
    from m2_validator_longitudinal import evaluate_long
    from m2_validator_replication import DATA,boundaries,evaluate as evaluate_replication
    from m2_validator_study import evaluate as evaluate_standard,freeze as freeze_fold
    from prepare_m1_splits import PAIRS
    from run_m1_baselines import read_export
    from run_m2_preprocessing import read_manifest
    parent=ROOT/"runs"/("m2-validator-replication-v1" if dataset=="replication" else f"m2-validator-finalists-{dataset}-v1")
    fields=("tgn","relation_tgn","temporal","neighbor")
    cache=ROOT/"runs/m2-validator-archive-cache-v1"
    manifest,digest=read_manifest(DATA)
    dump(out/"contract.json",{"dataset":dataset,"policies":list(POLICIES),"budget":50,
                              "code_sha256":sha256(Path(__file__))})
    for fold in (("archive",) if dataset=="archive" else PAIRS):
        if dataset=="archive":
            inputs=open_archive(parent,fields)
            info=json.loads((cache/"cache.json").read_text())
            if sha256(cache/"stream.npz")!=info["stream_sha256"]:
                raise ValueError("Archive scoring rows changed")
            with np.load(cache/"stream.npz") as obs:
                s=info["validation_offset"]
                rel=obs["relation"][s:]
                t=obs["time"][s:]
                ties=np.char.add(np.char.add(obs["relations"][rel],":"),obs["tie"][s:])
        else:
            inputs=open_fold(parent,fold,fields)
            period="validation" if dataset=="short" else "train"
            obs=read_export(DATA,manifest[fold][period]["observations"],usecols=["timestamp","relation","id"],dtype={"id":str})
            if dataset=="replication":
                _,a,b=boundaries(manifest[fold])
                obs=obs[(obs.timestamp>=a)&(obs.timestamp<b)]
            rel,t,ties=obs.relation.to_numpy(),obs.timestamp.to_numpy(),(obs.relation+":"+obs.id).to_numpy()
        all_scores={}
        for name,v in inputs.items():
            all_scores.update({name+"-"+k:rank for k,rank in rankings(v,rel,t//86400,ties).items()})
        if dataset=="archive":
            hashes={}
            for k,v in all_scores.items():
                path=out/f"{k}.npy"
                np.save(path,v)
                hashes[k]=sha256(path)
            dump(out/"freeze.json",{"scores":hashes,"start":0,"cache_sha256":sha256(cache/"cache.json")})
        elif dataset=="short":
            meta=json.loads((ROOT/f"runs/m2-validator-evidence-v1/{fold}/metadata.json").read_text())
            freeze_fold(out,fold,meta,all_scores,{})
        else:
            dest=out/fold
            dest.mkdir()
            np.savez_compressed(dest/"scores.npz",**all_scores)
            dump(dest/"freeze.json",{"scores_sha256":sha256(dest/"scores.npz"),"manifest_sha256":digest})
    if dataset=="short":
        evaluate_standard(out)
    elif dataset=="archive":
        evaluate_long(cache,out)
    else:
        dump(out/"freeze.json",{"contract_sha256":sha256(out/"contract.json"),"folds":{k:sha256(out/k/"freeze.json") for k in PAIRS}})
        evaluate_replication(out)


def crossed_ranks(base, graph, relation, days, tie, budget=50):
    from m2_validator_queue import daily_rank

    output = {}
    for day in np.unique(days):
        rows = np.flatnonzero(days == day)
        ranks = {k:daily_rank(v[rows], tie[rows]) for k,v in (("neighbor",base),("graph",graph))}
        for allocation, allocated_order in ranks.items():
            for head, order in ranks.items():
                selected = np.zeros(len(rows), bool)
                cells = relation[rows]
                labels, quotas = np.unique(cells[allocated_order<=budget], return_counts=True)
                for label, quota in zip(labels, quotas, strict=True):
                    local = np.flatnonzero(cells==label)
                    selected[local[np.argsort(order[local])[:quota]]] = True
                combined = -(np.argsort(np.lexsort((order, ~selected))) + 1)
                if selected.sum()!=min(len(rows),budget) or (head==allocation and not np.array_equal(combined,-order)):
                    raise ValueError("Crossed allocation changed a parent queue or the daily capacity")
                output.setdefault(f"{allocation}-allocation-{head}-order", np.empty(len(days),np.int32))[rows] = combined
    return output


def native_profile_quotas(run, out):
    """Hold the reviewer's observed operation counts fixed, then restore the arrival head's ordering."""
    spec = json.loads((run/"freeze.json").read_text())
    parent = Path(spec["parent"])
    if sha256(parent/"freeze.json")!=spec["parent_freeze_sha256"]:
        raise ValueError("Native parent changed")
    original = json.loads((parent/"freeze.json").read_text())
    if sha256(parent/"scores.npz")!=original["scores_sha256"]:
        raise ValueError("Native arrival scores changed")
    compact = "queues_sha256" in spec
    file = run/("queues.npz" if compact else "scores.npz")
    if sha256(file)!=spec["queues_sha256" if compact else "scores_sha256"]:
        raise ValueError("Frozen native reviewer changed")
    time, relation = clocks(spec["dataset"])
    days = time//DAY_MS
    group = pd.factorize(relation)[0]
    schedules = {}
    with np.load(parent/"scores.npz") as f, np.load(file) as source:
        anchors = {k:f[k] for k in ("neighbor","temporal")}
        for name in source.files:
            rows = source[name] if compact else np.flatnonzero(source[name]>=-50)
            if len(rows)!=50*len(np.unique(days)) or len(np.unique(rows))!=len(rows):
                raise ValueError("Incomplete native fixed-budget comparison")
            scores = anchors[name.split("-")[0]]
            retained = []
            for day in np.unique(days):
                today = rows[days[rows]==day]
                if len(today)!=50:
                    raise ValueError("Source date did not receive its full budget")
                categories, quotas = np.unique(group[today],return_counts=True)
                for category, quota in zip(categories,quotas,strict=True):
                    eligible = np.flatnonzero((days==day)&(group==category))
                    order = np.argsort(-scores[eligible],kind="stable")
                    retained.append(eligible[order[:quota]])
            schedules[name] = np.asarray(rows)
            schedules[name+"-quota-only"] = np.sort(np.concatenate(retained))
            if name.endswith("original"):
                np.testing.assert_array_equal(np.sort(rows),schedules[name+"-quota-only"])
    path = out/"queues.npz"
    np.savez_compressed(path,**schedules)
    dump(out/"freeze.json",{"parent_freeze_sha256":sha256(run/"freeze.json"),"queues_sha256":sha256(path),
                            "code_sha256":sha256(Path(__file__))})
    t,r,hit,nodes = population(spec["dataset"],spec["data_sha256"])
    np.testing.assert_array_equal(t,time)
    np.testing.assert_array_equal(r,relation)
    expected = json.loads((run/"results.json").read_text())
    report = {}
    with np.load(path) as saved:
        for name,rows in saved.items():
            result = measure(rows,r,hit,nodes)
            if name in expected:
                if nodes is None:
                    assert result["events_with_positive_target"] == expected[name]["hits_at_50_per_day"]
                else:
                    assert (result["cases"],result["positive_nodes"]) == (len(expected[name]["cases_hit"]),expected[name]["labeled_nodes_hit"])
            report[name] = result
    dump(out/"results.json",report)


def group_nominations(base, graph, marginal, src, rel, days, tie):
    """Represent each group in a reviewer's ten existing nominations once, then fill from the arrival ranking."""
    from m2_validator_queue import daily_rank

    result = {}
    for day in np.unique(days):
        rows = np.flatnonzero(days==day)
        original = daily_rank(base[rows],tie[rows])
        def save(name, rank):
            result.setdefault(name,np.empty(len(days), np.int32))[rows] = -rank
        save("neighbor",original)
        for name,priority in (("graph",graph),("marginal",marginal)):
            revised = daily_rank(priority[rows],tie[rows])
            save(name,revised)
            nominated = np.flatnonzero(revised<=10)
            for scope, groups in (("source",src[rows]),("source-relation",src[rows]*(rel.max()+1)+rel[rows])):
                witness, representative = [], []
                for g in np.unique(groups[nominated]):
                    candidates = nominated[groups[nominated]==g]
                    witness.append(candidates[np.argmin(original[candidates])])
                    available = np.flatnonzero(groups==g)
                    representative.append(available[np.argmin(original[available])])
                for label, selected in (("nominated",witness),("neighbor",representative)):
                    reserve = np.zeros(len(rows),bool)
                    reserve[selected] = True
                    save(f"{name}-{scope}-{label}",np.argsort(np.lexsort((original,~reserve)))+1)
    return result


def crossed_cert(out, stratum="relation", source_review=False):
    from collections import defaultdict
    from file_context import DAY
    from m2_validator_graph_audit import locked_periods, open_archive, open_fold
    from m2_validator_longitudinal import DATA as CERT
    from m2_validator_review_ties import observe
    from prepare_m1_splits import PAIRS, read_answers, read_observations

    def windows():
        for start,end,folder,spec in locked_periods():
            obs = read_observations(CERT/"r5.2", start, end)
            with np.load(folder/"scores.npz") as saved:
                key = "both-10-42" if "both-10-42" in saved else "neighbor_graph"
                marginal = "frequency-10-42" if "frequency-10-42" in saved else "neighbor_marginal"
                yield "locked", start, end, obs, saved["neighbor"], saved[key], saved[marginal] if source_review else None
        for ds in ("short","archive"):
            parent = ROOT/f"runs/m2-validator-graph-absolute-{ds}-v1"
            for p in (PAIRS if ds=="short" else ["archive"]):
                obs,(start,end) = observe(ds,p)
                fields = ("original","both-10","frequency-10") if source_review else ("original","both-10")
                score = open_fold(parent,p,fields) if ds=="short" else open_archive(parent,fields)
                yield ds,start,end,obs,score["original"],score["both-10"],score.get("frequency-10")

    def score(obs, base, graph, marginal):
        if len(base)!=len(obs) or len(graph)!=len(obs):
            raise ValueError("Graph and neighbor must cover the same population")
        relation = pd.factorize(obs.relation)[0]
        time = obs.timestamp.to_numpy()
        tie = (obs.relation+":"+obs.id).to_numpy()
        if source_review:
            return group_nominations(base,graph,marginal,pd.factorize(obs.user)[0],relation,time//DAY,tie)
        if stratum != "relation":
            other = time%DAY//3600 if stratum=="hour" else pd.factorize(obs["user" if stratum=="source" else "pc"])[0]
            if np.any(other < 0):
                raise ValueError("A conditioning cell is missing an endpoint")
            relation = other*(relation.max()+1)+relation
        return crossed_ranks(base,graph,relation,time//DAY,tie)

    digests = {}
    for ds,start,end,obs,base,graph,marginal in windows():
        ranks = score(obs,base,graph,marginal)
        digests[f"{ds}-{start}"] = {name:hashlib.sha256(v.tobytes()).hexdigest() for name,v in ranks.items()}
    dump(out/"freeze.json", {"full_rank_sha256":digests, "code_sha256":sha256(Path(__file__)), "budget":50,
                             "matched_cells":stratum,"source_review":source_review})
    scopes = defaultdict(lambda:defaultdict(lambda: {"cases":set(), "event_hits":0,"slots":0, "alerts_by_relation":defaultdict(int),
                                                      "hits_by_relation":defaultdict(int), "shared_alerts_with_graph":0,"shared_hits_with_graph":0}))
    periods = {}
    graph_key = "graph" if source_review else "graph-allocation-graph-order"
    base_key = "neighbor" if source_review else "neighbor-allocation-neighbor-order"
    for ds,start,end,obs,base,graph,marginal in windows():
        ranks = score(obs,base,graph,marginal)
        key = f"{ds}-{start}"
        if digests[key]!={name:hashlib.sha256(v.tobytes()).hexdigest() for name,v in ranks.items()}:
            raise ValueError("Regenerated ranking changed after freezing")
        answers = read_answers(CERT/"answers",start,end,obs)
        lookup = obs.reset_index(names="row").set_index(["relation","id"])
        memberships = answers.join(lookup[["row"]],on=["relation","id"],validate="many_to_one")
        positive = np.zeros(len(obs),bool)
        positive[np.unique(memberships.row)] = True
        relation = obs.relation.to_numpy()
        periods[key] = {}
        for name,v in ranks.items():
            selected = v>=-50
            reached = set(memberships.case_id[selected[memberships.row]])
            entry = scopes[ds][name]
            entry["cases"].update(reached)
            entry["event_hits"] += int((selected & positive).sum())
            entry["slots"] += int(selected.sum())
            shared = selected & (ranks[graph_key]>=-50)
            entry["shared_alerts_with_graph"] += int(shared.sum())
            entry["shared_hits_with_graph"] += int((shared & positive).sum())
            for r in np.unique(relation):
                entry["alerts_by_relation"][r] += int((selected & (relation==r)).sum())
                entry["hits_by_relation"][r] += int((selected & positive & (relation==r)).sum())
            periods[key][name] = {"cases":len(reached), "event_hits":int((selected & positive).sum()),
                                  "daily_rank_ap":float(average_precision_score(positive,v))}
    for scope in scopes.values():
        original = scope[base_key]["cases"]
        for entry in scope.values():
            detected = entry.pop("cases")
            entry.update(cases=len(detected),added_cases=len(detected-original),lost_cases=len(original-detected))
    dump(out/"results.json", {"scopes":scopes, "periods":periods})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    source=cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--run",type=Path)
    source.add_argument("--cert",choices=("short","archive","replication"))
    source.add_argument("--crossed-cert",action="store_true",help="Swap the graph and neighbor relation quotas and internal rankings")
    source.add_argument("--source-review",action="store_true",help="Choose one event for each source or source-relation group in the original ten graph nominations")
    source.add_argument("--profile-quotas",type=Path,help="Match a frozen native reviewer's operation counts with the original arrival head")
    cli.add_argument("--matched-cells",choices=("relation","hour","source","target"),default="relation",
                     help="In a crossed CERT control, preserve each method's relation quotas jointly with this field")
    cli.add_argument("--reevaluate",action="store_true",help="Recover native AP from previously frozen full-rank digests")
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    require_run_path(args.output)
    if args.reevaluate:
        if args.run is None:
            cli.error("Re-evaluation needs a frozen native run")
        evaluate(args.run,args.output)
    else:
        args.output.mkdir(parents=True,exist_ok=False)
        if args.profile_quotas:
            native_profile_quotas(args.profile_quotas,args.output)
        elif args.crossed_cert or args.source_review:
            crossed_cert(args.output,args.matched_cells,args.source_review)
        elif args.cert:
            cert(args.cert,args.output)
        else:
            freeze(args.run,args.output)
            evaluate(args.run,args.output)

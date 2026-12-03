"""Audit single-seed and vote-based endpoint reviews against independently matched CERT cases."""

import argparse
from collections import defaultdict
import hashlib
from pathlib import Path

import numpy as np

from file_context import DAY, sha256
from file_context_baselines import dump
from m2_validator_audit import average_precision
from m2_validator_graph_audit import open_archive, open_fold, read_json
from m2_validator_longitudinal import DATA as CERT
from m2_validator_review_ties import observe
from prepare_m1_splits import PAIRS, read_answers, read_observations
from run_m2_preprocessing import ROOT, require_run_path

RUNS = ROOT / "runs"
SEEDS = (42, 43, 44)
HEADS = ("any", "same", "cross", "future", "marginal")


def load_rankings(dataset, fold):
    if dataset == "confirmation":
        root = RUNS/"m2-validator-endpoint-confirmation-v1"
        top = read_json(root/"freeze.json")
        freeze = read_json(root/fold/"freeze.json")
        path = root/fold/"scores.npz"
        if sha256(root/fold/"freeze.json") != top["folds"][fold] or sha256(path) != freeze["scores_sha256"]:
            raise ValueError("Confirmation population or scores changed")
        spec = read_json(root/fold/"contract.json")
        start, end = spec["bounds"][-2:]
        obs = read_observations(CERT/"r5.2", start, end)
        with np.load(path) as scores:
            base = scores["neighbor"]
            arms = {h:[scores[f"{h}-10-seed{s}"] for s in SEEDS] for h in HEADS}
        return obs, (start,end), base, arms
    obs, dates = observe(dataset,fold)
    def load(stem, names):
        root = RUNS/f"m2-validator-{stem}-v1"
        return open_archive(root,names) if dataset=="archive" else open_fold(root,fold,names)
    primary = load(f"cross-relation-{dataset}", ("original","all_any-10","all_same-10","all_cross-10"))
    reverse = load(f"delayed-graph-{dataset}", ("original","future-10","marginal-10"))
    base = primary["original"]
    np.testing.assert_array_equal(base,reverse["original"])
    arms = {h:[primary[f"all_{h}-10"]] if h in ("any","same","cross") else [reverse[h+"-10"]] for h in HEADS}
    for seed in SEEDS[1:]:
        extra = load(f"endpoint-{dataset}-{seed}", ("original",*(h+"-10" for h in HEADS)))
        np.testing.assert_array_equal(base,extra["original"])
        for h in HEADS:
            arms[h].append(extra[h+"-10"])
    return obs,dates,base,arms


def vote(base, ranks, days, threshold):
    result = np.empty(len(base), np.int32)
    for day in np.unique(days):
        rows = np.flatnonzero(days==day)
        expected = min(10,len(rows))
        if any((r[rows]>=-10).sum()!=expected for r in ranks):
            raise ValueError("Seed-specific reservation has unexpected size")
        count = sum((r[rows]>=-10).astype(int) for r in ranks)
        order = np.lexsort((-base[rows], -count))
        chosen = np.zeros(len(rows),bool)
        chosen[order[:expected]] = count[order[:expected]]>=threshold
        result[rows] = -(np.argsort(np.lexsort((-base[rows], ~chosen)))+1)
    return result


def datasets(suite):
    if suite == "confirmation":
        return [("confirmation",p) for p in PAIRS]
    return [(s,p) for s in ("short","replication") for p in PAIRS]+[("archive","archive")]


def methods(base, arms, days):
    yield "original",base
    for head, individual in arms.items():
        for seed, value in zip(SEEDS,individual,strict=True):
            yield f"{head}-{seed}",value
        yield head+"-vote",vote(base,individual,days,1)
        yield head+"-majority",vote(base,individual,days,2)


def record(suite, output, action):
    spec = {"suite":suite,"seeds":list(SEEDS),"heads":list(HEADS),"budget":50,"reserve":10,
            "vote_tie":"original daily neighbor rank","code_sha256":sha256(Path(__file__))}
    file = output/"contract.json"
    if file.exists() and read_json(file)!=spec:
        raise ValueError("Review vote registration changed")
    if not file.exists():
        dump(file,spec)
    if action=="register":
        return
    if action=="freeze":
        hashes = {}
        for dataset,fold in datasets(suite):
            obs,_,base,arms = load_rankings(dataset,fold)
            days = obs.timestamp.to_numpy()//DAY
            hashes[dataset+"-"+fold] = {k:hashlib.sha256(np.asarray(v,dtype="<i4").tobytes()).hexdigest()
                                         for k,v in methods(base,arms,days)}
        dump(output/"freeze.json",{"methods":hashes,"contract_sha256":sha256(file)})
        return
    frozen = read_json(output/"freeze.json")
    if sha256(file)!=frozen["contract_sha256"]:
        raise ValueError("Vote rule changed after freezing")
    report, cumulative = {}, defaultdict(lambda:defaultdict(set))
    populations = defaultdict(set)
    for dataset,fold in datasets(suite):
        label = dataset+"-"+fold
        obs,(start,end),base,arms = load_rankings(dataset,fold)
        days = obs.timestamp.to_numpy()//DAY
        scores = dict(methods(base,arms,days))
        for k,v in scores.items():
            if hashlib.sha256(np.asarray(v,dtype="<i4").tobytes()).hexdigest()!=frozen["methods"][label][k]:
                raise ValueError("Frozen queue reconstruction differs")
        labels = read_answers(CERT/"answers",start,end,obs)
        lookup=obs.reset_index(names="row").set_index(["relation","id"])
        joined=labels.join(lookup[["row"]],on=["relation","id"],validate="many_to_one")
        positive=np.zeros(len(obs),bool)
        positive[joined.row.to_numpy()]=True
        case_rows={c:rows.to_numpy() for c,rows in joined.groupby("case_id").row}
        populations[dataset].update(case_rows)
        original=base>=-50
        base_day={c:int(days[v[original[v]]].min()) for c,v in case_rows.items() if original[v].any()}
        stats={}
        for k,v in scores.items():
            q=v>=-50
            first={c:int(days[rows[q[rows]]].min()) for c,rows in case_rows.items() if q[rows].any()}
            shared=base_day.keys()&first.keys()
            added=first.keys()-base_day.keys()
            dropped=base_day.keys()-first.keys()
            if q.sum()!=original.sum():
                raise ValueError("Vote changed review capacity")
            cumulative[dataset][k].update(first)
            stats[k]={"cases":len(first),"event_hits":int(positive[q].sum()),"average_precision":average_precision(v,positive),
                      "slots":int(q.sum()),"added_cases":len(added),"lost_cases":len(dropped),
                      "added_alerts":int((q&~original).sum()),"added_hits":int((q&~original&positive).sum()),
                      "removed_hits":int((original&~q&positive).sum()),
                      "shared_cases_earlier_day":sum(first[c]<base_day[c] for c in shared),
                      "shared_cases_later_day":sum(first[c]>base_day[c] for c in shared),
                      "signed_first_day_change":sum(first[c]-base_day[c] for c in shared),
                      "allocations":{str(r):int((q&(obs.relation.to_numpy()==r)).sum()) for r in obs.relation.unique()}}
        report[label]={"rows":len(obs),"dates":len(np.unique(days)),"positives":int(positive.sum()),
                       "cases":len(case_rows),"methods":stats}
    summaries={}
    for dataset in populations:
        baseline=cumulative[dataset]["original"]
        summaries[dataset]={"eligible_cases":len(populations[dataset]),"methods":{k:{"cases":len(v),
               "added":len(v-baseline),"lost":len(baseline-v)} for k,v in cumulative[dataset].items()}}
    dump(output/"verification.json",{"periods":report,"distinct":summaries})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("suite",choices=("previous","confirmation"))
    cli.add_argument("action",choices=("register","freeze","evaluate"))
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    require_run_path(args.output)
    args.output.mkdir(parents=True,exist_ok=True)
    record(args.suite,args.output,args.action)

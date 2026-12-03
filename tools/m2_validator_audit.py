"""Independently reconstruct shortlist queues, tie-aware AP, and cutoff-tie uncertainty."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, hypergeom

from evaluate_three_relation import read_labels, read_validation
from file_context import DAY, sha256
from file_context_baselines import dump
from m2_validator_longitudinal import DATA, STUDY
from prepare_m1_splits import PAIRS
from run_m1_baselines import read_export
from run_m2_preprocessing import ROOT, read_manifest, require_run_path


def average_precision(scores, y):
    order = np.argsort(-scores, kind="stable")
    sorted_scores, sorted_y = scores[order], y[order]
    end = np.r_[np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]), len(y)-1]
    total = sorted_y.cumsum()[end]
    return float(np.dot(np.diff(np.r_[0, total]), total/(end+1))/total[-1])


def ranks_by_day(values, days, ties):
    ranks = np.empty(len(values), dtype=int)
    for day in np.unique(days):
        rows = np.flatnonzero(days == day)
        tied = rows[np.argsort(ties[rows], kind="stable")]
        order = tied[np.argsort(-values[tied], kind="stable")]
        ranks[order] = np.arange(1, len(order)+1)
    return ranks


def summarize(values, times, relations, ties, y, cases, budget):
    days = times // DAY
    rank = ranks_by_day(values,days,ties)
    selected = rank <= budget
    reached = {k for k, rows in cases.items() if selected[rows].any()}
    first_wait = [(times[rows[selected[rows]]].min() - times[rows].min())/3600 for k,rows in cases.items() if k in reached]
    miss_probability = {k: 1. for k in cases}
    exchangeable_rows, expected_hits, ambiguous = 0, 0., 0
    for day in np.unique(days):
        day_rows = np.flatnonzero(days == day)
        slots = min(budget, len(day_rows))
        threshold = values[day_rows[rank[day_rows] == slots][0]]
        fixed = day_rows[values[day_rows] > threshold]
        tied = day_rows[values[day_rows] == threshold]
        n = slots - len(fixed)
        assert 0 < n <= len(tied)
        expected_hits += y[fixed].sum() + n * y[tied].mean()
        if n < len(tied):
            exchangeable_rows += len(tied)
            ambiguous += 1
        for k, rows in cases.items():
            relevant = rows[days[rows] == day]
            if np.any(values[relevant] > threshold):
                miss_probability[k] = 0.
            elif miss_probability[k]:
                count = int((values[relevant] == threshold).sum())
                if count:
                    miss_probability[k] *= hypergeom.pmf(0, len(tied), count, n)
    report = {"slots":int(selected.sum()), "hits":int(y[selected].sum()), "cases":len(reached),
              "eligible_cases":len(cases), "expected_hits_uniform_ties":float(expected_hits),
              "expected_cases_uniform_ties":float(sum(1-v for v in miss_probability.values())),
              "ambiguous_dates":ambiguous, "exchangeable_rows":exchangeable_rows,
              "median_hours_to_first_selected_event_among_reached":float(np.median(first_wait)) if first_wait else None,
              "allocation":{str(r):int((selected & (relations==r)).sum()) for r in np.unique(relations)}}
    return report, reached, selected


def compare(population, methods, observations, case_rows, truths):
    times, relations, tie, y = observations
    cases = {k:np.asarray(sorted(rows),dtype=int) for k,rows in case_rows.items()}
    rows = np.arange(len(times))
    methods_report = {}
    for name, (values, expected) in methods.items():
        if len(values) != len(y) or not np.isfinite(values).all():
            raise ValueError("Invalid frozen ranking")
        ap = average_precision(values, y)
        np.testing.assert_allclose(ap, expected["average_precision"], rtol=1e-10, atol=1e-14)
        findings = {}
        for b in (25,50,100):
            report, reached, selected = summarize(values,times,relations,tie,y,cases,b)
            findings[str(b)] = report
            if b == 50:
                assert (report["cases"],report["hits"],report["slots"]) == (
                    expected["case_hits"],expected["event_hits"],expected["queue_rows"])
                truths[name] = (reached,selected)
        # A second deterministic tie order reproduces the historical branch's stream-index rule.
        branch_order = ranks_by_day(values,times//DAY,rows) <= 50
        findings["row_index_ties_at_50"] = {"hits":int(y[branch_order].sum()),
                "cases":sum(bool(branch_order[positions].any()) for positions in cases.values())}
        methods_report[name] = {"average_precision":ap,**findings}
    anchor_cases, anchor_queue = truths["neighbor"]
    anchor_rank=ranks_by_day(methods["neighbor"][0],times//DAY,tie)
    missed=[positions for k,positions in cases.items() if k not in anchor_cases]
    missed_summary={"cases":len(missed),"annotations":sum(len(positions) for positions in missed)}
    if missed:
        best=np.array([anchor_rank[positions].min() for positions in missed])
        missed_summary.update({"best_daily_rank_range":[int(best.min()),int(best.max())],
            "median_best_daily_rank":float(np.median(best)),
            "best_rank_at_most_100":int((best<=100).sum()),
            "relations":{str(r):int(sum((relations[positions]==r).sum() for positions in missed))
                         for r in np.unique(relations)}})
    contrasts = {}
    for key,(reached,chosen) in truths.items():
        a,b = len(anchor_cases-reached),len(reached-anchor_cases)
        contrasts[key] = {"both":len(anchor_cases & reached),"neighbor_only":a,"other_only":b,
                          "shared_alerts":int((chosen & anchor_queue).sum()),
                          "two_sided_exact_p":float(binomtest(a,a+b,.5).pvalue) if a+b else 1.}
    return {"population":population,"rows":len(rows),"positives":int(y.sum()),"source_dates":len(set(times//DAY)),
            "methods":methods_report,"paired_at_50":contrasts,"neighbor_missed_cases":missed_summary}


def archived():
    split=json.loads((STUDY/"manifest.json").read_text())
    if sha256(STUDY/"validation-targets.npz")!=split["validation_targets_sha256"]:
        raise ValueError("Archived population changed")
    methods={}
    for stem,arms in (("finalists-archive",("tgn","relation_tgn","context","temporal","context_temporal","neighbor")),
                      ("branch-controls",("dept_dst_crossing","cauchy_cct","fisher_brown","chow_liu_sym_per_rel"))):
        folder=ROOT/f"runs/m2-validator-{stem}-v1"
        record=json.loads((folder/"freeze.json").read_text())
        results=json.loads((folder/"results.json").read_text())
        for arm in arms:
            path=folder/f"{arm}.npy"
            if record["start"]!=0 or record["scores"][arm]!=sha256(path):
                raise ValueError("Frozen scores changed")
            methods[arm]=(np.load(path),results[arm]["overall"])
    with np.load(STUDY/"validation-targets.npz") as data:
        keys,rel,_=read_validation(DATA,data,split)
        times,raw_id=data["time"],data["raw_id"]
    labels,members,_=read_labels(DATA/"answers",keys,*split["cutoffs"][1:],len(times))
    cases=defaultdict(list)
    for i,groups in members.items():
        for group in groups:
            cases[group].append(i)
    return compare("archive",methods,(times,rel,np.char.add(np.char.add(rel,":"),raw_id),labels),cases,{})


def fixed():
    data=ROOT/"local_data/m1-development-v1"
    manifest,digest=read_manifest(data)
    folder=ROOT/"runs/m2-validator-finalists-short-v1"
    results=json.loads((folder/"results.json").read_text())
    reports={}
    for pair in PAIRS:
        path=folder/pair/"scores.npz"
        frozen=json.loads((folder/pair/"freeze.json").read_text())
        if sha256(path)!=frozen["score_sha256"] or digest!=frozen["manifest_sha256"]:
            raise ValueError("Frozen fold changed")
        with np.load(path) as scores:
            methods={k:(scores[k],results[k][pair]["overall"]) for k in ("tgn","relation_tgn","context","temporal","context_temporal","neighbor")}
        spec=manifest[pair]["validation"]
        obs=read_export(data,spec["observations"],usecols=["timestamp","relation","id"],dtype={"id":str})
        answers=read_export(data,spec["labels"],usecols=["case_id","relation","id"],dtype=str)
        rows={(a,b):i for i,(a,b) in enumerate(zip(obs.relation,obs.id))}
        cases=defaultdict(set)
        y=np.zeros(len(obs),bool)
        for case,rel,ident in answers[["case_id","relation","id"]].itertuples(index=False,name=None):
            i=rows[(rel,ident)]
            y[i]=True
            cases[case].add(i)
        reports[pair]=compare(pair,methods,(obs.timestamp.to_numpy(),obs.relation.to_numpy(),(obs.relation+":"+obs.id).to_numpy(),y),cases,{})
    return reports


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    require_run_path(args.output)
    args.output.mkdir(parents=True,exist_ok=False)
    results=fixed()
    results["archive"]=archived()
    dump(args.output/"verification.json",{"code_sha256":sha256(Path(__file__)),"audited":results})

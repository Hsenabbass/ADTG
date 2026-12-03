"""Verify provenance alert allocations and the effect of observed scoring delays on day-close queues."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from file_context import sha256
from file_context_baselines import dump
from run_m1_theia import TEST
from run_m2_preprocessing import ROOT, require_run_path

DAY_MS = 86_400_000


def population(dataset, digest):
    if dataset == "theia":
        path = ROOT / "Data/THEIA/E3/darpa_theia_0to24/edges.csv"
        if sha256(path) != digest:
            raise ValueError("THEIA population changed")
        rows = pd.read_csv(path, usecols=["time","syscall","malicious"], dtype={"malicious":bool}).iloc[TEST:]
        return rows.time.to_numpy(), rows.syscall.to_numpy(), rows.malicious.to_numpy(), None
    from run_m1_atlas import read_export
    contract = ROOT/"runs/m1-atlas-v1/contract.json"
    data, split, labels, _, hashes = read_export(ROOT/"Data/ATLASv2/EDR")
    if sha256(contract) != digest or hashes != json.loads(contract.read_text())["dataset_sha256"]:
        raise ValueError("ATLAS population changed")
    s = split.boundaries[2]
    src, dst = data.source[s:], data.target[s:]
    positive = np.array(sorted(set.union(*map(set, labels.values()))))
    incident = np.isin(src, positive) | np.isin(dst, positive)
    return data.time[s:], np.asarray(data.relation_names)[data.relation[s:]], incident, (src,dst,labels)


def queue(scores, days, ready):
    selected = []
    for d in np.unique(days):
        rows = np.flatnonzero((days == d) & ready)
        order = np.argsort(-scores[rows], kind="stable")
        selected.append(rows[order[:50]])
    return np.concatenate(selected)


def measure(chosen, relation, hits, nodes):
    record = {"alerts": len(chosen), "events_with_positive_target": int(hits[chosen].sum()),
              "relations": {str(r): {"slots": int((relation[chosen]==r).sum()),
                                     "hits": int(hits[chosen][relation[chosen]==r].sum())} for r in np.unique(relation)}}
    if nodes is not None:
        src, dst, labels = nodes
        selected = set(np.r_[src[chosen], dst[chosen]])
        matched = [selected.intersection(v) for v in labels.values()]
        record.update({"cases": sum(bool(x) for x in matched), "positive_nodes": len(set.union(*matched))})
    return record


def audit(run, output):
    frozen = json.loads((run/"freeze.json").read_text())
    path = run/"scores.npz"
    if sha256(path) != frozen["scores_sha256"]:
        raise ValueError("Frozen score file changed")
    canonical = json.loads((run/"results.json").read_text())
    dataset = frozen["dataset"]
    t, r, positive, nodes = population(dataset, frozen["data_sha256"])
    days = t//DAY_MS
    report, deadline = {}, {}
    service = None
    if (run/"service.json").exists():
        service = json.loads((run/"service.json").read_text())
        if sha256(run/"service-delays.npz") != service["delays_sha256"]:
            raise ValueError("Frozen service delays changed")
    with np.load(path) as arms:
        for key in arms.files:
            scores = arms[key]
            chosen = queue(scores, days, np.ones(len(t), bool))
            v = measure(chosen,r,positive,nodes)
            original = canonical[key]
            if v["alerts"] != original["alerts"]:
                raise ValueError("Daily budget discrepancy")
            if dataset == "atlas":
                assert (v["cases"],v["positive_nodes"],v["events_with_positive_target"]) == (
                    len(original["cases_hit"]),original["labeled_nodes_hit"],original["alert_events_with_labeled_endpoint"])
            else:
                assert v["events_with_positive_target"] == original["hits_at_50_per_day"]
            report[key] = v
            if service and key in service["policies"]:
                with np.load(run/"service-delays.npz") as saved:
                    lag = saved[key]
                ready = lag <= DAY_MS-t%DAY_MS
                eligible = queue(scores,days,ready)
                deadline[key] = {**measure(eligible,r,positive,nodes), "expected_alerts": len(chosen),
                     "all_late_events": int((~ready).sum()), "late_unrestricted_alerts": int((~ready[chosen]).sum()),
                     "queue_turnover": len(set(eligible)-set(chosen)), "service":service["policies"][key]}
    dump(output/f"{run.name}.json", {"dataset":dataset, "source_freeze_sha256":sha256(run/"freeze.json"),
         "source_dates":len(np.unique(days)),"operations":len(np.unique(r)),"source_rows":len(t),
         "allocations":report,"day_close_with_measured_service":deadline})


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs",type=Path,nargs="+",required=True)
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    require_run_path(args.output)
    args.output.mkdir(parents=True,exist_ok=True)
    for run in args.runs:
        audit(run,args.output)

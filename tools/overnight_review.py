"""Verify shared-runner scores, rebuild review queues and compare paired event memberships."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.data.loaders import load_annotations, load_events
from src.data.pipeline import membership_sha256, sha256
from src.models.base import validate_predictions_table
from tools.overnight_study import OUT, RECORD, PREPARED
from tools.preservation_review import metric, ranks


def read(path):
    return json.loads(path.read_text())


def audit(allow_confirmation=False):
    splits = read(RECORD/"split_lock.json")
    ann = load_annotations(PREPARED,"train").set_index("event_idx")[["label","incident_ids"]]
    events = load_events(PREPARED,"train").set_index("event_idx")
    reports, changes, label_ranks = [], [], []
    folders = sorted((OUT/"runs").glob("*/summary.json"))
    configs = {}
    for file in folders:
        summary=read(file)
        if not summary["complete"]:
            continue
        folder=file.parent
        study=read(folder/"study.json")
        assert study["study_id"] == summary["study_id"]
        split=study["plan"]["split"]
        _,origin,size=split.split("_")
        origin,size=int(origin),int(size[:-1])
        if origin==4 and not allow_confirmation:
            continue
        jobs=summary["jobs"].values()
        fit,=[j for j in jobs if j["stage"]=="fit"]
        arm=study["plan"]["candidates"][0]["name"]
        configs[origin,size,fit["seed"],arm]=folder
    for (origin,size,seed,arm),folder in sorted(configs.items()):
        ref=configs.get((origin,size,seed,"base"))
        if ref is None:
            continue
        plan=read(folder/"study.json")
        split=plan["plan"]["split"]
        record=splits[split]
        _,lo,hi=record["offsets"]
        rows=events.iloc[lo:hi][["timestamp","relation_id","action_id"]].copy()
        assert record["val_sha"]==membership_sha256(rows.index)
        assert record["fit_sha"]==plan["execution"]["partitions"]["train"]["membership_sha256"]
        rows["day"]=rows.timestamp.dt.normalize()
        rows=rows.join(ann)
        summary=read(folder/"summary.json")
        fit,=[j for j in summary["jobs"].values() if j["stage"]=="fit"]
        for step in plan["plan"]["candidates"][0]["checkpoints"]:
            def scores(source):
                jobs=read(source/"summary.json")["jobs"].values()
                job,=[j for j in jobs if j["stage"]=="score" and j["step"]==step]
                assert job["evaluator_valid"] and job["membership_sha256"]==record["val_sha"]
                p=source/job["attempt"]/"predictions.parquet"
                assert sha256(p)==job["artifacts"][p.name]
                pred=pd.read_parquet(p)
                validate_predictions_table(pred,expected_event_idx=rows.index)
                return pred.set_index("event_idx").score
            old_score=scores(ref)
            new_score=old_score if folder==ref else scores(folder)
            old,new=ranks(rows,old_score),ranks(rows,new_score)
            ap=float(average_precision_score(rows.label,new_score)) if rows.label.any() else None
            key=dict(origin=origin,size=size,seed=seed,model=arm,step=step)
            positives=rows.label.eq(1)
            for e in rows.index[positives]:
                label_ranks.append(dict(**key,event_idx=e,day=str(rows.day[e].date()),action=int(rows.action_id[e]),
                                        incidents="|".join(rows.incident_ids[e]),base_rank=old[e],rank=new[e]))
            for budget in (50,100):
                m=metric(rows,old,new,budget)
                reports.append(dict(**key,budget=budget,**m,ap=ap,fit_seconds=fit["elapsed_seconds"]))
                changed=positives & old.le(budget).ne(new.le(budget))
                for e in rows.index[changed]:
                    changes.append(dict(**key,budget=budget,event_idx=e,day=str(rows.day[e].date()),
                                        action=int(rows.action_id[e]),incidents="|".join(rows.incident_ids[e]),
                                        base_rank=old[e],rank=new[e],change="gain" if new[e]<=budget else "loss"))
    for name,data in (("metrics",reports),("changes",changes),("labeled_ranks",label_ranks)):
        target=OUT/(name+".csv")
        temp=target.with_suffix(".tmp")
        pd.DataFrame(data).to_csv(temp,index=False)
        temp.replace(target)
    return pd.DataFrame(reports)


def order(report, size=200, seed=42, models=None):
    data=report.loc[(report.origin<=3) & report["size"].eq(size) & report.seed.eq(seed)]
    if models is not None:
        data=data.loc[data.model.isin(models)]
    rows=[]
    for (model,step),cell in data.groupby(["model","step"]):
        if len(cell)!=6 or not cell.recall.notna().any():
            continue
        a,b=cell.loc[cell.budget.eq(50)],cell.loc[cell.budget.eq(100)]
        rows.append(dict(model=model,step=int(step),mean50=float(a.recall.mean()),mean100=float(b.recall.mean()),
                         mean_ap=float(a.ap.mean()),gains50=int(a.gained.sum()),losses50=int(a.lost.sum()),
                         positive_origins=int((a.gained>a.lost).sum())))
    return sorted(rows,key=lambda r:(-r["mean50"],-r["mean100"],-r["mean_ap"],r["step"],r["model"]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--confirmation",action="store_true")
    args=p.parse_args()
    report=audit(args.confirmation)
    print(order(report) if len(report) else "Waiting for complete model pairs")

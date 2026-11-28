"""Lock the last development comparison and test personal activity change on complete weeks."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.data.loaders import load_events
from src.data.pipeline import membership_sha256, sha256
from tools.compare_action_surprise import read
from tools.preservation_confirmation import uncertainty
from tools.preservation_replay import OUT
from tools.preservation_review import BUDGETS, RECORD, candidate_ranks, labeled, metric, ranks
from tools.probe_activity_shift import activity_shift
from tools.probe_brief_visits import FRESH
from tools.probe_routine_alerts import habits_and_parents

LOCK=RECORD/"second_activity_selection.json"
SOURCE=("confirm_activity_review.py","probe_routine_alerts.py","probe_brief_visits.py",
        "probe_activity_shift.py","preservation_review.py","preservation_confirmation.py")


def hashes():
    return {name:sha256(Path("tools")/name) for name in SOURCE}


def lock():
    points=[v for m in ("july","october") for v in read(RECORD/f"{m}_activity_exchange.json")["methods"]["activity_exchange"].values()]
    qualifies=all(v["baseline"][str(k)]["lost"]==v["one_slot"][str(k)]["lost"]==0 for v in points for k in BUDGETS)
    extra=any(v["one_slot"]["50"]["gained"] for v in points)
    modes=["activity_one"]
    if qualifies and extra:
        modes.append("activity_exchange")
    result=dict(methods=modes,windows=FRESH,locked_utc=datetime.now(timezone.utc).isoformat(),sources=hashes(),
                contains_original_and_one_slot=qualifies,extra_at_50=extra)
    with LOCK.open("x") as f:
        f.write(json.dumps(result,indent=2)+"\n")
    print(result,flush=True)


def exchange(old,t,repeated):
    result=old.copy()
    for _day,idx in t.groupby("day").groups.items():
        baseline=old.loc[idx].sort_values()
        top=baseline.iloc[:50].index
        habit=repeated.loc[top]
        remove=habit[habit>0].sort_values(ascending=False,kind="stable").index[:5]
        beyond=t.loc[baseline.iloc[50:].index,["src_id","activity_shift"]]
        strong=beyond[beyond.activity_shift.ge(2*np.log(1000))]
        add=strong.sort_values("activity_shift",ascending=False,kind="stable").drop_duplicates("src_id").index
        for a,b in zip(remove,add):
            result[a],result[b]=old[b],old[a]
    return result


def compute(root,month):
    fresh=month in FRESH
    if fresh:
        held=read(LOCK)
        assert held["sources"]==hashes()
        modes=held["methods"]
    else:
        modes=["activity_one","activity_exchange"]
    bare=pd.read_parquet(OUT/f"{month}_unlabeled_evidence.parquet").set_index("event_idx")
    cols=["event_idx","timestamp","src_id","dst_id","action_id","relation_id"]
    prefix=pd.concat([load_events(root,d)[cols] for d in ("warmup","train")],ignore_index=True).iloc[:int(bare.index[-1])+1]
    signal=activity_shift(prefix,bare)
    if "activity_exchange" in modes:
        if fresh:
            habit=habits_and_parents(prefix,bare)
        else:
            habit=pd.read_csv(OUT/f"{month}_routine_alerts.csv",index_col="event_idx")
        repeated=habit.matched_days.where(habit.matched_days.ge(8)&habit.repeat_fraction.ge(.5),0.)
    t=labeled(root,month)
    t["activity_shift"]=signal.score
    if fresh:
        _,start,end,first,stop=FRESH[month]
        assert t.day.min()==pd.Timestamp(start) and t.day.max()==pd.Timestamp(end)-pd.Timedelta(days=1)
        assert t.day.nunique()==14 and len(t)==stop-first
    report=dict(events=len(t),labels=int(t.label.sum()),membership_sha256=membership_sha256(t.index),
                baseline_ap={},methods={},uncertainty={},weeks={})
    details=t[["raw_id","timestamp","action_id","label","incident_ids","activity_shift"]].copy()
    for step in (5,10):
        old=ranks(t,t[f"score{step}"])
        one,_=candidate_ranks(t,step,"activity","one")
        details[f"baseline_{step}"]=old
        report["baseline_ap"][step]=float(average_precision_score(t.label,t[f"score{step}"])) if t.label.any() else None
        for name in ["baseline",*modes]:
            if name=="baseline":
                order=old
            elif name=="activity_one":
                order=one
            else:
                order=exchange(old,t,repeated)
            details[f"{name}_{step}"]=order
            results={key:{k:metric(t,ref,order,k) for k in BUDGETS} for key,ref in (("baseline",old),("one_slot",one))}
            report["methods"].setdefault(name,{})[step]=results
            if fresh:
                report["uncertainty"].setdefault(name,{})[step]={k:uncertainty(t,old,order,k) for k in BUDGETS}
                weeks=(t.day-t.day.min()).dt.days//7
                report["weeks"].setdefault(name,{})[step]={int(w):{k:metric(rows,old[rows.index],order[rows.index],k) for k in BUDGETS}
                    for w,rows in t.groupby(weeks)}
    details[details.label.eq(1)|details.filter(regex=r"_(5|10)$").le(100).any(axis=1)].to_csv(OUT/f"{month}_activity_exchange_ranks.csv")
    (RECORD/f"{month}_activity_exchange.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(month,{name:{step:(v["baseline"][50]["hits"],v["baseline"][50]["gained"],v["baseline"][50]["lost"])
                      for step,v in data.items()} for name,data in report["methods"].items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("commands",nargs="+",choices=["july","october","lock",*FRESH])
    args=p.parse_args()
    for command in args.commands:
        if command=="lock":
            lock()
        else:
            compute(args.root,command)

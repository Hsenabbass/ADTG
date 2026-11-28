"""Lock development-only choices, then evaluate exactly those policies on later weeks."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from src.data.loaders import load_events
from src.data.pipeline import membership_sha256, sha256
from tools.compare_action_surprise import read
from tools.preservation_review import BUDGETS, OUT, PRIORITIES, RECORD, candidate_ranks, labeled, metric, ranks
from tools.probe_activity_shift import activity_shift
import pandas as pd


def select():
    reports = [read(RECORD / f"{m}_review.json") for m in ("july", "october")]
    eligible = []
    for rule in ("five","one"):
        for index, priority in enumerate(PRIORITIES):
            key = f"{priority}_{rule}"
            points = [r["methods"][key][step] for r in reports for step in ("5","10")]
            gain50 = sum(p["50"]["gained"] for p in points)
            if gain50 and all(p[str(k)]["lost"] == 0 for p in points for k in BUDGETS):
                eligible.append((gain50,sum(p["100"]["gained"] for p in points),-index,priority,rule))
        if eligible:
            break
    if not eligible:
        raise ValueError("No qualifying review policy")
    gain50, gain100, _, priority, rule = max(eligible)
    activity = read(RECORD / "activity_guarded.json")
    cells = [v for m in activity.values() for v in m.values()]
    rate_ok = all(v[str(k)]["lost"]==0 for v in cells for k in BUDGETS) and any(v["50"]["gained"] for v in cells)
    record = dict(priority=priority,rule=rule,development_checkpoint_gains={50:gain50,100:gain100},
                  december_policies=[f"{priority}_{rule}"] + (["activity_one"] if rate_ok else []),
                  november_days=["2010-11-01","2010-11-15"], december_days=["2010-12-06","2010-12-20"],
                  locked_at=datetime.now(timezone.utc).isoformat(),
                  code_hashes={s:sha256(Path("tools")/s) for s in ("preservation_review.py","preservation_replay.py","probe_activity_shift.py","preservation_confirmation.py")})
    path=RECORD/"confirmation_selection.json"
    with path.open("x") as file:
        file.write(json.dumps(record,indent=2)+"\n")
    print(json.dumps(record,indent=2))


def uncertainty(t, old, new, k):
    """Same noncircular moving calendar-day draws as M3, for the recall difference."""
    daily=pd.DataFrame(dict(day=t.day, y=t.label, change=(new.le(k).astype(int)-old.le(k).astype(int))*t.label)).groupby("day").sum()
    n=len(daily)
    assert n==14 and daily.index[-1]-daily.index[0]==pd.Timedelta(days=13)
    out={}
    for block in (1,7,14):
        rng=np.random.default_rng(42)
        starts=rng.integers(n-block+1,size=(2000,int(np.ceil(n/block))))
        days=(starts[:,:,None]+np.arange(block)).reshape(2000,-1)[:,:n]
        denom=daily.y.to_numpy()[days].sum(axis=1)
        valid=denom>0
        diffs=daily.change.to_numpy()[days].sum(axis=1)[valid]/denom[valid]
        out[block]=dict(valid=int(valid.sum()),total=2000,interval=np.quantile(diffs,[.025,.975]).tolist() if len(diffs) else None)
    return out


def confirm(root, month):
    choice=read(RECORD/"confirmation_selection.json")
    # Verify the selection/evaluation algorithms still match their locked versions.
    for name,digest in choice["code_hashes"].items():
        assert sha256(Path("tools")/name)==digest
    names=[choice["priority"]+"_"+choice["rule"]] if month=="november" else choice["december_policies"]
    t=labeled(root,month)
    start,end=map(pd.Timestamp,choice[month+"_days"])
    assert t.day.min()==start and t.day.max()==end-pd.Timedelta(days=1) and t.day.nunique()==14
    if "activity_one" in names:
        history=pd.concat([load_events(root,s)[["src_id","timestamp","relation_id"]] for s in ("warmup","train")])
        t["activity_shift"]=activity_shift(history,t).score
    positive=t.label.eq(1)
    ledger=t.loc[positive,["raw_id","timestamp","action_id","incident_ids"]].copy()
    selected=t[["raw_id","timestamp","action_id","label","incident_ids"]].copy()
    out=dict(events=len(t),membership_sha256=membership_sha256(t.index),labels=int(positive.sum()),
             label_by_action=t.loc[positive,"action_id"].value_counts().to_dict(),
             daily_counts={str(k.date()):list(map(int,v)) for k,v in t.groupby("day").label.agg(["count","sum"]).iterrows()},
             methods={})
    for step in (5,10):
        old=ranks(t,t[f"score{step}"])
        selected[f"baseline_{step}"]=old
        ledger[f"baseline_{step}"]=old
        for name in ["baseline",*names]:
            if name=="baseline":
                new=old
            else:
                p,r=name.rsplit("_",1)
                new,_=candidate_ranks(t,step,p,r)
            ledger[f"{name}_{step}"]=new
            selected[f"{name}_{step}"]=new
            allrow={k:metric(t,old,new,k) for k in BUDGETS}
            detail={}
            for week_idx in (0,1):
                cut=start+pd.Timedelta(days=7*week_idx)
                mask=t.day.between(cut,cut+pd.Timedelta(days=6))
                detail[str(cut.date())]={k:metric(t[mask],old[mask],new[mask],k) for k in BUDGETS}
            out["methods"].setdefault(name,{})[step]=dict(overall=allrow,weeks=detail)
            if name!="baseline":
                out["methods"][name][step]["recall_delta_bootstrap"]={k:uncertainty(t,old,new,k) for k in BUDGETS}
    selected[selected.filter(regex=r"_(5|10)$").le(100).any(axis=1)].to_parquet(OUT/f"{month}_reviewed.parquet")
    ledger.to_csv(OUT/f"{month}_rank_comparison.csv")
    (RECORD/f"{month}_confirmation.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=["lock","november","december"])
    parser.add_argument("root",type=Path)
    args=parser.parse_args()
    if args.command=="lock":
        select()
    else:
        confirm(args.root,args.command)

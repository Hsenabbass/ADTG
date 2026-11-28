"""Test for sustained within-user changes in device/session activity mix."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import xlogy

from src.data.loaders import load_events
from tools.preservation_review import BUDGETS, OUT, RECORD, candidate_ranks, labeled, metric, ranks


def activity_shift(history, targets):
    posts = {key: group.timestamp.to_numpy(dtype="datetime64[ns]").astype(np.int64)
             for key, group in history.groupby(["src_id", "relation_id"])}
    result = targets[["src_id","timestamp","relation_id"]].copy()
    day = 86400*10**9
    for rid in (0,1):
        for name, old, new in (("week",7,0),("reference",112,28)):
            counts = pd.Series(0,index=result.index,dtype="int64")
            for u,g in result.groupby("src_id"):
                times=posts.get((u,rid),np.empty(0,dtype=np.int64))
                t=g.timestamp.to_numpy(dtype="datetime64[ns]").astype(np.int64)
                counts.loc[g.index]=np.searchsorted(times,t-new*day)-np.searchsorted(times,t-old*day)
            result[f"{name}_{rid}"]=counts
    # Use the current observed relation as one additional trial.
    recent=result[["week_0","week_1"]].to_numpy()+.5
    recent[np.arange(len(result)),result.relation_id]+=1
    historical=result[["reference_0","reference_1"]].to_numpy()+.5
    rel=result.relation_id.to_numpy()
    def fraction(counts):
        return counts[np.arange(len(result)),rel]/counts.sum(axis=1)
    a,b,pooled=fraction(recent),fraction(historical),fraction(recent+historical)
    def kl(x,p):
        return xlogy(x,x/p)+xlogy(1-x,(1-x)/(1-p))
    improvement=2*(recent.sum(axis=1)*kl(a,pooled)+historical.sum(axis=1)*kl(b,pooled))
    result["score"]=np.where((a>b)&(historical.sum(axis=1)>=21),np.maximum(0,improvement),0)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    root=parser.parse_args().root
    history=pd.concat([load_events(root,s)[["src_id","timestamp","relation_id"]] for s in ("warmup","train")])
    report={}
    guarded={}
    for month in ("july","october"):
        t=labeled(root,month)
        rows=activity_shift(history,t)
        rank=ranks(t,rows.score)
        t["activity_shift"]=rows.score
        guarded[month]={}
        paired=t.loc[t.label.eq(1),["raw_id","action_id","timestamp"]].copy()
        for step in (5,10):
            old=ranks(t,t[f"score{step}"])
            new,_=candidate_ranks(t,step,"activity","one")
            paired[f"baseline_{step}"],paired[f"activity_{step}"]=old,new
            guarded[month][step]={k:metric(t,old,new,k) for k in BUDGETS}
        paired.to_csv(OUT/f"{month}_activity_guarded_ranks.csv")
        rows=rows.assign(rank=rank,label=t.label,incident=t.incident_ids.map(",".join))
        rows[t.label.eq(1)].to_csv(OUT/f"{month}_activity_shift_labels.csv")
        report[month]={step:{k:metric(t,ranks(t,t[f"score{step}"]),rank,k) for k in BUDGETS} for step in (5,10)}
    (RECORD/"activity_guarded.json").write_text(json.dumps(guarded,indent=2)+"\n")
    (RECORD/"activity_shift.json").write_text(json.dumps(report,indent=2)+"\n")

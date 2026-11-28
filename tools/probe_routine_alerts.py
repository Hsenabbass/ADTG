"""Replace repetitive top-50 alerts only when an unusual, corroborated workstation visit closes."""

import argparse
from bisect import bisect_left
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data.loaders import load_events
from src.data.pipeline import sha256
from src.eval.study_splits import load_study_frames
from src.models.one_hop import OneHopReplay
from src.models.one_hop_training import OneHopDetector
from tools.compare_action_surprise import read
from tools.preservation_confirmation import uncertainty
from tools.preservation_replay import DAY, HOUR, OUT, SNAPSHOT, extended_events
from tools.preservation_review import BUDGETS, RECORD, labeled, metric, ranks
from tools.probe_brief_visits import FRESH, frozen_extension, visit_evidence


def habits_and_parents(history, target):
    """Count earlier personal days at an absolute circular-clock distance of at most one hour."""
    fields = ["action_days","matched_days","repeat_fraction","opening_id"]
    result = pd.DataFrame(0.,index=target.index,columns=fields)
    result["opening_id"] = -1
    for (user,action),obs in history.groupby(["src_id","action_id"],sort=False):
        rows = target[(target.src_id==user)&(target.action_id==action)]
        if rows.empty:
            continue
        times = obs.timestamp.to_numpy(dtype="datetime64[ns]").astype("int64")
        pcs = obs.dst_id.to_numpy()
        for row in rows.itertuples():
            now = row.timestamp.value
            left,right=np.searchsorted(times,(now-28*DAY,(now//DAY)*DAY))
            prior=times[left:right]
            days=np.unique(prior//DAY).size
            delta=np.abs(prior%DAY-now%DAY)
            mask=(np.minimum(delta,DAY-delta)<=HOUR)&(pcs[left:right]==row.dst_id)
            matched=np.unique(prior[mask]//DAY).size
            result.loc[row.Index,fields[:3]]=(days,matched,matched/days if days else 0.)
    # Search only the session posting list for this exact pair, before the target timestamp.
    sessions=history[history.action_id.le(1)]
    targets=target[target.action_id.eq(1)].groupby(["src_id","dst_id"]).groups
    for pair,obs in sessions.groupby(["src_id","dst_id"],sort=False):
        if pair not in targets:
            continue
        rows=target.loc[targets[pair]]
        times=obs.timestamp.to_numpy(dtype="datetime64[ns]").astype("int64")
        now=rows.timestamp.to_numpy(dtype="datetime64[ns]").astype("int64")
        pos=np.searchsorted(times,now,side="left")-1
        take=(pos>=0)&(obs.action_id.to_numpy()[pos]==0)&(now-times[pos]<=8*HOUR)
        result.loc[rows.index[take],"opening_id"]=obs.event_idx.to_numpy()[pos[take]]
    return result


@torch.inference_mode()
def opening_percentiles(root, month, ids, evidence):
    origin=FRESH[month][0] if month in FRESH else month
    split="train_200k_"+origin
    fs=load_study_frames(root,"full",split,include_validation=True)
    if month in FRESH:
        fs["val"]=extended_events(root,fs,split,FRESH[month][-1])
    digest=read(SNAPSHOT/"manifest.json")["checkpoints"]
    samples=fs["train"].iloc[::100]
    cal=samples.loc[samples.action_id.eq(0),"event_idx"].to_numpy()
    # Independently score every opening as an additional check against the saved base.
    unique=np.union1d(cal,ids[ids>=0].unique()).astype(int)
    values={}
    for step in (5,10):
        key=f"{origin}/checkpoint_{step}.pt"
        assert sha256(SNAPSHOT/key)==digest[key]
        detector=OneHopDetector.restore(torch.load(SNAPSHOT/key,map_location="cpu",weights_only=True))
        replay=OneHopReplay(fs["warmup"],fs["train"],fs["val"],config=detector.history)
        scores=[]
        for group in np.array_split(unique,max(1,(len(unique)+63)//64)):
            examples=[]
            for idx in group:
                event=replay._events[idx]
                assert event.action==0
                replay._seek(bisect_left(replay._times,event.time))
                examples.append(replay.build(event))
            scores.extend(torch.sigmoid(-detector.model(examples)).reshape(-1).tolist())
        series=pd.Series(scores,index=unique)
        common=series.index.intersection(evidence.index)
        np.testing.assert_allclose(series[common],evidence.loc[common,f"score{step}"],atol=2e-6)
        series.loc[common]=evidence.loc[common,f"score{step}"]
        reference=np.sort(series.loc[cal].to_numpy())
        lookup=series.apply(lambda s: np.searchsorted(reference,s,side="left")/len(reference))
        values[step]=ids.map(lookup).fillna(0.)
    return values


def queue(base, habit, priority):
    """Swap positions directly. Every uninvolved event keeps its original rank."""
    old=base.sort_values()
    top=old[old<=50].index
    candidates=old[old>50].index
    removable=habit.loc[top]
    donors=removable[removable>0].sort_values(ascending=False,kind="stable").index[:2]
    strong=priority.loc[candidates]
    challengers=strong[strong>0].sort_values(ascending=False,kind="stable").index[:2]
    new=old.copy()
    for i,j in zip(donors,challengers):
        new[i],new[j]=old[j],old[i]
    return new


def run(root,month):
    if month in FRESH:
        reports=[read(RECORD/f"{m}_routine_alerts.json") for m in ("july","october")]
        if not (all(c[str(k)]["lost"]==0 for d in reports for c in d["methods"].values() for k in BUDGETS)
                and any(c["50"]["gained"] for c in reports[1]["methods"].values())):
            raise ValueError("Historical advancement rule failed")
        assert all(d["code_sha256"]==sha256(Path(__file__)) for d in reports)
        frozen_extension(root,month)
    t=pd.read_parquet(OUT/f"{month}_unlabeled_evidence.parquet").set_index("event_idx")
    cols=["event_idx","timestamp","src_id","dst_id","action_id"]
    hist=pd.concat([load_events(root,s)[cols] for s in ("warmup","train")],ignore_index=True).iloc[:int(t.index[-1])+1]
    profile=habits_and_parents(hist,t)
    visits=visit_evidence(hist,int(t.index[0]))
    frac=visits.prior_user_on_pc/visits.prior_on_pc.clip(lower=1)
    site=visits.prior_on_pc.ge(5)&visits.prior_other_owner_fraction.ge(.5)&frac.le(.1)
    pc_rarity=-np.log((visits.prior_user_on_pc+.5)/(visits.prior_on_pc+1))
    percentiles=opening_percentiles(root,month,profile.opening_id,t)
    repeats=profile.matched_days.where(profile.matched_days.ge(8)&profile.repeat_fraction.ge(.5),0.)
    priorities={s:(q*pc_rarity).where(q.ge(.99)&site,0.) for s,q in percentiles.items()}
    t=labeled(root,month)
    ledger=t[["raw_id","timestamp","label","action_id","incident_ids"]].join(profile).join(visits)
    report=dict(code_sha256=sha256(Path(__file__)),events=len(t),methods={},diagnosis={},uncertainty={})
    for step in (5,10):
        old=ranks(t,t[f"score{step}"])
        new=pd.concat([queue(old.loc[idx],repeats,priorities[step]) for idx in t.groupby("day").groups.values()])
        assert new.sort_index().index.equals(old.sort_index().index)
        new = new.reindex(old.index)
        eligible=repeats.gt(0)&old.le(50)
        eligible_add=priorities[step].gt(0)&old.gt(50)
        ledger[f"baseline_{step}"],ledger[f"visits_{step}"]=old,new
        ledger[f"open_percentile_{step}"],ledger[f"priority_{step}"]=percentiles[step],priorities[step]
        report["methods"][step]={k:metric(t,old,new,k) for k in BUDGETS}
        report["diagnosis"][step]=dict(removable=int(eligible.sum()),removable_positives=int(t.label[eligible].sum()),
             challengers=int(eligible_add.sum()),challenger_positives=int(t.label[eligible_add].sum()))
        if month in FRESH:
            report["uncertainty"][step]={k:uncertainty(t,old,new,k) for k in BUDGETS}
    ledger[ledger.label.eq(1)|ledger.filter(regex=r"^(baseline|visits)_").le(100).any(axis=1)].to_csv(OUT/f"{month}_routine_alerts.csv")
    (RECORD/f"{month}_routine_alerts.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(month,report["diagnosis"],report["methods"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("months",nargs="+",choices=["july","october",*FRESH])
    args=parser.parse_args()
    torch.set_num_threads(1)
    for name in args.months:
        run(args.root,name)

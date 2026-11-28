"""Run the registered timing fit and label-free gates against saved development windows."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier

from src.data.loaders import load_events
from src.data.pipeline import sha256
from src.eval.study_splits import load_study_frames, partition_facts
from src.models.balanced_timing import TimingData, build_data, features, pairs, permuted_profiles
from tools.preservation_replay import extended_events

OUT = Path("local_outputs/balanced_timing")
OLD = Path("local_outputs/temporal_factorial")
RECORD = Path("verification/issue38_preservation")
FIELDS = ["event_idx","src_id","relation_id","action_id","timestamp"]


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n")


def prepare(root, month):
    began = perf_counter()
    split = f"train_200k_{month}"
    frames = load_study_frames(root,"full",split,include_validation=True)
    facts = {k:partition_facts(v) for k,v in frames.items()}
    assert facts == json.loads((OLD/f"{month}_history/study.json").read_text())["execution"]["partitions"]
    train, val = frames["train"],frames["val"]
    if month=="october":
        source = load_events(root,"train")
        end = int(source.timestamp.searchsorted(pd.Timestamp("2010-10-25")))
        del source
        frames["val"] = extended_events(root,frames,split,end)
    all_events = pd.concat([f[FIELDS] for f in frames.values()],ignore_index=True)
    data = build_data(all_events,train.event_idx.iloc[0])
    rows = data.rows
    rows["window"] = "between"
    rows.loc[rows.event_idx.isin(train.event_idx),"window"] = "train"
    rows.loc[rows.event_idx.isin(val.event_idx),"window"] = month
    if month=="october":
        rows.loc[rows.day >= np.datetime64("2010-10-18","D").astype(int),"window"] = "october_week"
    rows.to_parquet(OUT/f"{month}_rows.parquet",index=False)
    np.savez(OUT/f"{month}_profiles.npz",profiles=data.profiles,keys=np.asarray(data.profile_keys))
    save(OUT/f"{month}_membership.json",dict(partitions=facts, seconds=perf_counter()-began))


def grid():
    """Construct raw streams. Two customary modes recur on different reference days."""
    records, targets = [], []
    base = pd.Timestamp("2010-06-01")
    for actor, (modes, recent) in enumerate([((2,),2),((2,),60),((60,),2),((60,),60),
                                             ((2,60),2),((2,60),60),((2,60),12), ((),2)]):
        for back in range(20,44):
            if not modes:
                break
            pace = modes[back%len(modes)]
            anchor = base-pd.Timedelta(days=back)+pd.Timedelta(hours=8)
            for j in range(8):
                records.append((anchor+pd.Timedelta(minutes=j*pace),actor))
        for j in range(5):
            records.append((base+pd.Timedelta(hours=16)-pd.Timedelta(minutes=1+j*recent),actor))
        targets.append((base+pd.Timedelta(hours=16),actor))
    df = pd.DataFrame(sorted(records+targets),columns=["timestamp","src_id"]).assign(relation_id=0,action_id=0)
    df["event_idx"] = np.arange(len(df))
    data = build_data(df,len(df)-len(targets))
    assert data.rows.profile.iloc[-1] == -1
    return features(data.rows.pace.iloc[:7],data.profiles[data.rows.profile.iloc[:7]])


def fit(month, seed):
    started = perf_counter()
    rows = pd.read_parquet(OUT/f"{month}_rows.parquet")
    arrays = np.load(OUT/f"{month}_profiles.npz")
    profiles,keys = arrays["profiles"],arrays["keys"]
    profile,pace = rows.profile.to_numpy(),rows.pace.to_numpy()
    supported = profile>=0
    own = np.zeros((len(rows),5))
    own[supported] = features(pace[supported],profiles[profile[supported]])
    shuffled_ref = permuted_profiles(keys,42023)
    shared = supported.copy()
    shared[supported] &= shuffled_ref[profile[supported]] >= 0
    shuffled = np.zeros_like(own)
    shuffled[shared] = features(pace[shared],profiles[shuffled_ref[profile[shared]]])
    train = rows[rows.window.eq("train")]
    assert len(train)==200000
    model = SGDClassifier(loss="log_loss",alpha=.001,learning_rate="constant",eta0=.003,
                          shuffle=False,random_state=seed,average=True)
    rng = np.random.default_rng(seed)
    evaluation = {}
    for window in rows.window.unique():
        if window in ("train","between"):
            continue
        a,b = pairs(rows[rows.window.eq(window)],np.random.default_rng(202642))
        evaluation[window] = (np.r_[a,b],np.r_[b,a])
    report = {"seed":seed,"origin":month,"training_pairs_by_pass":[],"passes":{}}
    scores = pd.DataFrame({"event_idx":rows.event_idx,"window":rows.window})
    panel = grid()
    for epoch in range(1,11):
        a,b = pairs(train,rng)
        ordered = np.argsort(np.maximum(a,b),kind="stable")
        a,b = a[ordered],b[ordered]
        assert np.all(rows.src_id.to_numpy()[a]!=rows.src_id.to_numpy()[b])
        quartet = np.stack([own[a],features(pace[a],profiles[profile[b]]),
                             features(pace[b],profiles[profile[a]]),own[b]],axis=1)
        model.partial_fit(quartet.reshape(-1,5),np.tile([0,1,1,0],len(a)),classes=[0,1])
        report["training_pairs_by_pass"].append(len(a))
        if epoch not in (5,10):
            continue
        synthetic = model.decision_function(panel)
        checks = {"fast":float(synthetic[2]-synthetic[0]),"slow":float(synthetic[1]-synthetic[3]),
                  "multimodal":float(synthetic[6]-max(synthetic[4:6]))}
        cutoff = float(np.quantile(model.decision_function(own[train.index[supported[train.index]]]),.99))
        result = {"synthetic_margins":checks,"threshold":cutoff,"coef":model.coef_.tolist(),
                  "intercept":model.intercept_.tolist(),"windows":{}}
        for name,(a,b) in evaluation.items():
            diff = model.decision_function(features(pace[a],profiles[profile[b]]))-model.decision_function(own[a])
            active = rows.window.eq(name).to_numpy()
            result["windows"][name] = dict(pairs=len(a)//2, aligned_win=float(((diff>1e-8)+.5*(abs(diff)<=1e-8)).mean()),
                 targets=int(active.sum()), supported=int((supported & active).sum()),
                 comparable=int((shared & active).sum()))
        for name,x in (("aligned",own),("shuffled",shuffled)):
            values = np.full(len(rows),-np.inf)
            values[shared] = model.decision_function(x[shared])
            scores[f"{name}_{epoch}"] = values
        report["passes"][epoch]=result
    scores[~rows.window.isin(["train","between"])].to_parquet(OUT/f"{month}_{seed}_scores.parquet",index=False)
    report["seconds"] = perf_counter()-started
    report["source_sha256"] = {str(p):sha256(p) for p in (Path(__file__).resolve().relative_to(Path.cwd()),Path("src/models/balanced_timing.py"))}
    save(RECORD/f"{month}_balanced_timing_{seed}.json",report)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["prepare","fit"])
    parser.add_argument("month",choices=["july","october"])
    parser.add_argument("--root",type=Path)
    parser.add_argument("--seed",type=int,default=42)
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.stage=="prepare":
        prepare(args.root,args.month)
    else:
        fit(args.month,args.seed)

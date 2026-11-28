"""Verify frozen references, replay the reserved week and audit the bounded daily queues."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from src.data.loaders import load_annotations, load_events
from src.data.pipeline import sha256, membership_sha256
from src.eval.study_splits import load_study_frames
from src.models.balanced_timing import build_data, features, permuted_profiles, bounded_order
from src.models.one_hop import OneHopConfig, OneHopReplay
from src.models.one_hop_training import OneHopDetector
from tools.balanced_timing_trial import OLD, OUT, RECORD, FIELDS, save
from tools.compare_action_surprise import ACTIONS, read, score_job
from tools.preservation_replay import extended_events
from tools.preservation_review import metric, ranks


def timing_record(month,seed):
    return read(RECORD/f"{month}_balanced_timing_{seed}.json")["passes"]


def passed(step,seed):
    for month in ("july","october"):
        result = timing_record(month,seed)[str(step)]
        if min(result["synthetic_margins"].values())<=0 or result["windows"][month]["aligned_win"]<=.5:
            return False
    return True


@torch.inference_mode()
def fresh(root):
    started = perf_counter()
    frames = load_study_frames(root,"full","train_200k_october",include_validation=True)
    source = load_events(root,"train")
    end = source.timestamp.searchsorted(pd.Timestamp("2010-11-01"))
    del source
    frames["val"] = extended_events(root,frames,"train_200k_october",end)
    events = pd.concat([f[FIELDS] for f in frames.values()],ignore_index=True)
    start = events.timestamp.searchsorted(pd.Timestamp("2010-10-25"))
    data = build_data(events,events.event_idx.iloc[start])
    rows = data.rows
    donor = permuted_profiles(data.profile_keys,42023)
    idx = rows.profile.to_numpy()
    eligible = idx >= 0
    eligible[eligible] &= donor[idx[eligible]] >= 0
    for seed in (42,43):
        even = pd.DataFrame({"event_idx":rows.event_idx,"window":"reserved"})
        for step in (5,10):
            if not passed(step,seed):
                continue
            r = timing_record("october",seed)[str(step)]
            for name, profiles in (("aligned",idx[eligible]),("shuffled",donor[idx[eligible]])):
                x = features(rows.pace[eligible],data.profiles[profiles])
                values = np.full(len(rows),-np.inf)
                values[eligible] = x @ np.array(r["coef"])[0] + r["intercept"][0]
                even[f"{name}_{step}"] = values
        even.to_parquet(OUT/f"reserved_{seed}_scores.parquet",index=False)
    del data,events
    reference = pd.read_parquet(OLD/"confirmation_scores.parquet")
    stream = frames["val"]
    # Reuse the approved replay and target-group batching. Score only a verification
    # prefix from the known week and the newly registered week itself.
    replay = OneHopReplay(**frames,config=OneHopConfig(latest=16,rhythm_history=True))
    base = stream.set_index("event_idx").loc[rows.event_idx,["src_id","relation_id","action_id","raw_id","timestamp"]].copy()
    assert base.timestamp.dt.normalize().nunique()==7
    models = {}
    for arm in ("original","history"):
        folder = OLD/f"october_{arm}"
        jobs = read(folder/"summary.json")["jobs"].values()
        fit, = [j for j in jobs if j["stage"]=="fit"]
        for step in (5,10):
            if not any(passed(step,seed) for seed in (42,43)):
                continue
            job, = [j for j in jobs if j["stage"]=="score" and j["step"]==step]
            path = folder/fit["attempt"]/fit["checkpoints"][str(step)]
            assert sha256(path)==job["checkpoint_sha256"]
            models[f"{arm}_{step}"] = OneHopDetector.restore(torch.load(path,weights_only=True,map_location="cpu")).model
    for verify in (True,False):
        first = int(reference.index[0] if verify else base.index[0])
        replay._seek(first)
        output = {name:[] for name in models}
        n = 0
        while group := replay.next_group():
            for i in range(0,len(group),64):
                inputs = [replay.build(e) for e in group[i:i+64]]
                for name,model in models.items():
                    output[name].extend(torch.sigmoid(-model(inputs)).tolist())
            replay.commit()
            n += len(group)
            if verify and n>=256:
                break
        for name,values in output.items():
            if verify:
                np.testing.assert_array_equal(reference[name].iloc[:n],values)
            else:
                base[name] = values
    base.to_parquet(OUT/"reserved_frozen_scores.parquet")
    save(OUT/"reserved_membership.json",dict(events=len(base),membership_sha256=membership_sha256(base.index),
         first=str(base.timestamp.iloc[0]),last=str(base.timestamp.iloc[-1]),seconds=perf_counter()-started))


def reference_table(root,window):
    if window in ("october_week","reserved"):
        path = OLD/"confirmation_scores.parquet" if window=="october_week" else OUT/"reserved_frozen_scores.parquet"
        table = pd.read_parquet(path)
        if window=="october_week":
            expected = read(RECORD/"temporal_factorial_confirmation.json")["partition"]
            assert membership_sha256(table.index)==expected["membership_sha256"]
            old = pd.read_csv(OLD/"confirmation_labeled_ranks.csv",index_col="event_idx")
            for arm in ("history","original"):
                for step in (5,10):
                    col = f"{arm}_{step}"
                    np.testing.assert_array_equal(ranks(table, table[col]).loc[old.index],old[col])
    else:
        frames = load_study_frames(root,"full",f"train_200k_{window}",include_validation=True)
        table = frames["val"].set_index("event_idx").copy()
        for arm in ("original","history"):
            for step in (5,10):
                _,job,scores,_,_ = score_job(OLD/f"{window}_{arm}",step,table)
                published = read(RECORD/f"{window}_temporal_factorial_results.json")["arms"][arm]["passes"][str(step)]
                assert job["checkpoint_sha256"]==published["checkpoint_sha256"]
                table[f"{arm}_{step}"] = scores
    table["day"] = table.timestamp.dt.normalize()
    return table


def evaluate(root,window):
    start = perf_counter()
    month = "july" if window=="july" else "october"
    table = reference_table(root,window)
    baselines = {f"{arm}_{s}":ranks(table,table[f"{arm}_{s}"]) for arm in ("original","history") for s in (5,10)}
    # Finish and verify every queue before the evaluator opens the annotations.
    orders = {}
    report = {"window":window,"events":len(table),"membership_sha256":membership_sha256(table.index),"methods":{}}
    evidence = {}
    for seed in (42,43):
        prefix = "reserved" if window=="reserved" else month
        info = pd.read_parquet(OUT/f"{prefix}_{seed}_scores.parquet").query("window == @window").set_index("event_idx")
        assert info.index.equals(table.index)
        for step in (5,10):
            if not passed(step,seed) or not passed(step,42):
                continue
            threshold = timing_record(month,seed)[str(step)]["threshold"]
            for mode in ("aligned","shuffled"):
                raw = info[f"{mode}_{step}"].to_numpy()
                for arm in ("history","original"):
                    column = f"{arm}_{step}"
                    frozen = baselines[column]
                    order = np.empty(len(raw),int)
                    slot_scores = np.empty(len(raw))
                    for _,loc in table.groupby("day",sort=False).indices.items():
                        base = loc[np.argsort(frozen.to_numpy()[loc])]
                        new = bounded_order(base,raw,threshold)
                        assert np.array_equal(np.sort(new),np.sort(base))
                        order[new] = np.arange(1,len(loc)+1)
                        slot_scores[new] = table[column].to_numpy()[base]
                    rank = pd.Series(order,index=table.index)
                    name = f"{arm}_{step}_{seed}_{mode}"
                    assert (rank-frozen).max()<=3
                    orders[name] = (column,rank,slot_scores)
                    evidence[name] = (np.isfinite(raw),raw>threshold)
    labels = load_annotations(root,"train",dataset="full").set_index("event_idx").loc[table.index]
    assert labels.index.equals(table.index)
    table = table.join(labels[["label","incident_ids"]])
    truth = table.label.eq(1)
    report["labels"] = int(truth.sum())
    ledger = table.loc[truth,["raw_id","timestamp","relation_id","action_id","incident_ids"]].copy()
    ledger["action"] = ledger.action_id.map(dict(enumerate(ACTIONS)))
    ledger["incident_ids"] = ledger.incident_ids.map(",".join)
    for col, rank in baselines.items():
        ledger[col] = rank
    changes = []
    for name,(column,rank,slot_scores) in orders.items():
        arm,step,seed,mode = name.split("_")
        base = baselines[column]
        supported,strong = evidence[name]
        result = {"ap_on_daily_score_slots":float(average_precision_score(table.label,slot_scores)) if truth.any() else None,
                  "frozen_ap":float(average_precision_score(table.label,table[column])) if truth.any() else None,
                  "max_drop":int((rank-base).max()),"supported":int(supported.sum()),"strong":int(strong.sum()),
                  "supported_labels":int((truth & supported).sum()),"strong_labels":int((truth & strong).sum()),
                  "budgets":{}}
        report["methods"][name] = result
        ledger[name] = rank
        for k in (50,100):
            bucket = result["budgets"][k] = metric(table,base,rank,k)
            bucket["strong_missed_labels"] = int((truth & strong & base.gt(k)).sum())
            for ref in dict.fromkeys([column,f"original_{step}"]):
                prev = baselines[ref]
                delta = truth & (prev.le(k) != rank.le(k))
                for idx in table.index[delta]:
                    changes.append(dict(window=window,method=name,budget=k,reference=ref,event_idx=int(idx),
                      raw_id=ledger.at[idx,"raw_id"],timestamp=str(ledger.at[idx,"timestamp"]),
                      action=ledger.at[idx,"action"],incidents=ledger.at[idx,"incident_ids"],
                      change="gain" if rank[idx]<=k else "loss",old_rank=int(prev[idx]),new_rank=int(rank[idx])))
    ledger.to_csv(OUT/f"{window}_labeled_ranks.csv")
    pd.DataFrame(changes,columns=("window","method","budget","reference","event_idx","raw_id","timestamp",
                                 "action","incidents","change","old_rank","new_rank")).to_csv(OUT/f"{window}_changes.csv",index=False)
    report["seconds"] = perf_counter()-start
    save(RECORD/f"{window}_balanced_review.json",report)


def summarize():
    """Collect direct changes and check label identities across both seeds and the null control."""
    logs = []
    report = {}
    for window in ("july","october","october_week","reserved"):
        ledger = pd.read_csv(OUT/f"{window}_labeled_ranks.csv",index_col="event_idx")
        changes = pd.read_csv(OUT/f"{window}_changes.csv")
        changes = changes[changes.method.str.endswith("42_aligned")].copy()
        direct = changes.method.str.split("_").str[:2].str.join("_")==changes.reference
        logs.append(changes[direct])
        origin = "july" if window=="july" else "october"
        prefix = "reserved" if window=="reserved" else origin
        scores = pd.read_parquet(OUT/f"{prefix}_42_scores.parquet").query("window==@window").set_index("event_idx")
        result = report[window] = {}
        if window!="reserved":
            rows = pd.read_parquet(OUT/f"{origin}_rows.parquet").set_index("event_idx").loc[ledger.index]
            result["labels_without_three_prior_arrivals_today"] = int(rows.pace.isna().sum())
            result["labels_with_recent_pace_and_insufficient_reference"] = int((rows.pace.notna() & rows.profile.lt(0)).sum())
        for step in (5,10):
            if not passed(step,42):
                continue
            eligible = scores.loc[np.isfinite(scores[f"aligned_{step}"]),f"aligned_{step}"]
            pct = eligible.rank(pct=True).reindex(ledger.index)
            result[str(step)] = dict(supported_labels=int(pct.notna().sum()),
                                      highest_label_window_percentile=float(pct.max()) if pct.notna().any() else None,
                                      identical_labeled_membership=all(
                ledger[f"{arm}_{step}_42_aligned"].le(k).equals(ledger[f"{arm}_{step}_{seed}_{mode}"].le(k))
                for arm in ("history","original") for seed in (42,43) if passed(step,seed)
                for mode in ("aligned","shuffled") for k in (50,100)))
    pd.concat(logs,ignore_index=True).to_csv(OUT/"primary_changes.csv",index=False)
    save(RECORD/"balanced_timing_summary.json",report)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["fresh","july","october","october_week","reserved","summary"])
    parser.add_argument("root",type=Path)
    args=parser.parse_args()
    if args.stage=="fresh":
        torch.set_num_threads(4)
        fresh(args.root)
    elif args.stage=="summary":
        summarize()
    else:
        evaluate(args.root,args.stage)

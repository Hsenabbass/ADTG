"""Matched 200K factorial, clock controls, frozen transfer, and paired budget audits."""
import argparse
from bisect import bisect_left
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from src.data.loaders import load_events
from src.data.pipeline import membership_sha256, sha256
from src.eval.study_splits import partition_facts
from src.models.base import validate_predictions_table
from src.models.one_hop import OneHopConfig, OneHopReplay
from src.models.one_hop_training import OneHopDetector
from tools.balanced_timing_trial import save
from tools.compare_action_surprise import read, score_job
from tools.compare_learned_activity import verify_initial_state
from tools.compare_temporal_rhythm import LOCAL as TEMPORAL, EPOCH_KEYS
from tools.partner_clock import OUT, WINDOWS, TRANSFER
from tools.preservation_replay import frames_for, extended_events, SNAPSHOT, OUT as OLD_RUNS
from tools.preservation_review import RECORD, metric, ranks
from tools.probe_familiar_preference import fixture

ARMS = ("original", "history", "allocation", "joint")
STEPS = (5, 10)


def folder(month, arm):
    return (TEMPORAL if arm in ("original", "history") else OUT) / f"{month}_{arm}"


def load_models(month, arms, frames):
    target = frames["val"].set_index("event_idx")
    facts = {k:partition_facts(v) for k,v in frames.items()}
    baseline, arch, scores = {}, read(SNAPSHOT/"manifest.json")["checkpoints"], {}
    models, report = {}, {}
    for step in STEPS:
        _,job,base,_,fit = score_job(folder(month,"original"),step,target)
        # Tensor serialization can vary between studies. Verify actual weights and scores.
        _,saved_job,saved_scores,_,_ = score_job(
            OUT.parent/f"m6_62_200k_10pass_{month}_2026-11-27",step,target)
        assert saved_job["checkpoint_sha256"] == arch[f"{month}/checkpoint_{step}.pt"]
        np.testing.assert_array_equal(base.to_numpy(),saved_scores.to_numpy())
        baseline[step] = fit
    for arm in arms:
        for step in STEPS:
            study,job,pred,_,fit = score_job(folder(month,arm),step,target)
            expected = deepcopy(baseline[step]["config"])
            if arm in ("joint","history"):
                expected["history"]["rhythm_history"] = True
            if arm in ("joint","allocation"):
                expected["history"]["partner_allocation"] = True
            assert fit["config"] == expected and study["execution"]["partitions"] == facts
            path = folder(month,arm) / fit["attempt"] / fit["checkpoints"][str(step)]
            ckpt = torch.load(path,weights_only=True,map_location="cpu")
            width = (8 if arm in ("history","joint") else 0) + (24 if arm in ("allocation","joint") else 0)
            if width:
                verify_initial_state(ckpt,baseline[step]["initial_weights_sha256"],fit["initial_weights_sha256"],width)
            models[arm,step] = OneHopDetector.restore(ckpt).model.eval()
            scores[arm,step] = pred
            matches = {k:sum(a[k]==b[k] for a,b in zip(fit["epochs"],baseline[step]["epochs"],strict=True))
                       for k in EPOCH_KEYS}
            assert all(matches[k]==10 for k in EPOCH_KEYS[1:])
            report[arm] = {"seconds":fit["elapsed_seconds"],"epoch_matches":matches}
    return models, scores, report


def load_repeat(month, frames):
    target = frames["val"].set_index("event_idx")
    facts = {k:partition_facts(v) for k,v in frames.items()}
    models, saved, info = {}, {}, {}
    for arm in ("original","history","allocation"):
        source = OLD_RUNS/f"{month}_repeat_seeds" if arm=="original" else OUT/f"{month}_{arm}_seed43"
        study,summary = read(source/"study.json"),read(source/"summary.json")
        assert study["study_id"]==summary["study_id"] and study["execution"]["partitions"]==facts
        jobs = [j for j in summary["jobs"].values() if j["seed"]==43]
        fit, = [j for j in jobs if j["stage"]=="fit"]
        assert fit["status"]=="complete"
        if arm=="original":
            base = fit
        else:
            cfg = deepcopy(base["config"])
            cfg["history"]["rhythm_history" if arm=="history" else "partner_allocation"] = True
            assert cfg==fit["config"]
        aligned = {key:sum(a[key]==b[key] for a,b in zip(base["epochs"],fit["epochs"],strict=True))
                   for key in EPOCH_KEYS}
        assert all(aligned[k]==10 for k in EPOCH_KEYS[1:])
        for step in STEPS:
            job, = [j for j in jobs if j["stage"]=="score" and j["step"]==step]
            assert job["status"]=="complete" and job["evaluator_valid"]
            assert job["membership_sha256"]==facts["val"]["membership_sha256"]
            ck = source/fit["attempt"]/fit["checkpoints"][str(step)]
            assert sha256(ck)==job["checkpoint_sha256"]
            path = source/job["attempt"]/"predictions.parquet"
            assert sha256(path)==job["artifacts"][path.name]
            pred = pd.read_parquet(path)
            validate_predictions_table(pred,expected_event_idx=target.index)
            saved[arm,step] = pred.set_index("event_idx").score
            state = torch.load(ck,weights_only=True,map_location="cpu")
            if arm!="original":
                verify_initial_state(state,base["initial_weights_sha256"],fit["initial_weights_sha256"],
                                     8 if arm=="history" else 24)
            models[arm,step] = OneHopDetector.restore(state).model.eval()
        info[arm] = dict(seconds=fit["elapsed_seconds"],epoch_matches=aligned)
    return models,saved,info


@torch.inference_mode()
def probe(models, config):
    results = {}
    for name, model in models.items():
        margins = {0:[],1:[]}
        for relation in (0,1):
            for flip in (False,True):
                for replica in range(4):
                    warm,train,alt = fixture(relation,flip,replica)
                    replay = OneHopReplay(warm,train,config=config)
                    replay.categories = model.vocabularies
                    replay._seek(len(warm))
                    event = replay.next_group()[0]
                    inputs = [replay.build(event),replay._build(replace(event,computer=alt))]
                    logits = model(inputs).tolist()
                    margins[relation].append((logits[1]-logits[0]) if flip else (logits[0]-logits[1]))
        results[f"{name[0]}_{name[1]}"] = {
            str(r): {"cases":len(values),"wins":sum(x>1e-6 for x in values),
                     "ties":sum(abs(x)<=1e-6 for x in values),"mean_margin":float(np.mean(values))}
            for r,values in margins.items()}
    return results


@torch.inference_mode()
def natural_choices(month, replay, models):
    # Reuse the pilot's fixed genuine/alternative destinations, matched on relation,
    # prior familiarity and recent destination volume, independently of incident labels.
    path = OUT.parent/"local_interaction_pilot"/f"{month}_choices.parquet"
    paired = pd.read_parquet(path)
    paired = paired[paired["eval"] & paired.phase.eq(0)]
    assert not paired.empty and paired.event_idx.is_unique
    margins = {name:[] for name in models}
    for start in range(0,len(paired),128):
        batch = []
        for row in paired.iloc[start:start+128].itertuples():
            event = replay._events[row.event_idx]
            replay._seek(bisect_left(replay._times,event.time))
            batch.extend((replay.build(event),replay._build(replace(event,computer=int(row.alternative)))))
        for name,model in models.items():
            pairs = model(batch).reshape(-1,2)
            margins[name].extend((pairs[:,0]-pairs[:,1]).tolist())
    results = {}
    for (arm,step),values in margins.items():
        margin = np.array(values)
        acc = np.where(abs(margin)<=1e-6,.5,margin>0)
        cell = {}
        for group,mask in (("first",paired.first_tie),("familiar",~paired.first_tie)):
            cell[group] = {"n":int(mask.sum()),"correct":float(acc[mask].mean())}
        results[f"{arm}_{step}"] = cell
    return results


def add_permuted_scores(table, models, hidden, contributions, allocations):
    allocation = np.array(allocations, dtype=np.float32)
    table["allocation_class"] = np.unique(allocation,axis=0,return_inverse=True)[1]
    direction = table.relation_id.to_numpy(dtype=int) * 12
    own = allocation[np.arange(len(table))[:,None], direction[:,None]+np.arange(12)]
    for j, label in enumerate(("recent_source_share","recent_source_concentration","recent_source_support",
                               "older_source_share","older_source_concentration","older_source_support",
                               "recent_dest_share","recent_dest_concentration","recent_dest_support",
                               "older_dest_share","older_dest_concentration","older_dest_support")):
        table[label] = own[:,j]
    context = table[["day","action_id"]].copy()
    context["seen"] = (own[:,0]>0) | (own[:,3]>0)
    context["older_at_both"] = (own[:,5]>0) & (own[:,11]>0)
    rng = np.random.default_rng(42)
    donor = np.arange(len(table))
    for group in context.groupby(list(context),sort=True).indices.values():
        perm = rng.permutation(group)
        donor[perm] = np.roll(perm,1)
    for name, parts in contributions.items():
        signal = torch.cat(parts)
        pre = torch.cat(hidden[name])
        head = models[name].head
        logits = head[2](head[1](pre - signal + signal[donor])).squeeze(1)
        table[f"{name[0]}_permuted_{name[1]}"] = torch.sigmoid(-logits).numpy()
    return float(np.any(allocation != allocation[donor],axis=1).mean())


@torch.inference_mode()
def score(month, root, mode, *, confirmation=False):
    start = perf_counter()
    arms = ARMS[:2] if mode=="controls" else ARMS[2:]
    if confirmation:
        chosen = read(RECORD / "partner_confirmation_choice.json")["choice"]
        arms = tuple(dict.fromkeys(("original","history",chosen))) if chosen in ARMS else ARMS[:2]
    windows = ("confirmation",) if confirmation else TRANSFER[month]
    if mode=="seed43" and month=="july":
        windows = (*windows,"confirmation")
    frames,_ = frames_for(root,month)
    if mode=="seed43":
        models,saved,model_info = load_repeat(month,frames)
        arms = ("original","history","allocation")
    else:
        models, saved, model_info = load_models(month,arms,frames)
    config = OneHopConfig(latest=16,rhythm_history=True,partner_allocation=any(a in ARMS[2:] for a in arms))
    report = {"fits":model_info,"controlled_preference":probe(models,config)}
    stream = load_events(root,"train")
    ranges = {}
    origin = frames["val"].event_idx
    ranges["primary"] = (int(origin.iloc[0]),int(origin.iloc[-1])+1)
    for key in windows:
        a,b = pd.to_datetime(WINDOWS[key])
        left,right = stream.timestamp.searchsorted([a,b])
        days = stream.timestamp.iloc[left:right].dt.normalize().unique()
        assert np.array_equal(days,pd.date_range(a,b,inclusive="left"))
        assert left > 0 and a > frames["val"].timestamp.iloc[-1]
        ranges[key] = (int(stream.event_idx.iloc[left]),int(stream.event_idx.iloc[right]))
    end = stream.timestamp.searchsorted(pd.Timestamp(WINDOWS[windows[-1]][1]))
    frames["val"] = extended_events(root,frames,"train_200k_"+month,end)
    replay = OneHopReplay(**frames,config=config)
    assert all(replay.categories==m.vocabularies for m in models.values())
    if not confirmation:
        report["natural_destination_choices"] = natural_choices(month,replay,models)
    stream = stream.set_index("event_idx")
    for key,(a,b) in ranges.items():
        table = stream.loc[a:b-1,["timestamp","relation_id","action_id"]].copy()
        table["day"] = table.timestamp.dt.normalize()
        replay._seek(a)
        batch, ids = [], []
        output = {k:[] for k in models}
        audit = mode=="candidates"
        hidden = {k:[] for k in models} if audit else {}
        contributions = {k:[] for k in models} if audit else {}
        allocations = []
        while replay.committed<b:
            for e in replay.next_group():
                batch.append(replay.build(e))
                ids.append(e.event_idx)
            replay.commit()
            if len(batch)>=128 or replay.committed>=b:
                if audit:
                    allocations.extend(item.allocation for item in batch)
                for name,model in models.items():
                    if audit:
                        x = model.features(batch)
                        head = model.head
                        z = head[0](x)
                        signal = x[:,-24:] @ head[0].weight[:,-24:].T
                        contributions[name].append(signal)
                        hidden[name].append(z)
                        logits = head[2](head[1](z)).squeeze(1)
                    else:
                        logits = model(batch)
                    output[name].extend(torch.sigmoid(-logits).tolist())
                batch.clear()
        assert np.array_equal(ids,table.index)
        for (arm,step),arr in output.items():
            if key=="primary":
                assert saved[arm,step].index.equals(table.index)
                np.testing.assert_allclose(arr,saved[arm,step],atol=1e-5,rtol=0)
                arr = saved[arm,step]
            table[f"{arm}_{step}"] = arr
        if audit:
            report.setdefault("fraction_changed_by_permutation",{})[key] = add_permuted_scores(
                table, models, hidden, contributions, allocations)
        if not confirmation or key!="primary":
            table.to_parquet(OUT/f"{month}_{key}_{mode}.parquet")
        print(month,key,mode,len(table),flush=True)
    report["scoring_seconds"] = perf_counter()-start
    save(RECORD/f"{month}_partner_{mode}_checks.json",report)


def budget_results(table, arm, comparator, step):
    col = f"{arm}_{step}"
    base = ranks(table,table[f"{comparator}_{step}"])
    new = ranks(table,table[col])
    y = table.label.eq(1)
    entry = {"ap":float(average_precision_score(y,table[col])) if y.any() else None}
    for k in (50,100):
        direct = table.groupby("day")[col].nlargest(k).index.get_level_values("event_idx")
        assert set(direct)==set(new.index[new.le(k)])
        rec = metric(table,base,new,k)
        rec["gained_ids"] = table.index[y & new.le(k) & base.gt(k)].tolist()
        rec["lost_ids"] = table.index[y & base.le(k) & new.gt(k)].tolist()
        daily = (new.le(k).astype(int)-base.le(k).astype(int)).where(y,0).groupby(table.day).sum()
        rec["days_gained_tied_lost"] = [int((daily>0).sum()),int((daily==0).sum()),int((daily<0).sum())]
        weeks = ((daily.index - daily.index.min()).days // 7)
        rec["weeks_net"] = [int(v) for v in daily.groupby(weeks).sum()]
        old_inc = set().union(*table.loc[y & base.le(k),"incident_ids"])
        new_inc = set().union(*table.loc[y & new.le(k),"incident_ids"])
        rec["gained_incidents"], rec["lost_incidents"] = sorted(new_inc-old_inc), sorted(old_inc-new_inc)
        deltas = (new.le(k).astype(int)-base.le(k).astype(int)).loc[y]
        by_incident = (table.loc[y,["incident_ids"]].assign(delta=deltas)
                       .explode("incident_ids").groupby("incident_ids").delta.sum())
        rec["incidents_more_equal_fewer_hits"] = [int((by_incident>0).sum()),
            int((by_incident==0).sum()), int((by_incident<0).sum())]
        if len(by_incident):
            excluded_delta = int(deltas.sum()) - by_incident
            rec["net_hits_omitting_one_incident"] = [int(excluded_delta.min()),int(excluded_delta.max())]
        entry[str(k)] = rec
    return entry


def block_labels(root, ids):
    manifest = read(root/"manifests/split_manifest_v1.json")
    which = manifest["datasets"]["full"]["partitions"]["train"]["annotations_file"]
    assert which == "development/full/annotations/train.parquet"
    path = root/which
    assert sha256(path) == manifest["artifacts"][which]["sha256"]
    labels = pd.read_parquet(path, filters=[("event_idx",">=",int(ids[0])),
                                             ("event_idx","<=",int(ids[-1]))]).set_index("event_idx")
    assert labels.index.equals(ids)
    return labels[["label","incident_ids"]]


def evaluate(root, month, *, confirmation=False):
    results = {}
    for key in (("confirmation",) if confirmation else ("primary",*TRANSFER[month])):
        if confirmation:
            table = pd.read_parquet(OUT/f"{month}_{key}_confirmation.parquet")
        else:
            table = pd.read_parquet(OUT/f"{month}_{key}_controls.parquet")
            structural = pd.read_parquet(OUT/f"{month}_{key}_candidates.parquet")
            shared = ["timestamp","day","relation_id","action_id"]
            pd.testing.assert_frame_equal(table[shared],structural[shared])
            table = table.join(structural.drop(columns=shared))
        table = table.join(block_labels(root,table.index))
        assert table.index.is_unique and table.label.notna().all()
        comparisons = {"original":"original","history":"original","allocation":"original","joint":"history"}
        if confirmation:
            choice = read(RECORD/"partner_confirmation_choice.json")["choice"]
            comparisons = {k:v for k,v in comparisons.items() if k in ("original","history",choice)}
        corrections = (("clock",) if choice.endswith("_clock") else ()) if confirmation else ("clock","clock_lag")
        for correction in corrections:
            clock = pd.read_parquet(OUT/f"{month}_{key}_{correction}.parquet")
            assert clock.index.equals(table.index)
            for base in ("original","history"):
                arm = f"{base}_{correction}"
                if confirmation and arm != choice:
                    continue
                comparisons[arm] = base
                for step in STEPS:
                    # Negative compatibility logit is the baseline anomaly log-odds.
                    old = table[f"{base}_{step}"].to_numpy(dtype=float)
                    assert ((old>=0)&(old<=1)).all()
                    adjustment = clock.compatibility_ratio.to_numpy()
                    table[f"{arm}_{step}"] = np.where(adjustment==0, old, old/(old+(1-old)*np.exp(adjustment)))
        summary = {"n":len(table),"days":table.day.nunique(),"labels":int(table.label.sum()),
                   "membership":membership_sha256(table.index),"arms":{}}
        cases = table.loc[table.label.eq(1),["timestamp","action_id","incident_ids"]].copy()
        for arm,control in comparisons.items():
            summary["arms"][arm] = {}
            for step in STEPS:
                entry = budget_results(table,arm,control,step)
                summary["arms"][arm][str(step)] = entry
                cases[f"{arm}_{step}"] = ranks(table,table[f"{arm}_{step}"]).loc[cases.index]
        if not confirmation:
            summary["attribution"] = {}
            for arm,control in (("allocation","original"),("joint","history")):
                for step in STEPS:
                    result = budget_results(table,arm+"_permuted",control,step)
                    summary["attribution"][f"{arm}_{step}"] = result
            supported = (table.older_source_support>=8/64) & (table.older_dest_support>=8/64)
            concentrated = (table.older_source_share>=.9) & (table.older_dest_share>=.9) & supported
            same_structure = table.groupby(["day","action_id","allocation_class"]).label
            indistinguishable = (same_structure.transform("size") - same_structure.transform("sum")).ge(50)
            strata = np.select([~supported,concentrated],["insufficient","concentrated"],default="other_supported")
            summary["review_turnover"] = {}
            for arm,control in (("allocation","original"),("joint","history")):
                for step in STEPS:
                    before = ranks(table,table[f"{control}_{step}"]).le(50)
                    after = ranks(table,table[f"{arm}_{step}"]).le(50)
                    moved = {}
                    for change,mask in (("in",after & ~before),("out",before & ~after)):
                        grouped = table.loc[mask,["label"]].groupby(strata[mask]).label.agg(["size","sum"])
                        moved[change] = {k:dict(events=int(v["size"]),labels=int(v["sum"]))
                                         for k,v in grouped.to_dict("index").items()}
                    summary["review_turnover"][f"{arm}_{step}"] = moved
            for step in STEPS:
                miss = table.label.eq(1) & ranks(table,table[f"original_{step}"]).gt(50)
                summary.setdefault("misses_on_concentrated_pairs",{})[str(step)] = {
                    "misses":int(miss.sum()),"supported":int((miss & supported).sum()),
                    "concentrated":int((miss & concentrated).sum()),
                    "shared_allocation_and_action_with_50_background":int((miss & indistinguishable).sum())}
        cases.to_csv(OUT/f"{month}_{key}_labeled_ranks.csv")
        results[key]=summary
    suffix = "confirmation_results" if confirmation else "results"
    save(RECORD/f"{month}_partner_{suffix}.json",results)


def evaluate_repeat(month,root):
    result = {}
    blocks = ("primary",*TRANSFER[month],*(("confirmation",) if month=="july" else ()))
    for key in blocks:
        q = pd.read_parquet(OUT/f"{month}_{key}_seed43.parquet")
        q = q.join(block_labels(root,q.index))
        cases = q.loc[q.label.eq(1),["timestamp","action_id","incident_ids"]].copy()
        arms = {}
        for arm in ("original","history","allocation"):
            arms[arm] = {}
            for step in STEPS:
                arms[arm][str(step)] = budget_results(q,arm,"original",step)
                cases[f"{arm}_{step}"] = ranks(q,q[f"{arm}_{step}"]).loc[cases.index]
        cases.to_csv(OUT/f"{month}_{key}_seed43_label_ranks.csv")
        result[key] = dict(n=len(q),labels=len(cases),days=q.day.nunique(),
                           membership=membership_sha256(q.index),arms=arms)
    save(RECORD/f"{month}_partner_seed43_results.json",result)


def select():
    candidates = ("allocation","joint","original_clock","history_clock")
    books = {m:read(RECORD/f"{m}_partner_results.json") for m in TRANSFER}
    summary = {}
    for arm in candidates:
        deltas = {}
        for m,blocks in TRANSFER.items():
            for block in blocks:
                cells = books[m][block]["arms"][arm]
                deltas[m+"_"+block] = [sum(cells[str(s)][str(k)]["gained"]-cells[str(s)][str(k)]["lost"]
                                            for s in STEPS) for k in (50,100)]
        counts = [sum(v[0]>0 for v in deltas.values()), sum(v[0] for v in deltas.values()),
                  sum(v[1] for v in deltas.values())]
        summary[arm] = {"block_net_across_two_passes":deltas,"selection_tuple":counts}
    choice = max(candidates,key=lambda a:summary[a]["selection_tuple"])
    save(RECORD/"partner_confirmation_choice.json",{"choice":choice,"ranking":summary})
    return choice


def review_tables():
    """Build a single local budget table and exact changed-event ledger from verified ranks."""
    cells, changes = [], []
    primary = ("july","october")
    all_origins = ("may",*primary)
    sources = {
        "partner": ("partner_results", "labeled_ranks", primary),
        "confirmation": ("partner_confirmation_results", "labeled_ranks", ("july",)),
        "composition": ("edge_composition_results", "composition_label_ranks", all_origins),
        "attribution": ("edge_attribution_results", "attribution_label_ranks", all_origins),
        "seed43": ("partner_seed43_results", "seed43_label_ranks", primary),
        "twohop": ("twohop_factorial_results", "twohop_label_ranks", all_origins),
        "history32": ("history32_factorial_results", "history32_label_ranks", primary),
    }
    for family,(suffix,rank_file,months) in sources.items():
        for month in months:
            for key,block in read(RECORD/f"{month}_{suffix}.json").items():
                ledger = pd.read_csv(OUT/f"{month}_{key}_{rank_file}.csv",index_col="event_idx")
                for arm,steps in block["arms"].items():
                    control = "history" if arm in ("joint","composition","restricted","twohop_history",
                                                   "history32_timing") or arm.startswith("history_clock") else "original"
                    references = [control,"original"]
                    without_timing = {"joint":"allocation","twohop_history":"twohop",
                                      "history32_timing":"history32","history_clock":"original_clock",
                                      "history_clock_lag":"original_clock_lag"}.get(arm)
                    if without_timing in block["arms"]:
                        references.append(without_timing)
                    for step,values in steps.items():
                        after = ledger[f"{arm}_{step}"]
                        for k in (50,100):
                            z = values[str(k)]
                            new = after.le(k)
                            assert int(new.sum()) == z["hits"]
                            for reference in dict.fromkeys(references):
                                before = ledger[f"{reference}_{step}"]
                                old = before.le(k)
                                gained, lost = new & ~old, old & ~new
                                base = dict(family=family,seed=43 if family=="seed43" else 42,
                                            month=month,block=key,step=step,budget=k,model=arm,reference=reference)
                                cells.append(dict(**base,events=block["n"],labels=z["labels"],hits=z["hits"],
                                                  recall=z["recall"],gained=int(gained.sum()),lost=int(lost.sum()),
                                                  session=z["session"],device=z["device"],incidents=z["incidents"],
                                                  ap=values["ap"]))
                                for status,mask in (("gained",gained),("lost",lost)):
                                    if reference == control:
                                        assert sorted(ledger.index[mask]) == sorted(z[status+"_ids"])
                                    for event in ledger.index[mask]:
                                        changes.append(dict(**base,status=status,event_idx=event,
                                            timestamp=ledger.at[event,"timestamp"],action_id=ledger.at[event,"action_id"],
                                            incident_ids=ledger.at[event,"incident_ids"],
                                            reference_rank=before.at[event],candidate_rank=after.at[event]))
    pd.DataFrame(cells).to_csv(OUT/"review_performance.csv",index=False)
    pd.DataFrame(changes).to_csv(OUT/"review_changes.csv",index=False)


def structural_coverage():
    """Describe which misses any measured queue reached, without constructing a new model."""
    results = {}
    for month, block in (("july", "august"), ("october", "november")):
        prefix = f"{month}_{block}"
        cases = pd.read_csv(OUT/f"{prefix}_labeled_ranks.csv", index_col="event_idx")
        composition = pd.read_csv(OUT/f"{prefix}_composition_label_ranks.csv", index_col="event_idx")
        assert cases.index.equals(composition.index)
        cases = cases.join(composition[["composition_5", "composition_10"]])
        arms = ("original", "history", "joint", "allocation", "original_clock", "history_clock", "composition")
        best = cases[[f"{arm}_{step}" for arm in arms for step in STEPS]].min(axis=1)
        table = pd.read_parquet(OUT/f"{prefix}_candidates.parquet")
        assert cases.index.isin(table.index).all()
        deep = cases.index[best.gt(500)]
        labeled = table.index.isin(cases.index)
        dominant = (table.older_source_support.ge(8/64) & table.older_dest_support.ge(8/64)
                    & table.older_source_share.ge(.90) & table.older_dest_share.ge(.90))
        results[block] = {
            "arms": arms, "passes": STEPS, "labels": len(cases),
            "labels_in_any_queue": {str(k): int(best.le(k).sum()) for k in (50, 100)},
            "labels_deeper_than_500_in_every_queue": int(best.gt(500).sum()),
            "device_among_labels_deeper_than_500": int(table.loc[deep, "relation_id"].eq(1).sum()),
            "unlabeled_events": int((~labeled).sum()),
            "unlabeled_events_on_dominant_pair": int((~labeled & dominant).sum()),
            "labeled_events_on_dominant_pair": int((labeled & dominant).sum()),
        }
    save(RECORD/"partner_structural_coverage.json", results)


def structural_fit_cost():
    """Charge each new fit and shared-runner scoring job once, excluding reused runs."""
    candidates = {
        "july": ("allocation","joint","composition","allocation_seed43","history_seed43",
                 "twohop_history","history32","history32_timing"),
        "october": ("allocation","joint","composition","allocation_seed43","history_seed43",
                    "twohop_history","history32","history32_timing"),
        "may": ("history","composition","twohop","twohop_history"),
    }
    rows = []
    for month, arms in candidates.items():
        for arm in arms:
            source = OUT/f"{month}_{arm}"
            study, summary = read(source/"study.json"), read(source/"summary.json")
            assert study["study_id"] == summary["study_id"] and summary["complete"]
            fit, = [v for v in summary["jobs"].values() if v["stage"] == "fit"]
            scoring = [v for v in summary["jobs"].values() if v["stage"] == "score"]
            assert fit["status"] == "complete" and all(v["status"]=="complete" for v in scoring)
            rows.append(dict(month=month,model=arm,seed=fit["seed"],study_id=study["study_id"],
                             attempts=summary["attempt_count"],reserved_seconds=summary["reserved_seconds"],
                             fit_seconds=fit["elapsed_seconds"],
                             scoring_seconds=sum(v["elapsed_seconds"] for v in scoring),
                             fit_peak_process_mb=fit["resources"]["sampled_peak_process_ram_mb"]))
    save(RECORD/"structural_fit_cost.json", dict(fits=len(rows),models=rows,
         total_fit_seconds=sum(r["fit_seconds"] for r in rows),
         total_scoring_seconds=sum(r["scoring_seconds"] for r in rows)))


def retrieval_repeat_choice():
    records, qualifying = {}, []
    for arm, family in (("twohop_history","twohop"), ("history32","history32"),
                        ("history32_timing","history32")):
        periods, gains, net100, losses = {}, [], 0, 0
        for month, block in (("july","august"),("october","november")):
            cells = read(RECORD/f"{month}_{family}_factorial_results.json")[block]["arms"][arm]
            delta = []
            for step in ("5","10"):
                at50, at100 = cells[step]["50"], cells[step]["100"]
                delta.append(at50["gained"]-at50["lost"])
                net100 += at100["gained"]-at100["lost"]
                losses += at50["lost"]
            periods[block] = sum(delta)
            gains.extend(delta)
        eligible = min(periods.values()) > 0 and sum(v >= 0 for v in gains) >= 3 and net100 >= 0
        records[arm] = dict(eligible=eligible,top50_changes=gains,top50_by_period=periods,
                            net_top100=net100,top50_losses=losses)
        if eligible:
            qualifying.append((arm,(min(periods.values()),sum(gains),-losses)))
    choice = max(qualifying,key=lambda row:row[1])[0] if qualifying else None
    save(RECORD/"retrieval_repeat_choice.json",dict(candidates=records,choice=choice))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation",choices=("controls","candidates","evaluate","select","confirm","summarize","seed43"))
    parser.add_argument("root",type=Path)
    parser.add_argument("month",choices=TRANSFER)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.operation=="seed43":
        score(args.month,args.root,"seed43")
        evaluate_repeat(args.month,args.root)
    elif args.operation=="summarize":
        review_tables()
        structural_coverage()
        structural_fit_cost()
        retrieval_repeat_choice()
    elif args.operation=="select":
        print(select())
    elif args.operation=="confirm":
        assert args.month == "july"
        score(args.month,args.root,"confirmation",confirmation=True)
        evaluate(args.root,args.month,confirmation=True)
    elif args.operation=="evaluate":
        evaluate(args.root,args.month)
    else:
        score(args.month,args.root,args.operation)

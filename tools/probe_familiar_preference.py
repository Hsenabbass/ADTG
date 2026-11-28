"""Test how much an actor's historical destination shares add to frozen one-hop scores."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from src.data.loaders import load_annotations, load_events
from src.data.pipeline import membership_sha256, sha256
from src.eval.study_splits import load_study_frames, partition_facts
from src.models.balanced_timing import bounded_order
from src.models.one_hop import OneHopReplay
from src.models.one_hop_training import OneHopDetector
from tests.test_history_and_contrasts import partitions, row
from tools.balanced_timing_trial import save
from tools.compare_action_surprise import ACTIONS, read
from tools.evaluate_balanced_timing import reference_table
from tools.preservation_review import metric, ranks
from tools.probe_structural_peers import NAMES, RECORD, SNAPSHOT

OUT = Path("local_outputs/familiar_preference")
KEYS = ["src_id", "relation_id", "dst_id"]


def frozen(month):
    archive = read(SNAPSHOT/"manifest.json")["checkpoints"]
    result = {}
    for step in (5, 10):
        path = SNAPSHOT/month/f"checkpoint_{step}.pt"
        assert sha256(path) == archive[f"{month}/{path.name}"]
        result[step] = OneHopDetector.restore(torch.load(path, weights_only=True, map_location="cpu"))
    return result


def fixture(rel, reverse, replica):
    """The older pair counts change while both recent within-scope suffixes stay identical."""
    rng = np.random.default_rng(131 + replica)
    actor, foil = rng.choice(100, 2, replace=False).tolist()
    a, b = rng.choice(100, 2, replace=False).tolist()
    usual, rare = (b, a) if reverse else (a, b)
    t = (80+replica)*86400 + 12*3600
    rows = []
    for days in range(5, 16):
        for u, d in [(actor, usual), (foil, rare)]:
            rows.append(row(t-days*86400, u, d, 2*rel, split="warmup"))
    for j in range(16):
        for u in (actor, foil):
            for d in (a, b):
                rows.append(row(t-2*86400-j*60, u, d, 2*rel, split="warmup"))
    warm, train, _ = partitions([*rows,row(t,actor,a,2*rel)])
    return warm,train,b


@torch.inference_mode()
def controlled():
    report = {}
    for month in ("july", "october"):
        for step, detector in frozen(month).items():
            cases = []
            for rel in (0, 1):
                for flip in (False, True):
                    for replica in range(4):
                        warm, train, alternative = fixture(rel, flip, replica)
                        replay = OneHopReplay(warm, train, config=detector.history)
                        replay.categories = detector.model.vocabularies
                        replay._seek(len(warm))
                        event = replay.next_group()[0]
                        inputs = [replay.build(event), replay._build(replace(event,computer=alternative))]
                        feat = detector.model.features(inputs)
                        logits = detector.model(inputs).tolist()
                        dates = warm[warm.src_id.eq(event.user)].groupby("dst_id").timestamp.agg(
                            lambda x:x.dt.normalize().nunique())
                        assert sorted(dates.tolist()) == [1,12]
                        cases.append(dict(relation=NAMES[rel],reverse=flip,replica=replica,
                            equal_input=inputs[0].visible()==inputs[1].visible(),
                            equal_features=torch.equal(feat[0],feat[1]),
                            preferred_margin=(logits[1]-logits[0]) if flip else (logits[0]-logits[1])))
            report[f"{month}_{step}"] = cases
    return report


def day_evidence(past, target, day, days=28):
    """Use only completed past dates. Return a row and any informative alternatives per choice."""
    prefix = past[(past.timestamp >= day-pd.Timedelta(days=days)) & (past.timestamp < day)]
    unique = prefix[KEYS].assign(day=prefix.timestamp.dt.normalize()).drop_duplicates()
    pairs = unique.groupby(KEYS).day.agg(["size","max"])
    active_days = unique.groupby(KEYS[:2]).day.nunique()
    pop = unique.groupby(["relation_id","dst_id"]).src_id.nunique().to_dict()
    groups = {key:group.droplevel([0,1]) for key,group in pairs.groupby(level=[0,1])}
    choices = []
    for u,rel,d in target[KEYS].drop_duplicates().itertuples(index=False,name=None):
        key = (u,rel)
        profile = groups.get(key)
        n_active = int(active_days.get(key,0))
        selected = int(profile.at[d,"size"]) if profile is not None and d in profile.index else 0
        n_dest = len(profile) if profile is not None else 0
        eligible = selected>0 and n_dest>=2 and n_active>=5
        total = int(profile["size"].sum()) if profile is not None else 0
        most = least = 0
        alternatives = []
        if eligible:
            recency = (day-profile.at[d,"max"]).days.bit_length()
            degree = int(pop[rel,d]).bit_length()
            other = profile.drop(index=d)
            most,least = int(other["size"].max()),int(other["size"].min())
            for alt,n,last in other.itertuples(name=None):
                if abs(n-selected)>=3 and 5*abs(n-selected)>=total:
                    matched = (int(pop[rel,alt]).bit_length()==degree and
                               (day-last).days.bit_length()==recency)
                    alternatives.append((int(alt),int(n),matched))
        weak = eligible and most-selected>=3 and 5*(most-selected)>=total
        strong = eligible and selected-least>=3 and 5*(selected-least)>=total
        ratio = (most+.5)/(selected+.5) if weak else 0.
        choices.append(dict(src_id=u,relation_id=rel,dst_id=d,active_days=n_active,
            partners=n_dest,selected_days=selected,total_pair_days=total,eligible=eligible,
            below_alternative=weak,above_alternative=strong,ratio=ratio,alternatives=alternatives))
    return target.merge(pd.DataFrame(choices), on=KEYS,how="left",validate="many_to_one",sort=False)


def coverage(table):
    groups = {}
    for rel, group in table.groupby("relation_id"):
        any_diff = group.below_alternative | group.above_alternative
        groups[NAMES[rel]] = dict(events=len(group), eligible=int(group.eligible.sum()),
            meaningful=int(any_diff.sum()), chose_less_favored=int(group.below_alternative.sum()),
            chose_more_favored=int(group.above_alternative.sum()), strong=int(group.ratio.gt(4).sum()),
            matched=int(group.alternatives.map(lambda options:any(opt[2] for opt in options)).sum()))
    return groups


@torch.inference_mode()
def natural(frames,window,table):
    """Draw targets uniformly per relation and then one informative alternative uniformly per target."""
    rng = np.random.default_rng(42)
    samples = {}
    for stratum,matched in (("meaningful",False),("matched",True)):
        tmp = {}
        for rel,g in table.groupby("relation_id"):
            options = g.alternatives.map(lambda choices:[x for x in choices if not matched or x[2]])
            idx = options.index[options.map(bool)]
            for i in rng.choice(idx,min(512,len(idx)),replace=False):
                pool = options.at[i]
                tmp[i] = pool[rng.integers(len(pool))]
        samples[stratum] = tmp
    detectors = frozen(window)
    replay = OneHopReplay(**frames,config=detectors[5].history)
    assert all(replay.categories==d.model.vocabularies for d in detectors.values())
    replay._seek(int(table.index[0]))
    records = []
    while batch:=replay.next_group():
        for event in batch:
            idx = event.event_idx
            for kind,picks in samples.items():
                if idx not in picks:
                    continue
                alt,n,_ = picks[idx]
                inputs = [replay.build(event),replay._build(replace(event,computer=alt))]
                sign = int(np.sign(table.at[idx,"selected_days"]-n))
                for step,detector in detectors.items():
                    logits = detector.model(inputs)
                    assert abs(torch.sigmoid(-logits[0]).item()-table.at[idx,f"original_{step}"])<1e-5
                    margin = float(logits[0]-logits[1])
                    records.append(dict(event_idx=idx,kind=kind,relation=NAMES[event.relation],step=step,
                        historical_prefers_observed=sign>0,baseline_observed_win=win(margin),
                        baseline_prefers_historical=win(sign*margin),alternative=alt))
        replay.commit()
    data = pd.DataFrame(records)
    data.to_csv(OUT/f"{window}_pairs.csv",index=False)
    return {f"{kind}_{rel}_{step}":dict(targets=len(g),observed_more_frequent=float(g.historical_prefers_observed.mean()),
            baseline_prefers_observed=float(g.baseline_observed_win.mean()),
            baseline_prefers_more_frequent=float(g.baseline_prefers_historical.mean()))
            for (kind,rel,step),g in data.groupby(["kind","relation","step"])}


def win(margin):
    return .5 if abs(margin)<=1e-5 else float(margin>0)


def window_trial(root,window):
    if window in ("july","october"):
        table = reference_table(root,window)
        frames = load_study_frames(root,"full","train_200k_"+window,include_validation=True)
        assert partition_facts(frames["val"])==read(SNAPSHOT/window/"study.json")["execution"]["partitions"]["val"]
        history = pd.concat([f[KEYS+["timestamp"]] for f in frames.values()],ignore_index=True)
    else:
        folder = Path("local_outputs")
        file = ("temporal_factorial/confirmation_scores.parquet" if window=="october_week"
                else "balanced_timing/reserved_frozen_scores.parquet")
        table = pd.read_parquet(folder/file)
        table["day"] = table.timestamp.dt.normalize()
        base = load_events(root,"train")
        canonical = base.set_index("event_idx").loc[table.index]
        for key in ("raw_id","timestamp","src_id","relation_id"):
            assert np.array_equal(table[key],canonical[key])
        table["dst_id"] = canonical.dst_id
        history = base[KEYS+["timestamp"]]
        assert membership_sha256(table.index)==(read(RECORD/"temporal_factorial_confirmation.json")["partition"]
            if window=="october_week" else read(Path("local_outputs/balanced_timing/reserved_membership.json")))["membership_sha256"]
    first = history.timestamp.searchsorted(table.day.min()-pd.Timedelta(days=28))
    end = history.timestamp.searchsorted(table.day.max())
    history = history.iloc[first:end]
    blocks = [day_evidence(history,g.reset_index(),day) for day,g in table.groupby("day",sort=False)]
    t = pd.concat(blocks).set_index("event_idx")
    assert t.index.equals(table.index)
    report = dict(coverage=coverage(t), events=len(t),membership_sha256=membership_sha256(t.index))
    if window in ("july","october"):
        report["paired_comparisons"] = natural(frames,window,t)
    aligned = t.ratio.to_numpy()
    shuffled = aligned.copy()
    rng = np.random.default_rng(42)
    for ix in t.groupby(["day","relation_id"]).indices.values():
        pool = ix[t.eligible.to_numpy()[ix]]
        shuffled[pool] = rng.permutation(aligned[pool])
    orders = {}
    for step in (5,10):
        col = f"original_{step}"
        frozen_rank = ranks(t,t[col])
        for mode,evidence in (("aligned",aligned),("shuffled",shuffled),
                              ("uncapped",aligned),("uncapped_shuffled",shuffled)):
            queue = np.empty(len(t),int)
            scores = np.empty(len(t))
            for ix in t.groupby("day").indices.values():
                base = ix[np.argsort(frozen_rank.to_numpy()[ix])]
                if mode.startswith("uncapped"):
                    priority = np.where(evidence[base]>4,evidence[base],0.)
                    new = base[np.argsort(-priority,kind="stable")]
                else:
                    new = bounded_order(base,evidence,4,limit=3)
                assert np.array_equal(np.sort(new),np.sort(base))
                queue[new] = np.arange(1,len(new)+1)
                scores[new] = t[col].to_numpy()[base]
            order = pd.Series(queue,index=t.index)
            if not mode.startswith("uncapped"):
                assert (order-frozen_rank).max()<=3
            orders[step,mode] = (frozen_rank,order,scores)
    # Inspect incident annotations only after all ranks are fixed.
    labels = load_annotations(root,"train").set_index("event_idx").loc[t.index]
    assert labels.index.equals(t.index)
    t = t.join(labels[["label","incident_ids"]])
    positive = t.label.eq(1)
    report.update(labels=int(positive.sum()),eligible_labels=int((positive&t.eligible).sum()),
                  strong_labels=int((positive & t.ratio.gt(4)).sum()),rankings={})
    ledger = t.loc[positive,["raw_id","timestamp","action_id","incident_ids","selected_days","total_pair_days","ratio"]].copy()
    ledger["incident_ids"] = ledger.incident_ids.map(",".join)
    changes = []
    for (step,mode),(base,order,scores) in orders.items():
        point = report["rankings"][f"{mode}_{step}"] = dict(
            ap=float(average_precision_score(t.label,scores)),baseline_ap=float(average_precision_score(t.label,t[f"original_{step}"])),budgets={})
        ledger[f"baseline_{step}"] = base
        ledger[f"{mode}_{step}"] = order
        for k in (50,100):
            point["budgets"][k]=metric(t,base,order,k)
            for i in t.index[positive & (base.le(k)!=order.le(k))]:
                changes.append(dict(step=step,mode=mode,budget=k,event_idx=i,raw_id=t.at[i,"raw_id"],
                    timestamp=str(t.at[i,"timestamp"]),action=ACTIONS[t.at[i,"action_id"]],
                    incidents=ledger.at[i,"incident_ids"],baseline_rank=int(base[i]),rank=int(order[i]),
                    change="gained" if order[i]<=k else "lost"))
    ledger.to_csv(OUT/f"{window}_label_ranks.csv")
    pd.DataFrame(changes,columns=["step","mode","budget","event_idx","raw_id","timestamp","action","incidents","baseline_rank","rank","change"]).to_csv(
        OUT/f"{window}_changes.csv",index=False)
    return report


def sensitivity(root,window):
    """Check dependence on reference length and independently scan recorded date counts."""
    frames = load_study_frames(root,"full",f"train_200k_{window}",include_validation=True)
    history = pd.concat([f[KEYS+["timestamp"]] for f in frames.values()],ignore_index=True)
    targets = frames["val"][KEYS+["event_idx","timestamp"]].copy()
    targets["day"] = targets.timestamp.dt.normalize()
    history = history[history.timestamp.ge(targets.day.min()-pd.Timedelta(days=84))]
    ledger = pd.read_csv(OUT/f"{window}_label_ranks.csv",index_col="event_idx")
    result = {}
    for days in (28,84):
        t = pd.concat([day_evidence(history,g,day,days=days) for day,g in targets.groupby("day")]).set_index("event_idx")
        assert np.array_equal(t.index,targets.event_idx)
        picks = set(np.linspace(0,len(t)-1,20,dtype=int))
        if t.below_alternative.any():
            picks.add(int(np.where(t.below_alternative)[0][0]))
        for pos in picks:
            x = t.iloc[pos]
            prefix = history[(history.timestamp < x.day) & (history.timestamp >= x.day-pd.Timedelta(days=days))
                             & history.src_id.eq(x.src_id) & history.relation_id.eq(x.relation_id)]
            distinct = set(zip(prefix.dst_id,prefix.timestamp.dt.normalize()))
            assert len(distinct)==x.total_pair_days
            assert sum(d==x.dst_id for d,_ in distinct)==x.selected_days
            assert len(set(d for _,d in distinct))==x.active_days
        result[days] = dict(coverage=coverage(t),oracle_events=len(picks))
        if days==28:
            assert result[days]["coverage"]==read(RECORD/f"{window}_destination_preference.json")["coverage"]
            info = t.loc[ledger.index]
            np.testing.assert_array_equal(info.ratio,ledger.ratio)
            reason = np.select([info.selected_days.eq(0),info.partners.lt(2),info.active_days.lt(5)],
                               ["no_recent_tie","sole_destination","few_actor_days"],default="eligible")
            result[days]["label_support"] = pd.Series(reason).value_counts().to_dict()
            result[days]["strong_label_positions"] = []
            for idx in info.index[info.ratio.gt(4)]:
                x = info.loc[idx]
                daily = t[t.day.eq(x.day)]
                result[days]["strong_label_positions"].append(dict(
                    stronger=int(daily.ratio.gt(x.ratio).sum()),equal=int(daily.ratio.eq(x.ratio).sum()),
                    choice_days=int(x.selected_days),all_pair_days=int(x.total_pair_days)))
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("window",choices=["controlled","july","october","october_week","reserved"])
    parser.add_argument("--prepared-root",type=Path)
    parser.add_argument("--sensitivity",action="store_true")
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    if args.sensitivity:
        if args.window not in ("july","october"):
            parser.error("Sensitivity uses one of the original two development blocks")
        save(RECORD/f"{args.window}_destination_preference_sensitivity.json",sensitivity(args.prepared_root,args.window))
    else:
        result=controlled() if args.window=="controlled" else window_trial(args.prepared_root,args.window)
        save(RECORD/f"{args.window}_destination_preference.json",result)

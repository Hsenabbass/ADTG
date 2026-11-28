"""Label-free structural visibility and peer-support coverage on the saved M6 windows."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch

from src.data.pipeline import sha256
from src.eval.study_splits import load_study_frames, partition_facts
from src.models.one_hop import OneHopReplay
from src.models.one_hop_training import OneHopDetector
from tests.test_history_and_contrasts import partitions, row


SNAPSHOT = Path("local_outputs/snapshots/r_on_before_login_hour")
RECORD = Path("verification/issue38_preservation")
OUT = Path("local_outputs/structural_peer_diagnostic")
KEYS = ["src_id","dst_id","relation_id"]
NAMES = ("session","device")


class PeerGraph:
    """One relation's graph before the current day. Count actors once, irrespective of volume."""

    def __init__(self, observations, min_days=2):
        self.users = defaultdict(set)
        self.anchors = defaultdict(set)
        self.volume = Counter()
        self.strict = defaultdict(list)
        self.loose = defaultdict(list)
        edges = observations.groupby(["src_id","dst_id"]).day.agg(["size","nunique"])
        for (u,d), count, days in edges.itertuples():
            self.users[d].add(u)
            self.volume[d] += count
            if days >= min_days:
                self.anchors[u].add(d)
        for d, users in self.users.items():
            volume = self.volume[d].bit_length()
            self.strict[len(users),volume].append(d)
            self.loose[len(users).bit_length(),volume].append(d)

    def peers(self,u,excluded):
        peers = set()
        for anchor in self.anchors.get(u, ()):
            if anchor not in excluded:
                peers.update(self.users[anchor])
        peers.discard(u)
        return peers

    def compare(self,u,d,other):
        peers = self.peers(u,(d,other))
        left = len(peers & self.users.get(d,set()))
        right = len(peers & self.users.get(other,set()))
        return len(peers), left, right

    def screen(self,u,d,counts,rel,loose, detail=None):
        n = counts.get((u,d,rel),0)
        users = len(self.users.get(d,()))
        if not users:
            return (0,0,0,0,0)
        vol = self.volume[d].bit_length()
        choices = self.loose[users.bit_length(),vol] if loose else self.strict[users,vol]
        matches = supported = different = meaningful = favors_actual = 0
        for other in choices:
            if other == d:
                continue
            direct = counts.get((u,other,rel),0)
            if bool(n) != bool(direct) or (not loose and n.bit_length()!=direct.bit_length()):
                continue
            matches += 1
            size, left, right = self.compare(u,d,other)
            supported += size >= 3
            diff = abs(left-right)
            different += diff>0
            if size>=3 and diff>=2 and 10*diff>=size:
                meaningful += 1
                favors_actual += left>right
                if detail is not None:
                    detail.append((other,size,left,right))
        return matches,supported,different,meaningful,favors_actual


def fixture(familiar, flip, replica, rel, direct_control=False):
    # Both candidate machines have exactly four non-focal users at identical times.
    rng = np.random.default_rng(500+replica)
    actor,*others = rng.permutation(np.arange(10,19)).tolist()
    anchor,far,d,e = rng.permutation(np.arange(100,104)).tolist()
    act = 2*rel
    cutoff = (40+replica)*86400 + 12*3600
    history = []
    for back in (2,4,6):
        for i,v in enumerate(others):
            pc = anchor if i<4 else far
            history.append(row(cutoff-back*86400-90, v,pc,act,split="warmup"))
            choice = d if (i<4) != flip else e
            history.append(row(cutoff-back*86400-60,v,choice,act,split="warmup"))
        history.append(row(cutoff-back*86400-75,actor,anchor,act,split="warmup"))
    if familiar:
        history.append(row(cutoff-5*86400,actor,d,act,split="warmup"))
        if not direct_control:
            history.append(row(cutoff-5*86400,actor,e,act,split="warmup"))
    warm,train,_ = partitions([*history,row(cutoff,actor,d,act)])
    graph = PeerGraph(warm.assign(day=warm.timestamp.dt.normalize()))
    peers, a, b = graph.compare(actor,d,e)
    assert (peers,a,b)==((4,0,4) if flip else (4,4,0))
    return warm,train,e


@torch.inference_mode()
def controlled():
    manifest=json.loads((SNAPSHOT/"manifest.json").read_text())
    report={}
    for month in ("july","october"):
        for step in (5,10):
            path = SNAPSHOT/month/f"checkpoint_{step}.pt"
            assert sha256(path)==manifest["checkpoints"][str(path.relative_to(SNAPSHOT))]
            detector = OneHopDetector.restore(torch.load(path,weights_only=True,map_location="cpu"))
            cases=[]
            for rel in range(2):
                for familiar in (False,True):
                    for flip in (False,True):
                        for replica in range(4):
                            warm,train,other=fixture(familiar,flip,replica,rel)
                            replay=OneHopReplay(warm,train,config=detector.history)
                            replay.categories=detector.model.vocabularies
                            replay._seek(len(warm))
                            event=replay.next_group()[0]
                            items=[replay.build(event),replay._build(replace(event,computer=other))]
                            same=items[0].visible()==items[1].visible()
                            projected=detector.model.features(items)
                            scores=detector.model(items).tolist()
                            cases.append(dict(relation=NAMES[rel],familiar=familiar,flipped=flip,
                                replica=replica,visible_equal=same, features_equal=torch.equal(projected[0],projected[1]),
                                peer_supported_logit_margin=(scores[1]-scores[0]) if flip else (scores[0]-scores[1])))
            warm,train,other=fixture(True,False,0,0,direct_control=True)
            replay=OneHopReplay(warm,train,config=detector.history)
            replay.categories=detector.model.vocabularies
            replay._seek(len(warm))
            event=replay.next_group()[0]
            items=[replay.build(event),replay._build(replace(event,computer=other))]
            control=detector.model(items).tolist()
            assert items[0].visible()!=items[1].visible()
            report[f"{month}_{step}"]=dict(cases=cases,direct_edge_control_margin=control[0]-control[1],
                                            checkpoint_sha256=sha256(path))
    return report


def describe(group):
    result=dict(events=len(group),unique_pairs=len(group[KEYS[:2]].drop_duplicates()),
                has_other_anchor=int(group.anchor.sum()),any_peers=int(group.peers.gt(0).sum()),
                three_peers=int(group.peers.ge(3).sum()),observed_positive=int(group.peer_users.gt(0).sum()),
                observed_positive_supported=int((group.peers.ge(3)&group.peer_users.gt(0)).sum()))
    for kind in ("strict","loose","one_use"):
        n=group[kind+"_matches"]
        good=group[kind+"_meaningful"]
        high=group[kind+"_higher"]
        result[kind]=dict(comparable=int(n.gt(0).sum()),supported=int(group[kind+"_supported"].gt(0).sum()),
            nonzero=int(group[kind+"_different"].gt(0).sum()),meaningful=int(good.gt(0).sum()),
            distinct_meaningful_actors=int(group.loc[good.gt(0),"src_id"].nunique()),
            distinct_meaningful_pairs=len(group.loc[good.gt(0),KEYS[:2]].drop_duplicates()),
            uniform_meaningful_rate=float(good.div(n.where(n.gt(0))).fillna(0).mean()),
            uniform_actual_higher_rate=float(high.div(n.where(n.gt(0))).fillna(0).mean()))
    return result


@torch.inference_mode()
def real_scores(month,frames,detail):
    """Score every strict meaningful contrast at both frozen passes, weighting each target equally."""
    models={}
    saved_scores={}
    archive=json.loads((SNAPSHOT/"manifest.json").read_text())
    folder=Path(f"local_outputs/m6_62_200k_10pass_{month}_2026-11-27")
    jobs=json.loads((folder/"summary.json").read_text())["jobs"].values()
    for step in (5,10):
        path=SNAPSHOT/month/f"checkpoint_{step}.pt"
        expected=archive["checkpoints"][f"{month}/{path.name}"]
        assert sha256(path)==expected
        detector=OneHopDetector.restore(torch.load(path,weights_only=True,map_location="cpu"))
        models[step]=detector.model
        job,=[j for j in jobs if j["stage"]=="score" and j["step"]==step and j["checkpoint_sha256"]==expected]
        path=folder/job["attempt"]/"predictions.parquet"
        assert sha256(path)==job["artifacts"]["predictions.parquet"]
        saved_scores[step]=pd.read_parquet(path).set_index("event_idx").score
    replay=OneHopReplay(**frames,config=detector.history)
    assert replay.categories==detector.model.vocabularies
    groups=detail.groupby("event_idx").indices
    differences={step:np.zeros(len(detail)) for step in models}
    errors={step:[] for step in models}
    replay._seek(int(frames["val"].event_idx.iloc[0]))
    while batch:=replay.next_group():
        for event in batch:
            loc=groups.get(event.event_idx)
            if loc is None:
                continue
            observed=replay.build(event)
            inputs=[observed]+[replay._build(replace(event,computer=int(d))) for d in detail.alternative.iloc[loc]]
            for step,model in models.items():
                logits=model(inputs)
                differences[step][loc]=(logits[0]-logits[1:]).numpy()
                errors[step].append(abs(torch.sigmoid(-logits[0]).item()-saved_scores[step].at[event.event_idx]))
        replay.commit()
    result={}
    for step,margins in differences.items():
        assert len(errors[step])==len(groups) and max(errors[step])<1e-5
        aligned=margins*np.sign(detail.actual_users-detail.alternative_users)
        def win(values):
            weights=np.where(np.abs(values)<=1e-5,.5,np.asarray(values)>0)
            return float(pd.Series(weights).groupby(detail.event_idx).mean().mean())
        result[step]=dict(targets=len(groups),pairs=len(detail),actual_win_rate=win(margins),
            peer_supported_win_rate=win(aligned),max_saved_score_error=max(errors[step]))
        detail[f"actual_logit_margin_{step}"]=margins
    return result


def check_prefix_examples(all_rows, data):
    """Recompute single-event and matched-case facts from raw preceding rows."""
    picks = []
    for _,group in data.groupby(["relation","familiar"]):
        picks.extend(group.iloc[np.linspace(0,len(group)-1,3,dtype=int)].event_idx)
    picks.extend(data.loc[data.strict_meaningful.gt(0),"event_idx"].head(3))
    checked = data.set_index("event_idx")
    events = all_rows.set_index("event_idx")
    for idx in sorted(set(picks)):
        target = events.loc[idx]
        observed = checked.loc[idx]
        day = target.timestamp.normalize()
        source = all_rows.loc[all_rows.relation_id.eq(target.relation_id)]
        window = source.loc[source.timestamp.ge(day-pd.Timedelta(days=28)) & source.timestamp.lt(day)]
        direct = source.loc[source.src_id.eq(target.src_id) & source.timestamp.lt(target.timestamp)].dst_id.value_counts()
        actors = window.groupby("dst_id").src_id.agg(set).to_dict()
        volume = window.dst_id.value_counts().to_dict()
        activity = window.loc[window.src_id.eq(target.src_id)]
        anchor_days = activity.groupby("dst_id").timestamp.agg(lambda x:x.dt.normalize().nunique())
        anchors = set(anchor_days.index[anchor_days>=2])
        actual = target.dst_id
        def peer_set(excluded):
            return set().union(*(actors[d] for d in anchors-excluded))-{target.src_id}
        peers = peer_set({actual})
        assert observed.peers==len(peers) and observed.peer_users==len(peers & actors.get(actual,set()))
        seen = int(direct.get(actual,0))
        assert observed.familiar==(seen>0)
        matches = meaningful = 0
        for d in actors:
            if d==actual or len(actors[d])!=len(actors.get(actual,set())):
                continue
            if volume[d].bit_length()!=volume[actual].bit_length() or int(direct.get(d,0)).bit_length()!=seen.bit_length():
                continue
            matches += 1
            pool = peer_set({d,actual})
            difference = abs(len(pool & actors[d])-len(pool & actors[actual]))
            meaningful += len(pool)>=3 and difference>=2 and difference/len(pool)>=.1
        assert (observed.strict_matches,observed.strict_meaningful)==(matches,meaningful)
    return len(set(picks))


def coverage(root,month):
    frames=load_study_frames(root,"full","train_200k_"+month,include_validation=True)
    facts={k:partition_facts(f) for k,f in frames.items()}
    assert facts==json.loads((SNAPSHOT/month/"study.json").read_text())["execution"]["partitions"]
    keep=["event_idx","timestamp",*KEYS]
    all_rows=pd.concat([f[keep] for f in frames.values()],ignore_index=True)
    validation=frames["val"][keep]
    counts=Counter(all_rows.iloc[:len(all_rows)-len(validation)].groupby(KEYS).size().to_dict())
    records=[]
    comparisons=[]
    for day, target in validation.groupby(validation.timestamp.dt.normalize()):
        first,last=all_rows.timestamp.searchsorted([day-pd.Timedelta(days=28),day])
        older=all_rows.iloc[first:last].copy()
        older["day"]=older.timestamp.dt.normalize()
        graphs=[PeerGraph(older.loc[older.relation_id.eq(rel)]) for rel in range(2)]
        one_use=[PeerGraph(older.loc[older.relation_id.eq(rel)],min_days=1) for rel in range(2)]
        for _,batch in target.groupby("timestamp",sort=False):
            pending=[]
            for idx,_,u,d,rel in batch.itertuples(index=False,name=None):
                graph=graphs[rel]
                peers=graph.peers(u,(d,))
                row_data=dict(event_idx=idx,src_id=u,dst_id=d,relation=NAMES[rel],
                    familiar=counts.get((u,d,rel),0)>0,anchor=bool(graph.anchors.get(u,set())-{d}),
                    peers=len(peers),peer_users=len(peers & graph.users.get(d,set())))
                details=[]
                for kind, network in (("strict",graph),("loose",graph),("one_use",one_use[rel])):
                    stats=network.screen(u,d,counts,rel,kind=="loose",details if kind=="strict" else None)
                    for name,value in zip(("matches","supported","different","meaningful","higher"),stats,strict=True):
                        row_data[f"{kind}_{name}"]=value
                comparisons.extend((idx,*x) for x in details)
                records.append(row_data)
                pending.append((u,d,rel))
            counts.update(pending)
    data=pd.DataFrame(records)
    assert np.array_equal(data.event_idx,validation.event_idx)
    OUT.mkdir(parents=True,exist_ok=True)
    data.to_parquet(OUT/f"{month}_coverage.parquet",index=False)
    detail=pd.DataFrame(comparisons,columns=["event_idx","alternative","peers","actual_users","alternative_users"])
    replay_results=real_scores(month,frames,detail) if len(detail) else {}
    detail.to_parquet(OUT/f"{month}_meaningful_pairs.parquet",index=False)
    return dict(membership=facts["val"], prefix_oracle_events=check_prefix_examples(all_rows,data),
                overall=describe(data), real_scores=replay_results,
                relations={r:describe(g) for r,g in data.groupby("relation")},
                strata={f"{r}_{'familiar' if f else 'new'}":describe(g)
                        for (r,f),g in data.groupby(["relation","familiar"])})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["controlled","july","october"])
    parser.add_argument("--prepared-root",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    result=controlled() if args.stage=="controlled" else coverage(args.prepared_root,args.stage)
    (RECORD/f"{args.stage}_structural_peers.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")

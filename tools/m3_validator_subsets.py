"""Replay the recorded neighbor and eight-centroid review on the first half of native test streams."""
import argparse
import json
import hashlib
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score, average_precision_score
from threadpoolctl import threadpool_limits

from file_context import DAY, sha256
from file_context_baselines import dump, selected_queue
from m2_validator_arrival import Neighborhood
from m2_validator_graph_review import available_review
from m2_validator_neighbors import transform_coordinates
from m2_validator_review import calibrated
from m2_validator_transitions import conditional, predecessor
from run_m2_preprocessing import ROOT, FEATURE_BATCH, require_run_path


def score(features, training, first, cut, stop, time, relation, source, target, groups, ticks, tie, digest, *, seed=42):
    fitting = np.concatenate([features(training[i:i+FEATURE_BATCH]) for i in range(0,len(training),FEATURE_BATCH)])
    state = np.empty(len(time)-first, dtype=int)
    distance = np.empty(len(time)-cut)
    models = {}
    for group in np.unique(relation[first:]):
        mask = relation[training] == group
        rows = fitting[mask] if mask.sum() >= 128 else fitting
        nn = Neighborhood.fit(rows)
        points = transform_coordinates(rows, nn.transform)
        k = min(8, len(np.unique(points, axis=0)))
        centers = KMeans(n_clusters=k, n_init=1, random_state=seed).fit(points)
        models[group] = nn, centers
    for i in range(first,len(time),FEATURE_BATCH):
        idx = np.arange(i,min(i+FEATURE_BATCH,len(time)))
        x = features(idx)
        for group in np.unique(relation[idx]):
            mask = relation[idx] == group
            pos = idx[mask]
            nn, centers = models[group]
            points = transform_coordinates(x[mask],nn.transform)
            state[pos-first] = 8*group + centers.predict(points)
            used = pos >= cut
            if used.any():
                distance[pos[used]-cut] = nn.index.kneighbors(points[used])[0].mean(axis=1)
    def tail(raw):
        return calibrated(raw[:stop-cut],raw[stop-cut:],relation[cut:stop],relation[stop:])
    neighbor = tail(distance)
    endpoint = np.zeros(len(neighbor))
    for keys in (source,target):
        prev, gap = predecessor(time[first:],keys[first:],state)
        raw, _, _ = conditional(cut-first,relation[first:],state,prev,gap/ticks,8,groups)
        endpoint += .5*tail(raw[cut-first:])
    occupied = [len(np.unique(state[:cut-first][relation[first:cut]==g])) for g in range(groups)]
    ok = np.asarray(occupied)[relation[stop:]] >= 2
    days = time[stop:]//(ticks*DAY)
    dates = np.unique(days)
    def rank(priority):
        return available_review(priority,priority,np.zeros(len(ok),bool),days,tie,reserve=0)
    scores = {"neighbor":rank(neighbor), "centroid_review":available_review(neighbor,endpoint,ok,days,tie),
              "centroid_only":rank(np.where(ok,endpoint,-1))}
    info = {"input_sha256":digest,"history_rows_before_fit":int(first),"fit_rows":int(cut-first),"coordinate_fit_sample":len(training),
            "calibration_rows":int(stop-cut),"rows":len(neighbor),"dates":len(dates),"unsupported_rows":int((~ok).sum())}
    return scores, time[stop:], tie, info


def spedia_subset(seed):
    import run_m1_spedia as spedia
    from m2_preprocessing import Mark, Settings, TypedPreprocessing, FAMILIES
    from run_m2_preprocessing_spedia import action_marks
    path = ROOT/"Data/SPEDIA/v2/logs_SPEDIA_annotated_en.csv"
    assert sha256(path) == spedia.SOURCE_SHA256
    obs, actions, _ = spedia.load_observations(path)
    end = obs.time.searchsorted(obs.time.iloc[(len(obs)+spedia.VAL_STOP)//2],side="right")
    obs = obs.iloc[:end]
    index,events,q,fields,_,_,_,order = spedia.prepare_events(obs,actions)
    marks = tuple(Mark("activity",name,events[2][events[1]==i],tuple(j for j,(r,_) in enumerate(actions) if r==name))
                  for i,name in enumerate(index.names))
    prep = TypedPreprocessing(index,events,Settings(int(events[0][0])),marks)
    restore = np.argsort(order)
    def features(rows):
        pos = restore[rows]
        _, blocks = prep.summarize(q.take(pos),events[1][pos],action_marks(fields[pos]))
        return np.column_stack([blocks[FAMILIES.index(k)] for k in ("temporal","context")])
    first, stop = spedia.FIT_STOP, spedia.VAL_STOP
    time = obs.time.to_numpy()
    boundary = time.searchsorted(time[first+(stop-first)*4//7])
    return score(features,np.arange(first,boundary),first,boundary,stop,time,events[1][restore],
                 q.user[restore],q.computer[restore],len(index.names),1,obs.id.to_numpy()[stop:],spedia.SOURCE_SHA256,seed=seed)


def evaluate(dataset, scores, times, tie, info):
    from m2_validator_native_audit import population, measure
    nodes = None
    seen_agents = None
    if dataset == "spedia":
        import run_m1_spedia as spedia
        path = ROOT/"Data/SPEDIA/v2/logs_SPEDIA_annotated_en.csv"
        obs,_,_ = spedia.load_observations(path)
        sub = obs.iloc[spedia.VAL_STOP:spedia.VAL_STOP+len(times)]
        np.testing.assert_array_equal(sub.id,tie)
        gold = spedia.labels_for(path,sub.id)
        relation = sub.relation.to_numpy()
        seen_agents = sub.pc.isin(obs.pc.iloc[:spedia.FIT_STOP]).to_numpy()
    else:
        orig, relation, gold, nodes = population(dataset,info["input_sha256"])
        np.testing.assert_array_equal(times,orig[:len(times)].astype(np.int64))
        relation,gold = relation[:len(times)],gold[:len(times)]
    days = times//(DAY if dataset=="spedia" else 1000*DAY)
    report = {}
    for name, values in scores.items():
        chosen = selected_queue(values,days,tie,50)
        result = measure(chosen,relation,gold,nodes)
        y, ranking = gold,values
        if nodes is not None:
            src,dst,labels = nodes
            ids, inv = np.unique(np.r_[src[:len(times)],dst[:len(times)]],return_inverse=True)
            top = np.full(len(ids),-np.inf)
            np.maximum.at(top,inv,np.tile(values,2))
            y,ranking = np.isin(ids,list(set.union(*map(set,labels.values())))),top
            result["eligible_cases"] = sum(bool(np.isin(ids,list(group)).any()) for group in labels.values())
        result.update({"ranked_units":len(y),"positives":int(y.sum()),
                       "auroc":float(roc_auc_score(y,ranking)) if len(np.unique(y))>1 else None,
                       "ap":float(average_precision_score(y,ranking)) if y.any() else None})
        if seen_agents is not None:
            ys, vs = gold[seen_agents], values[seen_agents]
            selected_seen = chosen[seen_agents[chosen]]
            result["seen_agents"] = {"rows":len(ys),"positives":int(ys.sum()),"alerts":len(selected_seen),
                                     "hits":int(gold[selected_seen].sum()),
                                     "auroc":float(roc_auc_score(ys,vs)) if len(np.unique(ys))>1 else None}
        report[name] = result
    return report


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset",choices=("spedia","theia","atlas"))
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--evaluate",action="store_true",help="Evaluate the checksum-verified frozen ranks")
    cli.add_argument("--allocation",action="store_true",help="Freeze and evaluate operation-allocation controls from saved ranks")
    cli.add_argument("--seed",type=int,default=42)
    opt=cli.parse_args()
    require_run_path(opt.output)
    if opt.evaluate or opt.allocation:
        info=json.loads((opt.output/"freeze.json").read_text())
        path=opt.output/"ranks.npz"
        if info["dataset"]!=opt.dataset or sha256(path)!=info["ranks_sha256"]:
            raise ValueError("Frozen subset changed")
        if opt.dataset=="spedia":
            import run_m1_spedia as spedia
            obs,_,_=spedia.load_observations(ROOT/"Data/SPEDIA/v2/logs_SPEDIA_annotated_en.csv")
            sub=obs.iloc[spedia.VAL_STOP:spedia.VAL_STOP+info["rows"]]
            times,tie=sub.time.to_numpy(),sub.id.to_numpy()
            operation=sub.relation.to_numpy()
        else:
            from m2_validator_allocation import clocks
            clock,operations=clocks(opt.dataset)
            times=clock[:info["rows"]].astype(np.int64)
            operation=operations[:len(times)]
            tie=np.arange(len(times))
        with np.load(path) as saved:
            if opt.allocation:
                from m2_validator_allocation import rankings, crossed_ranks
                days=times//(DAY if opt.dataset=="spedia" else 1000*DAY)
                controls=crossed_ranks(saved["neighbor"],saved["centroid_only"],operation,days,tie)
                for k in saved.files:
                    controls[k+"-equal-operations"]=rankings(saved[k],operation,days,tie)["equal"]
                dest=opt.output/"allocation"
                dest.mkdir()
                dump(dest/"freeze.json",{"parent_ranks_sha256":sha256(path),"full_rank_sha256":{
                    k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in controls.items()}})
                dump(dest/"results.json",evaluate(opt.dataset,controls,times,tie,info))
            else:
                dump(opt.output/"results.json",evaluate(opt.dataset,saved,times,tie,info))
        raise SystemExit
    opt.output.mkdir(parents=True,exist_ok=False)
    begin=perf_counter()
    with threadpool_limits(1):
        if opt.dataset=="spedia":
            result=spedia_subset(opt.seed)
        else:
            from m2_validator_provenance import build
            root=ROOT/("Data/ATLASv2/EDR" if opt.dataset=="atlas" else "Data/THEIA/E3/darpa_theia_0to24")
            result=build(root,None,opt.dataset,subset_score=partial(score,seed=opt.seed))
        scores,times,tie,info=result
        path=opt.output/"ranks.npz"
        np.savez_compressed(path,**scores)
        dump(opt.output/"freeze.json",{**info,"dataset":opt.dataset,"seed":opt.seed,"seconds":perf_counter()-begin,
                                      "code_sha256":sha256(Path(__file__)),"ranks_sha256":sha256(path)})
        with np.load(path) as saved:
            dump(opt.output/"results.json",evaluate(opt.dataset,saved,times,tie,info))

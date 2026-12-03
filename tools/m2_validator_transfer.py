"""Apply the fixed M2.3 validator ladder to the recorded SPEDIA R-on checkpoint."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits
import torch

from file_context import DAY, sha256
from file_context_baselines import dump, selected_queue
from m2_preprocessing import FAMILIES, Mark, Settings, TypedPreprocessing
from m2_validator_study import fit_models, load_reference
from m2_validator_review import calibrated
from m2_validator_forest_ablation import forest_scores
from m2_validator_neighbors import fit_score
from m2_validator_transitions import study as fit_transitions
from run_m2_preprocessing import ROOT, FEATURE_BATCH, require_run_path
from run_m2_preprocessing_spedia import action_marks
import run_m1_spedia as spedia


def prepare(data, prior, stage):
    started=perf_counter()
    observed,actions,_=spedia.load_observations(data)
    records=json.loads((prior/"results.json").read_text())
    fit=records["models"]["r_on"]
    if (sha256(data)!=spedia.SOURCE_SHA256 or records["contract_sha256"]!=sha256(prior/"contract.json")
            or sha256(prior/"r_on/checkpoint.pt")!=fit["checkpoint_sha256"]):
        raise ValueError("Pinned SPEDIA data or checkpoint changed")
    scores=[]
    for period in ("validation","test"):
        path=prior/"r_on"/f"{period}-scores.npy"
        if sha256(path)!=fit[f"{period}_score_sha256"]:
            raise ValueError("Frozen SPEDIA logits changed")
        scores.append(np.load(path))
    # Use the existing checkpoint selection window for reference and keep test labels in evaluation.
    first,stop=spedia.FIT_STOP,spedia.VAL_STOP
    index,events,query,fields,genuine,shape,tape_shape,order=spedia.prepare_events(observed,actions)
    del genuine
    marks=tuple(Mark("activity",name,events[2][events[1]==i],
               tuple(j for j,(kind,_) in enumerate(actions) if kind==name)) for i,name in enumerate(index.names))
    prep=TypedPreprocessing(index,events,Settings(int(events[0][0])),marks)
    parts=[]
    for i in range(first,len(order),FEATURE_BATCH):
        sl=slice(i,i+FEATURE_BATCH)
        schema,blocks=prep.summarize(query.take(sl),events[1][sl],action_marks(fields[sl]))
        parts.append(np.column_stack(blocks))
    positions=np.argsort(order[first:])
    np.testing.assert_array_equal(np.sort(order[first:]),np.arange(first,len(order)))
    cache={"X":np.concatenate(parts)[positions],"split":stop-first,"time":events[0][first:][positions],
        "names":np.array([f"{f}:{c}" for f,cols in zip(FAMILIES,schema,strict=True) for c in cols]),
        "relation":events[1][first:][positions],"source":query.user[first:][positions],"target":query.computer[first:][positions],
        "relations":np.array(index.names),"tgn":np.concatenate(scores)}
    np.testing.assert_array_equal(cache["relations"][cache["relation"]],observed.relation.iloc[first:].to_numpy())
    values,costs=fit_models(cache,42)
    from sklearn.ensemble import IsolationForest
    from m2_validator_walk_forward import forest_design
    split=stop-first
    boundary=int(np.searchsorted(cache["time"],cache["time"][split*4//7]))
    x=cache["X"]
    enabled=np.isfinite(x[:boundary]).any(axis=0)
    cols=np.flatnonzero(enabled)[np.nanstd(x[:boundary,enabled],axis=0)>1e-7]
    forest=IsolationForest(n_estimators=256,max_samples=1024,random_state=42,n_jobs=1)
    forest.fit(forest_design(x[:boundary],cols))
    f=-forest.score_samples(forest_design(x[boundary:],cols))
    r=cache["relation"]
    a=calibrated(cache["tgn"][boundary:split],cache["tgn"][split:],r[boundary:split],r[split:])
    b=calibrated(f[:split-boundary],f[split-boundary:],r[boundary:split],r[split:])
    values.update({"relation_tgn":a,"full_forest":b,"anchor_full_forest":.5*(a+b)})
    for family in ("context","temporal"):
        reference,review=forest_scores(x[:boundary],x[boundary:split],x[split:],cache["names"],family,42)
        values[family]=calibrated(reference,review,r[boundary:split],r[split:])
    values["context_temporal"]=(values["context"]+values["temporal"])/2
    values.update(fit_score(x,boundary,split,r,cache["tgn"],cache["names"],["context+temporal"]))
    graph,_=fit_transitions({**cache,"cut":boundary},8,42)
    values.update({"profile_"+k:graph[k] for k in ("source","target","profile_frequency","transition","emission")})
    values["profile_endpoints"]=(graph["source"]+graph["target"])/2
    if any(v.shape!=(spedia.EVENTS-stop,) or not np.isfinite(v).all() for v in values.values()):
        raise ValueError("Incomplete SPEDIA scores")
    from m2_validator_endpoint_review import study as endpoint_review
    ranked, _ = endpoint_review({**cache, "cut":boundary,
            "tie":observed.id.iloc[stop:].to_numpy()}, 42, graph["neighbor"])
    values.update({"day_"+k:v for k,v in ranked.items()})
    np.savez_compressed(stage/"scores.npz",**values)
    dump(stage/"freeze.json",{"scores_sha256":sha256(stage/"scores.npz"),"data_sha256":sha256(data),
         "prior_checkpoint_sha256":fit["checkpoint_sha256"],"fit_rows":boundary,
         "calibration_rows":split-boundary,"test_rows":len(a),"seconds":perf_counter()-started,
         "ladder_seconds":costs})


def evaluate_spedia(data,out):
    record=json.loads((out/"freeze.json").read_text())
    if sha256(data)!=record["data_sha256"] or record["scores_sha256"]!=sha256(out/"scores.npz"):
        raise ValueError("SPEDIA comparison changed after freezing")
    observed,_,_=spedia.load_observations(data)
    test=observed.iloc[spedia.VAL_STOP:]
    y=spedia.labels_for(data,test.id)
    seen=test.pc.isin(observed.pc.iloc[:spedia.FIT_STOP]).to_numpy()
    days = test.time.to_numpy()//DAY
    ties = test.id.to_numpy()
    relation = test.relation.to_numpy()
    population = np.unique(days)
    random_hits = sum(min(50, int((days==d).sum())) * y[days==d].mean() for d in population)
    results={}
    with np.load(out/"scores.npz") as scores:
        for k in scores.files:
            values=scores[k]
            selected = selected_queue(values,days,ties,50)
            results[k]={"daily_alerts":len(selected), "daily_hits":int(y[selected].sum()),
                        "seen_agent_alerts":int(seen[selected].sum()), "seen_agent_hits":int(y[selected][seen[selected]].sum()),
                        "per_relation":{g:{"alerts":int((relation[selected]==g).sum()),
                                          "hits":int(y[selected][relation[selected]==g].sum())} for g in np.unique(relation)},
                        "average_precision":float(average_precision_score(y,values)), "full_auroc":float(roc_auc_score(y,values)),
                        "seen_agent_auroc":float(roc_auc_score(y[seen],values[seen]))}
    dump(out/"results.json",{"events":len(y),"positives":int(y.sum()),"seen_agents":int(seen.sum()),
         "seen_positives":int(y[seen].sum()), "source_dates":len(population), "expected_random_daily_hits":float(random_hits), "arms":results})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output",required=True,type=Path)
    args=cli.parse_args()
    require_run_path(args.output)
    if args.output.exists():
        raise FileExistsError(args.output)
    data=ROOT/"Data/SPEDIA/v2/logs_SPEDIA_annotated_en.csv"
    load_reference(ROOT/"runs/m2-validator-reference-v1/tools")
    torch.set_num_threads(1)
    with TemporaryDirectory(dir=args.output.parent) as temp,threadpool_limits(1):
        stage=Path(temp)/"run"
        stage.mkdir()
        prepare(data,ROOT/"runs/m1-spedia-v2",stage)
        stage.rename(args.output)
        evaluate_spedia(data,args.output)

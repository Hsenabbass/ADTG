"""Review a genuine arrival against the recorded structural alternatives on its two endpoint roles."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import matched_r_training as tgn
import three_relation_study as study
from file_context import DAY,sha256
from file_context_baselines import dump
from file_context_order import ACTIONS
from m2_preprocessing import FAMILIES,Settings,TypedPreprocessing
from m2_tgn_forest_head import prepare_observations
from m2_validator_arrival import Neighborhood
from m2_validator_review import calibrated
from m2_validator_study import evaluate,freeze,load_cache
from prepare_m1_splits import PAIRS,timestamp
from probe_m2_frozen_objectives import observation_memory
from run_m1_baselines import load_fold
from run_m2_preprocessing import ROOT,FEATURE_BATCH,cert_marks,focal_marks,read_manifest,require_run_path
from structural_negatives import most_recent_different,compare_to_oracle
from typed_evidence import Query


def available_tail(raw,cal,r):
    ok=np.isfinite(raw)
    reference=ok & cal
    review=~cal
    out=np.zeros(review.sum())
    use=ok[review]
    if reference.any() and use.any():
        out[use]=calibrated(raw[reference],raw[review][use],r[reference],r[review][use])
    return out


def score_fold(pair,rec,manifest,model_folder,out,seed):
    began=perf_counter()
    cache,meta=load_cache(ROOT/"runs/m2-validator-evidence-v1",pair)
    obs,t,first,s=load_fold(ROOT/"local_data/m1-development-v1",rec)
    ref=int(np.searchsorted(t,meta["reference_start"]))
    c=int(np.searchsorted(t,t[s]-3*DAY))
    ck=model_folder/pair
    spec=json.loads((ck/"fit.json").read_text())
    if (spec["manifest_sha256"]!=manifest or meta["manifest_sha256"]!=manifest or spec["reference_rows"]!=s-ref
            or spec["seed"]!=seed or sha256(ck/"checkpoint.pt")!=spec["checkpoint_sha256"]
            or sha256(ck/"scores.npy")!=spec["scores_sha256"]):
        raise ValueError("The frozen held-out-reference checkpoint changed")
    index,events,q,fields,shape,order=prepare_observations(obs,t,first,ref)
    genuine=study.examples(index,q,fields)
    rows=events[-1]
    tape=tgn.tape((*events[:-1],np.where(rows<ref,-1,rows)),(0,first,ref,len(t)),*shape[:2],len(ACTIONS),first,None)
    net=tgn.RelationTGN(genuine,len(ACTIONS))
    net.load_state_dict(torch.load(ck/"checkpoint.pt",map_location="cpu",weights_only=True)["model"])
    net.requires_grad_(False).eval()
    actual,before=observation_memory(net,tape,shape,genuine,t,ref)
    canonical=np.load(ck/"scores.npy")[order[ref:]-ref]
    np.testing.assert_array_equal(actual,canonical)
    del tape
    pipeline=TypedPreprocessing(index,events,Settings(timestamp(rec["warmup"]["start_inclusive"])),cert_marks(index,events,fields))
    cols=np.array([n.split(":",1)[0] in ("temporal","context") for n in cache["names"]])
    features=cache["X"][:,cols]
    names=cache["names"][cols]
    rel=events[1][c:]
    cal=t[c:]<t[s]
    distance=np.full(len(rel),np.nan)
    margins={}
    support={}
    for g,layer in enumerate(index.relations.values()):
        active=np.flatnonzero(rel==g)
        targets=c+active
        positions=order[targets]-ref
        train=np.flatnonzero(cache["relation"][:c-ref]==g)
        if len(train)<128:
            train=np.arange(c-ref)
        neighborhood=Neighborhood.fit(features[train])
        distance[active]=neighborhood.distances(features[positions])
        base=q.take(targets)
        donors=[most_recent_different(layer,base,side) for side in (0,1)]
        compare_to_oracle(layer,base,donors,seed,max_queries=12)
        for side,tag in enumerate(("source","target")):
            selected=np.flatnonzero(donors[side]>=0)
            support[f"{g}-{tag}"]=len(selected)
            for key in ("tgn","neighbor"):
                margins.setdefault(f"{key}-{tag}",np.full(len(rel),np.nan))
            for j in range(0,len(selected),FEATURE_BATCH):
                ix=selected[j:j+FEATURE_BATCH]
                current=targets[ix]
                alt=donors[side][ix]
                if not np.all(layer.time[alt]<t[current]):
                    raise ValueError("A comparison used a future observation")
                query=Query(t[current],layer.user[alt],layer.computer[alt])
                ep=tgn.endpoint_matrix(index,query)
                memory=before(ep,t[current])
                blocks=[]
                for r,ref_layer in enumerate(index.relations.values()):
                    hist=torch.from_numpy(ref_layer.summarize(query).values)
                    blocks.append(torch.cat((memory[:,:,r].flatten(1),hist),dim=1))
                with torch.no_grad():
                    alt_logit=net.compatibility(genuine.clock_marks[current],blocks).numpy()
                # A high margin means the observed event was less compatible than its recorded alternative.
                coords=active[ix]
                margins["tgn-"+tag][coords]=actual[current-ref]+alt_logit
                schema,groups=pipeline.summarize(query,events[1][current],focal_marks(fields[current]))
                alt_names=[f"{f}:{n}" for f,nn in zip(FAMILIES,schema) if f in ("temporal","context") for n in nn]
                np.testing.assert_array_equal(names,alt_names)
                x=np.column_stack([v for f,v in zip(FAMILIES,groups) if f in ("temporal","context")])
                margins["neighbor-"+tag][coords]=distance[coords]-neighborhood.distances(x)
    if not np.isfinite(distance).all():
        raise ValueError("Some genuine rows have no score")
    scores={k:available_tail(v,cal,rel) for k,v in margins.items()}
    scores["neighbor"]=available_tail(distance,cal,rel)
    scores["tgn"]=available_tail(actual[c-ref:],cal,rel)
    for family in ("tgn","neighbor"):
        a,b=scores[family+"-source"],scores[family+"-target"]
        scores[family+"-margin"]=np.maximum(a,b)
        scores[family+"-joint"]=(scores["neighbor"]+np.maximum(a,b))/2
    order_back=np.argsort(order[s:])
    scores={k:v[order_back] for k,v in scores.items()}
    freeze(out,pair,meta,scores,{"all_probes":perf_counter()-began})
    dump(out/pair/"evidence.json",{"checkpoint_sha256":spec["checkpoint_sha256"],"support":support,
         "exact_canonical_replay":True,"calibration_source":"three pre-validation days excluded from upstream fit"})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--backbone",type=Path,required=True)
    cli.add_argument("--seed",type=int,default=42)
    cli.add_argument("--output",type=Path,required=True)
    opts=cli.parse_args()
    require_run_path(opts.output)
    opts.output.mkdir(parents=True,exist_ok=False)
    dump(opts.output/"contract.json",{"seed":opts.seed,"backbone":str(opts.backbone),"code_sha256":sha256(Path(__file__))})
    records,digest=read_manifest(ROOT/"local_data/m1-development-v1")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(1):
        for p in PAIRS:
            score_fold(p,records[p],digest,opts.backbone,opts.output,opts.seed)
            print(p,"counterfactuals frozen",flush=True)
        evaluate(opts.output)

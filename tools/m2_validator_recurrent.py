"""Fit matched flat and recurrent validator heads on the recorded TGN's ordinary pairs."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
import torch

import matched_r_training as tgn
import three_relation_study as study
from file_context import DAY, sha256
from file_context_baselines import dump
from file_context_tgn import LEARNING_RATE
from file_context_order import ACTIONS
from m2_preprocessing import FAMILIES, Settings, TypedPreprocessing
from prepare_m1_splits import PAIRS, timestamp
from run_m1_baselines import load_fold,frozen
from run_m1_tgn import prepare_adtg_observations
from run_m2_preprocessing import (ROOT,R_ON_FOLDER,FEATURE_BATCH,read_manifest,require_run_path,
                                  frozen_replay,cert_marks,focal_marks)
from m2_validator_study import evaluate,freeze
from typed_evidence import Query


class FlatValidator(tgn.RelationTGN):
    """The same readout with memory coordinates fixed at zero."""
    def relation_blocks(self,memory,endpoints,evidence):
        empty=memory.new_zeros((len(endpoints),2*tgn.HIDDEN))
        return tuple(torch.cat((empty,fields),dim=1) for fields in evidence)


def materialize(prep,query,rel,marks):
    result=[]
    for lo in range(0,len(rel),FEATURE_BATCH):
        sl=slice(lo,lo+FEATURE_BATCH)
        names,blocks=prep.summarize(query.take(sl),rel[sl],focal_marks(marks[sl]))
        result.append(np.column_stack([v for family,v in zip(FAMILIES,blocks,strict=True)
                                       if family in ("context","temporal")]))
    return np.concatenate(result)


def features(data,pair,rec,manifest_hash,days,out):
    start=perf_counter()
    observed,time,first,stop=load_fold(data,rec)
    boundary=timestamp(rec["validation"]["start_inclusive"])
    train_start=int(np.searchsorted(time,boundary-days*DAY))
    warm=int(np.searchsorted(time,boundary-(days+7)*DAY))
    if not 0<=warm<train_start<stop or train_start<first:
        raise ValueError("Stage needs its declared earlier warmup and ordinary training examples")
    base=ROOT/"runs/m1-tgn-v1"
    src=base/R_ON_FOLDER/pair
    fit=frozen(src,sha256(base/"contract.json"),len(time)-stop)
    original=np.load(src/"scores.npy")
    index,events,query,fields,order=prepare_adtg_observations(observed,time)
    del observed
    genuine=study.examples(index,query,fields)
    plan=study.make_plan(index,events,query,fields,first,stop)
    if plan.audit!=fit["contrast_counts"]:
        raise ValueError("Upstream ordinary plan changed")
    shape=(index.users+index.hosts,len(index.names),tgn.HIDDEN)
    args=(*shape[:2],len(ACTIONS),first)
    rows=events[-1]
    train=tgn.tape((*events[:-1],np.where(rows<first,-1,rows)),(0,first,stop),*args,plan)
    scoring=tgn.tape((*events[:-1],np.where(rows<stop,-1,rows)),(0,first,stop,len(time)),*args,None)
    net=tgn.RelationTGN(genuine,len(ACTIONS))
    net.load_state_dict(torch.load(src/"checkpoint.pt",map_location="cpu",weights_only=True)["model"])
    pos_neg,validation=frozen_replay(net.requires_grad_(False).eval(),(genuine,plan,train,scoring,shape),
                                      original,order,first,stop)
    del genuine,net,train,scoring
    admitted=plan.ordinary_valid[train_start-first:].copy()
    pos=np.flatnonzero(admitted)+train_start
    picks=pos-first
    alt=plan.ordinary.endpoints[picks]
    mod_query=Query(time[pos],alt[:,0],alt[:,1]-index.users)
    prep=TypedPreprocessing(index,events,Settings(timestamp(rec["warmup"]["start_inclusive"])),
                            cert_marks(index,events,fields))
    section=slice(stop,None)
    real=materialize(prep,query.take(pos),events[1][pos],fields[pos])
    fake=materialize(prep,mod_query,events[1][pos],plan.ordinary.clock_marks[picks].numpy())
    val=materialize(prep,query.take(section),events[1][section],fields[section])
    present=np.isfinite(real).any(axis=0)
    center=np.nanmean(real[:,present],axis=0)
    scale=np.maximum(.1,np.nanstd(real[:,present],axis=0))
    def encode(raw,logit,relation):
        x=raw[:,present]
        mask=np.isfinite(x)
        values=np.where(mask,(x-center)/scale,0).clip(-6,6)
        return np.column_stack((logit,np.eye(shape[1],dtype=np.float32)[relation],values,mask)).astype(np.float32)
    a=encode(real,pos_neg[0,picks],events[1][pos])
    b=encode(fake,pos_neg[1,picks],events[1][pos])
    c=encode(val,validation,events[1][section])
    stop_local=stop-warm
    original_rows=rows[warm:]-warm
    path=out/"features.npz"
    np.savez_compressed(path,positive=a,negative=b,validation=c,admitted=admitted,
        alternative=plan.ordinary.endpoints[train_start-first:],time=time[warm:],rel=events[1][warm:],
        action=events[2][warm:],source=events[3][warm:],target=events[4][warm:],rows=original_rows,
        order=order[stop:]-stop,cuts=np.array([0,train_start-warm,stop_local,len(time)-warm]),
        shape=np.asarray(shape),baseline=original)
    dump(out/"metadata.json",{"sha256":sha256(path),"manifest_sha256":manifest_hash,"validation_rows":len(c),
         "upstream_checkpoint_sha256":fit["checkpoint_sha256"],"ordinary_pairs":len(pos),"days":days,
         "code_sha256":sha256(Path(__file__)),"extraction_seconds":perf_counter()-start})


def train_comparison(path,out,seed):
    meta=json.loads((path/"metadata.json").read_text())
    if sha256(path/"features.npz")!=meta["sha256"]:
        raise ValueError("Recurrent-feature cache changed")
    with np.load(path/"features.npz") as f:
        d={k:f[k] for k in f.files}
    _,first,stop,end=map(int,d["cuts"])
    shape=tuple(map(int,d["shape"]))
    pos=np.flatnonzero(d["admitted"])
    width=d["positive"].shape[1]
    x=torch.zeros((end,width))
    x[pos+first]=torch.from_numpy(d["positive"])
    x[stop:]=torch.from_numpy(d["validation"])
    changes=torch.zeros((stop-first,width))
    changes[pos]=torch.from_numpy(d["negative"])
    def example(values,endpoints):
        return tgn.Examples(values,tuple(torch.empty((len(values),0)) for _ in range(shape[1])),endpoints)
    ends=np.column_stack((d["source"],d["target"]))
    real=example(x,ends)
    plan=tgn.TrainingPlan(example(changes,d["alternative"]),d["admitted"],ends[first:stop],
                          np.full(stop-first,-1),(),{})
    events=tuple(d[k] for k in ("time","rel","action","source","target"))
    args=(*shape[:2],len(ACTIONS),first)
    training=tgn.tape((*events,np.where(d["rows"]<first,-1,d["rows"])),(0,first,stop),*args,plan)
    scoring=tgn.tape((*events,np.where(d["rows"]<stop,-1,d["rows"])),(0,first,stop,end),*args,None)
    def predict(net):
        state=torch.zeros(shape)
        for part in scoring[:2]:
            tgn.replay_path(net,state,part)
        values=tgn.replay_path(net,state,scoring[2],real,stop,end)
        aligned=np.empty_like(values)
        aligned[d["order"]]=values
        return aligned
    scores={"upstream":d["baseline"]}
    cost={}
    for name,cls in (("flat",FlatValidator),("recurrent",tgn.RelationTGN)):
        began=perf_counter()
        torch.manual_seed(seed)
        net=cls(real,len(ACTIONS))
        optimizer=torch.optim.Adam(net.parameters(),lr=LEARNING_RATE)
        history=[]
        for epoch in range(1,study.EPOCHS+1):
            state=torch.zeros(shape)
            tgn.replay_path(net,state,training[0])
            total=0.
            n=0
            for block in training[1]:
                updated,_,pairs,_=net.process(block,state,real,first,plan,0.)
                loss,count,_=tgn.penalty(pairs)
                if count:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                    optimizer.step()
                    total+=float(loss.detach())*count
                    n+=count
                state.index_copy_(0,block.nodes,updated.detach())
            if n!=len(pos):
                raise ValueError("Ordinary pair eligibility changed")
            history.append(total/n)
        checkpoint=out/f"{name}.pt"
        torch.save(net.state_dict(),checkpoint)
        scores[name]=predict(net.eval())
        reload=cls(real,len(ACTIONS))
        reload.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True))
        np.testing.assert_array_equal(scores[name],predict(reload.eval()))
        cost[name]={"seconds":perf_counter()-began,"objective_by_epoch":history,"checkpoint_sha256":sha256(checkpoint)}
    return scores,cost,meta


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=["extract","train"])
    cli.add_argument("--cache",type=Path,required=True)
    cli.add_argument("--days",type=int,default=7)
    cli.add_argument("--seed",type=int,default=42)
    cli.add_argument("--output",type=Path)
    args=cli.parse_args()
    require_run_path(args.cache)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(1):
        if args.action=="extract":
            args.cache.mkdir(parents=True,exist_ok=False)
            data=ROOT/"local_data/m1-development-v1"
            records,h=read_manifest(data)
            for pair in PAIRS:
                with TemporaryDirectory(dir=args.cache) as tmp:
                    stage=Path(tmp)/pair
                    stage.mkdir()
                    features(data,pair,records[pair],h,args.days,stage)
                    stage.rename(args.cache/pair)
                    print(pair,"ready",flush=True)
        else:
            if not args.output:
                cli.error("train requires --output")
            require_run_path(args.output)
            args.output.mkdir(parents=True,exist_ok=False)
            for pair in PAIRS:
                ck=args.output/(pair+"-checkpoints")
                ck.mkdir()
                scores,cost,meta=train_comparison(args.cache/pair,ck,args.seed)
                freeze(args.output,pair,meta,scores,{k:v["seconds"] for k,v in cost.items()})
                dump(ck/"training.json",{"seed":args.seed,"epochs":study.EPOCHS,"arms":cost})
                print(pair,"frozen",flush=True)
            evaluate(args.output)

"""Replay original CERT checkpoints to obtain a strictly pre-validation score reference."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

import matched_r_training as tgn
import three_relation_study as study
from file_context import DATE_FORMAT,DAY,sha256
from file_context_baselines import dump
from file_context_order import ACTIONS
from file_context_tgn import BLOCK_EDGES
from m2_validator_longitudinal import DATA,STUDY
from run_m2_preprocessing import require_run_path
from typed_evidence import EvidenceIndex,Query


class OffsetExamples:
    def __init__(self,examples,offset):
        self.examples=examples
        self.offset=offset

    def read(self,rows):
        return self.examples.read(rows-self.offset)


def replay(stage):
    begin=perf_counter()
    study_record=json.loads((STUDY/"manifest.json").read_text())
    cutoffs=study_record["cutoffs"]
    history={}
    for name in study_record["relations"]:
        path=DATA/"r5.2"/f"{name}.csv"
        if sha256(path)!=study_record["source_sha256"][name]:
            raise ValueError("CERT observation source changed")
        columns=["id","date","user","pc","activity"]
        if name=="file":
            columns+=["to_removable_media","from_removable_media"]
        parts=[]
        for part in pd.read_csv(path,usecols=columns,dtype=str,keep_default_na=False,chunksize=100000):
            stamps=pd.to_datetime(part.pop("date"),format=DATE_FORMAT).dt.as_unit("s").astype("int64")
            ok=stamps<cutoffs[2]
            if ok.any():
                parts.append(part[ok].assign(time=stamps[ok]))
        history[name]=pd.concat(parts,ignore_index=True).sort_values("time",kind="stable",ignore_index=True)
        for col in columns:
            if col not in ("date","id"):
                history[name][col]=history[name][col].astype("category")
    index=EvidenceIndex(history,ACTIONS)
    events=tgn.observed_edges(index,ACTIONS,cutoffs[2])
    time,relation=events[:2]
    first,stop=np.searchsorted(time,cutoffs[:2])
    ref=int(np.searchsorted(time,(cutoffs[1]//DAY-35)*DAY))
    shape=(index.users+index.hosts,len(index.names),tgn.HIDDEN)
    rows=np.arange(len(time))
    fields=study.focal_fields(index,events)
    q=Query(time[ref:],events[3][ref:],events[4][ref:]-index.users)
    real=study.examples(index,q,fields[ref:])
    offset_examples=OffsetExamples(real,ref)
    scores={}
    models={}
    states={}
    paths={}
    for name in ("r_tgn","plain_tgn"):
        folder=STUDY/name
        fit=json.loads((folder/"fit.json").read_text())
        if sha256(folder/"checkpoint.pt")!=fit["checkpoint_sha256"] or sha256(folder/"scores.npy")!=fit["score_sha256"]:
            raise ValueError("Archived checkpoint or score changed")
        net=tgn.RelationTGN(real,len(ACTIONS))
        net.load_state_dict(torch.load(folder/"checkpoint.pt",weights_only=True,map_location="cpu")["model"])
        models[name]=net.requires_grad_(False).eval()
        scores[name]=np.full(len(time)-ref,np.nan,dtype=float)
        states[name]=torch.zeros(shape)
        paths[name]=fit["checkpoint_sha256"]
    blocks=0
    last=np.full(shape[0]*shape[1],-1,dtype=np.int64)
    with torch.no_grad():
        for lo,bound in zip((0,first,stop),(first,stop,len(time)),strict=True):
            while lo<bound:
                end=min(lo+BLOCK_EDGES,bound)
                if end<bound:
                    end=int(np.searchsorted(time,time[end-1],side="right"))
                section=slice(lo,end)
                target=np.where(rows[section]>=ref,rows[section],-1)
                block=tgn.make_block((*[x[section] for x in events[:-1]],target),*shape[:2],len(ACTIONS),last,first,None)
                for name,net in models.items():
                    state=states[name]
                    changed,logits,_,_=net.process(block,state,offset_examples)
                    state.index_copy_(0,block.nodes,changed)
                    for pos,val in logits:
                        scores[name][pos.numpy()-ref]=-val.numpy()
                lo=end
                blocks+=1
                if blocks%100==0:
                    print("upstream blocks",blocks,flush=True)
    if sha256(STUDY/"validation-targets.npz")!=study_record["validation_targets_sha256"]:
        raise ValueError("Archived target identity changed")
    # Event IDs are used solely for aligning ignored artifacts, never as validator inputs.
    ids=np.empty(len(q.time),dtype="<U64")
    for i,name in enumerate(index.names):
        mask=relation==i
        ids[mask[ref:]]=history[name].id.to_numpy()[mask[:ref].sum():]
    with np.load(STUDY/"validation-targets.npz") as target:
        np.testing.assert_array_equal(target["raw_id"],ids[stop-ref:])
        np.testing.assert_array_equal(target["time"],time[stop:])
        np.testing.assert_array_equal(target["relation"],relation[stop:])
    for name,arr in scores.items():
        if not np.isfinite(arr).all():
            raise ValueError("Missing archived scores")
        np.testing.assert_array_equal(arr[stop-ref:],np.load(STUDY/name/"scores.npy"))
    path=stage/"stream.npz"
    np.savez_compressed(path,time=q.time,source=q.user,target=q.computer,relation=relation[ref:],tie=ids,
                        relations=index.names,split=stop-ref,**scores)
    dump(stage/"metadata.json",{"reference_days":35,"reference_rows":int(stop-ref),"validation_rows":len(time)-int(stop),
         "upstream_sha256":paths,"sha256":sha256(path),"seconds":perf_counter()-begin,
         "exact_replay":True,"code_sha256":sha256(Path(__file__))})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    require_run_path(args.output)
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    with TemporaryDirectory(dir=args.output.parent) as tmp,threadpool_limits(1):
        stage=Path(tmp)/"archive"
        stage.mkdir()
        replay(stage)
        stage.rename(args.output)

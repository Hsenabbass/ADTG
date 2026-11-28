"""Test actual context assignments against exchanged assignments, without incident labels."""
import argparse
from bisect import bisect_left
from dataclasses import replace
import json

import numpy as np
import pandas as pd
import torch

from src.eval.study_splits import load_study_frames
from src.models.one_hop import OneHopConfig, OneHopReplay
from src.models.one_hop_training import OneHopDetector
from tools.overnight_study import PREPARED, OUT, RECORD
from tools.overnight_review import read


def paired_examples(frames):
    # Match action, day and hour. Place each event into at most one comparison.
    val=frames["val"].set_index("event_idx")
    rng=np.random.default_rng(42)
    pairs=[]
    complete=val.loc[val.role_id.ge(0) & val.dept_id.ge(0)]
    for _,stratum in complete.groupby([complete.timestamp.dt.floor("h"),"action_id"],observed=True):
        ids=list(rng.permutation(stratum.index))
        while len(ids)>1 and len(ids)>len(stratum)-8:
            a=ids.pop()
            others=[b for b in ids[-32:] if val.at[a,"src_id"]!=val.at[b,"src_id"] and
                    (val.at[a,"role_id"],val.at[a,"dept_id"])!=(val.at[b,"role_id"],val.at[b,"dept_id"])]
            if others:
                b=others[-1]; ids.remove(b); pairs.append((a,b))
    rng.shuffle(pairs)
    return pairs[:1200]


def run(origin):
    torch.set_num_threads(1)
    frames=load_study_frames(PREPARED,"full",f"overnight_{origin}_200k",include_validation=True)
    pairs=paired_examples(frames)
    config=OneHopConfig(latest=16,peer_context=True,query_pool=True,path_max=True,path_attention=True)
    replay=OneHopReplay(**frames,config=config)
    models={}
    for arm in ("base","query","peer","exercise_only","peer_exercise","conditional","path_query"):
        folder=OUT/"runs"/f"f{origin}_200_{arm}_s42"
        fit,=[j for j in read(folder/"summary.json")["jobs"].values() if j["stage"]=="fit"]
        for step in (5,10):
            path=folder/fit["attempt"]/fit["checkpoints"][str(step)]
            models[arm,step]=OneHopDetector.restore(torch.load(path,weights_only=True,map_location="cpu")).model.eval()
    margins={name:[] for name in models}
    strengths=[]
    with torch.inference_mode():
        for begin in range(0,len(pairs),32):
            batch=[]
            for a,b in pairs[begin:begin+32]:
                contrast=[]
                for target,other in ((a,b),(b,a)):
                    e,donor=replay._events[target],replay._events[other]
                    # The cursor must be at the beginning of the whole group.
                    replay._seek(bisect_left(replay._times,e.time))
                    genuine=replay.build(e)
                    changed=replay._build(replace(e,role=donor.role,department=donor.department))
                    batch.extend([genuine,changed])
                    contrast.append(any(x.peer!=y.peer for x,y in zip(genuine.relations,changed.relations)))
                strengths.append(any(contrast))
            for name,model in models.items():
                pred=model(batch).reshape(-1,4).numpy()
                margins[name].extend(pred[:,0]+pred[:,2]-pred[:,1]-pred[:,3])
    result={}
    for (arm,step),diff in margins.items():
        diff=np.array(diff)
        row={}
        for name,mask in (("all",np.ones(len(diff),dtype=bool)),("peer_changes",np.array(strengths))):
            d=diff[mask]
            row[name]={"n":len(d),"balanced_choice":float(np.mean((d>1e-5)+.5*(np.abs(d)<=1e-5))) if len(d) else None,
                       "mean_margin":float(d.mean()) if len(d) else None}
        result[f"{arm}_{step}"]=row
    (RECORD/f"context_probe_f{origin}.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("origins",type=int,nargs="+")
    for origin in p.parse_args().origins: run(origin)

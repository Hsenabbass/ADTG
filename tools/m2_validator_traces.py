"""Independently trace three selected arrivals from raw CERT observations to cached M2.1 evidence."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from file_context import DATE_FORMAT,sha256
from file_context_baselines import dump
from m2_validator_study import load_cache
from prepare_m1_splits import timestamp
from run_m1_baselines import read_export
from run_m2_preprocessing import ROOT,read_manifest,require_run_path


def trace(pair):
    data=ROOT/"local_data/m1-development-v1"
    records,digest=read_manifest(data)
    record=records[pair]
    origin=timestamp(record["warmup"]["start_inclusive"])
    cache,meta=load_cache(ROOT/"runs/m2-validator-evidence-v1",pair)
    if digest!=meta["manifest_sha256"]:
        raise ValueError("Evidence belongs to a different population")
    validation=read_export(data,record["validation"]["observations"],dtype={"id":str})
    column={n:i for i,n in enumerate(cache["names"])}
    cut=int(cache["split"])
    result={}
    for name in cache["relations"]:
        n=name.item()
        pop=validation.relation.to_numpy()==n
        key=f"structural:{n}/pair/cumulative"
        # Select by an observable pre-arrival condition, independently of any annotations.
        i=np.flatnonzero(pop & (cache["X"][cut:,column[key]]>=np.log(3)))[0]
        event=validation.iloc[i]
        t=int(event.timestamp)
        raw=ROOT/"Data/CERT/r5.2"/f"{n}.csv"
        columns=["id","date","user","pc","activity"]
        parts=[]
        for block in pd.read_csv(raw,usecols=columns,dtype=str,chunksize=200000):
            stamps=pd.to_datetime(block.date,format=DATE_FORMAT).dt.as_unit("s").astype("int64")
            mask=(stamps>=origin)&(stamps<=t)
            if mask.any():
                parts.append(block[mask].assign(time=stamps[mask]))
        df=pd.concat(parts,ignore_index=True)
        focal=df[df.id==event.id]
        if len(focal)!=1 or int(focal.iloc[0].time)!=t or any(str(focal.iloc[0][k])!=str(event[k]) for k in ["user","pc","activity"]):
            raise ValueError("Original event and M1 export differ")
        past=df[df.time<t]
        activity=past.activity==event.activity
        user=past.user==event.user
        host=past.pc==event.pc
        baseline=(activity.sum()+.5)/(len(past)+1)
        values=cache["X"][cut+i]
        grades={}
        prior=[]
        for role,scope in (("source",user),("target",host),("pair",user&host)):
            count=int(scope.sum())
            hits=int((scope&activity).sum())
            parent=baseline if role!="pair" else np.mean(prior)
            probability=(hits+8*parent)/(count+8)
            prior.append(probability)
            elapsed=int(t-past.time[scope].max()) if count else None
            np.testing.assert_allclose(values[column[f"structural:{n}/{role}/cumulative"]],np.log1p(count),rtol=2e-6)
            np.testing.assert_allclose(values[column[f"context:{n}/activity/{role}/surprisal"]],-np.log(probability),rtol=2e-5,atol=1e-7)
            np.testing.assert_allclose(values[column[f"context:{n}/activity/{role}/reference_support"]],np.log1p(count),rtol=2e-6)
            np.testing.assert_allclose(values[column[f"temporal:{n}/{role}/log_last_age"]],np.log1p(elapsed) if count else np.nan,rtol=2e-6)
            grades[role]={"prior_rows":count,"age_seconds":elapsed,"activity_surprisal":round(float(-np.log(probability)),6)}
        available=values[column["graph:same_component"]]
        result[n]={"scopes":grades,"component_usable":bool(np.isfinite(available)),
                   "same_timestamp_relation_rows_excluded":int((df.time==t).sum()),"source_sha256":sha256(raw)}
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output",type=Path,required=True)
    opts=cli.parse_args()
    require_run_path(opts.output)
    opts.output.mkdir(parents=True,exist_ok=False)
    dump(opts.output/"observed.json",trace("august"))

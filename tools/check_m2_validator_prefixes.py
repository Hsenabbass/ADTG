"""Rebuild CERT preprocessing from prefixes across relation, pair support, and tied arrivals."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from file_context import DAY,sha256
from file_context_baselines import dump
from m2_preprocessing import FAMILIES,Settings,TypedPreprocessing
from m2_validator_study import load_cache
from prepare_m1_splits import PAIRS,timestamp
from run_m1_baselines import load_fold
from run_m1_tgn import prepare_adtg_observations
from run_m2_preprocessing import ROOT,cert_marks,focal_marks,read_manifest,require_run_path


def selected(cached):
    split=int(cached["split"])
    x=cached["X"][split:]
    t=cached["time"][split:]
    r=cached["relation"][split:]
    names={n:i for i,n in enumerate(cached["names"])}
    ties=np.searchsorted(t,t,"right")-np.searchsorted(t,t,"left")
    rng=np.random.default_rng(4303)
    checks={}
    for day in np.unique(t//DAY):
        for g,rel in enumerate(cached["relations"]):
            support=np.rint(np.expm1(x[:,names[f"structural:{rel}/pair/cumulative"]]))
            tier=np.digitize(support,[.5,7.5])
            for n in (0,1,2):
                members=np.flatnonzero((t//DAY==day)&(r==g)&(tier==n))
                if len(members):
                    # Prefer a tied group so the isolated focal event also tests equal-time exclusion.
                    tied=members[ties[members]>1]
                    pos=int(rng.choice(tied if len(tied) else members))
                    checks[pos]=(str(rel),n,int(ties[pos]))
    return checks


def verify(pair,record,digest,out):
    observed,times,_,stop=load_fold(ROOT/"local_data/m1-development-v1",record)
    cached,metadata=load_cache(ROOT/"runs/m2-validator-evidence-v1",pair)
    if metadata["manifest_sha256"]!=digest:
        raise ValueError("Evidence and observations belong to different folds")
    s=int(cached["split"])
    np.testing.assert_array_equal(times[stop:],cached["time"][s:])
    settings=Settings(timestamp(record["warmup"]["start_inclusive"]))
    checks=selected(cached)
    summary=Counter()
    started=perf_counter()
    maximum={f:0. for f in FAMILIES}
    for n,(val,(relation,tier,size)) in enumerate(sorted(checks.items()),1):
        event=stop+val
        lower=int(np.searchsorted(times,times[event],side="left"))
        # The prefix contains exactly one member of the focal timestamp, even if the export has several.
        prefix=pd.concat((observed.iloc[:lower],observed.iloc[event:event+1]),ignore_index=True)
        t=prefix.timestamp.to_numpy()
        index,events,query,fields,order=prepare_adtg_observations(prefix,t)
        end=len(t)-1
        assert order[end]==end
        prep=TypedPreprocessing(index,events,settings,cert_marks(index,events,fields))
        sl=slice(end,end+1)
        schema,parts=prep.summarize(query.take(sl),events[1][sl],focal_marks(fields[sl]))
        offset=0
        for family,names,values in zip(FAMILIES,schema,parts,strict=True):
            keys=[f"{family}:{k}" for k in names]
            np.testing.assert_array_equal(keys,cached["names"][offset:offset+len(keys)])
            expected=cached["X"][s+val,offset:offset+len(keys)]
            np.testing.assert_array_equal(np.isfinite(values[0]),np.isfinite(expected))
            known=np.isfinite(expected)
            if known.any():
                delta=float(np.max(np.abs(values[0,known]-expected[known])))
                maximum[family]=max(maximum[family],delta)
            np.testing.assert_allclose(values[0],expected,rtol=2e-6,atol=1e-6,equal_nan=True,
                                       err_msg=f"{pair}, {relation}, support stratum {tier}, {family}")
            offset+=len(keys)
        summary[f"{relation}/support-{tier}"]+=1
        summary["tied_focal_events"]+=int(size>1)
        del prep,index,events,query,fields,prefix
        if n%10==0:
            print(pair,n,"of",len(checks),"prefixes verified",flush=True)
    dump(out/f"{pair}.json",{"checked_events":len(checks),"groups":summary,"max_feature_delta":maximum,
         "seconds":perf_counter()-started,"evidence_sha256":metadata["sha256"]})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output",type=Path,required=True)
    opts=cli.parse_args()
    require_run_path(opts.output)
    opts.output.mkdir(parents=True,exist_ok=False)
    records,digest=read_manifest(ROOT/"local_data/m1-development-v1")
    dump(opts.output/"contract.json",{"manifest_sha256":digest,"seed":4303,"support_bins":[0,1,8],
                                      "code_sha256":sha256(Path(__file__))})
    with threadpool_limits(1):
        for pair in PAIRS:
            verify(pair,records[pair],digest,opts.output)

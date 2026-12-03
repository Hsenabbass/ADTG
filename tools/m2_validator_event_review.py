"""Review TGN priorities through time-bounded links to events of other relations."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from file_context import DAY, sha256
from file_context_baselines import dump
from m2_validator_review import calibrated
from m2_validator_study import evaluate, freeze, load_cache
from prepare_m1_splits import PAIRS
from run_m2_preprocessing import ROOT, require_run_path


def event_links(times, source, target, relation, width=3600):
    """Link to the nearest event in each other relation at the source and exact pair."""
    n=len(times)
    if (np.diff(times)<0).any():
        raise ValueError("Expected chronological input")
    # Remap the pair once so both endpoint role namespaces remain distinct.
    _,pair=np.unique(np.column_stack((source,target)),axis=0,return_inverse=True)
    links={}
    for name,keys in (("source",source),("pair",pair)):
        for r in np.unique(relation):
            rows=np.flatnonzero(relation==r)
            rows=rows[np.lexsort((rows,times[rows],keys[rows]))]
            # Structured keys preserve comparisons even with large clocks or endpoint keys.
            ref=np.rec.fromarrays((keys[rows],times[rows]),names="entity,time")
            queries=np.rec.fromarrays((keys,times),names="entity,time")
            for direction in ("past","future"):
                if direction=="past":
                    which=np.searchsorted(ref,queries,side="left")-1
                else:
                    which=np.searchsorted(ref,queries,side="right")
                valid=(which>=0)&(which<len(rows))&(relation!=r)
                idx=rows[np.clip(which,0,len(rows)-1)]
                lag=np.abs(times-times[idx])
                valid &= (keys==keys[idx])&(lag>0)&(lag<=width)
                # Later review uses only observations within the same source date.
                if direction=="future":
                    valid &= times//DAY==times[idx]//DAY
                links[name,int(r),direction]=np.where(valid,idx,-1)
    return links


def strongest(scores,links,scope,direction):
    parts=[index for (name,_,d),index in links.items() if name==scope and d==direction]
    idx=np.column_stack(parts)
    return np.maximum(0,np.max(np.where(idx>=0,scores[np.maximum(idx,0)]-np.log(20),0),axis=1))


def passes(base,times,src,dst,rel):
    links=event_links(times,src,dst,rel)
    results={"relation_tgn":base}
    diagnostics={}
    for scope in ("source","pair"):
        past=strongest(base,links,scope,"past")
        future=strongest(base,links,scope,"future")
        initial=base+.5*past
        second=strongest(initial,links,scope,"past")
        later=strongest(initial,links,scope,"future")
        results.update({f"{scope}_past":initial,f"{scope}_past_twice":base+.5*second,
                        f"{scope}_later":base+.5*np.maximum(past,future),
                        f"{scope}_later_twice":base+.5*np.maximum(second,later)})
        diagnostics[scope]={"n_past_promotions":int((past>0).sum()),"n_future_promotions":int((future>past).sum())}
    return results,diagnostics


def probe():
    t=np.array([2,2,4,5,4000])
    r=np.array([0,1,1,0,1])
    src=np.zeros(5,int)
    dst=np.array([0,0,0,1,0])
    scores=np.array([9.,1.,2.,4.,5.])
    full,_=passes(scores,t,src,dst,r)
    # Tied arrivals cannot influence each other. The event at 4 can read the earlier score 9.
    assert full["pair_past"][1]==scores[1]
    np.testing.assert_allclose(full["pair_past"][2],2+.5*(9-np.log(20)))
    assert full["source_past"][4]==scores[4]
    for end in (2,3,4):
        truncated,_=passes(scores[:end],t[:end],src[:end],dst[:end],r[:end])
        for k in ("source_past","pair_past_twice"):
            np.testing.assert_array_equal(full[k][:end],truncated[k])
    # The next day and observations beyond the deadline cannot revise the original row.
    t=np.array([DAY-5,DAY+1,DAY+4000])
    delayed,_=passes(np.array([1.,9.,15.]),t,np.zeros(3,int),np.zeros(3,int),np.array([0,1,0]))
    assert delayed["source_later"][0]==1.


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache",type=Path,default=ROOT/"runs/m2-validator-evidence-v1")
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    require_run_path(args.output)
    probe()
    args.output.mkdir(parents=True,exist_ok=False)
    dump(args.output/"contract.json",{"reference_days":3,"link_horizon_seconds":3600,"tail_threshold":.05,
        "neighbor_weight":.5,"code_sha256":sha256(Path(__file__))})
    for pair in PAIRS:
        cache,meta=load_cache(args.cache,pair)
        s=int(cache["split"])
        t=cache["time"]
        start=int(np.searchsorted(t,t[s]-3*DAY))
        window=slice(start,s)
        logits=cache["tgn"]
        rel=cache["relation"]
        calibrated_all=calibrated(logits[window],logits,rel[window],rel)
        begin=perf_counter()
        all_scores,diag=passes(calibrated_all,t,cache["source"],cache["target"],rel)
        frozen={k:v[s:] for k,v in all_scores.items()}
        freeze(args.output,pair,meta,frozen,{"all_passes":perf_counter()-begin})
        dump(args.output/pair/"diagnostics.json",diag)
    evaluate(args.output)

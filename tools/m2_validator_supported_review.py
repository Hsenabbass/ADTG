"""Require a supported endpoint transition and resolve equal review priorities by original rank."""

import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from file_context import DAY, sha256
from file_context_baselines import dump
from m2_validator_finalists import local_distance
from m2_validator_graph_stream import ProfileGraph
from m2_validator_periods import experiment
from m2_validator_queue import daily_rank
from m2_validator_replication import compare_frozen_periods
from m2_validator_review import calibrated
from m2_validator_transitions import conditional, predecessor
from run_m2_preprocessing import require_run_path


def supported_rank(base, extra, eligible, quota=10):
    """base contains unique positive daily ranks. A flat or unavailable lane preserves that order."""
    ranked = np.asarray(base)
    candidates = np.flatnonzero(eligible & np.isfinite(extra))
    priority = np.lexsort((ranked[candidates], -extra[candidates]))
    chosen = np.zeros(len(base), bool)
    if len(priority) and np.ptp(extra[candidates]) > 0:
        chosen[candidates[priority[:quota]]] = True
    return -(np.argsort(np.lexsort((ranked, ~chosen)))+1)


def study(block):
    t, r = block["time"], block["relation"].astype(int)
    cut, s, n = block["cut"], int(block["split"]), len(block["relations"])
    graph = ProfileGraph(block)
    x = block["X"][:,graph.columns]
    states = graph._profiles(x,r)
    distance = local_distance(x,r,cut,0,42)
    base = calibrated(distance[:s-cut],distance[s-cut:],r[cut:s],r[s:])
    scores = {}
    diagnostics = {}
    for scope in ("any","same"):
        active = np.zeros(len(t)-s)
        support = np.zeros(len(t)-s, dtype=int)
        seen_contrast = np.zeros(len(t)-s, bool)
        for role in ("source","target"):
            key = block[role].astype(np.int64,copy=False)
            if scope=="same":
                key=key*n+r
            prev,age=predecessor(t,key,states)
            raw,prior,count=conditional(cut,r,states,prev,age,8,n)
            active+=.5*calibrated(raw[cut:s],raw[s:],r[cut:s],r[s:])
            support=np.maximum(support,count[s:])
            seen_contrast|=(count[s:]>0)&(raw[s:]>prior[s:])
        gates={"tied_by_neighbor":np.ones(len(base),bool),"observed_context":support>0,
               "prior_strength_support":support>=32,"exceeds_marginal":seen_contrast}
        diagnostics[scope]={k:int(v.sum()) for k,v in gates.items()}
        days=t[s:]//DAY
        for day in np.unique(days):
            rows=np.flatnonzero(days==day)
            initial=daily_rank(base[rows],block["tie"][rows])
            scores.setdefault("original",np.empty(len(base),np.int32))[rows]=-initial
            for name,eligible in gates.items():
                ranking=supported_rank(initial,active[rows],eligible[rows])
                scores.setdefault(scope+"-"+name,np.empty(len(base),np.int32))[rows]=ranking
    return scores,diagnostics


def probe():
    original=np.arange(1,101)[::-1]
    np.testing.assert_array_equal(supported_rank(original,np.ones(100),np.ones(100,bool)),-original)
    np.testing.assert_array_equal(supported_rank(original,original,np.zeros(100,bool)),-original)
    extra=np.zeros(100)
    extra[:3]=10
    revised=supported_rank(original,extra,np.ones(100,bool))
    assert (revised[:3]>=-10).all() and (revised>=-50).sum()==50
    missing=np.full(100,np.nan)
    np.testing.assert_array_equal(supported_rank(original,missing,np.ones(100,bool)),-original)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset",choices=("short","archive","replication"))
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    probe()
    require_run_path(args.output)
    args.output.mkdir(parents=True,exist_ok=False)
    dump(args.output/"contract.json",{"profiles":8,"seed":42,"reserve":10,"budget":50,
         "code_sha256":sha256(Path(__file__))})
    with threadpool_limits(1):
        if args.dataset=="replication":
            compare_frozen_periods(args.output,study)
        else:
            experiment(args.dataset,args.output,study)

"""Compare fixed predecessor definitions across initializations on the same evidence and queues."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from file_context import DAY, sha256
from file_context_baselines import dump
from m2_validator_cross_relation import cross_predecessor
from m2_validator_delayed_graph import visible_successor
from m2_validator_finalists import local_distance
from m2_validator_graph_review import review
from m2_validator_graph_stream import ProfileGraph
from m2_validator_periods import experiment
from m2_validator_replication import compare_frozen_periods
from m2_validator_review import calibrated
from m2_validator_transitions import conditional, predecessor
from run_m2_preprocessing import require_run_path


def profile_priorities(time, r, source, target, state, cut, split, n, ticks_per_second=1):
    """Score fixed profile assignments at each role under the declared source clock."""
    day = DAY*ticks_per_second
    phase_end = np.full(len(time), time[-1], dtype=np.int64)
    phase_end[:cut], phase_end[cut:split] = time[cut]-1, time[split]-1
    deadline = np.minimum.reduce((time+3600*ticks_per_second, ((time//day)+1)*day-1, phase_end))
    result = {}
    for endpoint in (source, target):
        key = endpoint.astype(np.int64, copy=False)
        next_state, next_age, _ = visible_successor(time, key, state, deadline)
        choices = {"any": predecessor(time,key,state), "same": predecessor(time,key*n+r,state),
                   "cross": cross_predecessor(time,key,r,state), "future": (next_state,next_age)}
        for name, (previous, age) in choices.items():
            raw, margin, _ = conditional(cut,r,state,previous,age/ticks_per_second,8,n)
            current = calibrated(raw[cut:split],raw[split:],r[cut:split],r[split:])
            result[name] = result.get(name,0) + .5*current
        result["marginal"] = calibrated(margin[cut:split],margin[split:],r[cut:split],r[split:])
    return result


def lanes(block, seed):
    r = block["relation"].astype(int)
    graph = ProfileGraph(block, seed=seed)
    state = graph._profiles(block["X"][:,graph.columns], r)
    return profile_priorities(block["time"], r, block["source"], block["target"], state,
                              block["cut"], int(block["split"]), len(block["relations"]))


def study(block, seed, base=None):
    cut, split = block["cut"], int(block["split"])
    r, time = block["relation"], block["time"]
    if base is None:
        cols = [i for i,n in enumerate(block["names"]) if n.partition(":")[0] in ("context","temporal")]
        distance = local_distance(block["X"][:,cols], r, cut, 0, 42)
        base = calibrated(distance[:split-cut],distance[split-cut:],r[cut:split],r[split:])
    weights = lanes(block, seed)
    ranks, _ = review(base,weights,time[split:],block["tie"])
    return {k:v for k,v in ranks.items() if k=="original" or k.endswith("-10")}, {}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset", choices=("short","archive","replication"))
    cli.add_argument("--seed", required=True, type=int)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    require_run_path(args.output)
    args.output.mkdir(parents=True, exist_ok=False)
    dump(args.output/"contract.json", {"profiles":8, "seed":args.seed, "reserved":10, "daily_budget":50,
         "future_horizon_seconds":3600,"code_sha256":sha256(Path(__file__))})
    with threadpool_limits(1):
        callback = partial(study,seed=args.seed)
        if args.dataset == "replication":
            compare_frozen_periods(args.output,callback)
        else:
            experiment(args.dataset,args.output,callback)

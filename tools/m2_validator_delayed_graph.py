"""Compare prior and later profile evidence at the same source-day review deadline."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from file_context import DAY, sha256
from file_context_baselines import dump
from m2_validator_finalists import local_distance
from m2_validator_graph_review import review
from m2_validator_graph_stream import ProfileGraph
from m2_validator_periods import experiment
from m2_validator_replication import compare_frozen_periods
from m2_validator_review import calibrated
from m2_validator_transitions import conditional, predecessor
from run_m2_preprocessing import require_run_path


def visible_successor(time, key, state, deadline):
    following, seconds = predecessor(-time, key, state)
    # A conflicting next timestamp remains one observable state.
    visible = (following != -1) & (time+seconds <= deadline)
    return np.where(visible, following, -1), np.where(visible, seconds, 0), np.where(visible, seconds, deadline-time)


def study(block, horizon, seed=42):
    cut, split = block["cut"], int(block["split"])
    time, r = block["time"], block["relation"].astype(int)
    model = ProfileGraph(block, seed=seed)
    x = block["X"][:, model.columns]
    state = model._profiles(x, r)
    group_count = len(block["relations"])
    # A fitting or calibration example never refers across the next phase boundary.
    phase_end = np.empty(len(time), dtype=np.int64)
    phase_end[:cut], phase_end[cut:split], phase_end[split:] = time[cut]-1, time[split]-1, time[-1]
    cutoff = np.minimum(time+horizon, ((time//DAY)+1)*DAY-1)
    deadline = np.minimum(cutoff, phase_end)
    if np.any(deadline < time):
        raise ValueError("Reference cut split an equal timestamp")
    distance = local_distance(x, r, cut, 0, 42)
    base = calibrated(distance[:split-cut], distance[split-cut:], r[cut:split], r[split:])
    arms, waits = {}, []
    for role in ("source", "target"):
        key = block[role]
        past, pa = predecessor(time, key, state)
        future, fa, wait = visible_successor(time, key, state, deadline)
        future_relation, future_age, _ = visible_successor(time, key, r, deadline)
        waits.append(wait[split:])
        choices = {"past": (past, pa), "future": (future, fa), "future_gap": ((future != -1).astype(int), fa),
                   "future_relation": (future_relation, future_age)}
        for name, (previous, age) in choices.items():
            value, marginal, _ = conditional(cut, r, state, previous, age, 8, group_count)
            arm = calibrated(value[cut:split], value[split:], r[cut:split], r[split:])
            arms[name] = arms.get(name, 0) + .5 * arm
        arms["marginal"] = calibrated(marginal[cut:split], marginal[split:], r[cut:split], r[split:])
    arms["both_directions"] = .5*(arms["past"]+arms["future"])
    arms["past_future_gap"] = .5*(arms["past"]+arms["future_gap"])
    ranking, _ = review(base, arms, time[split:], block["tie"])
    finish = np.maximum(*waits)
    return {k: v for k, v in ranking.items() if k == "original" or k.endswith("-10")}, {
           "seconds_to_establish_both_successors_or_timeout_p50_p95_max": np.quantile(finish, [.5,.95,1]).tolist(),
           "rows_with_phase_shortening": int((deadline[split:] < cutoff[split:]).sum()),
           "rows_without_wait": int((finish == 0).sum())}


def probe():
    t = np.array([10, 10, 11, 12, 12, 19])
    state = np.array([2, 4, 1, 3, 4, 2])
    k = np.zeros(len(t), int)
    due = np.minimum(t+3, 19)
    z, age, wait = visible_successor(t,k,state,due)
    np.testing.assert_array_equal(z, [1,1,-2,-1,-1,-1])
    np.testing.assert_array_equal(age, [1,1,1,0,0,0])
    np.testing.assert_array_equal(wait, [1,1,1,3,3,0])
    changed = state.copy()
    changed[-1] = 0
    np.testing.assert_array_equal(visible_successor(t,k,changed,due)[0], z)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset", choices=("short", "archive", "replication"))
    cli.add_argument("--horizon-seconds", type=int, default=3600)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.horizon_seconds <= 0:
        cli.error("Use a positive observation horizon")
    probe()
    require_run_path(args.output)
    args.output.mkdir(parents=True, exist_ok=False)
    dump(args.output / "contract.json", {"profiles": 8, "seed": args.seed, "review_slots": 10,
         "horizon_seconds": args.horizon_seconds, "queue_deadline": "source day close",
         "phase_boundaries": "Exclude successors beyond reference, calibration and scoring intervals",
         "code_sha256": sha256(Path(__file__))})
    with threadpool_limits(1):
        callback = partial(study, horizon=args.horizon_seconds, seed=args.seed)
        if args.dataset == "replication":
            compare_frozen_periods(args.output, callback)
        else:
            experiment(args.dataset, args.output, callback)

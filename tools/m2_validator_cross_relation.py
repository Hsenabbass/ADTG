"""Ablate cross-relation evidence in the neighbor coordinates and the profile transition review."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

from file_context import DAY, sha256
from file_context_baselines import dump
from m2_validator_graph_review import review
from m2_validator_neighbors import coordinates
from m2_validator_periods import experiment
from m2_validator_replication import compare_frozen_periods
from m2_validator_review import calibrated
from m2_validator_transitions import conditional, fit_profile, predecessor
from run_m2_preprocessing import require_run_path


def keyed(keys, times):
    rows = np.empty(len(keys), dtype=[("key", "i8"), ("time", "i8")])
    rows["key"], rows["time"] = keys, times
    return rows


def cross_predecessor(time, keys, relation, profiles):
    previous = np.full(len(time), -1, dtype=int)
    age = np.zeros(len(time), dtype=np.int64)
    for focal in np.unique(relation):
        other = np.flatnonzero(relation != focal)
        if not len(other):
            continue
        query = np.flatnonzero(relation == focal)
        order = other[np.lexsort((time[other], keys[other]))]
        k, t, p = keys[order], time[order], profiles[order]
        begin = np.r_[0, np.flatnonzero((k[1:] != k[:-1]) | (t[1:] != t[:-1]))+1]
        lo = np.minimum.reduceat(p, begin)
        hi = np.maximum.reduceat(p, begin)
        state = np.where(lo == hi, lo, -2)
        reference = keyed(k[begin], t[begin])
        locations = np.searchsorted(reference, keyed(keys[query], time[query]), side="left")-1
        known = (locations >= 0) & (k[begin[np.maximum(locations, 0)]] == keys[query])
        pos = locations[known]
        previous[query[known]] = state[pos]
        age[query[known]] = time[query[known]] - t[begin[pos]]
    return previous, age


def features_for(names, relation, view):
    selected = []
    for j, name in enumerate(names):
        family, _, field = name.partition(":")
        if family not in ("temporal", "context"):
            continue
        head = field.partition("/")[0]
        if view == "all" or (view == "focal" and head == relation) or (
                view == "foreign" and head not in ("pooled", relation) and
                not field.startswith(f"previous/{relation}/")):
            selected.append(j)
    return selected


def represent(block, view):
    r, cut, split = block["relation"].astype(int), block["cut"], int(block["split"])
    distance = np.zeros(len(r)-cut)
    profile = np.empty(len(r), int)
    for g in np.unique(r):
        cols = features_for(block["names"], block["relations"][g], view)
        fit = np.flatnonzero(r[:cut] == g)
        if len(fit) < 128:
            fit = np.arange(cut)
        rows = np.flatnonzero(r == g)
        x = block["X"][:, cols]
        a, b = coordinates(x[fit], x[rows])
        profile[rows] = int(g)*8 + fit_profile(a, 8, 42).predict(b)
        model = NearestNeighbors(algorithm="brute", n_neighbors=32, n_jobs=1).fit(a)
        mask = rows >= cut
        query = rows[mask]
        points = b[mask]
        for begin in range(0, len(query), 2048):
            sl = slice(begin, begin+2048)
            distance[query[sl]-cut] = model.kneighbors(points[sl])[0].mean(axis=1)
    scores = calibrated(distance[:split-cut], distance[split-cut:], r[cut:split], r[split:])
    return scores, profile


def study(block):
    time, r = block["time"], block["relation"].astype(int)
    cut, split = block["cut"], int(block["split"])
    n = len(block["relations"])
    arrivals, states = {}, {}
    for view in ("all", "focal", "foreign"):
        arrivals[view], states[view] = represent(block, view)
    lanes, diag = {}, {}
    for name in ("all", "focal"):
        state = states[name]
        for role in ("source", "target"):
            key = block[role].astype(np.int64, copy=False)
            any_p, any_age = predecessor(time, key, state)
            same = predecessor(time, key*n+r, state)
            other = cross_predecessor(time, key, r, state)
            cross = (any_p >= 0) & (any_p//8 != r)
            within = (any_p >= 0) & (any_p//8 == r)
            if name == "all":
                diag[role] = {"latest_known_cross": int(cross[split:].sum()),
                              "latest_known_same": int(within[split:].sum()),
                              "strict_cross_exists": int((other[0][split:] != -1).sum())}
            # Keep the previous relation and gap, but erase the profile identity of selected transitions.
            # A fixed profile per relation preserves relation identity. The additional code avoids collisions.
            for arm, (prev, age) in {"any": (any_p, any_age), "same": same, "cross": other,
                    "erase_cross_profile": (np.where(cross, n*8+any_p//8, any_p), any_age),
                    "erase_same_profile": (np.where(within, n*8+any_p//8, any_p), any_age)}.items():
                # One spare relation-sized block holds the coarsened states. No target can use these codes.
                address_groups = n + (n+7)//8 if arm.startswith("erase") else n
                value, _, _ = conditional(cut, r, state, prev, age, 8, address_groups)
                score = calibrated(value[cut:split], value[split:], r[cut:split], r[split:])
                label = name+"_"+arm
                lanes[label] = lanes.get(label, 0) + .5*score
    ranks, _ = review(arrivals["all"], lanes, time[split:], block["tie"])
    own_ranks, _ = review(arrivals["focal"], {"focal": lanes["focal_same"]}, time[split:], block["tie"])
    result = {k: v for k, v in ranks.items() if k == "original" or k.endswith("-10")}
    result.update({name+"_arrival": v for name, v in arrivals.items()})
    result["focal_arrival_focal_same-10"] = own_ranks["focal-10"]
    return result, diag


def probe():
    t = np.array([1, 1, 2, 4, 4, 5, 6, 7])
    r = np.array([0, 1, 2, 1, 2, 0, 2, 1])
    key = np.array([3, 3, 3, 3, 3, 3, 9, 9])
    p = 8*r+np.arange(len(t))
    observed = cross_predecessor(t, key, r, p)
    expected, ages = [], []
    for i in range(len(t)):
        mask = (key == key[i]) & (r != r[i]) & (t < t[i])
        if mask.any():
            last = t[mask].max()
            profiles = np.unique(p[mask & (t == last)])
            expected.append(int(profiles[0]) if len(profiles) == 1 else -2)
            ages.append(t[i]-last)
        else:
            expected.append(-1)
            ages.append(0)
    np.testing.assert_array_equal(observed[0], expected)
    np.testing.assert_array_equal(observed[1], ages)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset", choices=("short", "archive", "replication"))
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    probe()
    require_run_path(args.output)
    args.output.mkdir(parents=True, exist_ok=False)
    dump(args.output/"contract.json", {"profiles": 8, "seed": 42, "review_slots": 10, "budget": 50,
         "code_sha256": sha256(Path(__file__))})
    with threadpool_limits(1):
        if args.dataset == "replication":
            compare_frozen_periods(args.output, study)
        else:
            experiment(args.dataset, args.output, study)

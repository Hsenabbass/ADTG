"""Causal pace distributions, balanced training quartets and bounded review ordering."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

DAY = 86400
NS = 10**9
EDGES = np.linspace(0., np.log1p(DAY), 33)
CENTERS = (EDGES[:-1] + EDGES[1:]) / 2


@dataclass
class TimingData:
    rows: pd.DataFrame
    profiles: np.ndarray
    profile_keys: list


def build_data(events, first_id):
    """Compute each target's causal pace and day-start reference, including potential donors."""
    t = events.timestamp.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    if np.any(np.diff(t) < 0) or not events.event_idx.is_monotonic_increasing or not events.event_idx.is_unique:
        raise ValueError("Expected canonical chronological events")
    ids = events.event_idx.to_numpy()
    start = ids.searchsorted(first_id)
    rows = events.iloc[start:][["event_idx","src_id","relation_id","action_id"]].copy().reset_index(drop=True)
    days = t // (DAY*NS)
    rows["day"] = days[start:]
    rows["clock"] = (t[start:] // (3600*NS)) % 24 // 4
    profile = np.full(len(rows), -1)
    pace = np.full(len(rows), np.nan)
    last_bin = np.full(len(rows), -1)
    support = np.full(len(rows), -1)
    dates = np.unique(days[start:])
    profiles, keys = [], []
    for (actor, relation), ix in events.groupby(["src_id","relation_id"], sort=True).indices.items():
        times = np.unique(t[ix])
        if len(times) < 3:
            continue
        day = times // (DAY*NS)
        valid = day[2:] == day[:-2]
        ends = times[2:][valid]
        values = np.log1p((times[2:][valid] - times[:-2][valid]) / (2*NS))
        end_days = ends // (DAY*NS)
        bins = np.clip(np.searchsorted(EDGES, values, side="right")-1, 0, len(CENTERS)-1)
        targets = ix[ix >= start]
        pos = times.searchsorted(t[targets]) - 1
        bounded = np.maximum(pos, 2)
        valid_recent = (pos >= 2) & (day[bounded-2] == days[targets]) & (day[bounded] == days[targets])
        use = targets[valid_recent]
        if len(use):
            p = pos[valid_recent]
            pace[use-start] = np.log1p((times[p]-times[p-2]) / (2*NS))
            last_bin[use-start] = np.floor(np.log2(1+(t[use]-times[p])/(60*NS))).astype(int)
        # Historic samples use three same-day timestamps, so excluding the end date
        # at either boundary also excludes every window straddling that boundary.
        left = end_days.searchsorted(dates-84)
        right = end_days.searchsorted(dates-7)
        use_days = days[use]
        for d, lo, hi in zip(dates, left, right, strict=True):
            n = hi-lo
            if n < 8 or len(np.unique(end_days[lo:hi])) < 3:
                continue
            selected = use[use_days.searchsorted(d):use_days.searchsorted(d, side="right")] - start
            bucket = int(np.log2(n))//2
            profile[selected] = len(profiles)
            support[selected] = bucket
            keys.append((int(d),int(relation),bucket,int(actor)))
            profiles.append(np.bincount(bins[lo:hi], minlength=len(CENTERS))/n)
    rows["profile"], rows["pace"], rows["last_bin"], rows["support"] = profile, pace, last_bin, support
    return TimingData(rows, np.asarray(profiles,dtype=np.float32).reshape(-1,len(CENTERS)), keys)


def features(pace, profiles):
    diff = CENTERS[None,:] - np.asarray(pace)[:,None]
    columns = [np.sum(profiles*np.exp(-.5*(diff/width)**2), axis=1) for width in (.35,.8,1.6)]
    for side in (-1.,1.):
        columns.append(np.sum(profiles*np.clip(side*diff/2,0,1),axis=1))
    return np.column_stack(columns)


def pairs(rows, rng):
    """Disjoint actor pairs within matched strata. Only oversubscribed actors are trimmed."""
    eligible = rows.loc[rows.profile.ge(0)]
    groups = ["day","relation_id","action_id","clock","last_bin","support"]
    left, right = [], []
    for _, idx in eligible.groupby(groups, sort=False).indices.items():
        if len(idx) < 2:
            continue
        sub = eligible.iloc[idx]
        order = rng.permutation(len(sub))
        actors = sub.src_id.to_numpy()[order]
        actor_codes, counts = np.unique(actors,return_inverse=False,return_counts=True)
        major = actor_codes[counts.argmax()]
        other = len(actors)-counts.max()
        if not other:
            continue
        if counts.max() > other:
            order = order[(actors != major) | (np.cumsum(actors == major) <= other)]
        # Random group order and within-actor order, then rotate by half a pool.
        acts = sub.src_id.to_numpy()[order]
        unique, inverse = np.unique(acts,return_inverse=True)
        order = order[np.argsort(rng.permutation(len(unique))[inverse],kind="stable")]
        half = len(order)//2
        a, b = sub.index.to_numpy()[order[:half]], sub.index.to_numpy()[order[-half:]]
        left.extend(a)
        right.extend(b)
    return np.asarray(left,dtype=int), np.asarray(right,dtype=int)


def permuted_profiles(keys, seed):
    out = np.full(len(keys),-1)
    groups = {}
    for i,(day,relation,support,_) in enumerate(keys):
        groups.setdefault((day,relation,support),[]).append(i)
    for key, group in groups.items():
        if len(group)>1:
            rng = np.random.default_rng([seed, *(int(x) & 0xffffffff for x in key)])
            order = rng.permutation(sorted(group,key=lambda i: keys[i][3]))
            out[order] = np.roll(order,1)
    return out


def bounded_order(base, evidence, threshold, limit=3):
    """Return row offsets in review order, respecting rank + limit deadlines."""
    if limit < 0:
        raise ValueError("Displacement limit must be nonnegative")
    used = np.zeros(len(base),dtype=bool)
    strong = np.flatnonzero(evidence[base] > threshold)
    strong = strong[np.argsort(-evidence[base][strong],kind="stable")]
    first = promote = 0
    final = []
    for slot in range(len(base)):
        while used[first]:
            first += 1
        while promote < len(strong) and used[strong[promote]]:
            promote += 1
        pick = first
        if first+limit > slot and promote < len(strong):
            pick = strong[promote]
        used[pick] = True
        final.append(base[pick])
    return np.asarray(final,dtype=int)

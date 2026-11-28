"""Causal review priorities for typed timestamped events with arbitrary entity identities."""

from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import nbinom


def nanoseconds(timestamps):
    return pd.to_datetime(timestamps, utc=True).astype("datetime64[ns, UTC]").astype("int64").to_numpy()


def volume_evidence(history, queries, *, window="1D", period="7D", repeats=12):
    """Personal count surprise at matched earlier clock times, in negative natural-log units.

    Both frames use actor, relation and timestamp columns; IDs need only be hashable.
    A comparison week is available once its whole count window follows the actor's
    first observed event. Tied events and future rows never enter a count.
    """
    window_ns, period_ns = pd.Timedelta(window).value, pd.Timedelta(period).value
    if not 0 < window_ns <= period_ns or repeats < 2:
        raise ValueError("Use positive nonoverlapping reference windows and at least two repeats")
    if not queries.index.is_unique or queries[["actor","relation","timestamp"]].isna().any().any():
        raise ValueError("Query IDs must be unique and actor, relation and timestamp must be present")
    times = nanoseconds(history.timestamp)
    if np.any(np.diff(times)<0):
        raise ValueError("History must be in timestamp order")
    now = pd.Series(nanoseconds(queries.timestamp), index=queries.index)
    entered = pd.Series(times).groupby(history.actor.to_numpy(),sort=False).min()
    posting_rows = history.groupby(["actor","relation"],sort=False,observed=True).indices
    result = pd.Series(0., index=queries.index)
    offsets = np.arange(repeats+1, dtype=np.int64)*period_ns
    for key, rows in queries.groupby(["actor","relation"], sort=False,observed=True).groups.items():
        actor, _relation = key
        if key not in posting_rows or actor not in entered:
            continue
        posting = times[posting_rows[key]]
        cutoffs = now.loc[rows].to_numpy()[:,None]-offsets
        counts = posting.searchsorted(cutoffs,side="left")-posting.searchsorted(cutoffs-window_ns,side="left")
        available = cutoffs[:,1:]-window_ns >= entered[actor]
        n = available.sum(axis=1)
        enough = n>=2
        if not enough.any():
            continue
        ref = counts[enough,1:]
        valid = available[enough]
        n = n[enough]
        total = (ref*valid).sum(axis=1)
        empirical_mean = total/n
        mean = (total+.5)/n
        variance = (((ref-empirical_mean[:,None])**2)*valid).sum(axis=1)/(n-1)
        variance = np.maximum(variance, mean*(1+1/n))
        shape = mean**2/(variance-mean)
        prob = mean/variance
        tail = nbinom.sf(counts[enough,0]-1,shape,prob)
        result.loc[rows[enough]] = -np.log(np.maximum(tail,np.finfo("float64").tiny))
    return result


def empirical_upper_tail(calibration, targets, *, minimum=100):
    """Upper tail rank with conservative ties and a pooled fallback for sparse types."""
    pooled = np.sort(calibration.evidence.to_numpy())
    if not len(pooled):
        raise ValueError("The calibration sample is empty")
    groups = {key:np.sort(rows.evidence.to_numpy())
              for key,rows in calibration.groupby("relation",sort=False,observed=True) if len(rows)>=minimum}
    result = pd.Series(index=targets.index,dtype="float64")
    for key,ids in targets.groupby("relation",sort=False,observed=True).groups.items():
        reference = groups.get(key,pooled)
        above = len(reference)-reference.searchsorted(targets.loc[ids,"evidence"].to_numpy(),side="left")
        result.loc[ids]=(above+1)/(len(reference)+1)
    return result


def volume_review_order(baseline, actors, tail, *, tier=50, slots=5, alpha=.01, tiers=2):
    """Build one nested order, giving unused optional slots back to the baseline."""
    if not 0<slots<tier or not 0<alpha<1 or tiers<1:
        raise ValueError("Invalid tier, slot count or tail threshold")
    if not baseline.is_unique:
        raise ValueError("Daily event identifiers must be unique")
    priority=tail.loc[baseline]
    strong=priority[priority.le(alpha)].sort_values(kind="stable").index
    order,seen,inserted_actors=[],set(),set()
    for block in range(tiers):
        end=min(len(baseline),(block+1)*tier)
        if len(order)==end:
            break
        keep=min(end,block*tier+tier-slots)
        for idx in baseline:
            if len(order)==keep:
                break
            if idx not in seen:
                order.append(idx)
                seen.add(idx)
        for idx in strong:
            if len(order)==end:
                break
            actor=actors[idx]
            if idx not in seen and actor not in inserted_actors:
                order.append(idx)
                seen.add(idx)
                inserted_actors.add(actor)
        for idx in baseline:
            if len(order)==end:
                break
            if idx not in seen:
                order.append(idx)
                seen.add(idx)
    return order+[idx for idx in baseline if idx not in seen]


def outward_evidence(events, scores, *, horizon="8h", half_life="8h"):
    """Best earlier score on a different pair, looking up each endpoint and seen relation."""
    times=nanoseconds(events.timestamp)
    if not events.index.equals(scores.index) or np.any(np.diff(times)<0):
        raise ValueError("Scores must align with a chronologically ordered event stream")
    limit,scale=pd.Timedelta(horizon).value,pd.Timedelta(half_life).value
    if min(limit,scale)<=0:
        raise ValueError("Horizon and half-life must be positive")
    history=defaultdict(dict)
    result=np.zeros(len(events))
    src, dst, rel=(events[k].to_numpy() for k in ("actor","counterpart","relation"))
    values=scores.to_numpy()
    starts=np.r_[0,np.flatnonzero(np.diff(times))+1,len(times)]
    for left,right in zip(starts[:-1],starts[1:],strict=True):
        now=times[left]
        for i in range(left,right):
            highest=0.
            for endpoint,other in (((0,src[i]),dst[i]),((1,dst[i]),src[i])):
                for posting in history[endpoint].values():
                    eligible=next((row for row in posting if row[0]!=other),None)
                    if eligible is not None:
                        age=now-eligible[1]
                        assert age>0
                        if age<=limit:
                            highest=max(highest,eligible[2]*2**(-age/scale))
            result[i]=highest
        for i in range(left,right):
            for endpoint,other in (((0,src[i]),dst[i]),((1,dst[i]),src[i])):
                postings=history[endpoint]
                previous=postings.get(rel[i],())
                postings[rel[i]]=[(other,now,values[i])]+[row for row in previous if row[0]!=other][:1]
    return pd.Series(result,index=events.index)

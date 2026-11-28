"""Measure whether an observed event type has increased in an actor's recent activity."""

import numpy as np
import pandas as pd
from scipy.special import xlogy


def _within(posting, now, begin, end):
    return posting.searchsorted(now-end, side="left") - posting.searchsorted(now-begin, side="left")


def _kl(a, p):
    return xlogy(a,a/p) + xlogy(1-a,(1-a)/(1-p))


def activity_mix_evidence(history, queries, *, actor="actor", relation="relation", timestamp="timestamp",
                          recent="7D", reference_gap="28D", reference_length="84D", minimum_reference=20):
    """One-versus-rest signed binomial deviance, evaluated for the current event type.

    Counts use strict prefixes even when history includes the query or later rows.
    The observed query itself supplies exactly one additional count. Each comparison
    has one half-count on each side regardless of the number of distinct relations.
    If an actor has insufficient reference traffic, its evidence is zero.
    """
    short, gap, long = (pd.Timedelta(value).value for value in (recent,reference_gap,reference_length))
    if not 0 < short <= gap or long <= 0 or minimum_reference < 0:
        raise ValueError("Expected positive, nonoverlapping recent/reference windows")
    if not queries.index.is_unique or queries[[actor,relation,timestamp]].isna().any().any():
        raise ValueError("Query identifiers must be unique and event fields must be present")
    def times(frame):
        return pd.to_datetime(frame[timestamp],utc=True).astype("datetime64[ns, UTC]").astype("int64").to_numpy()
    seen=times(history)
    if np.any(np.diff(seen)<0):
        raise ValueError("History must be in chronological order")
    now=times(queries)
    by_actor=history.groupby(actor,sort=False,observed=True).indices
    typed=history.groupby([actor,relation],sort=False,observed=True).indices
    counts=np.zeros((len(queries),4),dtype=np.int64)
    for user,rows in queries.groupby(actor,sort=False,observed=True).indices.items():
        if user in by_actor:
            posting=seen[by_actor[user]]
            counts[rows,0]=_within(posting,now[rows],short,0)
            counts[rows,1]=_within(posting,now[rows],gap+long,gap)
    for key,rows in queries.groupby([actor,relation],sort=False,observed=True).indices.items():
        if key in typed:
            posting=seen[typed[key]]
            counts[rows,2]=_within(posting,now[rows],short,0)
            counts[rows,3]=_within(posting,now[rows],gap+long,gap)
    n_recent=counts[:,0]+2.
    n_reference=counts[:,1]+1.
    hit_recent=counts[:,2]+1.5
    hit_reference=counts[:,3]+.5
    a, b=hit_recent/n_recent, hit_reference/n_reference
    pooled=(hit_recent+hit_reference)/(n_recent+n_reference)
    deviance=2*(n_recent*_kl(a,pooled)+n_reference*_kl(b,pooled))
    valid=(a>b)&(counts[:,1]>=minimum_reference)
    return pd.Series(np.where(valid,np.maximum(deviance,0.),0.),index=queries.index,name="activity_shift")

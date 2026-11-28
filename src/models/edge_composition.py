"""Causal relation mix of a dyad and of the endpoints' disjoint outside traffic."""
from bisect import bisect_left
from functools import lru_cache
from math import log1p

from src.models.history import NS

DAY = 86400 * NS
WIDTH = 12


class EdgeComposition:
    def __init__(self, pairs, actors, destinations):
        self.postings = (pairs, actors, destinations)
        self.counts = lru_cache(maxsize=131072)(self._counts)

    def _counts(self, relation, pair, now, cutoff):
        recent, older = [], []
        for posts, key in zip(self.postings, (pair, pair[:1], pair[1:]), strict=True):
            post = posts.get((relation, *key))
            if post is None:
                recent.append(0)
                older.append(0)
                continue
            t = post.times
            end = bisect_left(t, cutoff)
            mid = bisect_left(t, now-DAY, hi=end)
            start = bisect_left(t, now-57*DAY, hi=mid)
            recent.append(end-mid)
            older.append(mid-start)
        # Each endpoint posting includes every pair event exactly once.
        def disjoint(count):
            p, u, v = count
            return p, u-p, v-p
        return disjoint(recent), disjoint(older)

    def features(self, relation, pair, now, relations, donor=None, donor_pair=None, history_end=None):
        counts = []
        for rid in relations:
            swap = rid == donor
            source = donor_pair if swap else pair
            cutoff = min(now,history_end) if swap and history_end is not None else now
            counts.append(self.counts(rid, source, now, cutoff))
        own = relations.index(relation)
        result = []
        for scope in range(3):
            recent = [c[0][scope] for c in counts]
            older = [c[1][scope] for c in counts]
            n, m = sum(recent), sum(older)
            prior = (older[own]+.5)/(m+len(counts)*.5)
            posterior = (recent[own]+prior)/(n+1)
            result.extend((prior,posterior,log1p(m),log1p(n)))
        return tuple(result)

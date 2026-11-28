"""Anonymous partner frequency and concentration in disjoint event-count windows."""
from bisect import bisect_left, bisect_right
from collections import Counter
from functools import lru_cache

WIDTH_PER_RELATION = 12
WINDOWS = ((0, 8), (8, 72))


def window_bounds(times, end, skip, limit):
    left, right = max(0, end - limit), max(0, end - skip)
    if left < right and left > 0 and times[left - 1] == times[left]:
        left = bisect_right(times, times[left], left, right)
    if left < right and right < end and times[right - 1] == times[right]:
        right = bisect_left(times, times[right], left, right)
    return left, right


class PartnerAllocation:
    def __init__(self, users, computers):
        self.postings = (users, computers)
        self.summary = lru_cache(maxsize=32768)(self._summary)

    def _summary(self, direction, relation, node, end):
        posting = self.postings[direction][relation, node]
        windows = []
        for skip, limit in WINDOWS:
            left, right = window_bounds(posting.times, end, skip, limit)
            events = posting.events[left:right]
            counts = Counter(e.user if direction else e.computer for e in events)
            n = len(events)
            concentration = sum(v * (v - 1) for v in counts.values()) / (n * (n - 1)) if n > 1 else 0.
            windows.append((counts, n, concentration, n / (limit - skip)))
        return windows

    def features(self, relation, pair, cutoff):
        result = []
        for direction, node in enumerate(pair):
            posting = self.postings[direction].get((relation, node))
            end = bisect_left(posting.times, cutoff) if posting else 0
            if not end:
                result.extend((0.,) * 6)
                continue
            for counts, n, concentration, support in self.summary(direction, relation, node, end):
                share = counts[pair[1-direction]] / n if n else 0.
                result.extend((share, concentration, support))
        return tuple(result)

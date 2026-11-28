"""Prefix-only actor/relation rhythm and matched within-day timing alternatives."""

from bisect import bisect_left, bisect_right
from dataclasses import replace
from functools import lru_cache
from math import expm1, log1p, sqrt

import numpy as np

from src.models.history import NS

HOUR = 3600 * NS
DAY = 24 * HOUR
WIDTH = 8
MIN_GAPS = 8
DAY_LOG_AGE = float(np.float32(log1p(24)))


class RhythmIndex:
    """Cumulative sufficient statistics over distinct actor/relation arrival times."""

    def __init__(self, users, start):
        self.start = start
        self.series = {}
        for key, posting in users.items():
            times = np.unique(np.asarray(posting.times, dtype=np.int64))
            phase = (2 * np.pi / DAY) * (times % DAY)
            valid = np.r_[False, np.diff(times // DAY) == 0]
            gaps = np.r_[0., np.log1p(np.diff(times) / HOUR)] * valid
            columns = np.column_stack((np.sin(phase), np.cos(phase), valid, gaps, gaps*gaps))
            self.series[key] = times, np.vstack((np.zeros(5), columns.cumsum(axis=0)))
        self.features = lru_cache(maxsize=32768)(self._features)

    def _features(self, relation, actor, target, cutoff):
        begin, end = target - 84*DAY, min(target - 7*DAY, cutoff)
        exposure = max(0, end - max(self.start, begin)) / DAY
        series = self.series.get((relation, actor))
        if series is None or end <= begin:
            return (0., 0., 0., 0., 0., 0., log1p(exposure), 0.)
        times, sums = series
        left, right = bisect_left(times, begin), bisect_left(times, end)
        count = right - left
        if count == 0:
            return (0., 0., 0., 0., 0., 0., log1p(exposure), 0.)
        sine, cosine = (sums[right, :2] - sums[left, :2]) / count
        # Both endpoints of each included same-calendar-day gap must be in range.
        n, total, squares = sums[right, 2:] - sums[left+1, 2:]
        supported = n >= MIN_GAPS
        mean = total / n if supported else 0.
        spread = sqrt(max(0., squares/n - mean*mean)) if supported else 0.
        return (mean, spread, sine, cosine, log1p(count), log1p(n), log1p(exposure), float(supported))


def matched_timing(example, event, relation_position, reference):
    """Return an alternative only when the recent cadence moves further from its reference."""
    if not reference[-1]:
        return None
    block = example.relations[relation_position]
    ages = [tuple(float(x) for x in group.rows[:, 3]) for group in block.groups]
    day_edge = (event.time % DAY) / HOUR
    boundary = log1p(day_edge)
    if not day_edge:
        return None
    # Require complete retained rolling-day histories in all three disjoint scopes.
    if any(sum(x <= DAY_LOG_AGE for x in group_ages) != round(expm1(group.scalars[1]))
           for group_ages, group in zip(ages, block.groups, strict=True)):
        return None
    actor_ages = sorted({x for group in ages[:2] for x in group if x < boundary})
    if len(actor_ages) < 3:
        return None
    anchors = sorted({0., day_edge, *(expm1(group[-1]) for group in ages if group and group[-1] < boundary)})
    hours = {x: expm1(x) for group in ages for x in group if x < boundary}

    def warp(value, stretch):
        if value in anchors:
            return value
        i = bisect_right(anchors, value)
        left, right = anchors[i-1:i+1]
        f = (value-left)/(right-left)
        return left + (right-left) * stretch*f/(1+(stretch-1)*f)

    def discrepancy(sequence):
        return abs(sum(log1p(b-a) for a, b in zip(sequence, sequence[1:])) /
                   (len(sequence)-1) - reference[0])

    original = discrepancy([hours[x] for x in actor_ages])
    candidates = [{x: warp(v, factor) for x, v in hours.items()} for factor in (.5, 2.)]
    changes = [discrepancy([candidate[x] for x in actor_ages]) for candidate in candidates]
    best = int(changes[1] > changes[0])
    if changes[best] <= original + 1e-5:
        return None
    mapping = {x: log1p(y) for x, y in candidates[best].items()}
    groups = []
    for group, group_ages in zip(block.groups, ages, strict=True):
        rows = group.rows.copy()
        rows[:, 3] = [mapping.get(x, x) for x in group_ages]
        rows.setflags(write=False)
        groups.append(replace(group, rows=rows))
    blocks = list(example.relations)
    blocks[relation_position] = replace(block, groups=tuple(groups))
    return replace(example, relations=tuple(blocks))

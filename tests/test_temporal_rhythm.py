"""Prefix and invariance checks for the four-way temporal screen."""

from math import expm1, log1p
from types import SimpleNamespace

import numpy as np

from src.models.one_hop import OneHopConfig
from src.models.temporal_rhythm import DAY, HOUR, RhythmIndex, matched_timing
from tools.audit_tsc_views import temporal_panel


def test_both_gap_endpoints_and_cutoff_boundaries():
    target = 100*DAY + HOUR
    left, end = target - 84*DAY, target - 7*DAY
    times = [left-1, left, *[left+i*HOUR//2 for i in range(1, 9)], end, end, target]
    index = RhythmIndex({(0, 1): SimpleNamespace(times=times)}, left-DAY)
    values = index.features(0, 1, target, target)
    np.testing.assert_allclose(values[:2], [log1p(.5), 0], atol=1e-8)
    np.testing.assert_allclose(values[4:], [log1p(9), log1p(8), log1p(77), 1])
    assert index.features(0, 1, target, left+4*HOUR)[-1] == 0
    assert index.features(1, 1, target, target)[4] == 0
    changed = RhythmIndex({(0, 1): SimpleNamespace(times=times[:-3])}, left-DAY)
    np.testing.assert_array_equal(values, changed.features(0, 1, target, target))


def test_synthetic_older_rhythm_is_visible_and_matched_exercise_preserves_controls():
    grid, _ = temporal_panel(4, OneHopConfig(latest=16, rhythm_history=True))
    assert grid[0].rhythm[0] < grid[2].rhythm[0]
    event = SimpleNamespace(time=11*HOUR)
    for genuine in grid:
        altered = matched_timing(genuine, event, 0, genuine.rhythm)
        assert altered.current == genuine.current and altered.rhythm == genuine.rhythm
        assert altered.relations[1] is genuine.relations[1]
        old, new = genuine.relations[0], altered.relations[0]
        assert old.elapsed == new.elapsed and old.prefix_counts == new.prefix_counts
        assert old.latest_times == new.latest_times
        for a, b in zip(old.groups, new.groups, strict=True):
            assert a.scalars == b.scalars
            np.testing.assert_array_equal(a.rows[:, :3], b.rows[:, :3])
            np.testing.assert_array_equal(a.rows[:, 4:], b.rows[:, 4:])
            if len(a.rows):
                assert a.rows[-1, 3] == b.rows[-1, 3]
                assert np.all(np.diff(b.rows[:, 3]) < 0)
                older = a.rows[:, 3] >= log1p(11)
                np.testing.assert_array_equal(a.rows[older], b.rows[older])
        def mismatch(rows):
            hours = sorted(expm1(x) for x in rows[:, 3] if x < log1p(11))
            return abs(np.log1p(np.diff(hours)).mean() - genuine.rhythm[0])
        assert mismatch(new.groups[0].rows) > mismatch(old.groups[0].rows)
        assert matched_timing(genuine, event, 0, (0.,)*8) is None


def test_overlap_latest_anchors_and_dense_scope_fallback():
    from src.models.one_hop import OneHopReplay
    from tests.test_history_and_contrasts import partitions, row

    target = 120*86400 + 17*3600
    older = [row(target-40*86400-i*60, 1, 2, 0, split="warmup") for i in range(16)]
    recent = [row(target-minutes*60, user, pc, 0, split="warmup")
              for user, pc, offsets in ((1,2,[2,5,10,16]), (1,3,[3,8,11,16]), (4,2,[1,6,12]))
              for minutes in offsets]
    warm, train, _ = partitions([*older, *recent, row(target, 1, 2, 0)])
    for limit in (2, 16):
        replay = OneHopReplay(warm, train, config=OneHopConfig(latest=limit, rhythm_history=True))
        replay._seek(len(warm))
        event = replay.next_group()[0]
        observed = replay.build(event)
        altered = matched_timing(observed, event, 0, observed.rhythm)
        if limit == 2:
            assert altered is None
            continue
        assert altered is not None
        mapping = {}
        for original, alternative in zip(observed.relations[0].groups, altered.relations[0].groups, strict=True):
            xs, ys = original.rows[:, 3], alternative.rows[:, 3]
            assert xs[-1] == ys[-1]
            for x, y in zip(xs, ys, strict=True):
                assert mapping.setdefault(x, y) == y
        assert np.all(np.diff([mapping[x] for x in sorted(mapping)]) > 0)

"""Causal counts and same-duration reference windows for typed event histories."""

import numpy as np


WINDOWS = (3600, 86_400, 604_800)
REFERENCE_WINDOWS = 4


class GroupedTimeCounts:
    """Index a sequence of records by scope key and timestamp."""

    def __init__(self, keys, times, origin, span):
        self.origin = origin
        self.span = span
        self.ordered = np.sort(self.encode(keys, times))

    def encode(self, keys, times):
        offsets = times - self.origin
        if (np.any(keys < 0) or np.any(offsets < 0) or np.any(offsets >= self.span)
                or int(keys.max(initial=0)) > (np.iinfo(np.int64).max - self.span) // self.span):
            raise ValueError("Scope or timestamp is outside the count index domain")
        return keys * self.span + offsets

    def before(self, keys, times, beginnings):
        return np.searchsorted(self.ordered, self.encode(keys, times), side="left") - beginnings

    def first(self, keys):
        return np.searchsorted(self.ordered, keys * self.span, side="left")


def window_support(times, source_start, window):
    observed = np.maximum(times - source_start, 0)
    coverage = np.minimum(observed / window, 1.0)
    support = np.clip(observed // window - 1, 0, REFERENCE_WINDOWS)
    return coverage, support


def rolling_pair(index, keys, times, beginnings, cumulative, window, support):
    older = index.before(keys, times - window, beginnings)
    reference_begin = index.before(keys, times - (support + 1) * window, beginnings)
    recent = cumulative - older
    total = older - reference_begin
    expected = np.divide(total, support, out=np.zeros(len(times)), where=support > 0)
    available = support > 0
    raw = np.where(available, np.log1p(recent), 0.0)
    relative = np.where(available, raw - np.log1p(expected), 0.0)
    return raw, relative


def context_columns(logs, actions, scopes):
    targets = logs["file"]
    times = targets["time"].to_numpy(dtype=np.int64)
    first = {source: int(frame["time"].iloc[0]) for source, frame in logs.items()}
    origin = min(first.values()) - (1 + REFERENCE_WINDOWS) * max(WINDOWS)
    span = max(int(frame["time"].iloc[-1]) for frame in logs.values()) - origin + 1
    raw, relative, common_names = {}, {}, []
    for source, frame in logs.items():
        support = {}
        for window in WINDOWS:
            coverage, periods = window_support(times, first[source], window)
            support[window] = periods
            fields = {
                f"{source}_{window}_coverage": coverage.astype(np.float32),
                f"{source}_{window}_reference_windows": periods.astype(np.float32) / REFERENCE_WINDOWS,
            }
            raw.update(fields)
            relative.update(fields)
            common_names.extend(fields)
        for kind, action in actions:
            if kind != source:
                continue
            history = frame[frame["activity"].eq(action)]
            events = history["time"].to_numpy(dtype=np.int64)
            for scope in scopes:
                keys = targets[scope].to_numpy(dtype=np.int64)
                index = GroupedTimeCounts(history[scope].to_numpy(dtype=np.int64), events, origin, span)
                beginnings = index.first(keys)
                cumulative = index.before(keys, times, beginnings)
                prefix = f"{source}/{action}/{scope}"
                name = f"{prefix}/cumulative"
                raw[name] = relative[name] = np.log1p(cumulative).astype(np.float32)
                common_names.append(name)
                for window in WINDOWS:
                    a, b = rolling_pair(index, keys, times, beginnings, cumulative, window, support[window])
                    name = f"{prefix}/{window}"
                    raw[name], relative[name] = a.astype(np.float32), b.astype(np.float32)
    return raw, relative, tuple(common_names)


def check_counts():
    times = np.array([2, 6, 7, 10, 12, 15, 15, 20, 24])
    keys = np.array([3, 3, 1, 3, 3, 3, 3, 1, 3])
    query_times = np.array([10, 12, 15, 15, 25])
    query_keys = np.array([3, 3, 3, 1, 3])
    window = 5
    index = GroupedTimeCounts(keys, times, 0, 40)
    coverage, support = window_support(query_times, 2, window)
    starts = index.first(query_keys)
    cumulative = index.before(query_keys, query_times, starts)
    expected_raw, expected_relative = [], []
    for t, key, period_count in zip(query_times, query_keys, support, strict=True):
        prior = times[keys == key]
        recent = np.count_nonzero((t - window <= prior) & (prior < t))
        ref = [
            np.count_nonzero((t - (j + 1) * window <= prior) & (prior < t - j * window))
            for j in range(1, period_count + 1)
        ]
        expected_raw.append(np.log1p(recent) if ref else 0)
        expected_relative.append(np.log((recent + 1) / (np.mean(ref) + 1)) if ref else 0)
    actual = rolling_pair(index, query_keys, query_times, starts, cumulative, window, support)
    np.testing.assert_allclose(actual, [expected_raw, expected_relative], atol=1e-15)
    np.testing.assert_array_equal(cumulative, [2, 3, 4, 1, 7])
    np.testing.assert_array_equal(support, [0, 1, 1, 1, 3])
    assert np.all(coverage == 1.0)


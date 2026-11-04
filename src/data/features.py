"""O(N) causal feature pass; all members of a timestamp group share prior state."""
from collections import deque
import numpy as np
import pandas as pd
from .schema import ELAPSED, MASKS, SCOPES

DEFAULT_WINDOWS = (3600, 86400)


def count_columns(windows=DEFAULT_WINDOWS):
    return tuple(f'count_{s}_{int(w)}s' for w in windows for s in SCOPES)


def compute_causal_features(events, windows=DEFAULT_WINDOWS):
    """Return a copy with six elapsed/masks and six counts per window.

    Windows include their left boundary: [t-W, t). Amortized O(N * |windows|).
    This consumes observed fields only; it never accepts evaluator annotations.
    """
    if {'label', 'incident_ids', 'scenario_ids', 'file_tree'}.intersection(events):
        raise ValueError('Forbidden model-facing columns')
    if any(int(w) != w or w <= 0 for w in windows) or len(set(windows)) != len(windows):
        raise ValueError('Windows must be unique positive integer seconds')
    n = len(events)
    ts = events.timestamp.to_numpy(dtype='datetime64[ns]').view('int64')
    if n > 1 and (np.diff(ts) < 0).any():
        raise ValueError('Feature pass requires chronological input')
    src, dst, rel = (events[c].to_numpy() for c in ('src_id', 'dst_id', 'relation_id'))
    elapsed = np.full((n, 6), np.nan)
    counts = np.zeros((n, 6 * len(windows)), dtype=np.int64)
    last = [{} for _ in range(6)]
    queues = [[{} for _ in range(6)] for _ in windows]
    bounds = np.r_[0, np.flatnonzero(np.diff(ts)) + 1, n] if n else [0]
    for a, b in zip(bounds[:-1], bounds[1:]):
        t = int(ts[a])
        # Read all group features before committing any event.
        for i in range(a, b):
            keys = (int(src[i]), int(src[i]), int(dst[i]), int(dst[i]),
                    (int(src[i]), int(dst[i])), (int(src[i]), int(dst[i])))
            for j, key in enumerate(keys):
                prev = last[j].get(key)
                if prev is not None:
                    elapsed[i, j] = (t - prev) / 1e9
                for wi, w in enumerate(windows):
                    q = queues[wi][j].get(key)
                    if q is not None:
                        cutoff = t - int(w) * 1_000_000_000
                        while q and q[0] < cutoff:
                            q.popleft()
                        counts[i, wi * 6 + j] = len(q)
        for i in range(a, b):
            r = int(rel[i])
            if r not in (0, 1):
                raise ValueError('Unknown relation in feature tracker')
            for j, key in ((r, int(src[i])), (2+r, int(dst[i])),
                           (4+r, (int(src[i]), int(dst[i])))):
                last[j][key] = t
                for wi, w in enumerate(windows):
                    q = queues[wi][j].setdefault(key, deque())
                    cutoff = t - int(w) * 1_000_000_000
                    while q and q[0] < cutoff:
                        q.popleft()
                    q.append(t)
    out = events.copy()
    for j, (el, mask) in enumerate(zip(ELAPSED, MASKS)):
        out[el] = elapsed[:, j]
        out[mask] = np.isfinite(elapsed[:, j])
    for j, col in enumerate(count_columns(windows)):
        out[col] = counts[:, j]
    return out


class TrainOnlyPreprocessor:
    """Fit category vocabularies and optional continuous transforms on train only.

    Stored event features stay in raw units; transforms are optional consumers.
    Existing IsolationForestDetector continues to fit its own preprocessing.
    """
    def __init__(self, windows=DEFAULT_WINDOWS):
        self.windows = tuple(windows)
        self.record = None

    def fit(self, train):
        if len(train) == 0 or not (train.split == 'train').all():
            raise ValueError('Preprocessing fit requires nonempty train-only rows')
        vocabs = {}
        for col in ('role', 'department'):
            vocabs[col] = {v: i for i, v in enumerate(sorted(set(train[col].dropna().astype(str))))}
        cols = list(ELAPSED) + list(count_columns(self.windows))
        x = train[cols].to_numpy(dtype=float)
        log_x = np.log1p(x)
        fill = np.zeros(len(cols))
        medians = []
        for j in range(6):
            valid = log_x[np.isfinite(log_x[:, j]), j]
            medians.append(float(np.median(valid)) if len(valid) else None)
        # Protocol default: zero imputation plus an independent availability mask.
        log_x = np.where(np.isfinite(log_x), log_x, fill)
        mean, scale = log_x.mean(axis=0), log_x.std(axis=0)
        scale[scale == 0] = 1.0
        self.record = {'fit_split': 'train', 'fit_count': len(train),
                       'fit_event_idx_min': int(train.event_idx.min()),
                       'fit_event_idx_max': int(train.event_idx.max()),
                       'category_vocabulary': vocabs, 'missing_category_id': -1,
                       'unknown_category_id': -2, 'continuous_columns': cols,
                       'transform': 'log1p -> zero impute -> population standard scaling',
                       'elapsed_log_medians_diagnostic_only': medians,
                       'fill_values': fill.tolist(), 'mean': mean.tolist(), 'scale': scale.tolist(),
                       'rolling_windows_seconds': list(self.windows)}
        return self

    def encode_context(self, frame):
        if self.record is None:
            raise RuntimeError('Fit preprocessing first')
        out = frame.copy()
        for col, dest in [('role', 'role_id'), ('department', 'dept_id')]:
            mapping = self.record['category_vocabulary'][col]
            values = [(-1 if pd.isna(v) else mapping.get(str(v), -2)) for v in out[col]]
            out[dest] = np.asarray(values, dtype=np.int32)
        return out.drop(columns=['role', 'department'])

    def transform_continuous(self, events):
        if self.record is None:
            raise RuntimeError('Fit preprocessing first')
        x = np.log1p(events[self.record['continuous_columns']].to_numpy(dtype=float))
        x = np.where(np.isfinite(x), x, np.asarray(self.record['fill_values']))
        return (x - np.asarray(self.record['mean'])) / np.asarray(self.record['scale'])

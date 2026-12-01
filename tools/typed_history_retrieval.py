"""Matched recency and group-guided lookups over strictly prior incident events."""

from dataclasses import dataclass

import numpy as np

import typed_history_groups as groups

POOL = 64
SLOTS = 8
LOOKBACK = groups.WEEK
UNGUIDED = "unguided"
CHUNK = 8192


@dataclass
class IncidentHistory:
    time: np.ndarray
    action: np.ndarray
    partner: np.ndarray
    first: np.ndarray
    stop: np.ndarray


def index_histories(logs, actions):
    """Give both policies the same incident-event pool and deterministic order."""
    times, identifiers, encoded = [], [], []
    keys = ([], [])
    for source, frame in logs.items():
        code = {action: j for j, (kind, action) in enumerate(actions) if kind == source}
        times.append(frame["time"].to_numpy(dtype=np.int64))
        identifiers.append(frame["id"].to_numpy(dtype=object))
        values = frame["activity"].map(code)
        if values.isna().any():
            raise ValueError(f"Unknown action in {source}")
        encoded.append(values.to_numpy(dtype=np.uint8))
        for side, role in enumerate(groups.ROLES):
            keys[side].append(frame[role].to_numpy(dtype=np.int64))
    event_time = np.concatenate(times)
    event_id = np.concatenate(identifiers)
    event_action = np.concatenate(encoded)
    endpoints = tuple(np.concatenate(parts) for parts in keys)
    target = logs["file"]
    target_time = target["time"].to_numpy(dtype=np.int64)
    origin = int(event_time.min()) - LOOKBACK
    span = int(event_time.max()) - origin + 1
    result = []
    for side, role in enumerate(groups.ROLES):
        node, partner = endpoints[side], endpoints[1 - side]
        order = np.lexsort((event_id, event_time, node))
        sorted_time = event_time[order]
        sorted_keys = node[order] * span + (sorted_time - origin)
        q = target[role].to_numpy(dtype=np.int64) * span + (target_time - origin)
        first = np.searchsorted(sorted_keys, q - LOOKBACK, side="left")
        stop = np.searchsorted(sorted_keys, q, side="left")
        result.append(IncidentHistory(sorted_time, event_action[order], partner[order],
                                      np.maximum(first, stop - POOL), stop))
    return tuple(result), target_time


def partner_match(membership, soft):
    if soft:
        q = membership.toarray().astype(np.float32)
        return q @ q.T
    labels = np.full(membership.shape[0], -1, dtype=np.int32)
    assigned = np.diff(membership.indptr) > 0
    labels[assigned] = membership.indices
    return labels


def pick(history, rows, target_partner, matches):
    stop = history.stop[rows]
    newest = stop[:, None] - 1 - np.arange(POOL)
    eligible = newest >= history.first[rows, None]
    positions = np.maximum(newest, 0)
    if matches is None:
        return positions[:, :SLOTS], eligible[:, :SLOTS], 0
    previous = history.partner[positions]
    if matches.ndim == 1:
        target_group = matches[target_partner][:, None]
        affinity = (target_group >= 0) & (matches[previous] == target_group)
        # Rank equal-group matches, other eligible events, then unavailable slots.
        priority = np.where(eligible, np.where(affinity, 0, 1), 2)
    else:
        priority = np.where(eligible, -matches[target_partner[:, None], previous], np.inf)
    ranked = np.argsort(priority, axis=1, kind="stable")[:, :SLOTS]
    replaced = int((ranked >= SLOTS).sum())
    positions = np.take_along_axis(positions, ranked, axis=1)
    eligible = np.take_along_axis(eligible, ranked, axis=1)
    return positions, eligible, replaced


def feature_names(actions):
    return [f"retrieval/{side}/{kind}/{action}/{field}" for side in groups.ROLES
            for field in ("count", "mean_log_age_hours") for kind, action in actions]


def transform(arm, prepared, incident, actions, validation_start):
    snapshots, endpoints, _ = prepared
    histories, target_time = incident
    size = len(actions)
    values = np.zeros((len(target_time), 2, 2, size), dtype=np.float32)
    validation = [{"queries": 0, "pool_events": 0, "selected_events": 0,
                   "replaced_vs_recency": 0, "age_hours_sum": 0.0} for _ in groups.ROLES]
    for lo, hi, snapshot in snapshots:
        if hi <= lo:
            continue
        match = (None, None)
        if arm != UNGUIDED:
            degree = groups.degrees(snapshot.types)
            active = tuple(d.sum(axis=1) > 0 for d in degree)
            membership = groups.memberships(arm, snapshot, degree, active)
            match = tuple(partner_match(p, arm == "mixed_membership") for p in membership)
        # Keep diagnostics restricted to validation without changing pool membership at the boundary.
        bounds = (lo, validation_start, hi) if lo < validation_start < hi else (lo, hi)
        for first, stop in zip(bounds[:-1], bounds[1:], strict=True):
            for start in range(first, stop, CHUNK):
                rows = np.arange(start, min(start + CHUNK, stop))
                query_time = target_time[rows]
                for side, history in enumerate(histories):
                    positions, eligible, replaced = pick(
                        history, rows, endpoints[1 - side][rows], match[1 - side]
                    )
                    expected = np.minimum(history.stop[rows] - history.first[rows], SLOTS)
                    np.testing.assert_array_equal(eligible.sum(axis=1), expected)
                    age = (query_time[:, None] - history.time[positions]) / 3600
                    if np.any((age[eligible] <= 0) | (age[eligible] > LOOKBACK / 3600)):
                        raise ValueError("A retrieved edge violates the arrival-time window")
                    age = np.where(eligible, age, 0)
                    log_age = np.log1p(age)
                    observed = history.action[positions]
                    for j in range(size):
                        mask = eligible & (observed == j)
                        count = mask.sum(axis=1)
                        values[rows, side, 0, j] = count
                        values[rows, side, 1, j] = (mask * log_age).sum(axis=1) / np.maximum(count, 1)
                    if start >= validation_start:
                        stats = validation[side]
                        stats["queries"] += int(len(rows))
                        stats["pool_events"] += int(np.sum(history.stop[rows] - history.first[rows]))
                        stats["selected_events"] += int(expected.sum())
                        stats["replaced_vs_recency"] += replaced
                        stats["age_hours_sum"] += float(age.sum())
    for stats in validation:
        stats["mean_selected_age_hours"] = stats.pop("age_hours_sum") / max(stats["selected_events"], 1)
    columns = values.reshape(len(target_time), -1)
    return dict(zip(feature_names(actions), columns.T, strict=True)), validation


def check_retrieval():
    import pandas as pd
    from scipy.sparse import csr_matrix

    actions = (("file", "a"), ("other", "b"))
    t = 40 * groups.DAY
    columns = ("id", "time", *groups.ROLES, "activity")
    file = pd.DataFrame([("target", t, 0, 0, "a"), ("later", t + 1, 0, 0, "a")], columns=columns)
    older_partner = [(f"match{i}", t - 120 + i, 0, 2, "b") for i in range(4)]
    newer_partner = [(f"recent{i}", t - 30 + i, 0, 1, "b") for i in range(8)]
    other = pd.DataFrame([("too_old", t - LOOKBACK - 1, 0, 2, "b"),
                          *older_partner, *newer_partner, ("simultaneous", t, 0, 2, "b")], columns=columns)
    histories, _ = index_histories({"file": file, "other": other}, actions)
    source = histories[0]
    membership = csr_matrix([[1, 0], [0, 1], [1, 0]])
    recent = pick(source, np.array([0]), np.array([0]), None)
    hard = partner_match(membership, False)
    groups_first = pick(source, np.array([0]), np.array([0]), hard)
    renamed = pick(source, np.array([0]), np.array([0]), partner_match(membership[:, ::-1], False))
    soft = partner_match(csr_matrix([[0.7, 0.3], [0.1, 0.9], [0.8, 0.2]]), True)
    np.testing.assert_array_equal(source.partner[recent[0]], [[1] * SLOTS])
    np.testing.assert_array_equal(source.partner[groups_first[0]], [[2] * 4 + [1] * 4])
    np.testing.assert_array_equal(groups_first[0], renamed[0])
    np.testing.assert_array_equal(groups_first[0], pick(source, np.array([0]), np.array([0]), soft)[0])
    assert groups_first[2] == 4
    assert source.stop[0] - source.first[0] == 12
    assert np.all(source.time[groups_first[0]] < t)
    blank = pick(histories[1], np.array([0]), np.array([0]), None)
    assert not np.any(blank[1])

"""Causal, deduplicated two-hop path retrieval from a matched candidate pool."""

from dataclasses import dataclass

import numpy as np

import typed_history_groups as groups
import typed_history_retrieval as incident

WINDOW = incident.LOOKBACK
INCIDENT_LIMIT = incident.POOL
SLOTS = incident.SLOTS
BRIDGES = 8
PER_BRIDGE = 8
POOL = BRIDGES * PER_BRIDGE
ROLE_COHORT = "role_peers"
CHUNK = 4096
GAP_SCALE = np.log1p(WINDOW / 3600)


@dataclass
class History:
    packed: np.ndarray
    time: np.ndarray
    action: np.ndarray
    partner: np.ndarray
    before_partner_run: np.ndarray


def build_histories(logs, actions):
    endpoints = tuple(
        np.concatenate([frame[key].to_numpy(dtype=np.int64) for frame in logs.values()])
        for key in groups.ROLES
    )
    stamp = np.concatenate([frame["time"].to_numpy(dtype=np.int64) for frame in logs.values()])
    raw_ids = np.concatenate([frame["id"].to_numpy(dtype=object) for frame in logs.values()])
    action_arrays = []
    for source, frame in logs.items():
        encoding = {value: index for index, (kind, value) in enumerate(actions) if kind == source}
        mapped = frame["activity"].map(encoding)
        if mapped.isna().any():
            raise ValueError(f"Unknown action in {source}")
        action_arrays.append(mapped.to_numpy(dtype=np.uint8))
    action = np.concatenate(action_arrays)
    origin = int(stamp.min()) - WINDOW
    span = int(stamp.max()) - origin + 1
    histories = []
    for side in (0, 1):
        order = np.lexsort((raw_ids, stamp, endpoints[side]))
        node, other = endpoints[side][order], endpoints[1 - side][order]
        timeline = stamp[order]
        starts = np.r_[True, (node[1:] != node[:-1]) | (other[1:] != other[:-1])]
        before_run = np.maximum.accumulate(np.where(starts, np.arange(len(node)), -1)) - 1
        histories.append(History(
            node * span + (timeline - origin), timeline, action[order], other, before_run
        ))
    target = logs["file"]
    return (
        tuple(histories), origin, span, target["time"].to_numpy(dtype=np.int64),
        tuple(target[key].to_numpy(dtype=np.int64) for key in groups.ROLES),
    )


def bridge_positions(history, root, counterpart, now, origin, span):
    query = root * span + (now - origin)
    first = np.searchsorted(history.packed, query - WINDOW, side="left")
    last = np.searchsorted(history.packed, query, side="left")
    recent = last[:, None] - 1 - np.arange(INCIDENT_LIMIT)
    eligible = recent >= first[:, None]
    bridge = history.partner[np.maximum(recent, 0)]
    eligible &= bridge != counterpart[:, None]
    # Stable sorting puts the newest available appearance first for each bridge.
    bridge = np.where(eligible, bridge, -1)
    order = np.argsort(bridge, axis=1, kind="stable")
    sorted_bridge = np.take_along_axis(bridge, order, axis=1)
    unique = (sorted_bridge >= 0) & np.column_stack(
        (np.ones(len(root), dtype=bool), sorted_bridge[:, 1:] != sorted_bridge[:, :-1])
    )
    ranks = np.sort(np.where(unique, order, INCIDENT_LIMIT), axis=1)[:, :BRIDGES]
    return np.take_along_axis(np.maximum(recent, 0), np.minimum(ranks, INCIDENT_LIMIT - 1), axis=1), ranks < INCIDENT_LIMIT


def candidate_paths(first, second, root, counterpart, now, origin, span):
    bridge_index, valid_bridge = bridge_positions(first, root, counterpart, now, origin, span)
    bridge = first.partner[bridge_index]
    t1 = first.time[bridge_index]
    key = bridge * span - origin
    lower = np.searchsorted(second.packed, key + now[:, None] - WINDOW, side="left")
    cursor = np.searchsorted(second.packed, key + t1, side="left") - 1
    paths = np.full((*cursor.shape, PER_BRIDGE), -1, dtype=np.int64)
    for step in range(PER_BRIDGE):
        safe = np.maximum(cursor, 0)
        backtrack = second.partner[safe] == root[:, None]
        cursor = np.where(backtrack, second.before_partner_run[safe], cursor)
        valid = valid_bridge & (cursor >= lower)
        paths[:, :, step] = np.where(valid, cursor, -1)
        cursor -= 1

    p2 = paths.reshape(len(root), POOL)
    p1 = np.repeat(bridge_index, PER_BRIDGE, axis=1)
    t2 = second.time[np.maximum(p2, 0)]
    recency = np.argsort(np.where(p2 >= 0, -t2, np.iinfo(np.int64).max), axis=1, kind="stable")
    return np.take_along_axis(p1, recency, axis=1), np.take_along_axis(p2, recency, axis=1)


def rank_guided(second, root, second_path, cohorts):
    group = cohorts[root][:, None]
    same_group = (group >= 0) & (cohorts[second.partner[np.maximum(second_path, 0)]] == group)
    priority = np.where(second_path >= 0, np.where(same_group, 0, 1), 2)
    # Preserve recency order within the selected set for both policies.
    return np.sort(np.argsort(priority, axis=1, kind="stable")[:, :SLOTS], axis=1)


def path_tokens(first, second, p1, p2, now, action_count):
    valid = p2 >= 0
    safe = np.maximum(p2, 0)
    step1, step2 = first.time[p1], second.time[safe]
    if np.any((step1 >= now[:, None])[valid]) or np.any((step2 >= step1)[valid]):
        raise ValueError("Two-hop path must go strictly backward in time")
    if np.any((step2 < now[:, None] - WINDOW)[valid]):
        raise ValueError("Two-hop path left the common seven-day window")
    codes = 1 + action_count * first.action[p1].astype(np.int16) + second.action[safe]
    age = np.where(valid, (now[:, None] - step1) / 3600, 0)
    gap = np.where(valid, (step1 - step2) / 3600, 0)
    return np.stack((np.where(valid, codes, 0), np.log1p(age) / GAP_SCALE,
                     np.log1p(gap) / GAP_SCALE), axis=-1).astype(np.float32)


def transform(prepared, indexed, actions, validation_start, validation_labels):
    histories, origin, span, times, endpoints = indexed
    snapshots = prepared[0]
    newest = np.zeros((len(times), 2, SLOTS, 3), dtype=np.float32)
    guided = np.zeros_like(newest)
    names = ("all", "annotated")
    stats = {cohort: [dict(queries=0, with_pool=0, with_full_slots=0, pool_paths=0, slots=0,
                           replaced=0, token_changes=0, queries_changed=0)
                      for _ in groups.ROLES] for cohort in names}
    for lo, hi, snapshot in snapshots:
        if hi <= lo:
            continue
        degree = groups.degrees(snapshot.types)
        active = tuple(d.sum(axis=1) > 0 for d in degree)
        memberships = groups.memberships(ROLE_COHORT, snapshot, degree, active)
        cohorts = tuple(incident.partner_match(p, soft=False) for p in memberships)
        for start in range(lo, hi, CHUNK):
            stop = min(start + CHUNK, hi)
            now = times[start:stop]
            row = np.arange(start, stop)
            evaluating = row >= validation_start
            annotated = np.zeros(len(row), dtype=bool)
            annotated[evaluating] = validation_labels[row[evaluating] - validation_start]
            for side in (0, 1):
                first, second = histories[side], histories[1 - side]
                root = endpoints[side][start:stop]
                counterpart = endpoints[1 - side][start:stop]
                p1, p2 = candidate_paths(first, second, root, counterpart, now, origin, span)
                eligible = p2 >= 0
                pool_count = eligible.sum(axis=1)
                if np.any(second.partner[np.maximum(p2, 0)][eligible] == np.broadcast_to(
                        root[:, None], p2.shape)[eligible]):
                    raise ValueError("Two-hop path backtracked to its anchor")
                if np.any(first.partner[p1][eligible] == np.broadcast_to(counterpart[:, None], p1.shape)[eligible]):
                    raise ValueError("Two-hop path used the other target endpoint as a bridge")
                order = rank_guided(second, root, p2, cohorts[side])
                choice1 = np.take_along_axis(p1, order, axis=1)
                choice2 = np.take_along_axis(p2, order, axis=1)
                np.testing.assert_array_equal((choice2 >= 0).sum(axis=1), np.minimum(pool_count, SLOTS))
                baseline = path_tokens(first, second, p1[:, :SLOTS], p2[:, :SLOTS], now, len(actions))
                selected = path_tokens(first, second, choice1, choice2, now, len(actions))
                newest[start:stop, side] = baseline
                guided[start:stop, side] = selected
                replacements = ((order >= SLOTS) & (choice2 >= 0)).sum(axis=1)
                changed_tokens = np.any(baseline != selected, axis=2).sum(axis=1)
                for name, mask in zip(names, (evaluating, annotated), strict=True):
                    available = pool_count[mask]
                    counters = stats[name][side]
                    counters["queries"] += int(mask.sum())
                    counters["with_pool"] += int((available > 0).sum())
                    counters["with_full_slots"] += int((available >= SLOTS).sum())
                    counters["pool_paths"] += int(available.sum())
                    counters["slots"] += int(np.minimum(available, SLOTS).sum())
                    counters["replaced"] += int(replacements[mask].sum())
                    counters["token_changes"] += int(changed_tokens[mask].sum())
                    counters["queries_changed"] += int((replacements[mask] > 0).sum())
    return {"unguided": newest, "guided": guided}, stats


def check_two_hop():
    import pandas as pd

    t = 20 * groups.DAY
    cols = ("id", "time", *groups.ROLES, "activity")
    file = pd.DataFrame([("target", t, 0, 0, "file"), ("target2", t, 9, 0, "file")], columns=cols)
    prior = pd.DataFrame([
        ("too-old", t - WINDOW - 1, 5, 2, "second"),
        ("early", t - 80, 1, 1, "second"),
        ("second-2", t - 65, 4, 2, "second"),
        ("second-1", t - 60, 2, 1, "second"),
        ("excluded-bridge", t - 60, 3, 0, "second"),
        ("old-first-1", t - 55, 0, 1, "first"),
        ("first-1", t - 50, 0, 1, "first"),
        ("same-time", t - 50, 6, 1, "second"),
        ("after-first", t - 49, 7, 1, "second"),
        ("first-2", t - 45, 0, 2, "first"),
        ("target-bridge", t - 30, 0, 0, "first"),
        ("simultaneous-first", t, 0, 3, "first"),
    ], columns=cols)
    actions = (("file", "file"), ("edge", "first"), ("edge", "second"))
    (a, b), origin, span, times, keys = build_histories({"file": file, "edge": prior}, actions)
    p1, p2 = candidate_paths(a, b, *keys, times, origin, span)
    mask = p2[0] >= 0
    np.testing.assert_array_equal(b.partner[p2[0, mask]], [2, 4, 1])
    np.testing.assert_array_equal(a.time[p1[0, mask]], [t - 50, t - 45, t - 50])
    assert not np.any(p2[1] >= 0)
    tokens = path_tokens(a, b, p1[:, :SLOTS], p2[:, :SLOTS], times, len(actions))
    np.testing.assert_array_equal(tokens[0, :3, 0], [6, 6, 6])
    assert np.all(tokens[0, 3:] == 0)
    assert np.all(tokens[1] == 0)
    long = p2[[0]].copy()
    long[0, :10] = p2[0, 0]
    long[0, 9] = p2[0, 2]
    groups_by_role = np.full(10, -1)
    groups_by_role[[0, 1]] = 0
    selected = rank_guided(b, keys[0][:1], long, groups_by_role)
    np.testing.assert_array_equal(selected, [[0, 1, 2, 3, 4, 5, 6, 9]])

"""Strict-prefix grouping and a common set of endpoint and mixing features."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD

from typed_history_counts import GroupedTimeCounts

DAY = 86400
WEEK = 7 * DAY
LAYERS = 4
GROUPS = 8
SEED = 42
BLOCK_STEPS = 6
MIXTURE_STEPS = 12
ROLES = ("user_key", "host_key")
ARMS = ("role_peers", "components", "typed_blocks", "multilayer", "mixed_membership")


def degrees(arrays):
    return tuple(np.column_stack([np.asarray(a.sum(axis=axis)).ravel() for a in arrays])
                 for axis in (1, 0))


def add_layers(arrays):
    return sum(arrays[1:], arrays[0])


@dataclass
class Snapshot:
    types: tuple
    layers: tuple
    exposures: np.ndarray


def prepare(logs, actions, first_target):
    """Build chronological 7-day slices strictly before each cutoff."""
    target_time = logs["file"]["time"].to_numpy(dtype=np.int64)
    endpoints = tuple(logs["file"][role].to_numpy(dtype=np.int64) for role in ROLES)
    shape = tuple(max(int(frame[role].max()) for frame in logs.values()) + 1 for role in ROLES)
    start_by_source = {kind: int(frame["time"].iloc[0]) for kind, frame in logs.items()}
    origin = min(start_by_source.values()) - DAY
    span = max(int(frame["time"].iloc[-1]) for frame in logs.values()) - origin + 1
    recent = np.empty((len(target_time), 2, len(actions)), dtype=np.float32)
    history = []
    for j, (kind, action) in enumerate(actions):
        filtered = logs[kind].loc[logs[kind]["activity"].eq(action)]
        times = filtered["time"].to_numpy(dtype=np.int64)
        keys = tuple(filtered[role].to_numpy(dtype=np.int64) for role in ROLES)
        history.append((times, keys))
        for side in (0, 1):
            index = GroupedTimeCounts(keys[side], times, origin, span)
            query = endpoints[side]
            begin = index.first(query)
            recent[:, side, j] = index.before(query, target_time, begin) - index.before(
                query, target_time - DAY, begin
            )
    def slice_layer(begin, cutoff):
        arrays = []
        for times, keys in history:
            first, stop = np.searchsorted(times, (begin, cutoff), side="left")
            rows = tuple(key[first:stop] for key in keys)
            array = sparse.csr_matrix((np.ones(stop - first), rows), shape=shape)
            arrays.append(array)
        return tuple(arrays)

    first_cutoff = int(target_time[first_target] // DAY * DAY)
    slices = [slice_layer(t - WEEK, t) for t in
              range(first_cutoff - (LAYERS - 1) * WEEK, first_cutoff + 1, WEEK)]
    snapshots = []
    for cutoff in range(first_cutoff, int(target_time[-1]) + 1, WEEK):
        lo, hi = np.searchsorted(target_time, (cutoff, cutoff + WEEK), side="left")
        oldest = cutoff - LAYERS * WEEK
        exposure = np.array([np.clip((cutoff - start_by_source[kind]) / DAY, 0, LAYERS * 7)
                             for kind, _ in actions])
        snapshots.append((int(lo), int(hi), Snapshot(
            types=tuple(add_layers(items) for items in zip(*slices, strict=True)),
            layers=tuple(matrix for period in slices for matrix in period),
            exposures=exposure,
        )))
        if cutoff + WEEK <= target_time[-1]:
            slices = [*slices[1:], slice_layer(cutoff, cutoff + WEEK)]
    return snapshots, endpoints, recent


def one_hot(labels):
    nodes = np.flatnonzero(labels >= 0)
    groups = max(1, int(labels.max(initial=-1)) + 1)
    return sparse.csr_matrix((np.ones(len(nodes)), (nodes, labels[nodes])),
                             shape=(len(labels), groups))


def cluster(embedding, active):
    labels = np.full(len(active), -1, dtype=np.int64)
    values = embedding[active]
    if len(values):
        n_groups = min(GROUPS, len(np.unique(np.round(values, 10), axis=0)))
        labels[active] = KMeans(n_clusters=n_groups, n_init=3, random_state=SEED).fit_predict(values)
    return labels


def normalize(matrix):
    left, right = (np.maximum(np.asarray(matrix.sum(axis=axis)).ravel(), 1) ** -0.5
                   for axis in (1, 0))
    result = matrix.multiply(left[:, None]).multiply(right).tocsr()
    scale = np.linalg.norm(result.data)
    if scale > 0:
        result.data /= scale
    return result


def spectral_roles(layers, active):
    labels = []
    for side in (0, 1):
        blocks = layers if side == 0 else tuple(m.T for m in layers)
        matrix = sparse.hstack(blocks, format="csr")
        n_components = min(GROUPS, min(matrix.shape) - 1)
        if matrix.nnz and n_components > 0:
            embedding = TruncatedSVD(n_components=n_components, n_iter=5,
                                     random_state=SEED).fit_transform(matrix)
            norm = np.linalg.norm(embedding, axis=1)
            embedding /= np.maximum(norm[:, None], 1e-12)
        else:
            embedding = np.zeros((matrix.shape[0], 1))
        labels.append(cluster(embedding, active[side]))
    return labels


def peer_labels(types, degree, active):
    partners = degrees(tuple((a > 0).astype(float) for a in types))
    groups = []
    for d, p, eligible in zip(degree, partners, active, strict=True):
        features = np.column_stack((np.log1p(d), np.log1p(p), d > 0))
        observed = features[eligible]
        if len(observed):
            features = (features - observed.mean(axis=0)) / np.maximum(observed.std(axis=0), 1e-6)
        groups.append(cluster(features, eligible))
    return groups


def component_memberships(types, active):
    pooled = add_layers(types)
    adjacency = sparse.bmat([[None, pooled], [pooled.T, None]], format="csr")
    _, labels = connected_components(adjacency, directed=False)
    memberships = []
    for block, eligible in zip(np.split(labels, [pooled.shape[0]]), active, strict=True):
        _, compact = np.unique(block[eligible], return_inverse=True)
        compact_labels = np.full(len(block), -1)
        compact_labels[eligible] = compact
        memberships.append(one_hot(compact_labels))
    return tuple(memberships)


def group_margin(members, degree):
    return np.asarray(members.T @ degree).ravel()


def block_profile(matrix, left, right, left_degree, right_degree):
    seen = left.T @ matrix @ right
    total = left_degree.sum()
    m, n = group_margin(left, left_degree), group_margin(right, right_degree)
    baseline = np.outer(m, n) / max(total, 1)
    lift = (seen.toarray() + 1) / (baseline + 1)
    return lift, m, n


def hard_blocks(types, degree, active):
    pooled = add_layers(tuple(normalize(a) for a in types))
    labels = spectral_roles((pooled,), active)
    for _ in range(BLOCK_STEPS):
        left, right = map(one_hot, labels)
        scores = [np.zeros(p.shape) for p in (left, right)]
        for j, matrix in enumerate(types):
            du, dv = degree[0][:, j], degree[1][:, j]
            total = du.sum()
            if total:
                lift, m, n = block_profile(matrix, left, right, du, dv)
                du = du / total
                dv = dv / total
                scores[0] += ((matrix @ right) @ np.log(lift).T
                              - du[:, None] * (lift @ n)) / total
                scores[1] += ((matrix.T @ left) @ np.log(lift)
                              - dv[:, None] * (lift.T @ m)) / total
        updated = [np.where(eligible, score.argmax(axis=1), -1)
                   for eligible, score in zip(active, scores, strict=True)]
        if all(np.array_equal(a, b) for a, b in zip(updated, labels, strict=True)):
            break
        labels = updated
    return tuple(map(one_hot, labels))


def mixture_memberships(types, degree, active, hard):
    left, right = hard
    tables = [[], []]
    for j, matrix in enumerate(types):
        if matrix.nnz:
            du, dv = degree[0][:, j], degree[1][:, j]
            lift, m, n = block_profile(matrix, left, right, du, dv)
            for table, incidence, propensity in zip(
                    tables, ((matrix @ right).toarray(), (matrix.T @ left).toarray()),
                    (lift * (n + 1), lift.T * (m + 1)), strict=True):
                propensity /= propensity.sum(axis=1, keepdims=True)
                incidence /= np.maximum(incidence.sum(axis=1, keepdims=True), 1)
                table.append((incidence, propensity))
    memberships = []
    for eligible, prototypes, table in zip(active, hard, tables, strict=True):
        valid_groups = np.asarray(prototypes.sum(axis=0)).ravel() > 0
        prior = valid_groups / max(valid_groups.sum(), 1)
        q = np.broadcast_to(prior, prototypes.shape).copy()
        for _ in range(MIXTURE_STEPS):
            responsibilities = np.zeros_like(q)
            for incidence, propensity in table:
                ratio = incidence / np.maximum(q @ propensity, 1e-12)
                responsibilities += q * (ratio @ propensity.T)
            responsibilities += 0.1 * prior
            q = responsibilities / np.maximum(responsibilities.sum(axis=1, keepdims=True), 1e-12)
        q[~eligible] = 0
        memberships.append(sparse.csr_matrix(q))
    return tuple(memberships)


def memberships(arm, snapshot, degree, active):
    if arm == "role_peers":
        return tuple(map(one_hot, peer_labels(snapshot.types, degree, active)))
    if arm == "components":
        return component_memberships(snapshot.types, active)
    if arm == "multilayer":
        layers = tuple(normalize(a) for a in snapshot.layers if a.nnz)
        if not layers:
            layers = (snapshot.types[0],)
        return tuple(map(one_hot, spectral_roles(layers, active)))
    hard = hard_blocks(snapshot.types, degree, active)
    if arm == "typed_blocks":
        return hard
    if arm == "mixed_membership":
        return mixture_memberships(snapshot.types, degree, active, hard)
    raise ValueError(arm)


def peer_features(members, degree, exposure, keys, counts):
    rate = degree / np.maximum(exposure, 1)
    mass = np.asarray(members.sum(axis=0)).ravel()
    peer_mass = np.maximum(np.asarray(members @ mass).ravel()
                           - np.asarray(members.power(2).sum(axis=1)).ravel(), 0)
    own_weight = np.asarray(members.power(2).sum(axis=1)).ravel()
    peer_rate_sum = np.maximum(np.asarray(members @ (members.T @ rate))
                               - own_weight[:, None] * rate, 0)
    reference = peer_rate_sum[keys] / np.maximum(peer_mass[keys, None], 1e-12)
    available = (peer_mass[keys, None] > 1e-10) & (exposure >= 1)
    return (np.where(available, np.log1p(counts) - np.log1p(reference), 0),
            np.where(available, np.log1p(peer_mass[keys, None]), 0))


def affinity_features(array, left, right, left_degree, right_degree, keys):
    total = left_degree.sum()
    if not total:
        return np.zeros(len(keys[0])), np.zeros(len(keys[0]))
    observed = (left.T @ array @ right).tocsr()
    m, n = group_margin(left, left_degree), group_margin(right, right_degree)
    expected = np.asarray(left @ m).ravel()[keys[0]] * np.asarray(right @ n).ravel()[keys[1]] / total
    # Evaluate only distinct target pairs. Large component tables remain sparse.
    u, v = keys
    unique, inverse = np.unique(u * right.shape[0] + v, return_inverse=True)
    a, b = np.divmod(unique, right.shape[0])
    left_q, right_q = left[a], right[b]
    evidence = np.asarray((left_q @ observed).multiply(right_q).sum(axis=1)).ravel()[inverse]
    return np.log1p(evidence) - np.log1p(expected), np.log1p(expected)


def feature_names(actions):
    return [
        f"group/{side}/{kind}/{action}/{feature}"
        for side in ROLES for feature in ("peer_delta", "peer_mass") for kind, action in actions
    ] + [
        f"group/pair/{kind}/{action}/{feature}"
        for kind, action in actions for feature in ("affinity", "null_mass")
    ]


def transform(arm, prepared, actions):
    snapshots, endpoints, recent = prepared
    names = feature_names(actions)
    values = np.zeros((len(recent), len(names)), dtype=np.float32)
    summaries = []
    for lo, hi, snapshot in snapshots:
        began = perf_counter()
        degree = degrees(snapshot.types)
        active = tuple(d.sum(axis=1) > 0 for d in degree)
        left, right = memberships(arm, snapshot, degree, active)
        for p, eligible in zip((left, right), active, strict=True):
            np.testing.assert_allclose(np.asarray(p.sum(axis=1)).ravel(), eligible, atol=1e-10)
        u, v = (key[lo:hi] for key in endpoints)
        score_fields = []
        for side, (p, d, key) in enumerate(zip((left, right), degree, (u, v), strict=True)):
            score_fields.extend(peer_features(p, d, snapshot.exposures, key, recent[lo:hi, side]))
        for j, a in enumerate(snapshot.types):
            score_fields.extend(affinity_features(a, left, right, degree[0][:, j], degree[1][:, j], (u, v)))
        values[lo:hi] = np.column_stack(score_fields)
        summaries.append({
            "target_rows": [lo, hi],
            "active_endpoints": [int(a.sum()) for a in active],
            "nonempty_groups": [int(np.count_nonzero(np.asarray(p.sum(axis=0)))) for p in (left, right)],
            "seconds": perf_counter() - began,
        })
    if not np.isfinite(values).all():
        raise ValueError(f"Invalid group features in {arm}")
    return dict(zip(names, values.T, strict=True)), summaries


def check_group_features():
    import pandas as pd

    actions = (("file", "a"), ("link", "b"))
    cutoff = 40 * DAY
    common = pd.DataFrame([
        (cutoff - DAY, 0, 0, "a"),
        (cutoff - DAY, 1, 0, "a"),
        (cutoff - DAY, 2, 2, "a"),
        (cutoff, 0, 0, "a"),
        (cutoff, 0, 1, "a"),
        (cutoff + 1, 0, 1, "a"),
        (cutoff + WEEK, 2, 2, "a"),
    ], columns=("time", *ROLES, "activity"))
    link = common.assign(activity="b")
    before = prepare({"file": common, "link": link}, actions, 3)
    changed = link.copy()
    changed.loc[changed.time >= cutoff, "user_key"] = 2
    after = prepare({"file": common, "link": changed}, actions, 3)
    np.testing.assert_array_equal(before[2][[3, 4], 0], [[1, 1], [1, 1]])
    for arm in ARMS:
        a, _ = transform(arm, before, actions)
        b, _ = transform(arm, after, actions)
        repeat, _ = transform(arm, before, actions)
        for field in a:
            np.testing.assert_array_equal(a[field][3:5], b[field][3:5])
            np.testing.assert_array_equal(a[field], repeat[field])

    matrix = sparse.csr_matrix([[3, 0, 1], [3, 2, 0], [1, 2, 1]])
    q, r = (sparse.csr_matrix(weights) for weights in (
        [[0.75, 0.25], [1, 0], [0, 1]], [[1, 0], [0.4, 0.6], [0, 1]],
    ))
    du, dv = (d.ravel() for d in degrees((matrix,)))
    keys = (np.array([0, 1, 1, 2]), np.array([1, 0, 0, 2]))
    affinity, support = affinity_features(matrix, q, r, du, dv, keys)
    for pair in (
        affinity_features(matrix, q[:, ::-1], r, du, dv, keys),
        affinity_features(matrix.T.tocsr(), r, q, dv, du, keys[::-1]),
    ):
        np.testing.assert_allclose(pair, (affinity, support), atol=1e-12)
    i = keys[0][0]
    weights = q.toarray() @ q.toarray()[i]
    weights[i] = 0
    expected = np.dot(weights, du) / weights.sum()
    delta, peer_mass = peer_features(q, du[:, None], np.array([1]), np.array([i]), np.array([[5]]))
    np.testing.assert_allclose([delta.item(), peer_mass.item()],
                               [np.log1p(5) - np.log1p(expected), np.log1p(weights.sum())])

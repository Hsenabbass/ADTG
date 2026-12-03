"""Causal typed block references and weak connectivity on a rolling graph."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from file_context import DAY
from typed_history_groups import add_layers, block_profile, degrees, hard_blocks


@dataclass(frozen=True)
class Snapshot:
    nodes: tuple
    components: tuple
    groups: tuple
    degree: tuple
    peer_size: tuple
    group_volume: tuple
    log_affinity: tuple
    expected: tuple
    observed: tuple
    covered_days: float


def locate(nodes, keys):
    positions = np.minimum(np.searchsorted(nodes, keys), len(nodes) - 1)
    return positions, nodes[positions] == keys


class GroupSnapshots:
    def __init__(self, records, settings):
        self.records = tuple(records.values())
        self.settings = settings
        self.stride = settings.windows[1]
        self.width = settings.windows[2]
        self.snapshot = lru_cache(maxsize=2)(self.build)

    def build(self, cutoff):
        layers = []
        for records in self.records:
            lo, hi = np.searchsorted(records.time, (cutoff - self.width, cutoff), side="left")
            layers.append((records.user[lo:hi], records.computer[lo:hi]))
        if all(not len(src) for src, _ in layers):
            return None
        # Compact both role namespaces using only nodes active in this snapshot.
        nodes = tuple(np.unique(np.concatenate(items)) for items in zip(*layers, strict=True))
        shape = tuple(len(keys) for keys in nodes)
        matrices = tuple(sparse.csr_matrix(
            (np.ones(len(src)), (np.searchsorted(nodes[0], src), np.searchsorted(nodes[1], dst))), shape=shape)
            for src, dst in layers)
        pooled = add_layers(matrices)
        adjacency = sparse.bmat([[None, pooled], [pooled.T, None]], format="csr")
        _, components = connected_components(adjacency, directed=False)
        degree = degrees(matrices)
        memberships = hard_blocks(matrices, degree, tuple(np.ones(n, dtype=bool) for n in shape))
        groups = tuple(m.indices for m in memberships)
        sizes = tuple(np.asarray(m.sum(axis=0)).ravel() for m in memberships)
        volume = tuple(np.asarray(m.T @ d) for m, d in zip(memberships, degree, strict=True))
        affinities, expected, observed = [], [], []
        for i, matrix in enumerate(matrices):
            left, right = memberships
            lift, mass_left, mass_right = block_profile(matrix, left, right, degree[0][:, i], degree[1][:, i])
            affinities.append(np.log(lift))
            expected.append(np.outer(mass_left, mass_right) / max(float(matrix.sum()), 1))
            observed.append((left.T @ matrix @ right).toarray())
        ticks = min(self.width, cutoff - self.settings.observation_start)
        return Snapshot(nodes, tuple(np.split(components, [shape[0]])), groups, degree, sizes, volume,
                        tuple(affinities), tuple(expected), tuple(observed),
                        ticks / (DAY * self.settings.ticks_per_second))

    def summarize(self, query, relation, recent, output):
        # NaN distinguishes missing endpoints or evidence from a supported zero.
        names = ("same_component", "snapshot_window_coverage", "snapshot_age_fraction",
                 "pair_log_affinity", "pair_log_observed", "pair_log_expected",
                 "source_peer_log_rate", "source_peer_log_count", "source_peer_rate_delta",
                 "target_peer_log_rate", "target_peer_log_count", "target_peer_rate_delta")
        values = np.full((len(names), len(query.time)), np.nan, dtype=np.float32)
        cutoffs = query.time // self.stride * self.stride
        for cutoff in np.unique(cutoffs):
            rows = np.flatnonzero(cutoffs == cutoff)
            snapshot = self.snapshot(int(cutoff))
            if snapshot is None:
                continue
            src, src_known = locate(snapshot.nodes[0], query.user[rows])
            dst, dst_known = locate(snapshot.nodes[1], query.computer[rows])
            known = (src_known, dst_known)
            both = src_known & dst_known
            values[0, rows[both]] = snapshot.components[0][src[both]] == snapshot.components[1][dst[both]]
            g0, g1 = snapshot.groups[0][src], snapshot.groups[1][dst]
            for i, (affinity, expected, observed) in enumerate(
                    zip(snapshot.log_affinity, snapshot.expected, snapshot.observed, strict=True)):
                subset = (relation[rows] == i)
                support = expected[g0, g1]
                valid = subset & both & (support > 0)
                ix = g0[valid], g1[valid]
                values[3, rows[valid]] = affinity[ix]
                values[4, rows[valid]] = np.log1p(observed[ix])
                values[5, rows[valid]] = np.log1p(expected[ix])
                for side, (node, group) in enumerate(((src, g0), (dst, g1))):
                    peers = snapshot.peer_size[side][group] - 1
                    valid = subset & known[side] & (peers > 0)
                    g = group[valid]
                    population = snapshot.group_volume[side][g, i] - snapshot.degree[side][node[valid], i]
                    rate = population / (snapshot.covered_days * peers[valid])
                    exposure = np.minimum(query.time[rows[valid]] - self.settings.observation_start, self.stride)
                    current = recent[i][side][rows[valid]] * (DAY * self.settings.ticks_per_second) / exposure
                    offset = 6 + 3 * side
                    values[offset, rows[valid]] = np.log1p(rate)
                    values[offset + 1, rows[valid]] = np.log1p(peers[valid])
                    values[offset + 2, rows[valid]] = np.log1p(current) - np.log1p(rate)
            supported = both | np.isfinite(values[6, rows]) | np.isfinite(values[9, rows])
            values[1, rows[supported]] = min((cutoff - self.settings.observation_start) / self.width, 1)
            values[2, rows[supported]] = (query.time[rows[supported]] - cutoff) / self.stride
        for name, column in zip(names, values, strict=True):
            output.add(name, column)

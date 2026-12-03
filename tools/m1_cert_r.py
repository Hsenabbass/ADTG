"""Training-only history contrasts for the frozen CERT folds."""

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from file_context import SOURCES


R_WEIGHT = 0.5
DONOR_ATTEMPTS = 16
RELATIONS = len(SOURCES)
PLAN_BATCH = 4_096


class EdgeHistory:
    """Index chronological edge IDs by an endpoint, pair, or relation."""

    def __init__(self, groups, edges, stride):
        self.stride = stride
        self.keys = np.sort(groups.astype(np.int64) * stride + edges)
        self.edges = (self.keys % stride).astype(np.int32)

    def bounds(self, groups, stop):
        prefix = groups.astype(np.int64) * self.stride
        return np.searchsorted(self.keys, prefix), np.searchsorted(self.keys, prefix + stop)

    def counts(self, groups, stop):
        first, end = self.bounds(groups, stop)
        return end - first

    def latest(self, groups, stop, width):
        first, end = self.bounds(groups, stop)
        positions = end[:, None] - np.arange(width, 0, -1)
        if not len(self.edges):
            return np.zeros_like(positions, dtype=np.int32)
        return np.where(positions >= first[:, None], self.edges[np.maximum(positions, 0)], 0)


def bands(value):
    return np.floor(np.log2(1 + value))


def cooccurrence_counts(neighbors, endpoints):
    nodes = np.concatenate((endpoints[:, :, None], neighbors), axis=2)
    source, target = nodes[:, 0], nodes[:, 1]
    matching = source[:, :, None] == target[:, None, :]
    return np.stack((
        np.stack(((source[:, :, None] == source[:, None, :]).sum(2), matching.sum(2)), axis=-1),
        np.stack((matching.sum(1), (target[:, :, None] == target[:, None, :]).sum(2)), axis=-1),
    ), axis=1) * (nodes[..., None] != 0)


class BatchHistory:
    """Expose exactly the two recorded endpoint history reads for an R pass."""

    sample_neighbor_strategy = "recent"

    def __init__(self, endpoints, clock, neighbors, edge_ids, stamps):
        self.endpoints = endpoints
        self.clock = clock
        self.histories = (neighbors, edge_ids, stamps)
        self.side = 0

    def read(self, node_ids, node_interact_times):
        side = self.side
        if (side >= 2 or not np.array_equal(node_ids, self.endpoints[:, side])
                or not np.array_equal(node_interact_times, self.clock)):
            raise ValueError("Unexpected neighbor read in the R forward pass")
        self.side += 1
        return tuple(values[:, side] for values in self.histories)

    def get_historical_neighbors(self, node_ids, node_interact_times, num_neighbors):
        arrays = self.read(node_ids, node_interact_times)
        if arrays[0].shape[1] != num_neighbors:
            raise ValueError("GraphMixer requested a different R history width")
        return arrays

    def get_all_first_hop_neighbors(self, node_ids, node_interact_times):
        neighbors, edge_ids, stamps = self.read(node_ids, node_interact_times)
        mask = edge_ids != 0
        return tuple([row[keep] for row, keep in zip(values, mask, strict=True)]
                     for values in (neighbors, edge_ids, stamps))


@dataclass
class SwapPlan:
    start: int
    genuine: np.ndarray
    alternate: np.ndarray
    alternate_neighbors: np.ndarray
    admitted: np.ndarray
    endpoints_by_edge: np.ndarray
    times_by_edge: np.ndarray
    coverage: dict
    shared_nodes: bool = False

    def batch(self, first, last, endpoints, clock, preserve_widths):
        begin, end = first - self.start, last - self.start
        admitted = self.admitted[begin:end]
        eligible = np.flatnonzero(admitted)
        if not len(eligible):
            return None
        events = self.genuine[begin:end]
        rows = eligible
        if preserve_widths:
            # A genuine row of maximum length on each side preserves the
            # original batch's native padding, including on small sub-batches.
            longest = np.argmax(np.count_nonzero(events, axis=2), axis=0)
            rows = np.union1d(eligible, longest)
        chosen = admitted[rows]
        offsets = begin + rows
        edge_ids = np.where(chosen[:, None, None], self.alternate[offsets], events[rows])
        natural = opposite_endpoints(self.endpoints_by_edge, edge_ids, endpoints[rows])
        neighbors = np.where(chosen[:, None, None], self.alternate_neighbors[offsets], natural)
        stamps = self.times_by_edge[edge_ids]
        sampler = BatchHistory(endpoints[rows], clock[rows], neighbors.astype(np.int64),
                               edge_ids.astype(np.int64), stamps if self.shared_nodes else stamps.astype(np.float32))
        return rows, chosen, sampler


def opposite_endpoints(endpoints, edge_ids, nodes):
    past = endpoints[edge_ids]
    if nodes.ndim < edge_ids.ndim:
        nodes = nodes[..., None]
    return np.where(past[..., 0] == nodes, past[..., 1], past[..., 0])


def build_swap_plan(name, relations, src, dst, times, marks, start, stop, width, seed, *,
                    preserve_positions=True, relation_names=SOURCES, node_types=None, time_scale=1,
                    guarded=False):
    """Choose one relation per training event and freeze the first matched swap."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    edge = np.arange(1, stop + 1)
    stride = stop + 1
    relation = np.r_[-1, relations[:stop]]
    stamp = np.r_[0, times[:stop]]
    endpoints = np.column_stack((np.r_[0, src[:stop]], np.r_[0, dst[:stop]]))
    n_nodes = int(endpoints.max()) + 1
    n_relations = len(relation_names)
    if n_relations < 2 or np.any((relations[:stop] < 0) | (relations[:stop] >= n_relations)):
        raise ValueError("The training relations do not match the swap relation schema")
    focal = relations[start:stop]
    requested = (focal + rng.integers(1, n_relations, len(focal))) % n_relations
    nodes = np.r_[src[:stop], dst[:stop]]
    edges = np.tile(edge, 2)
    kinds = relation[edges]
    full = EdgeHistory(nodes, edges, stride)
    typed = EdgeHistory(nodes * n_relations + kinds, edges, stride)
    if preserve_positions and not guarded:
        other = EdgeHistory(np.tile(nodes, n_relations - 1) * n_relations
                            + np.concatenate([(kinds + i) % n_relations for i in range(1, n_relations)]),
                            np.tile(edges, n_relations - 1), stride)
    def pair_key(source, target, kind):
        return (source.astype(np.int64) * n_nodes + target) * n_relations + kind

    pair_groups = pair_key(src[:stop], dst[:stop], relations[:stop])
    if node_types is not None:
        pair_keys, pair_groups = np.unique(pair_groups, return_inverse=True)
    pairs = EdgeHistory(pair_groups, edge, stride)
    by_relation = [edge[relations[:stop] == r] for r in range(n_relations)]
    mark_codes = marks[:stop + 1] if marks.ndim == 1 else marks[:stop + 1] @ (1 << np.arange(marks.shape[1]))

    genuine = np.empty((len(focal), 2, width), dtype=np.int32)
    alternate = np.zeros_like(genuine)
    alternate_neighbors = np.zeros_like(genuine)
    admitted = np.zeros(len(focal), dtype=bool)
    visible = np.zeros_like(admitted)

    def volume(query, relation_id, cutoff):
        endpoint_count = typed.counts((query * n_relations + relation_id[:, None]).ravel(),
                                      np.repeat(cutoff, 2)).reshape(-1, 2)
        keys = pair_key(query[:, 0], query[:, 1], relation_id)
        if node_types is not None:
            position = np.searchsorted(pair_keys, keys)
            keys = np.where(pair_keys[np.minimum(position, len(pair_keys) - 1)] == keys, position, len(pair_keys))
        pair_count = pairs.counts(keys, cutoff)
        return bands(np.column_stack((endpoint_count, pair_count)))

    for lo in range(0, len(focal), PLAN_BATCH):
        hi = min(len(focal), lo + PLAN_BATCH)
        labels = focal[lo:hi]
        selection = requested[lo:hi]
        cutoff = np.searchsorted(times[:stop], times[start + lo:start + hi], side="left") + 1
        clock = times[start + lo:start + hi]
        anchor = endpoints[start + lo + 1:start + hi + 1]
        twice = np.repeat(cutoff, 2)
        before = full.latest(anchor.ravel(), twice, width).reshape(-1, 2, width)
        genuine[lo:hi] = before
        if guarded:
            # Choose from the distinct nonfocal types actually visible to the encoder.
            kinds_seen = relation[before].reshape(len(labels), -1)
            possible = np.zeros((len(labels), n_relations), dtype=bool)
            row, col = np.nonzero(kinds_seen >= 0)
            possible[row, kinds_seen[row, col]] = True
            possible[np.arange(len(labels)), labels] = False
            supported = possible.any(axis=1)
            selection[supported] = np.where(possible, rng.random(possible.shape), -1).argmax(axis=1)[supported]
        replace = relation[before] == selection[:, None, None]
        visible[lo:hi] = replace.any(axis=(1, 2))
        remaining = np.flatnonzero(visible[lo:hi])
        if not len(remaining):
            continue
        if preserve_positions and not guarded:
            intact = other.latest((anchor * n_relations + selection[:, None]).ravel(), twice, width)
            intact = intact.reshape(-1, 2, width)
        else:
            intact = np.where(replace, 0, before)
            replacement_count = np.count_nonzero(replace, axis=2)
        vol = volume(anchor, selection, cutoff)
        latest = np.max(np.where(replace, before, 0), axis=2)
        recency = bands(np.where(latest != 0, (clock[:, None] - stamp[latest]) // time_scale, 0))

        # The first eight proposals share a recent focal-relation endpoint.
        # The rest sample earlier focal-relation edges with near and full support.
        candidates = np.zeros((len(labels), DONOR_ATTEMPTS), dtype=np.int32)
        nearest = typed.latest((anchor * n_relations + labels[:, None]).ravel(), twice, 4)
        candidates[:, :8] = nearest.reshape(-1, 8)[:, [3, 7, 2, 6, 1, 5, 0, 4]]
        for kind, pool in enumerate(by_relation):
            selected = np.flatnonzero(labels == kind)
            if not len(pool) or not len(selected):
                continue
            end = np.searchsorted(pool, cutoff[selected])
            near = np.maximum(0, end - 512)
            draw = rng.random((len(selected), 8))
            draw[:, :4] = near[:, None] + draw[:, :4] * (end - near)[:, None]
            draw[:, 4:] *= end[:, None]
            draw = np.minimum(draw.astype(int), np.maximum(0, end - 1)[:, None])
            candidates[selected, 8:] = np.where(end[:, None] > 0, pool[draw], 0)

        for attempt in range(DONOR_ATTEMPTS):
            proposal = candidates[remaining, attempt]
            donor = endpoints[proposal]
            possible = (proposal != 0) & np.any(donor != anchor[remaining], axis=1)
            if node_types is not None:
                possible &= (node_types[donor] == node_types[anchor[remaining]]).all(axis=1)
            rows = remaining[possible]
            donor = donor[possible]
            if not len(rows):
                continue
            chosen = selection[rows]
            matched = (volume(donor, chosen, cutoff[rows]) == vol[rows]).all(axis=1)
            rows, donor = rows[matched], donor[matched]
            if not len(rows):
                continue
            chosen = selection[rows]
            borrowed = typed.latest((donor * n_relations + chosen[:, None]).ravel(),
                                    np.repeat(cutoff[rows], 2), width).reshape(-1, 2, width)
            if not preserve_positions or guarded:
                count = replacement_count[rows]
                # Take exactly as many donor events as the genuine visible
                # window has for this relation, separately for each endpoint.
                enough = (np.count_nonzero(borrowed, axis=2) >= count).all(axis=1)
                borrowed = np.where(np.arange(width) >= width - count[:, :, None], borrowed, 0)
            after = np.sort(np.concatenate((intact[rows], borrowed), axis=2), axis=2)[:, :, -width:]
            changed = relation[after] == chosen[:, None, None]
            newest = np.max(np.where(changed, after, 0), axis=2)
            comparable_age = bands(np.where(newest != 0, (clock[rows, None] - stamp[newest]) // time_scale, 0))
            if preserve_positions:
                keep = ((changed == replace[rows]) & ((after == before[rows]) | changed)).all(axis=(1, 2))
            else:
                keep = enough
            if guarded:
                keep &= enough & ((after != 0) == (before[rows] != 0)).all(axis=(1, 2))
            keep &= (comparable_age == recency[rows]).all(axis=1)
            rows, donor, after, changed = rows[keep], donor[keep], after[keep], changed[keep]
            if not len(rows):
                continue

            history_nodes = np.where(changed, donor[..., None], anchor[rows, :, None])
            neighbors_after = opposite_endpoints(endpoints, after, history_nodes)
            genuine_neighbors = opposite_endpoints(endpoints, before[rows], anchor[rows])
            same_type = np.ones(len(rows), dtype=bool)
            if node_types is not None:
                original_role = endpoints[before[rows], 0] == anchor[rows, :, None]
                borrowed_role = endpoints[after, 0] == history_nodes
                same_type = ((~changed) | ((original_role == borrowed_role) &
                             (node_types[genuine_neighbors] == node_types[neighbors_after]))).all(axis=(1, 2))
            edge_change = ((stamp[after] != stamp[before[rows]])
                           | (mark_codes[after] != mark_codes[before[rows]])).any(axis=(1, 2))
            if name == "DyGFormer":
                donor_reverse, anchor_reverse = donor[:, ::-1, None], anchor[rows, ::-1, None]
                mapped = changed & (neighbors_after == donor_reverse) & (donor_reverse != anchor_reverse)
                collision = (mapped.any(axis=2) &
                             (changed & (neighbors_after == anchor_reverse)).any(axis=2)).any(axis=1)
                neighbors_after = np.where(mapped, anchor_reverse, neighbors_after)
                if guarded:
                    prior = cooccurrence_counts(genuine_neighbors, anchor[rows])
                    revised = cooccurrence_counts(neighbors_after, anchor[rows])
                    untouched = np.concatenate((np.ones_like(changed[:, :, :1]), ~changed), axis=2)
                counts_may_change = ~edge_change & (neighbors_after != genuine_neighbors).any(axis=(1, 2))
                if counts_may_change.any():
                    before_counts = cooccurrence_counts(genuine_neighbors[counts_may_change],
                                                        anchor[rows[counts_may_change]])
                    after_counts = cooccurrence_counts(neighbors_after[counts_may_change],
                                                       anchor[rows[counts_may_change]])
                    edge_change[counts_may_change] = (before_counts != after_counts).any(axis=(1, 2, 3))
                edge_change &= ~collision
                if guarded:
                    # Only identity changes within swapped tokens can supplement time/mark changes.
                    edge_change &= np.all((prior == revised) | ~untouched[..., None], axis=(1, 2, 3))
            edge_change &= same_type
            rows = rows[edge_change]
            if not len(rows):
                continue
            after = after[edge_change]
            if np.any((after != 0) & (after >= cutoff[rows, None, None])):
                raise ValueError("An R history includes a tied or future observation")
            alternate[lo + rows] = after
            alternate_neighbors[lo + rows] = neighbors_after[edge_change]
            admitted[lo + rows] = True
            remaining = remaining[~admitted[lo + remaining]]
            if not len(remaining):
                break

    coverage = {}
    for i, source in enumerate(relation_names):
        coverage[source] = {}
        for j, replacement in enumerate(relation_names):
            if i != j:
                rows = (focal == i) & (requested == j)
                coverage[source][replacement] = {"requested": int(rows.sum()),
                                                  "visible": int((rows & visible).sum()),
                                                  "accepted": int((rows & admitted).sum())}
    return SwapPlan(start, genuine, alternate, alternate_neighbors, admitted, endpoints, stamp, coverage,
                    shared_nodes=node_types is not None)


def auxiliary_loss(model, name, compatibility, plan, first, last, users, hosts, clock, context,
                   genuine, dropout_rng):
    batch = plan.batch(first, last, np.column_stack((users, hosts)), clock, name == "DyGFormer")
    if batch is None:
        return None, 0
    rows, chosen, sampler = batch
    backbone = model[0]
    original = backbone.neighbor_sampler
    backbone.set_neighbor_sampler(sampler)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.random.set_rng_state(dropout_rng.get_state())
            alternate = compatibility(model, users[rows], hosts[rows], clock[rows], context[rows])
            dropout_rng.set_state(torch.random.get_rng_state())
    finally:
        backbone.set_neighbor_sampler(original)
    if sampler.side != 2:
        raise ValueError("The R forward pass did not read both endpoint histories")
    positive = genuine[rows[chosen]]
    return (F.softplus(-positive) + F.softplus(alternate[chosen])).mean(), int(chosen.sum())

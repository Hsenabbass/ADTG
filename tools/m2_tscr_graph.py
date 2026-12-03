"""Fit the T/S/C dependency forest with an optional R leaf."""

from itertools import combinations

import numpy as np
from scipy.special import log_ndtr, ndtri

from m2_validator_arrival import Neighborhood


MIN_ROWS = 30
MIN_INFORMATION = .02
CORE = ("time", "structure", "context")


def references(values):
    return np.sort(values[np.isfinite(values)])


def tail(reference, values):
    above = len(reference) - np.searchsorted(reference, values, side="left")
    return (1 + above) / (1 + len(reference))


def coordinates(refs, values):
    z = np.full(values.shape, np.nan)
    for j, ref in enumerate(refs):
        mask = np.isfinite(values[:, j])
        if len(ref) >= MIN_ROWS and ref[0] < ref[-1]:
            p = tail(ref, values[mask, j])
            z[mask, j] = -ndtri(p).clip(-6, 6)
    return z


def edge(z, i, j):
    rows = z[:, [i, j]]
    rows = rows[np.isfinite(rows).all(axis=1)]
    if len(rows) < MIN_ROWS or np.min(rows.std(axis=0)) == 0:
        return 0., 0.
    rho = np.corrcoef(rows.T)[0, 1] * len(rows) / (len(rows) + 5)
    rho = np.clip(rho, -.995, .995)
    return -.5 * np.log1p(-rho**2), rho


def learn_edges(z, times):
    candidates = []
    for i, j in combinations(range(3), 2):
        info, rho = edge(z, i, j)
        if info >= MIN_INFORMATION:
            candidates.append((info, i, j, rho))
    # With three nodes, any two distinct edges form a tree.
    core = [(i, j, rho) for _, i, j, rho in sorted(candidates, reverse=True)[:2]]
    if z.shape[1] == 3:
        return core, None

    midpoint = times[len(times) // 2]
    candidates = []
    for parent in range(3):
        estimates = [edge(part, parent, 3) for part in (z, z[times < midpoint], z[times >= midpoint])]
        info, rho = estimates[0]
        if all(w >= MIN_INFORMATION and np.sign(r) == np.sign(rho) for w, r in estimates):
            candidates.append((info, parent, rho))
    if not candidates:
        return core, None
    _, parent, rho = max(candidates)
    return core, (parent, rho)


def residual(child, parent, rho):
    return (child - rho * parent) / np.sqrt(1 - rho**2)


def core_statistic(z, edges):
    """Average one-sided log-tail sums over active roots of each connected component."""
    result = np.zeros(len(z))
    adjacency = [[] for _ in CORE]
    for i, j, rho in edges:
        adjacency[i].append((j, rho))
        adjacency[j].append((i, rho))
    masks, membership = np.unique(np.isfinite(z[:, :3]), axis=0, return_inverse=True)
    for k, active in enumerate(masks):
        rows = membership == k
        part = z[rows, :3]
        total = np.zeros(len(part))
        for root in np.flatnonzero(active):
            score = -log_ndtr(-part[:, root])
            count = 1
            stack = [(root, -1, root, 1.)]
            while stack:
                node, previous, ancestor, product = stack.pop()
                for child, rho in adjacency[node]:
                    if child == previous:
                        continue
                    weight = product * rho
                    if active[child]:
                        score -= log_ndtr(-residual(part[:, child], part[:, ancestor], weight))
                        count += 1
                        stack.append((child, node, child, 1.))
                    else:
                        stack.append((child, node, ancestor, weight))
            total += score / count
        result[rows] = total
    return result


class CueGraph:
    """One event type, with disjoint graph-fitting and priority-calibration intervals."""

    def __init__(self, fit, time, calibration):
        if fit.ndim != 2 or fit.shape[1] not in (3, 4) or not len(fit):
            raise ValueError("Expected time, structure, context and optionally relation")
        self.refs = [references(col) for col in fit.T]
        z = coordinates(self.refs, fit)
        self.edges, self.parent = learn_edges(z, time)
        core, extra, independent, mask = self.statistics(calibration)
        self.core_ref = references(core[mask != 0])
        self.extended_refs = {}
        for pattern in np.unique(mask):
            eligible = (mask == pattern) & np.isfinite(extra)
            if eligible.sum() >= MIN_ROWS:
                self.extended_refs[int(pattern)] = (references((core + extra)[eligible]),
                                                    references((core + independent)[eligible]))

    def statistics(self, values):
        if values.ndim != 2 or values.shape[1] != len(self.refs):
            raise ValueError("Cue schema differs from the fitted model")
        z = coordinates(self.refs, values)
        core = core_statistic(z, self.edges)
        mask = np.isfinite(z[:, :3]) @ np.array([1, 2, 4])
        extra = np.full(len(z), np.nan)
        independent = extra.copy()
        if z.shape[1] == 4:
            independent = -log_ndtr(-z[:, 3])
            r = z[:, 3].copy()
            if self.parent is not None:
                parent, rho = self.parent
                ok = np.isfinite(z[:, parent])
                r[ok] = residual(r[ok], z[ok, parent], rho)
            extra = -log_ndtr(-r)
        return core, extra, independent, mask

    def score(self, values):
        core, extra, independent, mask = self.statistics(values)
        baseline = np.zeros(len(values))
        if len(self.core_ref) >= MIN_ROWS:
            active = mask != 0
            baseline[active] = -np.log(tail(self.core_ref, core[active]))
        result = baseline.copy()
        independent_result = baseline.copy()
        for pattern, (ref, independent_ref) in self.extended_refs.items():
            use = np.isfinite(extra) & (mask == pattern)
            result[use] = -np.log(tail(ref, (core + extra)[use]))
            independent_result[use] = -np.log(tail(independent_ref, (core + independent)[use]))
        return baseline, result, independent_result


def core_inputs(pipeline, query, relation, marks):
    """Compact relation-local timing vectors, pair shares, and categorical mark surprise."""
    schema, blocks = pipeline.summarize_history(query, relation, marks)
    structural, temporal, context = [dict(zip(names, block.T, strict=True))
                                     for names, block in zip(schema, blocks, strict=True)]
    timing, structure, action = {}, np.full(len(relation), np.nan), np.full(len(relation), np.nan)
    for i, name in enumerate(pipeline.names):
        rows = relation == i
        timing[i] = np.column_stack([col[rows] for key, col in temporal.items()
                                     if key.startswith(name + "/")])
        shares = [structural[f"{name}/pair/cumulative_share_of_{role}"][rows]
                  for role in ("source", "target")]
        structure[rows] = 1 - np.sqrt(shares[0] * shares[1])
        marks_here = [col[rows] for key, col in context.items()
                      if key.startswith(name + "/") and key.endswith("/pair/surprisal")]
        if marks_here:
            action[rows] = np.fmax.reduce(marks_here)
    return timing, structure, action


class RelationValidator:
    def __init__(self, timing, other, times, graph_start, calibration_start, scoring_start):
        if not (0 < graph_start < calibration_start < scoring_start <= len(times)):
            raise ValueError("Expected nonempty ordered bank, graph and calibration periods")
        boundaries = [i for i in (graph_start, calibration_start, scoring_start) if i < len(times)]
        if np.any(np.diff(times) < 0) or any(times[i - 1] >= times[i] for i in boundaries):
            raise ValueError("Reference periods must preserve timestamp groups")
        bank, fit, cal = np.split(np.arange(scoring_start), [graph_start, calibration_start])
        bank = bank[np.isfinite(timing[bank]).any(axis=1)]
        self.bank = Neighborhood.fit(timing[bank]) if len(bank) >= MIN_ROWS else None
        self.graph = CueGraph(self.cues(timing[fit], other[fit]), times[fit],
                              self.cues(timing[cal], other[cal]))
        self.last_reference = times[scoring_start - 1]

    def cues(self, timing, other):
        distance = np.full(len(timing), np.nan)
        if self.bank is not None and self.bank.transform:
            cols = [j for j, _ in self.bank.transform]
            active = np.isfinite(timing[:, cols]).any(axis=1)
            if active.any():
                distance[active] = self.bank.distances(timing[active])
        return np.column_stack((distance, other))

    def score(self, timing, other, times):
        if np.any(times <= self.last_reference):
            raise ValueError("Events must follow validator calibration")
        return self.graph.score(self.cues(timing, other))

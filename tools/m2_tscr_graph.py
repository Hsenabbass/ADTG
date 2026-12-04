"""Fit the T/S/C dependency forest with an optional R leaf."""

from itertools import combinations

import numpy as np
from scipy.special import log_ndtr, ndtri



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

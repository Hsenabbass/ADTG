"""A joint 32-neighbor score with nested, one-sided R and S adjustments."""

import numpy as np
from scipy.spatial.distance import cdist

from m2_shared_neighbor_graph import NEIGHBORS, local_surprise, nearest_rows
from m2_tscr_graph import MIN_INFORMATION, MIN_ROWS, coordinates, edge, references, residual, tail
from m2_validator_arrival import fit_coordinates, neighbor_features, transform_coordinates


TAIL_CUTOFF = 0.05
TEMPORAL, CONTEXT, JOINT = 1, 2, 3
N, S, R = 0, 1, 2  # Raw cue column order, with R omitted for ordinary training.
CUE_NAMES = ("N", "S", "R")


class AnchorBank:
    def __init__(self, names, features, evidence, kinds):
        self.transform = fit_coordinates(features)
        self.fields = {}
        self.views = {}
        families = np.array([TEMPORAL if names[j].startswith("temporal:") else CONTEXT
                             for j, _ in self.transform], dtype=int)
        for family in (TEMPORAL, CONTEXT):
            self.fields[family] = sorted({j for (j, _), f in zip(self.transform, families)
                                          if f == family})
        present = self.availability(features)
        points = transform_coordinates(features, self.transform)
        for view in (JOINT, TEMPORAL, CONTEXT):
            rows = np.flatnonzero((present & view) == view)
            if len(rows) >= NEIGHBORS:
                cols = np.flatnonzero(families & view)
                self.views[view] = (cols, rows, points[np.ix_(rows, cols)])
        self.evidence = evidence
        self.kinds = kinds

    def availability(self, features):
        flags = np.zeros(len(features), dtype=np.uint8)
        for family, fields in self.fields.items():
            flags[np.isfinite(features[:, fields]).any(axis=1)] |= family
        return flags

    def measure(self, features, evidence, kinds):
        present = self.availability(features)
        points = transform_coordinates(features, self.transform)
        view_used = np.zeros(len(points), dtype=np.uint8)
        cues = np.full((len(points), 1 + evidence.shape[1]), np.nan)
        support = np.zeros(evidence.shape, dtype=np.int16)
        for view, (cols, bank_rows, bank_points) in self.views.items():
            rows = np.flatnonzero((view_used == 0) & ((present & view) == view))
            view_used[rows] = view
            batch_size = max(1, min(256, 1_000_000 // len(bank_rows)))
            for begin in range(0, len(rows), batch_size):
                batch = rows[begin:begin + batch_size]
                distances = cdist(points[np.ix_(batch, cols)], bank_points, metric="euclidean")
                nearest = nearest_rows(distances)
                cues[batch, N] = np.take_along_axis(distances, nearest, axis=1).mean(axis=1)
                indices = bank_rows[nearest]
                same_kind = self.kinds[indices] == kinds[batch, None]
                for j in range(evidence.shape[1]):
                    neighbors = np.where(same_kind, self.evidence[indices, j], np.nan)
                    cues[batch, 1+j], support[batch, j] = local_surprise(evidence[batch, j], neighbors)
        return cues, support, view_used


class EvidenceLeaf:
    """Choose one stable parent, with an independent marginal if no edge qualifies."""

    def __init__(self, child, parents, fit, times, calibration):
        self.child = child
        midpoint = times[len(times) // 2]
        candidates = []
        for parent in parents:
            estimates = [edge(part, parent, child) for part in
                         (fit, fit[times < midpoint], fit[times >= midpoint])]
            information, rho = estimates[0]
            if all(info >= MIN_INFORMATION and np.sign(r) == np.sign(rho) for info, r in estimates):
                candidates.append((information, parent, rho))
        self.parent, self.rho = (None, 0.)
        if candidates:
            _, self.parent, self.rho = max(candidates)
        statistic, conditioned = self.statistic(calibration)
        self.refs = {flag: references(statistic[conditioned == flag]) for flag in (False, True)}

    def statistic(self, z):
        value = z[:, self.child].copy()
        conditioned = np.zeros(len(z), dtype=bool)
        if self.parent is not None:
            conditioned = np.isfinite(z[:, self.parent])
            value[conditioned] = residual(value[conditioned], z[conditioned, self.parent], self.rho)
        return value, conditioned

    def adjustment(self, z):
        value, conditioned = self.statistic(z)
        bonus = np.zeros(len(value))
        for flag, ref in self.refs.items():
            if len(ref) >= MIN_ROWS:
                rows = (conditioned == flag) & np.isfinite(value)
                bonus[rows] = np.maximum(0., np.log(TAIL_CUTOFF / tail(ref, value[rows])))
        return bonus


class AnchorGraph:
    def __init__(self, fit, times, calibration):
        self.refs = [references(col) for col in fit.T]
        z = coordinates(self.refs, fit)
        cal = coordinates(self.refs, calibration)
        use_r = fit.shape[1] == 3
        self.relation = EvidenceLeaf(R, (N,), z, times, cal) if use_r else None
        self.structure = EvidenceLeaf(S, (N, R) if use_r else (N,), z, times, cal)

    def adjustments(self, cues):
        z = coordinates(self.refs, cues)
        r = self.relation.adjustment(z) if self.relation else np.zeros(len(z))
        return r, self.structure.adjustment(z)

    def parents(self):
        leaves = {"S": self.structure}
        if self.relation is not None:
            leaves["R"] = self.relation
        return {name: {"parent": CUE_NAMES[leaf.parent] if leaf.parent is not None else None,
                       "rho": float(leaf.rho)} for name, leaf in leaves.items()}


class AnchoredValidator:
    def __init__(self, names, features, evidence, kinds, relation_count):
        self.names = names
        self.relation_count = relation_count
        self.evidence_width = evidence.shape[1]
        self.banks = {}
        self.pooled = None
        for kind in range(relation_count):
            mask = kinds == kind
            if mask.sum() >= 128:
                self.banks[kind] = AnchorBank(names, features[mask], evidence[mask], kinds[mask])
            elif self.pooled is None:
                self.pooled = AnchorBank(names, features, evidence, kinds)

    def measure(self, names, features, evidence, kinds):
        if (names != self.names or features.shape != (len(kinds), len(names))
                or evidence.shape != (len(kinds), self.evidence_width)
                or np.any((kinds < 0) | (kinds >= self.relation_count))):
            raise ValueError("Arrival and fitted cue schemas must agree")
        cues = np.full((len(kinds), 1 + self.evidence_width), np.nan)
        support = np.zeros(evidence.shape, dtype=np.int16)
        views = np.zeros(len(kinds), dtype=np.uint8)
        for kind in np.unique(kinds):
            rows = kinds == kind
            bank = self.banks.get(kind, self.pooled)
            cues[rows], support[rows], views[rows] = bank.measure(features[rows], evidence[rows], kinds[rows])
        return cues, support, views

    def calibrate(self, cues, views, kinds, time, split):
        if (not 0 < split < len(time) or not len(cues) == len(kinds) == len(views) == len(time)
                or np.any(np.diff(time) < 0) or time[split - 1] >= time[split]):
            raise ValueError("Graph fitting and calibration need separate chronological intervals")
        self.last_reference = time[-1]
        self.graphs, self.refs, self.pooled_refs = {}, {}, {}
        fit, cal = np.split(np.arange(len(time)), [split])
        for view in (JOINT, TEMPORAL, CONTEXT):
            cal_view = cal[views[cal] == view]
            self.pooled_refs[view] = references(cues[cal_view, N])
            for kind in np.unique(kinds[cal_view]):
                key = int(kind), view
                later = cal_view[kinds[cal_view] == kind]
                if len(later) < MIN_ROWS:
                    continue
                self.refs[key] = references(cues[later, N])
                earlier = fit[(views[fit] == view) & (kinds[fit] == kind)]
                if len(earlier) >= MIN_ROWS:
                    self.graphs[key] = AnchorGraph(cues[earlier], time[earlier], cues[later])

    def score(self, names, features, evidence, kinds, time):
        if len(time) != len(kinds) or np.any(time <= self.last_reference):
            raise ValueError("Every arrival must follow the frozen calibration interval")
        cues, support, views = self.measure(names, features, evidence, kinds)
        n, r, s = np.zeros((3, len(kinds)))
        for kind in np.unique(kinds):
            for view in (JOINT, TEMPORAL, CONTEXT):
                key = int(kind), view
                rows = (kinds == kind) & (views == view)
                ref = self.refs.get(key, self.pooled_refs[view])
                if rows.any() and len(ref) >= MIN_ROWS:
                    n[rows] = -np.log(tail(ref, cues[rows, N]))
                    if key in self.graphs:
                        r[rows], s[rows] = self.graphs[key].adjustments(cues[rows])
        nr = n + r
        return {"n_only": n, "n_r": nr, "n_r_s": nr + s, "r_adjustment": r, "s_adjustment": s,
                "cues": cues, "neighbor_support": support, "neighbor_view": views}

    def contract(self, relation_names):
        return {"variants": ["n_only", "n_r", "n_r_s"], "tail_cutoff": TAIL_CUTOFF,
                "cue_columns": list(CUE_NAMES[:1 + self.evidence_width]),
                "parents_by_relation_and_view": {
                    relation_names[kind]: {str(view): graph.parents() for (k, view), graph in self.graphs.items()
                                           if k == kind} for kind in range(len(relation_names))}}


def fit_anchored_validators(prep, query, kinds, fields, mark_values, boundaries, use_r, r_scores=None):
    start, graph_start, calibration, evaluation = boundaries
    time = query.time
    if (not 0 <= start < graph_start < calibration < evaluation < len(time)
            or len(kinds) != len(time) or len(fields) != len(time) or np.any(np.diff(time) < 0)
            or np.any((kinds < 0) | (kinds >= len(prep.names)))
            or any(cut and time[cut - 1] >= time[cut] for cut in boundaries)):
        raise ValueError("Expected aligned chronological stages with intact timestamp groups")
    if (r_scores is not None) != use_r or (use_r and np.shape(r_scores) != (len(time) - start,)):
        raise ValueError("Supply one aligned genuine-event compatibility vector for R-on only")

    def batches(first, last):
        for begin in range(first, last, 4096):
            stop = min(begin + 4096, last)
            sl = slice(begin, stop)
            q = query.take(sl)
            schema, blocks = prep.summarize_history(q, kinds[sl], mark_values(fields[sl], q))
            names, features = neighbor_features(schema, blocks)
            structure = np.full(stop - begin, np.nan)
            for i in np.unique(kinds[sl]):
                mask = kinds[sl] == i
                prefix = prep.names[i] + "/pair/cumulative_share_of_"
                src, dst = [schema[0].index(prefix + role) for role in ("source", "target")]
                structure[mask] = 1 - np.sqrt(blocks[0][mask, src] * blocks[0][mask, dst])
            evidence = (np.column_stack((structure, r_scores[begin-start:stop-start]))
                        if use_r else structure[:, None])
            yield names, features, evidence, kinds[sl], time[sl]

    bank_batches = list(batches(start, graph_start))
    names = bank_batches[0][0]
    if any(batch[0] != names for batch in bank_batches):
        raise ValueError("Preprocessing schema changed during bank construction")
    model = AnchoredValidator(names, np.concatenate([b[1] for b in bank_batches]),
                              np.concatenate([b[2] for b in bank_batches]), kinds[start:graph_start],
                              len(prep.names))
    del bank_batches
    measured = [model.measure(*batch[:4]) for batch in batches(graph_start, evaluation)]
    model.calibrate(np.concatenate([m[0] for m in measured]), np.concatenate([m[2] for m in measured]),
                    kinds[graph_start:evaluation], time[graph_start:evaluation], calibration-graph_start)
    outputs = {}
    for batch in batches(evaluation, len(time)):
        for key, values in model.score(*batch).items():
            outputs.setdefault(key, []).append(values)
    arrays = {key: np.concatenate(parts) for key, parts in outputs.items()}
    if use_r:
        arrays["r_cue"] = r_scores[evaluation-start:]
    return model, arrays

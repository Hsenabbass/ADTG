"""Shared timing/context neighbors for the T/S/C forest and optional R leaf."""

import numpy as np
from scipy.spatial.distance import cdist

from m2_tscr_graph import CueGraph, MIN_ROWS, references, tail
from m2_validator_arrival import fit_coordinates, transform_coordinates


NEIGHBORS = 32
MIN_LOCAL_SUPPORT = 8


def local_surprise(value, neighbors):
    present = np.isfinite(neighbors)
    support = present.sum(axis=1)
    active = np.isfinite(value) & (support >= MIN_LOCAL_SUPPORT)
    higher = (present & (neighbors >= value[:, None])).sum(axis=1)
    result = np.full(len(value), np.nan)
    result[active] = np.log1p(support[active]) - np.log1p(higher[active])
    return result, support


def nearest_rows(distances):
    """Select exactly 32 rows. Break cutoff ties by bank order, independently of the cues."""
    cutoff = np.partition(distances, NEIGHBORS - 1, axis=1)[:, NEIGHBORS - 1]
    result = np.empty((len(distances), NEIGHBORS), dtype=np.intp)
    for i, (row, limit) in enumerate(zip(distances, cutoff, strict=True)):
        closer = np.flatnonzero(row < limit)
        tied = np.flatnonzero(row == limit)[:NEIGHBORS - len(closer)]
        result[i] = np.concatenate((closer, tied))
    return result


def extract_inputs(prep, query, relations, marks):
    schema, blocks = prep.summarize_history(query, relations, marks)
    structural, temporal, context = schema
    for i, relation in enumerate(prep.names):
        rows = relations == i
        prefix = relation + "/"
        t = [j for j, col in enumerate(temporal) if col.startswith(prefix)]
        c = [j for j, col in enumerate(context) if col.startswith(prefix)]
        pair = [structural.index(prefix + "pair/cumulative_share_of_" + role)
                for role in ("source", "target")]
        shares = blocks[0][np.ix_(rows, pair)]
        structure = 1 - np.sqrt(shares[:, 0] * shares[:, 1])
        names = tuple("T:" + temporal[j] for j in t) + tuple("C:" + context[j] for j in c)
        x = np.column_stack((blocks[1][np.ix_(rows, t)], blocks[2][np.ix_(rows, c)]))
        yield i, names, x, structure


class SharedBank:
    def __init__(self, names, features, evidence):
        self.names = tuple(names)
        if len(set(names)) != len(names) or any(not n.startswith(("T:", "C:")) for n in names):
            raise ValueError("Use unique, family-qualified timing and context field names")
        self.transform = fit_coordinates(features)
        self.temporal = np.array([names[j].startswith("T:") for j, _ in self.transform], dtype=bool)
        self.t_columns = [j for (j, _), t in zip(self.transform, self.temporal) if t]
        self.c_columns = [j for (j, _), t in zip(self.transform, self.temporal) if not t]
        rows = self.eligible(features)
        self.points = transform_coordinates(features[rows], self.transform)
        self.evidence = evidence[rows].copy()
        self.bank_rows = np.flatnonzero(rows)

    def eligible(self, features):
        return (np.isfinite(features[:, self.t_columns]).any(axis=1)
                & np.isfinite(features[:, self.c_columns]).any(axis=1))

    def cues(self, names, features, evidence):
        if tuple(names) != self.names or features.shape != (len(evidence), len(names)):
            raise ValueError("Retrieval fields must match the fitted schema")
        if evidence.shape != (len(features), self.evidence.shape[1]):
            raise ValueError("Expected S and, in R-on mode, the trained R incompatibility")
        cues = np.full((len(features), 2 + evidence.shape[1]), np.nan)
        support = np.zeros(evidence.shape, dtype=np.int16)
        if len(self.points) < NEIGHBORS:
            return cues, support

        active = np.flatnonzero(self.eligible(features))
        # Bound both the dense query-by-bank distance matrix and its partition copy.
        batch_size = max(1, min(256, 1_000_000 // len(self.points)))
        for start in range(0, len(active), batch_size):
            rows = active[start:start + batch_size]
            points = transform_coordinates(features[rows], self.transform)
            neighbors = nearest_rows(cdist(points, self.points, metric="sqeuclidean"))
            delta = self.points[neighbors].astype(float) - points[:, None, :]
            squares = np.square(delta)
            distances = np.sqrt(squares.sum(axis=2))
            divisor = np.where(distances > 0, distances, 1.)
            cues[rows, 0] = (squares[:, :, self.temporal].sum(axis=2) / divisor).mean(axis=1)
            cues[rows, 2] = (squares[:, :, ~self.temporal].sum(axis=2) / divisor).mean(axis=1)
            for col, destination in enumerate((1, 3)[:evidence.shape[1]]):
                cues[rows, destination], support[rows, col] = local_surprise(
                    evidence[rows, col], self.evidence[neighbors, col])
        return cues, support


class SharedNeighborValidator:
    """Fit on three disjoint reference stages for one focal relation."""

    def __init__(self, names, x, evidence, times, graph_start, calibration_start):
        if (evidence.ndim != 2 or evidence.shape[1] not in (1, 2)
                or not len(x) == len(times) == len(evidence)
                or not 0 < graph_start < calibration_start < len(times)):
            raise ValueError("Expected aligned bank, graph-fit and calibration rows")
        cuts = np.array([graph_start, calibration_start])
        if np.any(np.diff(times) < 0) or np.any(times[cuts - 1] >= times[cuts]):
            raise ValueError("Reference periods must be chronological and preserve timestamp ties")
        self.last_reference = times[-1]
        self.bank = SharedBank(names, x[:graph_start], evidence[:graph_start])
        later, _ = self.bank.cues(names, x[graph_start:], evidence[graph_start:])
        split = calibration_start - graph_start
        self.graph = CueGraph(later[:split], times[graph_start:calibration_start], later[split:])
        self.joint_ref = references(later[split:, 0] + later[split:, 2])

    def score(self, names, x, evidence, times):
        if len(times) != len(x) or np.any(times <= self.last_reference):
            raise ValueError("Every arrival must follow the frozen calibration interval")
        cues, support = self.bank.cues(names, x, evidence)
        core, priority, independent = self.graph.score(cues)
        joint_distance = cues[:, 0] + cues[:, 2]
        joint = np.zeros(len(x))
        if len(self.joint_ref) >= MIN_ROWS:
            valid = np.isfinite(joint_distance)
            joint[valid] = -np.log(tail(self.joint_ref, joint_distance[valid]))
        return {"core": core, "priority": priority, "independent_r": independent,
                "joint_neighbor": joint, "cues": cues, "neighbor_support": support}


def fit_shared_validators(prep, query, kinds, fields, mark_values, boundaries, use_r, r_scores=None):
    """Adapter common to CERT and native samples. Outputs follow chronological replay order."""
    start, graph_start, calibration, evaluation = boundaries
    time = query.time
    if (not 0 <= start < graph_start < calibration < evaluation < len(time)
            or len(fields) != len(time) or len(kinds) != len(time) or np.any(np.diff(time) < 0)):
        raise ValueError("Expected chronological, aligned observations")
    for cut in boundaries:
        if cut and time[cut - 1] >= time[cut]:
            raise ValueError("A stage boundary splits a timestamp group")
    if (r_scores is not None) != use_r or (use_r and np.shape(r_scores) != (len(time)-start,)):
        raise ValueError("Supply one aligned compatibility vector for R-on only")

    chunks = [[] for _ in prep.names]
    schemas = {}
    for begin in range(start, len(time), 4096):
        sl = slice(begin, min(begin + 4096, len(time)))
        q = query.take(sl)
        for i, names, x, s in extract_inputs(prep, q, kinds[sl], mark_values(fields[sl], q)):
            if schemas.setdefault(i, names) != names:
                raise ValueError("Preprocessing schema changed within the stream")
            chunks[i].append((x, s))

    n = len(time) - evaluation
    outputs = {name: np.zeros(n) for name in ("core", "priority", "joint_neighbor")}
    if use_r:
        outputs["independent_r"] = np.zeros(n)
        outputs["r_cue"] = r_scores[evaluation-start:]
    outputs["cues"] = np.full((n, 4 if use_r else 3), np.nan)
    outputs["neighbor_support"] = np.zeros((n, 2 if use_r else 1), dtype=np.int16)
    models = {}
    for i, name in enumerate(prep.names):
        local = kinds[start:] == i
        t = time[start:][local]
        g, c, e = t.searchsorted(time[[graph_start, calibration, evaluation]])
        if g < NEIGHBORS or min(c-g, e-c) < MIN_ROWS:
            continue
        matrices, structures = zip(*chunks[i], strict=True)
        x, s = np.concatenate(matrices), np.concatenate(structures)
        evidence = np.column_stack((s, r_scores[local])) if use_r else s[:, None]
        model = SharedNeighborValidator(schemas[i], x[:e], evidence[:e], t[:e], g, c)
        models[name] = model
        scores = model.score(schemas[i], x[e:], evidence[e:], t[e:])
        for key, values in scores.items():
            if key in outputs:
                outputs[key][kinds[evaluation:] == i] = values
    return models, outputs

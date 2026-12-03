"""Fit a relation-calibrated neighbor priority on the frozen M2.1 feature interface."""

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtri
from sklearn.neighbors import NearestNeighbors

from m2_preprocessing import HISTORY_FAMILIES


def neighbor_inputs(preprocessing, query, relation, marks):
    """Build the default validator inputs directly from M2.1 history."""
    return neighbor_features(*preprocessing.summarize_history(query, relation, marks))


def neighbor_features(schema, blocks):
    """Select the broad temporal and context fields in their original order."""
    names = []
    values = []
    for family, fields, block in zip(HISTORY_FAMILIES, schema, blocks, strict=True):
        if family in ("temporal", "context"):
            names.extend(f"{family}:{field}" for field in fields)
            values.append(block)
    return tuple(names), np.column_stack(values)


def fit_coordinates(train):
    """Fit per-column ranks and availability indicators on the reference events."""
    columns = []
    for j, values in enumerate(train.T):
        available = np.isfinite(values)
        reference = np.sort(values[available])
        if len(reference) < 30:
            continue
        if reference[0] < reference[-1]:
            columns.append((j, reference))
        if not available.all():
            columns.append((j, None))
    return columns


def transform_coordinates(values, columns):
    # A constant zero coordinate gives a neutral distance for an unsupported bank.
    points = np.zeros((len(values), max(1, len(columns))), dtype=np.float32)
    for i, (j, reference) in enumerate(columns):
        available = np.isfinite(values[:, j])
        if reference is None:
            points[:, i] = available
            continue
        observed = values[available, j]
        left = np.searchsorted(reference, observed, side="left")
        right = np.searchsorted(reference, observed, side="right")
        quantiles = (left + right + 1) / (2 * (len(reference) + 1))
        points[available, i] = ndtri(quantiles).clip(-4, 4)
    return points


@dataclass(frozen=True)
class Neighborhood:
    transform: list
    index: NearestNeighbors

    @classmethod
    def fit(cls, values):
        transform = fit_coordinates(values)
        coordinates = transform_coordinates(values, transform)
        index = NearestNeighbors(algorithm="brute", n_neighbors=min(32, len(values)), n_jobs=1)
        return cls(transform, index.fit(coordinates))

    def distances(self, values):
        points = transform_coordinates(values, self.transform)
        return self.index.kneighbors(points)[0].mean(axis=1)


def check_rows(values, relation, time):
    if values.ndim != 2 or time.shape != (len(values),) or relation.shape != time.shape:
        raise ValueError("Expected one timestamp and relation per evidence row")
    if time.dtype.kind not in "iu":
        raise ValueError("Timestamps must be integer source-clock ticks")


class NeighborValidator:
    """Arrival scoring between refreshes. Fit and calibration rows precede every scored event."""

    def __init__(self, names, values, relation, time, fit_rows):
        self.names = tuple(names)
        values, relation, time = np.asarray(values), np.asarray(relation), np.asarray(time)
        check_rows(values, relation, time)
        if len(self.names) != values.shape[1] or len(set(self.names)) != len(self.names):
            raise ValueError("Feature names must uniquely identify the matrix columns")
        self.columns = [i for i, name in enumerate(self.names) if name.partition(":")[0] in ("context", "temporal")]
        if not self.columns:
            raise ValueError("The validator needs temporal or context evidence")
        if not 0 < fit_rows < len(time) or np.any(time[1:] < time[:-1]) or time[fit_rows-1] >= time[fit_rows]:
            raise ValueError("Use nonempty ordered fit and calibration periods with intact timestamps")
        self.last_calibration_time = int(time[-1])
        fitting = values[:fit_rows, self.columns]
        self.pooled = Neighborhood.fit(fitting)
        self.groups = {}
        for group in np.unique(relation[:fit_rows]):
            mask = relation[:fit_rows] == group
            if mask.sum() >= 128:
                self.groups[group] = Neighborhood.fit(fitting[mask])
        cal_rel = relation[fit_rows:]
        distances = self._distances(values[fit_rows:, self.columns], cal_rel)
        self.calibration = {g: np.sort(distances[cal_rel == g]) for g in np.unique(cal_rel) if (cal_rel == g).sum() >= 30}
        self.pooled_calibration = np.sort(distances)

    def _distances(self, features, relation):
        result = np.empty(len(features), dtype=float)
        for group in np.unique(relation):
            mask = relation == group
            model = self.groups.get(group, self.pooled)
            result[mask] = model.distances(features[mask])
        return result

    def score(self, names, values, relation, time):
        values, relation, time = np.asarray(values), np.asarray(relation), np.asarray(time)
        check_rows(values, relation, time)
        if values.shape[1] != len(self.names) or tuple(names) != self.names:
            raise ValueError("Scoring must use the fitted column schema and order")
        if np.any(time <= self.last_calibration_time):
            raise ValueError("Scoring rows must follow calibration strictly")
        distances = self._distances(values[:, self.columns], relation)
        scores = np.empty(len(values))
        for group in np.unique(relation):
            mask = relation == group
            ref = self.calibration.get(group, self.pooled_calibration)
            exceed = len(ref) - np.searchsorted(ref, distances[mask], side="left")
            scores[mask] = np.log1p(len(ref)) - np.log1p(exceed)
        return scores

    def support(self, relation):
        model = self.groups.get(relation, self.pooled)
        return {"earlier_neighbors_available": int(model.index.n_samples_fit_),
                "neighbors_used": int(model.index.n_neighbors),
                "learned_coordinates": len(model.transform),
                "calibration_rows": len(self.calibration.get(relation, self.pooled_calibration)),
                "pooled_fit": relation not in self.groups,
                "pooled_calibration": relation not in self.calibration}

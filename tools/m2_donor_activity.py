"""Earlier-only activity descriptors and a bounded R donor selection rule."""

from dataclasses import dataclass

import numpy as np


RARITY_BUDGET_FRACTION = 0.5


def choose(ranking, rows, inverse, allowed, fallback):
    selected = ranking[allowed[ranking]]
    winners = selected[np.r_[True, np.diff(rows[selected]) != 0]] if len(selected) else selected
    result = fallback.copy()
    result[inverse[winners]] = winners
    return result


def bounded_activity_choice(rows, inverse, proposals, visible, gap, standard, forest, mismatches, distance, covered):
    """Use only part of the forest rarity improvement where activity can be closer."""
    initial_gap, forest_gap = gap[standard][inverse], gap[forest][inverse]
    budget = forest_gap + RARITY_BUDGET_FRACTION * (initial_gap - forest_gap)
    eligible = (visible & covered & (gap <= budget) & (mismatches <= mismatches[forest][inverse])
                & (distance <= distance[forest][inverse]))
    ranking = np.lexsort((proposals, gap, distance, mismatches, rows))
    selected = choose(ranking, rows, inverse, eligible, forest)
    if (np.any(gap[selected] > budget[standard]) or np.any(mismatches[selected] > mismatches[forest])
            or np.any(distance[selected] > distance[forest])):
        raise ValueError("The activity choice exceeded its rarity budget or worsened the activity match")
    return selected


@dataclass(frozen=True)
class ActivityMatch:
    """Compare the same typed scopes over a fully covered native-clock window."""

    start: int
    window: int
    scopes: tuple[int, ...] = (0, 1, 2)

    def __post_init__(self):
        if self.window <= 0 or len(set(self.scopes)) != len(self.scopes) or set(self.scopes) - {0, 1, 2}:
            raise ValueError("Declare a positive window and distinct supported endpoint or pair scopes")

    def counts(self, layer, query):
        keys = layer.keys(query)
        counts = []
        for side in self.scopes:
            idx = layer.scopes[side].index
            key = keys[side]
            first = idx.first(key)
            counts.append(idx.before(key, query.time, first) - idx.before(key, query.time - self.window, first))
        return np.column_stack(counts)

    def descriptor(self, layer, original, donors, inverse, use):
        """Return activity mismatch, distance and coverage in the proposal order."""
        mismatches = np.zeros(len(donors.time), dtype=np.int8)
        distances = np.zeros(len(donors.time))
        covered = use & (donors.time - self.start >= self.window) & bool(self.scopes)
        if covered.any():
            targets, repeated = np.unique(inverse[covered], return_inverse=True)
            a = self.counts(layer, original.take(targets))[repeated]
            b = self.counts(layer, donors.take(covered))
            mismatches[covered] = (np.floor(np.log2(1 + a)) != np.floor(np.log2(1 + b))).sum(axis=1)
            distances[covered] = np.abs(np.log1p(a) - np.log1p(b)).mean(axis=1)
        return mismatches, distances, covered

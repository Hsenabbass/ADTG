"""Training input selection and matching evidence for the Gate E controls."""

from hashlib import sha256
import json
from math import isfinite

from src.models.contrasts import Coverage

VARIANTS = ("reference", "proposed", "same_relation", "shuffled")


def resolve_weight(variant, weight):
    if variant not in VARIANTS:
        raise ValueError("Unknown reference-family training variant")
    if weight is None:
        weight = 0.0 if variant == "reference" else 0.5
    if not isfinite(weight) or weight < 0 or (variant == "reference" and weight != 0):
        raise ValueError("Use a finite nonnegative auxiliary weight, zero for the reference")
    return float(weight)


class ShuffleUnavailable(ValueError):
    """A required training path cannot preserve the matched full shuffle."""


def training_inputs(plan, controls, variant):
    """Return the event examples followed by the optional auxiliary positive/negative pair."""
    genuine = (plan.genuine, *(example for _, example in plan.contrasts))
    event_examples = genuine
    if variant == "shuffled":
        expected = ("positive", *(family for family, _ in plan.contrasts))
        if tuple(path for path, _ in controls.shuffled_paths) != expected:
            raise ShuffleUnavailable("Full shuffle changed the event contrast families")
        failed = [(path, candidate.search.outcome)
                  for path, candidate in controls.shuffled_paths if candidate.input is None]
        if failed:
            detail = ", ".join(f"{path}={outcome}" for path, outcome in failed)
            raise ShuffleUnavailable(f"Full shuffle unavailable at event {plan.genuine.event.event_idx}: {detail}")
        event_examples = tuple(candidate.input for _, candidate in controls.shuffled_paths)
        if any(altered.event != original.event or altered.own is not original.own
               for altered, original in zip(event_examples, genuine)):
            raise ShuffleUnavailable("Full shuffle changed an event or its own history")

    if controls is None or not controls.auxiliary_eligible:
        return event_examples, None
    if variant == "shuffled":
        return event_examples, (event_examples[0], controls.other_b.input)
    negative = controls.same if variant == "same_relation" else controls.other_a
    return event_examples, (event_examples[0], negative.input)


def _add_hash(digest, row):
    digest.update(json.dumps(row, separators=(",", ":"), ensure_ascii=True).encode())
    digest.update(b"\n")


class TrainingAudit:
    """Streaming counts and deterministic identities for comparing otherwise matched fits."""

    def __init__(self, epoch):
        self.epoch = epoch
        self.coverage = Coverage()
        self.events = sha256()
        self.auxiliary = sha256()
        self.shuffle = sha256()
        self.steps = sha256()
        self.difficulty = {}
        self.planned = self.committed = 0
        self.complete = False

    def record(self, plan, controls):
        event = plan.genuine.event
        self.planned += 1
        self.coverage.record(plan, controls)
        _add_hash(self.events, [event.event_idx, [
            (family, candidate.event.computer, candidate.event.time, candidate.event.action)
            for family, candidate in plan.contrasts
        ]])
        if controls is not None and controls.auxiliary_eligible:
            _add_hash(self.auxiliary, [event.event_idx, controls.other_a.input.other.source_pair,
                                      controls.other_b.input.other.source_pair,
                                      controls.same.input.own.source_pair])
        if controls is not None and controls.shuffled_paths:
            _add_hash(self.shuffle, [event.event_idx, [
                (path, candidate.search.outcome,
                 candidate.input.other.source_pair if candidate.input is not None else None)
                for path, candidate in controls.shuffled_paths
            ]])

    def record_difficulty(self, relation, margin):
        totals = self.difficulty.setdefault(relation, {"count": 0, "margin_sum": 0.0, "positive_margin": 0})
        totals["count"] += 1
        totals["margin_sum"] += margin
        totals["positive_margin"] += margin > 0

    def summary(self):
        return {
            "epoch": self.epoch, "complete": self.complete,
            "targets_planned": self.planned, "targets_committed": self.committed,
            "event_plan_sha256": self.events.hexdigest(),
            "common_auxiliary_plan_sha256": self.auxiliary.hexdigest(),
            "shuffle_plan_sha256": self.shuffle.hexdigest(),
            "optimizer_steps_sha256": self.steps.hexdigest(),
            "auxiliary_difficulty": self.difficulty,
            "coverage": [{"key": key, "count": count}
                         for key, count in sorted(self.coverage.counts.items())],
        }

    def record_step(self, end_event, eligible):
        _add_hash(self.steps, (end_event, eligible))

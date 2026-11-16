"""Gate E event and donor plans, with explicit path-level eligibility."""

from collections import Counter
from dataclasses import dataclass, replace
from random import Random

from src.models.history import ACTIONS, stable_seed
from src.models.history_inputs import ModelInput, VIEWS


@dataclass(frozen=True, slots=True)
class SamplerConfig:
    seed: int = 42
    repeat: int = 0
    event_attempts: int = 16
    donor_attempts: int = 32
    views: tuple[str, ...] = VIEWS
    match_joint: bool = True

    def __post_init__(self):
        for value in (self.event_attempts, self.donor_attempts):
            if type(value) is not int or value <= 0:
                raise ValueError("Attempt limits must be positive integers")
        if not self.views or tuple(v for v in VIEWS if v in self.views) != self.views:
            raise ValueError("Supply a nonempty subset of S, T, C in canonical order")


@dataclass(frozen=True, slots=True)
class Search:
    outcome: str
    support: int = 0
    attempts: int = 0
    rejections: tuple[tuple[str, int], ...] = ()


@dataclass(frozen=True, slots=True)
class Candidate:
    input: ModelInput | None
    search: Search


@dataclass(frozen=True, slots=True)
class EventPlan:
    genuine: ModelInput
    families: tuple[tuple[str, Candidate], ...]
    epoch: int
    distinct_visible: int

    @property
    def contrasts(self):
        return tuple((family, candidate.input) for family, candidate in self.families
                     if candidate.input is not None)

    @property
    def eligible(self):
        return bool(self.contrasts)


@dataclass(frozen=True, slots=True)
class ControlPlan:
    other_a: Candidate
    other_b: Candidate
    same: Candidate
    shuffled_paths: tuple[tuple[str, Candidate], ...]

    @property
    def auxiliary_eligible(self):
        return all(candidate.input is not None and candidate.search.outcome == "accepted"
                   for candidate in (self.other_a, self.other_b, self.same))

    @property
    def shuffle_available(self):
        return bool(self.shuffled_paths) and all(
            candidate.input is not None for _, candidate in self.shuffled_paths
        )


def _unsuccessful(size, attempts, rejected):
    outcome = "empty_support" if size == 0 else ("exhausted" if attempts == size else "cap_hit")
    return Candidate(None, Search(outcome, size, attempts, tuple(sorted(rejected.items()))))


class ContrastSampler:
    def __init__(self, replay, *, config=SamplerConfig(), reuse_fixed=False):
        self.replay = replay
        self.config = config
        self._fixed_inputs = {}
        self._fixed_nodes_left = 180_000 if reuse_fixed else 0
        self.fixed_hits = 0

    def _genuine_input(self, event):
        if event.event_idx in self._fixed_inputs:
            self.fixed_hits += 1
            return self._fixed_inputs[event.event_idx]
        genuine = ModelInput.build(self.replay, event)
        if self._fixed_nodes_left:
            nodes = 6 + sum(1 + len(record.children)
                            for context in (genuine.own, genuine.other)
                            for scope in context.scopes for record in scope.records)
            if nodes > self._fixed_nodes_left:
                self._fixed_nodes_left = 0
            else:
                self._fixed_inputs[event.event_idx] = genuine
                self._fixed_nodes_left -= nodes
        return genuine

    def _rng(self, original, epoch, family, path, slot):
        return Random(stable_seed("contrast", self.config.seed, self.config.repeat, epoch,
                                  *original.key, family, path, slot))

    def _keys(self, example):
        return example.comparison_keys(self.config.views, self._match_joint)

    @property
    def _match_joint(self):
        return self.config.match_joint and self.config.views == VIEWS

    def _context_keys(self, example, slot):
        return example.context_keys(slot, self.config.views, self._match_joint)

    @staticmethod
    def _changed(before, after):
        return all(a != b for a, b in zip(before, after))

    def event_plan(self, event, *, epoch=0):
        """One accepted contrast per enabled family. The original stream stays untouched."""
        self.replay.require_target(event, "train")
        genuine = self._genuine_input(event)
        genuine_keys = self._keys(genuine)
        families, visible = [], set()
        for family in self.config.views:
            candidate, keys = self._event_contrast(genuine, genuine_keys, family, epoch)
            families.append((family, candidate))
            if keys is not None:
                visible.add(keys[0])
        return EventPlan(genuine, tuple(families), epoch, len(visible))

    def _event_contrast(self, genuine, genuine_keys, family, epoch):
        event = genuine.event
        if family == "C":
            low, high = ACTIONS[event.relation]
            size, candidates = 1, (low + high - event.action,)
        else:
            rng = self._rng(event, epoch, "event", family, "original")
            size, candidates = self.replay.candidates(family, event, rng, self.config.event_attempts)

        rejected = Counter()
        attempts = 0
        field = {"S": "computer", "T": "time", "C": "action"}[family]
        for value in candidates:
            attempts += 1
            changed = replace(event, **{field: value})
            if family == "T" and not self.replay.endpoints_seen(changed):
                rejected["unseen_endpoint"] += 1
                continue
            example = replace(genuine, event=changed) if family == "C" else ModelInput.build(
                self.replay, changed,
            )
            keys = self._keys(example)
            if not self._changed(genuine_keys, keys):
                rejected["invisible"] += 1
                continue
            return Candidate(example, Search(
                "accepted", size, attempts, tuple(sorted(rejected.items())),
            )), keys
        return _unsuccessful(size, attempts, rejected), None

    def _donor(self, base, original, epoch, path, slot, *, different_from=None, preserve=None):
        source = getattr(base, slot)
        if not any(available for available, _ in source.signature):
            return Candidate(None, Search("empty_context"))
        rng = self._rng(original, epoch, "donor", path, slot)
        size, pairs = self.replay.candidates("donor", base.event, rng, self.config.donor_attempts)
        baseline = self._context_keys(base, slot)
        forbidden = self._context_keys(different_from, slot) if different_from is not None else None
        rejected = Counter()
        attempts = 0
        for pair in pairs:
            attempts += 1
            if different_from is not None and pair == getattr(different_from, slot).source_pair:
                rejected["repeated_donor"] += 1
                continue
            context = self.replay.context(
                base.event, source.relation, source_pair=pair, match=source.signature,
            )
            if context is None:
                rejected["signature"] += 1
                continue
            example = base.replace_context(slot, context)
            keys = self._context_keys(example, slot)
            if (not self._changed(baseline, keys)
                    or (forbidden is not None and not self._changed(forbidden, keys))):
                rejected["invisible"] += 1
                continue
            if preserve is not None and not self._changed(preserve, self._keys(example)):
                rejected["lost_event_contrast"] += 1
                continue
            return Candidate(example, Search("accepted", size, attempts, tuple(sorted(rejected.items()))))
        return _unsuccessful(size, attempts, rejected)

    def controls(self, plan, *, shuffle=True):
        """Build the common auxiliary population and strict shuffled event paths."""
        original = plan.genuine.event
        self.replay.require_target(original, "train")
        genuine = plan.genuine
        a = (self._donor(genuine, original, plan.epoch, "A", "other")
             if plan.eligible or shuffle else Candidate(None, Search("no_event_contrast")))
        b = Candidate(None, Search("no_other_a" if plan.eligible else "no_event_contrast"))
        same = Candidate(None, Search("no_event_contrast"))
        if plan.eligible:
            same = self._donor(genuine, original, plan.epoch, "same", "own")
            if a.input is not None:
                b = self._donor(genuine, original, plan.epoch, "B", "other", different_from=a.input)

        if not shuffle:
            return ControlPlan(a, b, same, ())
        positive = Candidate(genuine, a.search) if a.search.outcome == "empty_context" else a
        positive_keys = None if positive.input is None else self._keys(positive.input)
        paths = [("positive", positive)]
        for family, altered in plan.contrasts:
            candidate = self._shuffle_path(
                altered, original, plan.epoch, family, positive, positive_keys,
            )
            paths.append((family, candidate))
        return ControlPlan(a, b, same, tuple(paths))

    def _shuffle_path(self, altered, original, epoch, family, positive, positive_keys):
        if family == "C":
            if positive.input is None:
                return Candidate(None, Search("positive_unavailable"))
            example = altered.replace_context("other", positive.input.other)
            outcome = "reused_positive"
        else:
            donor = self._donor(altered, original, epoch, family, "other", preserve=positive_keys)
            if donor.search.outcome != "empty_context":
                return donor
            example, outcome = altered, "empty_context"
        if positive_keys is not None and not self._changed(positive_keys, self._keys(example)):
            return Candidate(None, Search("lost_event_contrast"))
        return Candidate(example, Search(outcome))

    def audit_collisions(self, plan):
        """After committing the target group, check the accepted tuples against observations."""
        if plan.genuine.event.event_idx >= self.replay.committed:
            raise ValueError("Collision audit requires the target group to be committed")
        return {family: self.replay.observed_collision(altered.event)
                for family, altered in plan.contrasts}

    def inference_disruption(self, event):
        """Return genuine input and an optional validation-only replacement."""
        self.replay.require_target(event, "val")
        genuine = ModelInput.build(self.replay, event)
        replacement = self._donor(genuine, event, 0, "inference", "other")
        return genuine, replacement


class Coverage:
    """Streaming aggregate over plans. Retain no event identities or input trees."""

    def __init__(self):
        self.counts = Counter()

    @staticmethod
    def _availability(example):
        return tuple(
            tuple((s.summary.available, bool(s.records)) for s in context.scopes)
            for context in (example.own, example.other)
        )

    def _record(self, group, path, candidate):
        search = candidate.search
        self.counts[group, path, search.outcome] += 1
        self.counts[group, path, "support"] += search.support
        self.counts[group, path, "attempts"] += search.attempts
        for reason, count in search.rejections:
            self.counts[group, path, "rejected", reason] += count

    def _record_context(self, group, path, event, original, replacement):
        for label, context in (("original", original), ("replacement", replacement)):
            for i, scope in enumerate(context.scopes):
                key = group, path, label, i
                self.counts[*key, "prefix_records"] += scope.summary.count
                self.counts[*key, "retained_records"] += len(scope.records)
                if scope.summary.last is not None:
                    self.counts[*key, "recency_observations"] += 1
                    self.counts[*key, "last_age_ns"] += context.cutoff - scope.summary.last
                for record in scope.records:
                    edge = record.event
                    for name in ("role", "department"):
                        value = getattr(edge, name)
                        self.counts[*key, f"{name}_missing"] += value == -1
                        self.counts[*key, f"{name}_unknown"] += value == -2
                        self.counts[*key, f"{name}_different_from_target"] += value != getattr(event, name)

    def record(self, plan, controls=None, *, collisions=None):
        """Count targets, coverage and failure reasons by split, relation and availability."""
        genuine = plan.genuine
        group = genuine.event.split, genuine.event.relation, self._availability(genuine)
        self.counts[group, "targets"] += 1
        self.counts[group, "event_eligible"] += plan.eligible
        self.counts[group, "distinct_event_contrasts"] += plan.distinct_visible
        for family, candidate in plan.families:
            path = f"event_{family}"
            self._record(group, path, candidate)
            if collisions is not None and family in collisions:
                self.counts[group, path, "collision_audited"] += 1
                self.counts[group, path, "observed_collision"] += collisions[family]
        if controls is None:
            return
        self.counts[group, "auxiliary_eligible"] += controls.auxiliary_eligible
        if controls.shuffled_paths:
            self.counts[group, "shuffle_available"] += controls.shuffle_available
        for path, candidate, slot in (("other_a", controls.other_a, "other"),
                                      ("other_b", controls.other_b, "other"),
                                      ("same", controls.same, "own")):
            self._record(group, path, candidate)
            if candidate.input is not None:
                self._record_context(group, path, genuine.event, getattr(genuine, slot),
                                     getattr(candidate.input, slot))
        original_paths = {"positive": genuine, **dict(plan.contrasts)}
        for path, candidate in controls.shuffled_paths:
            self._record(group, f"shuffle_{path}", candidate)
            if candidate.input is not None:
                base = original_paths[path]
                self._record_context(group, f"shuffle_{path}", base.event, base.other,
                                     candidate.input.other)

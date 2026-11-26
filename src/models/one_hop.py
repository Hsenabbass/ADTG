"""One-hop inputs and bounded training example construction."""

from collections import Counter
from dataclasses import dataclass, replace
from math import gcd
from random import Random

import numpy as np
from numpy.typing import NDArray

from src.models.contrasts import Search
from src.models.history import ACTIONS, NS, SCOPES, Event, _PrefixReplay, stable_seed
from src.models.history_inputs import VIEWS, _age, _calendar, _log_count, _one_hot

RELATION_NAMES = ("session", "device")
_ACTION_IDS = tuple(action for pair in ACTIONS for action in pair)
_SCOPE_FIELDS = tuple(_one_hot(i, range(len(SCOPES))) for i in range(len(SCOPES)))
_ACTION_FIELDS = tuple(_one_hot(i, _ACTION_IDS) for i in _ACTION_IDS)
EDGE_FIELDS = len(SCOPES) + 1 + len(_ACTION_IDS)
CURRENT_FIELDS = 4 + len(_ACTION_IDS) + len(RELATION_NAMES)


@dataclass(frozen=True, slots=True)
class OneHopConfig:
    latest: int = 8
    window_seconds: int = 86400
    relations: tuple[str, ...] = RELATION_NAMES
    views: tuple[str, ...] = VIEWS

    def __post_init__(self):
        if any(type(n) is not int or n <= 0 for n in (self.latest, self.window_seconds)):
            raise ValueError("History limit and count window must be positive integers")
        if (not isinstance(self.relations, tuple) or len(self.relations) != len(RELATION_NAMES)
                or set(self.relations) != set(RELATION_NAMES)):
            raise ValueError("Supply the two CERT relation names in the configured input order")
        if not self.views or tuple(v for v in VIEWS if v in self.views) != self.views:
            raise ValueError("Supply a nonempty subset of S, T, C in canonical order")


@dataclass(frozen=True, slots=True)
class OneHopSampling:
    seed: int = 42
    event_attempts: int = 8
    donor_attempts: int = 16

    def __post_init__(self):
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("Seed must be a nonnegative integer")
        if any(type(n) is not int or n <= 0 for n in (self.event_attempts, self.donor_attempts)):
            raise ValueError("Attempt limits must be positive integers")


@dataclass(frozen=True, slots=True, eq=False)
class OneHopGroup:
    """Pre-projection edge rows and three scalars: occupancy, rolling count, distinct count."""

    rows: NDArray[np.float32]
    scalars: tuple[float, float, float]

    def visible(self):
        # The mean depends on proportions, including when all rows are repeated equally.
        counts = Counter(map(tuple, self.rows.tolist()))
        divisor = gcd(*counts.values())
        distribution = tuple(sorted((row, n // divisor) for row, n in counts.items()))
        return self.scalars, distribution


def _signature(counts):
    return tuple((n > 0, (1 + n).bit_length() - 1) for n in counts)


@dataclass(frozen=True, slots=True, eq=False)
class OneHopRelation:
    name: str
    groups: tuple[OneHopGroup, ...]
    elapsed: tuple[float, ...]
    # Audit metadata. Raw counts and timestamps are outside the scorer input.
    prefix_counts: tuple[int, ...]
    latest_times: tuple[int | None, ...]

    def visible(self):
        return tuple(group.visible() for group in self.groups), self.elapsed


@dataclass(frozen=True, slots=True, eq=False)
class OneHopInput:
    current: tuple[float, ...]
    relations: tuple[OneHopRelation, ...]

    def visible(self):
        return self.current, tuple(relation.visible() for relation in self.relations)


def _elapsed(cutoff, previous):
    age, missing = _age(cutoff, previous)
    return age, float(not missing)


def _most_recent(left, right):
    if left is None:
        return right
    return left if right is None else max(left, right)


class OneHopReplay(_PrefixReplay):
    """Canonical replay for the proposed model, with only direct-neighbor retrieval."""

    def __init__(self, warmup, train, val=None, *, test=None, config=OneHopConfig()):
        self.config = config
        self._structure, self._time, self._context = (v in config.views for v in VIEWS)
        super().__init__(warmup, train, val, test=test)
        self.training_end = train.timestamp.iloc[-1].value + 1

    def build(self, event):
        """Build input for a genuine target in the next uncommitted group."""
        self.require_target(event, event.split)
        return self._build(event)

    def _current(self, event):
        clock = _calendar(event.time) if self._time else (0.0,) * 4
        context = ()
        if self._context:
            context = _ACTION_FIELDS[event.action]
            for code, known in zip((event.role, event.department), self.categories, strict=True):
                value = code if code in known or code == -1 else -2
                context += _one_hot(value, known + (-1, -2))
        else:
            context = (0.0,) * (len(_ACTION_IDS) + sum(len(v) + 2 for v in self.categories))
        relation = _one_hot(RELATION_NAMES[event.relation], self.config.relations)
        return clock + context + relation

    def _build(self, event):
        relations = tuple(self._relation(event.time, event.pair, name)
                          for name in self.config.relations)
        return OneHopInput(self._current(event), relations)

    def _group(self, cutoff, prefix, retained, scope):
        structure = _SCOPE_FIELDS[scope] if self._structure else (0.0,) * len(SCOPES)
        rows = [
            structure + (_age(cutoff, edge.time)[0] if self._time else 0.0,)
            + (_ACTION_FIELDS[edge.action] if self._context else (0.0,) * len(_ACTION_IDS))
            for edge in retained
        ]
        edge_rows = np.asarray(rows, dtype=np.float32).reshape(-1, EDGE_FIELDS)
        edge_rows.setflags(write=False)
        rolling = prefix.count_since(cutoff - self.config.window_seconds * NS) if self._time else 0
        if not self._structure:
            distinct = 0
        elif scope == 0:
            distinct = int(bool(retained))
        elif scope == 1:
            distinct = len({edge.computer for edge in retained})
        else:
            distinct = len({edge.user for edge in retained})
        return OneHopGroup(edge_rows, (float(bool(retained)), _log_count(rolling), _log_count(distinct)))

    def _relation(self, cutoff, pair, name, *, match=None, history_end=None):
        self._check_cutoff(cutoff)
        history_cutoff = cutoff if history_end is None else min(cutoff, history_end)
        prefixes = self._scope_prefixes(pair, RELATION_NAMES.index(name), history_cutoff)
        counts = tuple(prefix.count for prefix in prefixes)
        if match is not None and _signature(counts) != match:
            return None
        records = tuple(prefix.latest(self.config.latest) for prefix in prefixes)
        groups = tuple(self._group(cutoff, prefix, retained, i)
                       for i, (prefix, retained) in enumerate(zip(prefixes, records, strict=True)))
        latest = tuple(edges[-1].time if edges else None for edges in records)
        pair_last, user_last, computer_last = latest
        inclusive = (pair_last, _most_recent(pair_last, user_last),
                     _most_recent(pair_last, computer_last))
        elapsed = (tuple(value for time in inclusive for value in _elapsed(cutoff, time))
                   if self._time else (0.0,) * 6)
        return OneHopRelation(name, groups, elapsed, counts, latest)


@dataclass(frozen=True, slots=True)
class OneHopAlteration:
    input: OneHopInput | None
    search: Search
    event: Event | None = None
    donor_pair: tuple[int, int] | None = None


@dataclass(frozen=True, slots=True)
class OneHopPlan:
    event: Event
    epoch: int
    genuine: OneHopInput
    family: str
    alteration: OneHopAlteration
    swap: OneHopAlteration


def _search_failure(size, attempts, rejected):
    outcome = "empty_support" if not size else ("exhausted" if attempts == size else "cap_hit")
    return OneHopAlteration(None, Search(outcome, size, attempts, tuple(sorted(rejected.items()))))


class OneHopSampler:
    """One event alteration and, if eligible, one matched other-relation swap."""

    def __init__(self, replay: OneHopReplay, *, config=OneHopSampling()):
        self.replay = replay
        self.config = config

    def _rng(self, event, epoch, stream, slot=None):
        return Random(stable_seed("one-hop-v2", self.config.seed, epoch, event.event_idx, stream, slot))

    def plan(self, event, *, epoch=0, include_swap=True):
        """Prepare training examples without changing the observed prefix."""
        self.replay.require_target(event, "train")
        if type(epoch) is not int or epoch < 0:
            raise ValueError("Epoch must be a nonnegative integer")
        genuine = self.replay.build(event)
        family = self._rng(event, epoch, "family").choice(self.replay.config.views)
        alteration = self._alter_event(event, genuine, family, epoch)
        if alteration.input is None:
            swap = OneHopAlteration(None, Search("event_ineligible"))
        elif not include_swap:
            swap = OneHopAlteration(None, Search("disabled"))
        else:
            swap = self._swap_other(event, genuine, epoch)
        return OneHopPlan(event, epoch, genuine, family, alteration, swap)

    def _alter_event(self, event, genuine, family, epoch):
        if family == "C":
            low, high = ACTIONS[event.relation]
            size, candidates = 1, (low + high - event.action,)
        else:
            size, candidates = self.replay.candidates(
                family, event, self._rng(event, epoch, "event", family), self.config.event_attempts,
            )
        field = {"S": "computer", "T": "time", "C": "action"}[family]
        key = genuine.current if family == "C" else genuine.visible()
        rejected = Counter()
        attempts = 0
        for attempts, value in enumerate(candidates, start=1):
            altered = replace(event, **{field: value})
            if family == "T" and not self.replay.endpoints_seen(altered):
                rejected["unseen_endpoint"] += 1
                continue
            if family == "C":
                candidate = replace(genuine, current=self.replay._current(altered))
                candidate_key = candidate.current
            else:
                candidate = self.replay._build(altered)
                candidate_key = candidate.visible()
            if key == candidate_key:
                rejected["invisible"] += 1
                continue
            audit = Search("accepted", size, attempts, tuple(sorted(rejected.items())))
            return OneHopAlteration(candidate, audit, event=altered)
        return _search_failure(size, attempts, rejected)

    def _swap_other(self, event, genuine, epoch):
        own = RELATION_NAMES[event.relation]
        other = next(block.name for block in genuine.relations if block.name != own)
        return self.swap_history(event, genuine, other, epoch=epoch, stream="donor")

    def swap_history(self, event, genuine, relation, *, epoch, stream, exclude=None,
                     history_end=None):
        """Replace one visible block from a bounded, matched causal donor search."""
        slot, original = next((i, block) for i, block in enumerate(genuine.relations)
                              if block.name == relation)
        if not any(original.prefix_counts):
            return OneHopAlteration(None, Search("empty_context"))
        signature = _signature(original.prefix_counts)
        anchor = event if history_end is None else replace(event, time=min(event.time, history_end))
        size, pairs = self.replay.candidates(
            "donor", anchor, self._rng(event, epoch, stream, original.name), self.config.donor_attempts,
        )
        key = original.visible()
        exclude_key = None if exclude is None else exclude.input.relations[slot].visible()
        rejected = Counter()
        attempts = 0
        for attempts, pair in enumerate(pairs, start=1):
            if exclude is not None and pair == exclude.donor_pair:
                rejected["used_pair"] += 1
                continue
            donor = self.replay._relation(event.time, pair, original.name, match=signature,
                                          history_end=history_end)
            if donor is None:
                rejected["signature"] += 1
                continue
            if donor.visible() in (key, exclude_key):
                rejected["invisible"] += 1
                continue
            blocks = genuine.relations[:slot] + (donor,) + genuine.relations[slot + 1:]
            audit = Search("accepted", size, attempts, tuple(sorted(rejected.items())))
            return OneHopAlteration(replace(genuine, relations=blocks), audit, donor_pair=pair)
        return _search_failure(size, attempts, rejected)

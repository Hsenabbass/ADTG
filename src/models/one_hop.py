"""One-hop inputs and bounded training example construction."""

from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
from math import gcd, log, sqrt
from random import Random

import numpy as np
from numpy.typing import NDArray

from src.models.action_surprise import ActionSurpriseIndex
from src.models.temporal_rhythm import RhythmIndex, matched_timing
from src.models.edge_composition import EdgeComposition
from src.models.peer_context import peer_profile
from src.models.partner_allocation import PartnerAllocation
from src.models.login_hour import LoginHourIndex
from src.models.contrasts import Search
from src.models.history import ACTIONS, NS, SCOPES, Event, _PrefixReplay, stable_seed
from src.models.history_inputs import VIEWS, _age, _calendar, _log_count, _one_hot

RELATION_NAMES = ("session", "device")
_ACTION_IDS = tuple(action for pair in ACTIONS for action in pair)
_SCOPE_FIELDS = tuple(_one_hot(i, range(len(SCOPES))) for i in range(len(SCOPES)))
_ACTION_FIELDS = tuple(_one_hot(i, _ACTION_IDS) for i in _ACTION_IDS)
EDGE_FIELDS = len(SCOPES) + 1 + len(_ACTION_IDS)
PATH_MESSAGE_FIELDS = 9
PATH_PARENTS = 2
PATH_CHILDREN = 4
PATH_FIELDS = 2 + len(_ACTION_IDS)
CURRENT_FIELDS = 4 + len(_ACTION_IDS) + len(RELATION_NAMES)


@lru_cache(maxsize=4096)
def _spaced_distances(count, limit):
    """Ranks from newest, with a dense recent half and a geometric older half."""
    if count <= limit:
        return tuple(range(count, 0, -1))
    recent = (limit + 1) // 2
    slots = limit - recent
    older = []
    for index in range(slots):
        position = count if slots == 1 else round(
            (recent + 1) * (count / (recent + 1)) ** (index / (slots - 1)))
        lower = older[-1] + 1 if older else recent + 1
        upper = count - (slots - index - 1)
        older.append(min(max(position, lower), upper))
    return tuple(reversed(older)) + tuple(range(recent, 0, -1))


@dataclass(frozen=True, slots=True)
class OneHopConfig:
    latest: int = 8
    window_seconds: int = 86400
    relations: tuple[str, ...] = RELATION_NAMES
    views: tuple[str, ...] = VIEWS
    action_recency: bool = False
    action_surprise: bool = False
    login_hour: bool = False

    two_hop: bool = False
    path_max: bool = False
    activity_change: bool = False
    activity_shares: bool = False
    rhythm_history: bool = False
    peer_context: bool = False
    query_pool: bool = False
    path_attention: bool = False
    spaced_history: bool = False
    partner_allocation: bool = False
    edge_composition: bool = False

    def __post_init__(self):
        if any(type(v) is not bool for v in (self.peer_context, self.query_pool, self.path_attention,
                                               self.spaced_history)):
            raise ValueError("Use boolean contextual and pooling settings")
        if self.peer_context and self.views != VIEWS:
            raise ValueError("Peer context requires all three views")
        if self.path_attention and not self.path_max:
            raise ValueError("Path attention requires the bounded path encoder")
        if type(self.edge_composition) is not bool or (self.edge_composition and self.views != VIEWS):
            raise ValueError("Edge composition requires all views")
        if type(self.partner_allocation) is not bool or (self.partner_allocation and "S" not in self.views):
            raise ValueError("Partner allocation requires the structural view")
        if type(self.rhythm_history) is not bool or (self.rhythm_history and self.views != VIEWS):
            raise ValueError("Rhythm history requires all views")
        if type(self.activity_shares) is not bool or (self.activity_shares and
                (self.activity_change or self.views != VIEWS)):
            raise ValueError("Use separate shares with all views and without the deviance input")
        if type(self.activity_change) is not bool or (self.activity_change and self.views != VIEWS):
            raise ValueError("Activity change uses all three views")
        if type(self.path_max) is not bool or (self.path_max and (self.two_hop or self.views != VIEWS)):
            raise ValueError("Pooled paths require all three views and a single path encoder")
        if type(self.two_hop) is not bool or (self.two_hop and self.views != VIEWS):
            raise ValueError("Two-hop history uses all three views")
        if type(self.login_hour) is not bool or (self.login_hour and self.views != VIEWS):
            raise ValueError("Login-hour history uses all three views")
        if type(self.action_surprise) is not bool or (self.action_surprise and self.views != VIEWS):
            raise ValueError("Action surprise uses all three views")
        if type(self.action_recency) is not bool:
            raise ValueError("action_recency must be a boolean")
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
    device_donor_attempts: int | None = None
    all_event_families: bool = False
    familiar_probability: float = 0.0
    matched_timing: bool = False
    context_probability: float = 0.

    def __post_init__(self):
        if type(self.context_probability) not in (float,int) or not 0 <= self.context_probability <= 1:
            raise ValueError("Context exercise probability must be between zero and one")
        if type(self.matched_timing) is not bool:
            raise ValueError("matched_timing must be a boolean")
        if type(self.familiar_probability) not in (int, float) or not 0 <= self.familiar_probability <= 1:
            raise ValueError("Familiar probability must be between zero and one")
        if type(self.all_event_families) is not bool:
            raise ValueError("all_event_families must be a boolean")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("Seed must be a nonnegative integer")
        limits = (self.event_attempts, self.donor_attempts)
        if self.device_donor_attempts is not None:
            limits += (self.device_donor_attempts,)
        if any(type(n) is not int or n <= 0 for n in limits):
            raise ValueError("Attempt limits must be positive integers")


@dataclass(frozen=True, slots=True, eq=False)
class OneHopGroup:
    """Edge rows, group statistics and optional retained-action ages and presence flags."""

    rows: NDArray[np.float32]
    scalars: tuple[float, ...]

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

    paths: tuple[float, ...] = ()
    path_groups: tuple = ()
    peer: tuple = ()

    def visible(self):
        direct = tuple(group.visible() for group in self.groups), self.elapsed
        if self.path_groups:
            # Max pooling sees the set of distinct projected rows in each direction.
            return (*direct, tuple(tuple(sorted(set(rows))) for rows in self.path_groups))
        return (*direct, self.paths) if self.paths else direct


@dataclass(frozen=True, slots=True, eq=False)
class OneHopInput:
    current: tuple[float, ...]
    relations: tuple[OneHopRelation, ...]
    surprise: float | None = None
    login_hour: tuple[float, ...] = ()

    change: float | None = None
    shares: tuple[float, ...] = ()
    rhythm: tuple[float, ...] = ()
    allocation: tuple[float, ...] = ()
    composition: tuple[float, ...] = ()

    def visible(self):
        base = self.current, tuple(relation.visible() for relation in self.relations)
        if self.surprise is not None:
            base = (*base, self.surprise)
        if self.change is not None:
            base = (*base, self.change)
        return (*base, *self.login_hour, *self.shares, *self.rhythm, *self.allocation, *self.composition)


def _elapsed(cutoff, previous):
    age, missing = _age(cutoff, previous)
    return age, float(not missing)


def _most_recent(left, right):
    if left is None:
        return right
    return left if right is None else max(left, right)


def activity_change_input(recent, old, own):
    """Root deviance for an increase in the current type's share of actor traffic."""
    total_old = sum(old)
    if total_old < 20:
        return 0.0
    n, m = sum(recent) + 2, total_old + 1
    a, b = (recent[own] + 1.5) / n, (old[own] + 0.5) / m
    if a <= b:
        return 0.0
    p = (recent[own] + old[own] + 2) / (n + m)

    def kl(q):
        return q * log(q / p) + (1 - q) * log((1 - q) / (1 - p))

    return sqrt(max(0.0, 2 * (n * kl(a) + m * kl(b))))


class OneHopReplay(_PrefixReplay):
    """Canonical replay for the proposed model, with optional bounded second-hop retrieval."""

    def __init__(self, warmup, train, val=None, *, test=None, config=OneHopConfig()):
        self.config = config
        self._structure, self._time, self._context = (v in config.views for v in VIEWS)
        super().__init__(warmup, train, val, test=test)
        self.composition_index = (EdgeComposition(self._pairs, self._users, self._computers)
                                  if config.edge_composition else None)
        self.allocation_index = PartnerAllocation(self._users, self._computers) if config.partner_allocation else None
        self.rhythm_index = RhythmIndex(self._users, self._times[0]) if config.rhythm_history else None
        self.surprise_index = ActionSurpriseIndex(self._events, self._pairs) if config.action_surprise else None
        self.login_hour_index = LoginHourIndex(self._events, self._pairs) if config.login_hour else None
        if config.activity_change or config.activity_shares:
            self._change_counts = lru_cache(maxsize=131072)(self._activity_counts)
        if config.path_max:
            self._cached_children = lru_cache(maxsize=32768)(self._child_descriptions)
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
        relations = tuple(self._relation(event.time, event.pair, name, attributes=(event.role,event.department))
                          for name in self.config.relations)
        return self.with_history_features(OneHopInput(self._current(event), relations), event)

    def _activity_counts(self, relation, user, time, cutoff):
        posting = self._users.get((relation, user))
        if posting is None:
            return 0, 0
        times = posting.times
        day = 86400 * NS

        def count(begin, end):
            return bisect_left(times, min(cutoff, end)) - bisect_left(times, min(cutoff, begin))

        return count(time - 7 * day, time), count(time - 112 * day, time - 28 * day)

    def with_history_features(self, example, event, donor_name=None, donor_pair=None, history_end=None):
        if self.composition_index is not None:
            self._check_cutoff(event.time)
            indices = tuple(RELATION_NAMES.index(name) for name in self.config.relations)
            donor = RELATION_NAMES.index(donor_name) if donor_name is not None else None
            composition = self.composition_index.features(event.relation, event.pair, event.time, indices,
                                                          donor, donor_pair, history_end)
            example = replace(example, composition=composition)
        if self.allocation_index is not None:
            self._check_cutoff(event.time)
            values = []
            for name in self.config.relations:
                swap = name == donor_name
                pair = donor_pair if swap else event.pair
                cutoff = min(event.time, history_end) if swap and history_end is not None else event.time
                values.extend(self.allocation_index.features(RELATION_NAMES.index(name), pair, cutoff))
            example = replace(example, allocation=tuple(values))
        if self.config.rhythm_history:
            self._check_cutoff(event.time)
            swapped = donor_name == RELATION_NAMES[event.relation]
            actor = donor_pair[0] if swapped else event.user
            cutoff = min(event.time, history_end) if swapped and history_end is not None else event.time
            example = replace(example, rhythm=self.rhythm_index.features(event.relation, actor, event.time, cutoff))
        if self.surprise_index is None and self.login_hour_index is None and not (
                self.config.activity_change or self.config.activity_shares):
            return example
        self._check_cutoff(event.time)
        if self.config.activity_change or self.config.activity_shares:
            counts = []
            for rid, name in enumerate(RELATION_NAMES):
                swapped = name == donor_name
                user = donor_pair[0] if swapped else event.user
                cutoff = min(event.time, history_end) if swapped and history_end is not None else event.time
                counts.append(self._change_counts(rid, user, event.time, cutoff))
            recent, old = zip(*counts)
            if self.config.activity_shares:
                n, m = sum(recent), sum(old)
                shares = ((recent[event.relation] + 1.5) / (n + 2), (old[event.relation] + 0.5) / (m + 1),
                          log(1 + n), log(1 + m))
                example = replace(example, shares=shares)
            else:
                example = replace(example, change=activity_change_input(recent, old, event.relation))
        if self.login_hour_index is not None:
            values = self.login_hour_index.features(event, donor_name, donor_pair, history_end)
            example = replace(example, login_hour=values)
        if self.surprise_index is not None:
            relation = RELATION_NAMES.index(donor_name) if donor_name is not None else None
            value = self.surprise_index.score(event, relation, donor_pair, history_end)
            example = replace(example, surprise=value)
        return example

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
        scalars = (float(bool(retained)), _log_count(rolling), _log_count(distinct))
        if self.config.action_recency:
            action_times = [None, None]
            if self._time and self._context:
                for edge in retained:
                    # Within each relation ACTIONS lists opening first and closing second.
                    slot = int(edge.action == ACTIONS[edge.relation][1])
                    action_times[slot] = edge.time
            scalars += tuple(value for previous in action_times for value in _elapsed(cutoff, previous))
        return OneHopGroup(edge_rows, scalars)

    def second_hop(self, retained, scope):
        """Follow the newest outward parent through its non-target endpoint."""
        if not retained:
            return None
        parent = retained[-1]
        # User remainder reaches a computer; computer remainder reaches a user.
        child_prefix = self._scope_prefixes(parent.pair, parent.relation, parent.time)[3 - scope]
        if child_prefix.count:
            return parent, child_prefix.at(child_prefix.count - 1)
        return None

    def _path_fields(self, records):
        fields = ()
        for scope in (1, 2):
            path = self.second_hop(records[scope], scope)
            if path is None:
                fields += (0.0,) * PATH_FIELDS
            else:
                parent, child = path
                fields += (1.0, _age(parent.time, child.time)[0]) + _ACTION_FIELDS[child.action]
        return fields

    def _child_descriptions(self, parent_id, scope):
        parent = self._events[parent_id]
        prefixes = self._scope_prefixes(parent.pair, parent.relation, parent.time)
        pair = prefixes[0]
        previous = pair.at(pair.count - 1).time if pair.count else None
        prior = (_log_count(pair.count),) + _elapsed(parent.time, previous)
        parent_action = _one_hot(parent.action, ACTIONS[parent.relation])
        children = prefixes[3-scope].latest(PATH_CHILDREN)
        return tuple(parent_action + _one_hot(child.action, ACTIONS[child.relation])
                     + (_age(parent.time, child.time)[0],) + prior for child in children)

    def _path_group(self, cutoff, retained, scope):
        counterparties = set()
        rows = []
        for parent in reversed(retained):
            node = parent.computer if scope == 1 else parent.user
            if node in counterparties:
                continue
            counterparties.add(node)
            age = _age(cutoff, parent.time)[0]
            rows.extend((age,) + child for child in self._cached_children(parent.event_idx, scope))
            if len(counterparties) == PATH_PARENTS:
                break
        return tuple(rows)

    def _relation(self, cutoff, pair, name, *, match=None, history_end=None, attributes=(-2,-2)):
        self._check_cutoff(cutoff)
        history_cutoff = cutoff if history_end is None else min(cutoff, history_end)
        prefixes = self._scope_prefixes(pair, RELATION_NAMES.index(name), history_cutoff)
        counts = tuple(prefix.count for prefix in prefixes)
        if match is not None and _signature(counts) != match:
            return None
        limit = self.config.latest
        if self.config.spaced_history:
            records = tuple(tuple(prefix.at(prefix.count - distance)
                                  for distance in _spaced_distances(min(prefix.count, 8 * limit), limit))
                            for prefix in prefixes)
        else:
            records = tuple(prefix.latest(limit) for prefix in prefixes)
        groups = tuple(self._group(cutoff, prefix, retained, i)
                       for i, (prefix, retained) in enumerate(zip(prefixes, records, strict=True)))
        latest = tuple(edges[-1].time if edges else None for edges in records)
        pair_last, user_last, computer_last = latest
        inclusive = (pair_last, _most_recent(pair_last, user_last),
                     _most_recent(pair_last, computer_last))
        elapsed = (tuple(value for time in inclusive for value in _elapsed(cutoff, time))
                   if self._time else (0.0,) * 6)
        paths = self._path_fields(records) if self.config.two_hop else ()
        path_groups = tuple(self._path_group(cutoff, records[s], s) for s in (1, 2)) if self.config.path_max else ()
        peer = peer_profile(prefixes[2].latest(64), attributes) if self.config.peer_context else ()
        return OneHopRelation(name, groups, elapsed, counts, latest, paths, path_groups, peer)


@dataclass(frozen=True, slots=True)
class OneHopAlteration:
    input: OneHopInput | None
    search: Search
    event: Event | None = None
    donor_pair: tuple[int, int] | None = None
    destination_route: str | None = None
    timing_route: str | None = None


@dataclass(frozen=True, slots=True)
class OneHopPlan:
    event: Event
    epoch: int
    genuine: OneHopInput
    family: str
    alteration: OneHopAlteration
    swap: OneHopAlteration
    extra_exercises: tuple[tuple[str, OneHopAlteration], ...] = ()

    @property
    def exercises(self):
        return ((self.family, self.alteration), *self.extra_exercises)


def _search_failure(size, attempts, rejected):
    outcome = "empty_support" if not size else ("exhausted" if attempts == size else "cap_hit")
    return OneHopAlteration(None, Search(outcome, size, attempts, tuple(sorted(rejected.items()))))


class OneHopSampler:
    """One event alteration and, if eligible, one matched other-relation swap."""

    def __init__(self, replay: OneHopReplay, *, config=OneHopSampling()):
        self.replay = replay
        self.config = config
        if config.matched_timing:
            h = replay.config
            if (h.views != VIEWS or h.window_seconds != 86400 or h.action_recency or h.path_max
                    or h.two_hop or config.all_event_families):
                raise ValueError("Matched timing requires ordinary one-hop groups and the daily count")
            if replay.rhythm_index is None:
                replay.rhythm_index = RhythmIndex(replay._users, replay._times[0])

    def _rng(self, event, epoch, stream, slot=None):
        return Random(stable_seed("one-hop-v2", self.config.seed, epoch, event.event_idx, stream, slot))

    def plan(self, event, *, epoch=0, include_swap=True):
        """Prepare training examples without changing the observed prefix."""
        self.replay.require_target(event, "train")
        if type(epoch) is not int or epoch < 0:
            raise ValueError("Epoch must be a nonnegative integer")
        genuine = self.replay.build(event)
        extras = ()
        if self.config.all_event_families:
            exercises = [(f, self._alter_event(event, genuine, f, epoch)) for f in self.replay.config.views]
            first = next((i for i, (_, alt) in enumerate(exercises) if alt.input is not None), 0)
            family, alteration = exercises.pop(first)
            extras = tuple(exercises)
        else:
            family = self._rng(event, epoch, "family").choice(self.replay.config.views)
            alteration = self._alter_event(event, genuine, family, epoch)
        if self.config.matched_timing and family == "T" and alteration.input is not None:
            reference = self.replay.rhythm_index.features(event.relation, event.user, event.time, event.time)
            position = self.replay.config.relations.index(RELATION_NAMES[event.relation])
            timing = matched_timing(genuine, event, position, reference)
            if timing is None:
                alteration = replace(alteration, timing_route="original_fallback")
            else:
                alteration = replace(alteration, input=timing, event=event, timing_route="matched_timing")
        if alteration.input is None:
            swap = OneHopAlteration(None, Search("event_ineligible"))
        elif not include_swap:
            swap = OneHopAlteration(None, Search("disabled"))
        else:
            swap = self._swap_other(event, genuine, epoch)
        return OneHopPlan(event, epoch, genuine, family, alteration, swap, extras)

    def _alter_event(self, event, genuine, family, epoch):
        if family == "C" and self.config.context_probability:
            rng = self._rng(event, epoch, "context_exchange")
            if rng.random() < self.config.context_probability and min(event.role,event.department) >= 0:
                stop = bisect_left(self.replay._times,event.time)
                start = max(0,stop-8192)
                for attempt,index in enumerate(rng.sample(range(start,stop), min(32,stop-start)),1):
                    donor = self.replay._events[index]
                    if donor.user == event.user or donor.action != event.action:
                        continue
                    if min(donor.role,donor.department) < 0 or (donor.role,donor.department)==(event.role,event.department):
                        continue
                    altered = replace(event,role=donor.role,department=donor.department)
                    candidate = self.replay._build(altered)
                    if candidate.current != genuine.current:
                        return OneHopAlteration(candidate, Search("accepted",stop-start,attempt,()),event=altered)
        if family == "C":
            low, high = ACTIONS[event.relation]
            size, candidates = 1, (low + high - event.action,)
        else:
            size, candidates = self.replay.candidates(
                family, event, self._rng(event, epoch, "event", family), self.config.event_attempts,
            )
        route = None
        if family == "S" and self.config.familiar_probability:
            route = "standard"
            if self._rng(event, epoch, "choose_familiar").random() < self.config.familiar_probability:
                count, familiar = self.replay.candidates(
                    "familiar_destination", event, self._rng(event, epoch, "familiar_destination"),
                    self.config.event_attempts,
                )
                if count:
                    size, candidates = count, familiar
                    route = "familiar"
                else:
                    route = "fallback_empty"
        field = {"S": "computer", "T": "time", "C": "action"}[family]
        rejected = Counter()
        attempts = 0
        for attempts, value in enumerate(candidates, start=1):
            altered = replace(event, **{field: value})
            if family == "T" and not self.replay.endpoints_seen(altered):
                rejected["unseen_endpoint"] += 1
                continue
            if family == "C":
                candidate = replace(genuine, current=self.replay._current(altered))
                candidate = self.replay.with_history_features(candidate, altered)
                identical = candidate.current == genuine.current
            else:
                candidate = self.replay._build(altered)
                # A different current vector or elapsed field suffices to establish visibility.
                identical = (candidate.current == genuine.current
                             and all(a.elapsed == b.elapsed for a, b in zip(candidate.relations, genuine.relations))
                             and candidate.visible() == genuine.visible())
            if identical:
                rejected["invisible"] += 1
                continue
            audit = Search("accepted", size, attempts, tuple(sorted(rejected.items())))
            return OneHopAlteration(candidate, audit, event=altered, destination_route=route)
        failure = _search_failure(size, attempts, rejected)
        return replace(failure, destination_route=route) if route else failure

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
        limit = self.config.donor_attempts
        if RELATION_NAMES[event.relation] == "device" and self.config.device_donor_attempts is not None:
            limit = self.config.device_donor_attempts
        size, pairs = self.replay.candidates(
            "donor", anchor, self._rng(event, epoch, stream, original.name), limit,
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
                                          history_end=history_end, attributes=(event.role,event.department))
            if donor is None:
                rejected["signature"] += 1
                continue
            if donor.visible() in (key, exclude_key):
                rejected["invisible"] += 1
                continue
            blocks = genuine.relations[:slot] + (donor,) + genuine.relations[slot + 1:]
            audit = Search("accepted", size, attempts, tuple(sorted(rejected.items())))
            mixed = self.replay.with_history_features(replace(genuine, relations=blocks), event, relation, pair, history_end)
            return OneHopAlteration(mixed, audit, donor_pair=pair)
        return _search_failure(size, attempts, rejected)

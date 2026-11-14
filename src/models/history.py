"""M5.2 strict-prefix retrieval over the canonical observed development stream."""

from array import array
from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass
from hashlib import blake2b
from heapq import nsmallest
from itertools import chain, islice
import json

from src.data.schema import CANONICAL_DTYPES, validate_events

NS = 1_000_000_000
SCOPES = ("pair", "user_remainder", "computer_remainder")
ACTIONS = ((0, 1), (2, 3))


def stable_seed(*fields):
    """Use a stable byte encoding with an explicit domain as the first field."""
    payload = json.dumps(fields, ensure_ascii=True, separators=(",", ":")).encode()
    return int.from_bytes(blake2b(payload, digest_size=16).digest())


@dataclass(frozen=True, slots=True)
class HistoryConfig:
    recent: int = 32
    older: int = 32
    child_recent: int = 2
    child_older: int = 2
    windows: tuple[int, ...] = (3600, 86400, 604800)
    seed: int = 0

    def __post_init__(self):
        for value in (self.recent, self.older, self.child_recent, self.child_older):
            if type(value) is not int or value < 0:
                raise ValueError("Retention quotas must be nonnegative integers")
        if (not isinstance(self.windows, tuple)
                or any(type(w) is not int or w <= 0 for w in self.windows)
                or len(set(self.windows)) != len(self.windows)):
            raise ValueError("Windows must be distinct positive integer seconds")


@dataclass(frozen=True, slots=True)
class Event:
    event_idx: int
    raw_id: str
    time: int
    user: int
    computer: int
    relation: int
    action: int
    split: str
    role: int
    department: int

    @property
    def key(self):
        return self.relation, self.raw_id

    @property
    def pair(self):
        return self.user, self.computer


@dataclass(frozen=True, slots=True)
class Summary:
    count: int
    actions: tuple[int, int]
    first: int | None
    last: int | None
    distinct: int
    rolling: tuple[int, ...]

    @property
    def available(self):
        return self.count > 0

    def elapsed(self, cutoff):
        return None if self.last is None else (cutoff - self.last) / NS


@dataclass(frozen=True, slots=True)
class Record:
    event: Event
    summaries: tuple[Summary, ...]
    previous: int | None
    children: tuple["Record", ...] = ()


@dataclass(frozen=True, slots=True)
class Scope:
    summary: Summary
    records: tuple[Record, ...]


@dataclass(frozen=True, slots=True)
class RelationHistory:
    relation: int
    cutoff: int
    source_pair: tuple[int, int]
    target_pair: tuple[int, int]
    scopes: tuple[Scope, ...]

    def endpoints(self, event):
        """Expose typed endpoint positions. Negative IDs are local to this donor slot."""
        if self.source_pair == self.target_pair:
            return event.pair
        return tuple(
            target if node == source else -1 - node
            for node, source, target in zip(event.pair, self.source_pair, self.target_pair)
        )

    @property
    def signature(self):
        return tuple((s.summary.available, (1 + s.summary.count).bit_length() - 1)
                     for s in self.scopes)

    def inclusive_summaries(self):
        """Return M3's pair, user and computer summaries within this relation slot."""
        pair, user, computer = (scope.summary for scope in self.scopes)
        return pair, _combine(pair, user), _combine(pair, computer)


def _combine(left, right):
    return Summary(
        left.count + right.count,
        tuple(a + b for a, b in zip(left.actions, right.actions)),
        min((t for t in (left.first, right.first) if t is not None), default=None),
        max((t for t in (left.last, right.last) if t is not None), default=None),
        left.distinct + right.distinct,
        tuple(a + b for a, b in zip(left.rolling, right.rolling)),
    )


class _Posting:
    """Chronological event references, action prefix sums and counterpart arrivals."""

    def __init__(self):
        self.events = []
        self.times = array("q")
        self.indices = array("q")
        self.first_actions = array("q", [0])
        self.arrivals = array("q")

    def append(self, event, new_pair):
        self.events.append(event)
        self.times.append(event.time)
        self.indices.append(event.event_idx)
        self.first_actions.append(self.first_actions[-1] + (event.action % 2 == 0))
        if new_pair:
            self.arrivals.append(event.time)


_EMPTY = _Posting()


class _PrefixScope:
    """A posting prefix, optionally minus the corresponding pair prefix."""

    def __init__(self, posting, cutoff, excluded=_EMPTY):
        self.posting = posting
        self.excluded = excluded
        self.end = bisect_left(posting.times, cutoff)
        self.excluded_end = bisect_left(excluded.times, cutoff)
        self.count = self.end - self.excluded_end

    def at(self, rank):
        if not self.excluded_end:
            return self.posting.events[rank]
        # At a posting position, subtract the number of excluded keys through it.
        def kept_through(position):
            key = self.posting.indices[position]
            return position - bisect_right(self.excluded.indices, key, hi=self.excluded_end)

        position = bisect_left(range(self.end), rank, key=kept_through)
        return self.posting.events[position]

    def older_pool(self, boundary):
        posting = self.posting
        end = self.end if boundary is None else bisect_left(posting.indices, boundary, hi=self.end)
        if not self.excluded_end:
            yield from islice(posting.events, end)
            return
        excluded = self.excluded.indices
        for i in range(end):
            key = posting.indices[i]
            pos = bisect_left(excluded, key, hi=self.excluded_end)
            if pos == self.excluded_end or excluded[pos] != key:
                yield posting.events[i]

    def summary(self, cutoff, windows):
        posting, excluded = self.posting, self.excluded
        action0 = posting.first_actions[self.end] - excluded.first_actions[self.excluded_end]
        distinct = bisect_left(posting.arrivals, cutoff) - bool(self.excluded_end)
        rolling = tuple(
            self.count - bisect_left(posting.times, cutoff - w * NS)
            + bisect_left(excluded.times, cutoff - w * NS)
            for w in windows
        )
        return Summary(
            self.count, (action0, self.count - action0),
            self.at(0).time if self.count else None,
            self.at(self.count - 1).time if self.count else None,
            distinct, rolling,
        )


class _Arrivals:
    """Unique values in first-observation order, with a strict cutoff on support."""

    def __init__(self):
        self.first = {}
        self.values = []
        self.times = array("q")

    def add(self, value, time):
        if value not in self.first:
            self.first[value] = (time, len(self.values))
            self.values.append(value)
            self.times.append(time)

    def candidates(self, cutoff, limit, rng, exclude=None):
        end = bisect_left(self.times, cutoff)
        entry = self.first.get(exclude)
        skip = entry[1] if entry is not None and entry[1] < end else end
        size = end - (skip < end)
        return size, (
            self.values[i + (i >= skip)]
            for i in rng.sample(range(size), min(size, limit))
        )


class HistoryReplay:
    """Index observed rows once. Only the committed prefix is visible to queries.

    Inputs are canonical frames for warmup, train and optional later partitions.
    Production callers obtain complete partitions from the manifest-backed loader.
    """

    def __init__(self, warmup, train, val=None, *, test=None, config=HistoryConfig()):
        if test is not None and val is None:
            raise ValueError("Test replay requires the genuine validation prefix")
        self.config = config
        self._events = []
        self._times = array("q")
        self._priorities = []
        self._pairs = defaultdict(_Posting)
        self._users = defaultdict(_Posting)
        self._computers = defaultdict(_Posting)
        self._pair_arrivals = _Arrivals()
        self._user_arrivals = _Arrivals()
        self._computer_arrivals = _Arrivals()
        self._train_times = _Arrivals()
        self._observed = {}
        self._cursor = 0
        self._group_end = 0
        self.preparation = dict(warmup.attrs.get("preparation") or {})
        categories = (set(), set())

        for split, frame in (("warmup", warmup), ("train", train), ("val", val), ("test", test)):
            if frame is None and split in ("val", "test"):
                continue
            validate_events(frame, require_features=False)
            if not len(frame) or not frame.split.eq(split).all():
                raise ValueError(f"Expected a nonempty {split} partition")
            if (frame.attrs.get("preparation") or {}) != self.preparation:
                raise ValueError("Mixed preparation identities")
            if self._times and frame.timestamp.iloc[0].value <= self._times[-1]:
                raise ValueError("Partition boundary must advance past the entire timestamp group")
            rows = frame[list(CANONICAL_DTYPES)].itertuples(index=False, name=None)
            for idx, raw_id, timestamp, user, pc, rel, action, _, role, dept in rows:
                if idx != len(self._events):
                    raise ValueError("Replay requires contiguous membership from event zero")
                if role < -2 or dept < -2:
                    raise ValueError("Invalid category code")
                event = Event(idx, raw_id, timestamp.value, user, pc, rel, action, split, role, dept)
                if event.key in self._observed:
                    raise ValueError("Repeated observed event key")
                self._append(event)
                if split == "train":
                    for vocab, code in zip(categories, (role, dept)):
                        if code >= 0:
                            vocab.add(code)
        self.categories = tuple(tuple(sorted(vocab)) for vocab in categories)
        self.reset()

    def _append(self, event):
        self._events.append(event)
        self._times.append(event.time)
        self._observed[event.key] = event
        self._priorities.append(stable_seed("retention", self.config.seed, *event.key))
        pair = self._pairs[(event.relation, *event.pair)]
        new_pair = not pair.events
        pair.append(event, new_pair)
        self._users[(event.relation, event.user)].append(event, new_pair)
        self._computers[(event.relation, event.computer)].append(event, new_pair)
        self._pair_arrivals.add(event.pair, event.time)
        self._user_arrivals.add(event.user, event.time)
        self._computer_arrivals.add(event.computer, event.time)
        if event.split == "train":
            self._train_times.add(event.time, event.time)

    def reset(self):
        self._cursor = 0
        self._group_end = bisect_right(self._times, self._times[0])

    @property
    def committed(self):
        return self._cursor

    def next_group(self):
        return tuple(self._events[self._cursor:self._group_end])

    def commit(self):
        """Advance by exactly the next original group, even if processed in chunks."""
        self._cursor = self._group_end
        if self._cursor < len(self._events):
            self._group_end = bisect_right(
                self._times, self._times[self._cursor], lo=self._cursor,
            )

    def require_target(self, event, split):
        index = event.event_idx
        if (event.split != split or not self._cursor <= index < self._group_end
                or self._events[index] != event):
            raise ValueError(f"Expected an observed target in the current {split} group")

    def _check_cutoff(self, cutoff):
        if self._cursor < len(self._events) and cutoff > self._times[self._cursor]:
            raise ValueError("Cutoff would read an uncommitted timestamp group")

    def _scope_prefixes(self, pair, relation, cutoff):
        user, pc = pair
        own = self._pairs.get((relation, user, pc), _EMPTY)
        return (
            _PrefixScope(own, cutoff),
            _PrefixScope(self._users.get((relation, user), _EMPTY), cutoff, own),
            _PrefixScope(self._computers.get((relation, pc), _EMPTY), cutoff, own),
        )

    def _retained(self, scopes, recent, older):
        if recent:
            latest = nsmallest(
                recent,
                (scope.at(i) for scope in scopes
                 for i in range(max(0, scope.count - recent), scope.count)),
                key=lambda event: -event.event_idx,
            )
        else:
            latest = []
        if older:
            # The smallest recent key divides the disjoint union into recent and older.
            boundary = latest[-1].event_idx if latest else None
            older_pool = chain.from_iterable(scope.older_pool(boundary) for scope in scopes)
            selected = nsmallest(
                older, older_pool, key=lambda e: (self._priorities[e.event_idx], e.event_idx),
            )
        else:
            selected = []
        return sorted(chain(latest, selected), key=lambda e: e.event_idx)

    def _record(self, event, *, expand):
        scopes = self._scope_prefixes(event.pair, event.relation, event.time)
        summaries = tuple(s.summary(event.time, self.config.windows) for s in scopes)
        children = ()
        if expand:
            children = tuple(
                self._record(child, expand=False) for child in self._retained(
                    scopes, self.config.child_recent, self.config.child_older,
                )
            )
        return Record(event, summaries, summaries[0].last, children)

    def context(self, event, relation, *, source_pair=None, match=None):
        """Build one relation slot. A mismatched donor is rejected before expansion."""
        self._check_cutoff(event.time)
        if relation not in (0, 1):
            raise ValueError("Expected a CERT relation")
        pair = event.pair if source_pair is None else source_pair
        prefixes = self._scope_prefixes(pair, relation, event.time)
        signature = tuple((s.count > 0, (1 + s.count).bit_length() - 1) for s in prefixes)
        if match is not None and signature != match:
            return None
        scopes = tuple(
            Scope(
                scope.summary(event.time, self.config.windows),
                tuple(self._record(record, expand=True) for record in self._retained(
                    (scope,), self.config.recent, self.config.older,
                )),
            )
            for scope in prefixes
        )
        return RelationHistory(relation, event.time, pair, event.pair, scopes)

    def observed_collision(self, event):
        """Check for the altered tuple in a committed group only."""
        self._check_cutoff(event.time)
        posting = self._pairs.get((event.relation, *event.pair), _EMPTY)
        if self._cursor <= bisect_left(self._times, event.time):
            raise ValueError("Collision audit requires the candidate timestamp to be committed")
        left = bisect_left(posting.times, event.time)
        right = bisect_right(posting.times, event.time)
        return any(posting.events[i].action == event.action for i in range(left, right))

    def candidates(self, family, event, rng, limit):
        self._check_cutoff(event.time)
        if family == "S":
            return self._computer_arrivals.candidates(event.time, limit, rng, event.computer)
        if family == "T":
            return self._train_times.candidates(event.time, limit, rng)
        if family == "donor":
            return self._pair_arrivals.candidates(event.time, limit, rng, event.pair)
        raise ValueError("Unknown candidate family")

    def endpoints_seen(self, event):
        self._check_cutoff(event.time)
        user = self._user_arrivals.first.get(event.user)
        pc = self._computer_arrivals.first.get(event.computer)
        return user is not None and pc is not None and max(user[0], pc[0]) < event.time

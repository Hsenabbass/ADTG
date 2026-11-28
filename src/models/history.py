"""M5.2 strict-prefix retrieval over the canonical observed development stream."""

from array import array
from bisect import bisect_left, bisect_right
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field
from hashlib import blake2b
from heapq import heapify, heappop, heapreplace, nsmallest
from itertools import chain
import json

from src.data.schema import CANONICAL_DTYPES, validate_events

NS = 1_000_000_000
SCOPES = ("pair", "user_remainder", "computer_remainder")
ACTIONS = ((0, 1), (2, 3))
_PRIORITY_BLOCK = 64
_RECORD_CACHE_SIZE = 32768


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
    _summary_fields: dict = field(default_factory=dict, init=False, repr=False, compare=False)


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
    _features: dict = field(default_factory=dict, init=False, repr=False, compare=False)
    _visible: dict = field(default_factory=dict, init=False, repr=False, compare=False)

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
        self.priority_blocks = {}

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

    def latest(self, limit):
        return tuple(self.at(i) for i in range(max(0, self.count - limit), self.count))

    def count_since(self, oldest):
        """Count from the inclusive lower bound through the strict cutoff."""
        return (self.count - bisect_left(self.posting.times, oldest, hi=self.end)
                + bisect_left(self.excluded.times, oldest, hi=self.excluded_end))

    def at(self, rank):
        if not self.excluded_end:
            return self.posting.events[rank]
        # At a posting position, subtract the number of excluded keys through it.
        def kept_through(position):
            key = self.posting.indices[position]
            return position - bisect_right(self.excluded.indices, key, hi=self.excluded_end)

        position = bisect_left(range(self.end), rank, key=kept_through)
        return self.posting.events[position]

    def oldest_priority(self, boundary, limit, priorities):
        """Return the lowest-priority eligible records, searching sorted blocks."""
        if not self.count:
            return []
        posting = self.posting
        end = self.end if boundary is None else bisect_left(posting.indices, boundary, hi=self.end)
        excluded_end = (self.excluded_end if boundary is None else
                        bisect_left(self.excluded.indices, boundary, hi=self.excluded_end))
        count = end - excluded_end
        if count <= limit:
            # All eligible older records fit. The caller orders the final union.
            return [self.at(rank) for rank in range(count)]
        excluded = self.excluded.events[0] if excluded_end else None

        def eligible(start, offsets):
            for offset in offsets:
                event = posting.events[start + offset]
                if (excluded is None or event.user != excluded.user
                        or event.computer != excluded.computer):
                    yield priorities[event.event_idx], event.event_idx, event

        def order(start, size):
            return bytes(sorted(range(size), key=lambda offset: (
                priorities[posting.indices[start + offset]], offset,
            )))

        if end <= _PRIORITY_BLOCK:
            return [entry[2] for entry in nsmallest(limit, eligible(0, range(end)))]

        heap = []
        for start in range(0, end, _PRIORITY_BLOCK):
            size = min(_PRIORITY_BLOCK, end - start)
            if size == _PRIORITY_BLOCK:
                offsets = posting.priority_blocks.get(start)
                if offsets is None:
                    offsets = posting.priority_blocks[start] = order(start, size)
            else:
                offsets = order(start, size)
            stream = eligible(start, offsets)
            head = next(stream, None)
            if head is not None:
                heap.append((*head, stream))
        heapify(heap)
        selected = []
        while heap and len(selected) < limit:
            _, _, event, stream = heap[0]
            selected.append(event)
            head = next(stream, None)
            if head is None:
                heappop(heap)
            else:
                heapreplace(heap, (*head, stream))
        return selected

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


class _PrefixReplay:
    """Index observed rows once. Only the committed prefix is visible to queries.

    Inputs are canonical frames for warmup, train and optional later partitions.
    Production callers obtain complete partitions from the manifest-backed loader.
    """

    def __init__(self, warmup, train, val=None, *, test=None):
        if test is not None and val is None:
            raise ValueError("Test replay requires the genuine validation prefix")
        self._events = []
        self._times = array("q")
        self._pairs = defaultdict(_Posting)
        self._users = defaultdict(_Posting)
        self._computers = defaultdict(_Posting)
        self._destinations = defaultdict(_Arrivals)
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
        pair = self._pairs[(event.relation, *event.pair)]
        new_pair = not pair.events
        if new_pair:
            self._destinations[(event.relation, event.user)].add(event.computer, event.time)
        pair.append(event, new_pair)
        self._users[(event.relation, event.user)].append(event, new_pair)
        self._computers[(event.relation, event.computer)].append(event, new_pair)
        self._pair_arrivals.add(event.pair, event.time)
        self._user_arrivals.add(event.user, event.time)
        self._computer_arrivals.add(event.computer, event.time)
        if event.split == "train":
            self._train_times.add(event.time, event.time)

    def reset(self):
        self._seek(0)

    def _seek(self, cursor):
        """Position at a verified group boundary."""
        self._cursor = cursor
        self._group_end = (bisect_right(self._times, self._times[cursor], lo=cursor)
                           if cursor < len(self._events) else cursor)

    @property
    def committed(self):
        return self._cursor

    def next_group(self):
        return tuple(self._events[self._cursor:self._group_end])

    def commit(self):
        """Advance by exactly the next original group, even if processed in chunks."""
        self._seek(self._group_end)

    def checked_batch_end(self, frame, guard):
        """Verify supplied rows against the indexed observations before moving the cursor."""
        if not len(frame):
            return self._cursor
        end = self._cursor + len(frame)
        if (end > len(self._events)
                or (end < len(self._events) and self._times[end - 1] == self._times[end])):
            raise ValueError("Expected complete observed timestamp groups")
        rows = frame[list(CANONICAL_DTYPES)].itertuples(index=False, name=None)
        for i, ((idx, raw, time, *rest), index) in enumerate(
            zip(rows, range(self._cursor, end), strict=True)
        ):
            if i % 4096 == 0:
                guard()
            event = self._events[index]
            if ((idx, raw, time.value, *rest)
                    != (event.event_idx, event.raw_id, event.time, event.user, event.computer,
                        event.relation, event.action, event.split, event.role, event.department)):
                raise ValueError("Expected the next complete observed timestamp groups")
        return end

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
        if family == "familiar_destination":
            arrivals = self._destinations.get((event.relation, event.user))
            if arrivals is None:
                return 0, iter(())
            return arrivals.candidates(event.time, limit, rng, event.computer)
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


class HistoryReplay(_PrefixReplay):
    """Version 1 replay with recent/older retention and two-hop context trees."""

    def __init__(self, warmup, train, val=None, *, test=None, config=HistoryConfig()):
        self.config = config
        self._priorities = []
        self._records = OrderedDict()
        self._contexts = OrderedDict()
        super().__init__(warmup, train, val, test=test)

    def _append(self, event):
        super()._append(event)
        self._priorities.append(stable_seed("retention", self.config.seed, *event.key))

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
            selected = nsmallest(
                older,
                (event for scope in scopes
                 for event in scope.oldest_priority(boundary, older, self._priorities)),
                key=lambda e: (self._priorities[e.event_idx], e.event_idx),
            )
        else:
            selected = []
        return sorted(chain(latest, selected), key=lambda e: e.event_idx)

    def _record(self, event, *, expand):
        key = event.event_idx, expand
        cached = self._records.get(key)
        if cached is not None:
            self._records.move_to_end(key)
            return cached
        scopes = self._scope_prefixes(event.pair, event.relation, event.time)
        summaries = tuple(s.summary(event.time, self.config.windows) for s in scopes)
        children = ()
        if expand:
            children = tuple(
                self._record(child, expand=False) for child in self._retained(
                    scopes, self.config.child_recent, self.config.child_older,
                )
            )
        record = Record(event, summaries, summaries[0].last, children)
        self._records[key] = record
        if len(self._records) > _RECORD_CACHE_SIZE:
            self._records.popitem(last=False)
        return record

    def context(self, event, relation, *, source_pair=None, match=None):
        """Build one relation slot. A mismatched donor is rejected before expansion."""
        self._check_cutoff(event.time)
        if relation not in (0, 1):
            raise ValueError("Expected a CERT relation")
        pair = event.pair if source_pair is None else source_pair
        key = relation, event.time, pair, event.pair
        cached = self._contexts.get(key)
        if cached is not None:
            self._contexts.move_to_end(key)
            return cached if match is None or match == cached.signature else None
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
        context = RelationHistory(relation, event.time, pair, event.pair, scopes)
        self._contexts[key] = context
        if len(self._contexts) > 128:
            self._contexts.popitem(last=False)
        return context

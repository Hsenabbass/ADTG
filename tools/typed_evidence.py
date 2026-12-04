"""Read-only typed histories and reusable T–S–C evidence at an arrival cutoff."""

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
import pandas as pd

import file_context as replay
from typed_history_counts import (
    REFERENCE_WINDOWS, WINDOWS, GroupedTimeCounts, rolling_pair, window_support,
)

FOCAL_NAMES = (
    "file_open", "day_sin", "day_cos", "weekend", "after_hours",
    "to_removable_media", "from_removable_media",
)
SCOPES = replay.SCOPES
ROLES = SCOPES[:2]
MARGIN = (1 + REFERENCE_WINDOWS) * max(WINDOWS)


@dataclass(frozen=True)
class Query:
    time: np.ndarray
    user: np.ndarray
    computer: np.ndarray

    def take(self, rows):
        return Query(self.time[rows], self.user[rows], self.computer[rows])


@dataclass(frozen=True)
class EvidenceField:
    name: str
    relation: str
    dimension: str
    scope: str | None = None
    action: str | None = None
    window_seconds: int | None = None


@dataclass(frozen=True)
class EvidenceBlock:
    query: Query
    fields: tuple[EvidenceField, ...]
    values: np.ndarray
    observed_since: int

    @property
    def columns(self):
        return MappingProxyType({field.name: self.values[:, j] for j, field in enumerate(self.fields)})


@dataclass(frozen=True)
class FocalEvidence:
    query: Query
    event_id: np.ndarray
    fields: tuple[EvidenceField, ...]
    values: np.ndarray


def file_focal(frame):
    """Return current file attributes and clock fields before history is combined."""
    time = frame["time"].to_numpy(dtype=np.int64)
    clock = time % replay.DAY
    context = {
        "file_open": frame["activity"].eq("File Open").to_numpy(),
        "day_sin": np.sin(clock / replay.DAY * 2 * np.pi),
        "day_cos": np.cos(clock / replay.DAY * 2 * np.pi),
        "weekend": (time // replay.DAY + 3) % 7 >= 5,
        "after_hours": (clock < 8 * replay.HOUR) | (clock >= 18 * replay.HOUR),
    }
    marks = ("file_open", "to_removable_media", "from_removable_media")
    for key in marks[1:]:
        if not frame[key].isin(("True", "False")).all():
            raise ValueError(f"Unexpected media flag {key}")
        context[key] = frame[key].eq("True").to_numpy()
    values = np.column_stack([context[field] for field in FOCAL_NAMES]).astype(np.float32)
    values.setflags(write=False)
    fields = tuple(EvidenceField(key, "file", "C" if key in marks else "T") for key in FOCAL_NAMES)
    query = Query(*(frame[name].to_numpy(dtype=np.int64) for name in ("time", *ROLES)))
    return FocalEvidence(query, frame["id"].to_numpy(), fields, values)


@dataclass(frozen=True)
class HistoryRows:
    time: np.ndarray
    user: np.ndarray
    computer: np.ndarray
    action: np.ndarray
    event_id: np.ndarray


class ScopedHistory:
    def __init__(self, keys, times, row_order, origin, span):
        order = np.argsort(keys[row_order], kind="stable")
        self.rows = row_order[order]
        self.times = times
        self.index = GroupedTimeCounts(keys, times, origin, span)

    def bounds(self, keys, cutoffs):
        begin = self.index.first(keys)
        return begin, begin + self.index.before(keys, cutoffs, begin)

    def recent(self, keys, cutoffs, limit):
        """Return row offsets newest first with -1 padding and strict cutoff."""
        if limit < 1:
            raise ValueError("History limit must be positive")
        begin, stop = self.bounds(keys, cutoffs)
        position = stop[:, None] - 1 - np.arange(limit)
        if len(self.rows) == 0:
            return np.full(position.shape, -1, dtype=np.int64)
        return np.where(position >= begin[:, None], self.rows[np.maximum(position, 0)], -1)


class RelationEvidence:
    def __init__(self, relation, frame, actions, hosts, origin, span, *, time_scale=1, compact_pairs=False):
        self.relation = relation
        self.hosts = hosts
        self.time_scale = time_scale
        self.fields = self.describe_fields(relation, actions)
        self.time = frame["time"].to_numpy(dtype=np.int64)
        self.start = int(self.time[0])
        self.user, self.computer = (frame[role].to_numpy(dtype=np.int64) for role in ROLES)
        self.action = frame["activity"].to_numpy()
        self.id = frame["id"].to_numpy()
        if not set(self.action).issubset(actions):
            raise ValueError(f"Unknown action in {relation}")
        order = np.lexsort((self.id, self.time))
        raw_pairs = self.user * hosts + self.computer
        self.pair_keys = None
        if compact_pairs:
            self.pair_keys, raw_pairs = np.unique(raw_pairs, return_inverse=True)
        keys = (self.user, self.computer, raw_pairs)
        self.scopes = [ScopedHistory(key, self.time, order, origin, span) for key in keys]
        self.action_indices = {
            action: ([scope.index for scope in self.scopes] if len(actions) == 1 else [
                GroupedTimeCounts(key[self.action == action], self.time[self.action == action], origin, span)
                for key in keys])
            for action in actions
        }
        _, first = np.unique(keys[2], return_index=True)
        self.partners = [GroupedTimeCounts(key[first], self.time[first], origin, span) for key in keys[:2]]

    @staticmethod
    def describe_fields(source, actions):
        fields = []
        for window in WINDOWS:
            fields.extend(EvidenceField(f"{source}_{window}_{name}", source, "support",
                                        window_seconds=window)
                          for name in ("coverage", "reference_windows"))
        for action in actions:
            for scope in SCOPES:
                prefix = f"{source}/{action}/{scope}"
                fields.append(EvidenceField(f"{prefix}/cumulative", source, "T", scope, action))
                fields.extend(EvidenceField(f"{prefix}/{window}", source, "T", scope, action, window)
                              for window in WINDOWS)
        for scope in SCOPES:
            fields.extend(EvidenceField(f"{source}/{scope}/{name}", source, dimension, scope)
                          for name, dimension in (("known", "S"), ("elapsed", "T"), ("volume", "T")))
        for scope in ROLES:
            fields.append(EvidenceField(f"{source}/{scope}/prior_partners", source, "S", scope))
        return tuple(fields)

    def keys(self, query):
        source, target = query.user.astype(np.int64, copy=False), query.computer.astype(np.int64, copy=False)
        raw_pairs = source * self.hosts + target
        if self.pair_keys is not None:
            ranks = np.searchsorted(self.pair_keys, raw_pairs)
            safe = np.minimum(ranks, len(self.pair_keys) - 1)
            raw_pairs = np.where(self.pair_keys[safe] == raw_pairs, ranks, len(self.pair_keys))
        return source, target, raw_pairs

    def activity(self, query):
        """Raw prefix volumes for the two endpoints and exact pair."""
        return np.column_stack([
            history.index.before(key, query.time, history.index.first(key))
            for history, key in zip(self.scopes, self.keys(query), strict=True)
        ])

    def recent(self, query, scope, limit):
        side = SCOPES.index(scope)
        return self.scopes[side].recent(self.keys(query)[side], query.time, limit)

    def take(self, rows):
        if np.any(rows < 0):
            raise ValueError("Resolve missing history rows before reading")
        return HistoryRows(self.time[rows], self.user[rows], self.computer[rows], self.action[rows], self.id[rows])

    def summarize(self, query):
        times = query.time
        keys = self.keys(query)
        columns = []
        support = {}
        for window_seconds in WINDOWS:
            window = window_seconds * self.time_scale
            coverage, available = window_support(times, self.start, window)
            columns.extend((coverage, available / REFERENCE_WINDOWS))
            support[window] = available
        for indices in self.action_indices.values():
            for index, key in zip(indices, keys, strict=True):
                begin = index.first(key)
                prefix = index.before(key, times, begin)
                columns.append(np.log1p(prefix))
                for window in (duration * self.time_scale for duration in WINDOWS):
                    _, relative = rolling_pair(index, key, times, begin, prefix, window, support[window])
                    columns.append(relative)
        for scoped, key in zip(self.scopes, keys, strict=True):
            begin, stop = scoped.bounds(key, times)
            known = stop > begin
            latest = scoped.rows[np.maximum(stop - 1, 0)]
            gap = np.where(known, times - scoped.times[latest], 0)
            columns.extend((known, np.log1p(gap / self.time_scale), np.log1p(stop - begin)))
        for index, key in zip(self.partners, keys[:2], strict=True):
            distinct = index.before(key, times, index.first(key))
            columns.append(np.log1p(distinct))
        values = np.column_stack(columns).astype(np.float32)
        values.setflags(write=False)
        return EvidenceBlock(query, self.fields, values, self.start)


class EvidenceIndex:
    """Construct stable typed namespaces from the admitted event prefix."""

    def __init__(self, logs, actions):
        self.names = tuple(logs)
        if not logs or any(frame.empty or not frame["time"].is_monotonic_increasing for frame in logs.values()):
            raise ValueError("Supply nonempty timestamp-sorted source frames")
        self.logs = self.typed_keys(logs)
        self.hosts = 1 + max(int(frame["host_key"].max()) for frame in self.logs.values())
        self.users = 1 + max(int(frame["user_key"].max()) for frame in self.logs.values())
        self.origin = min(int(frame["time"].iloc[0]) for frame in logs.values()) - MARGIN
        span = max(int(frame["time"].iloc[-1]) for frame in logs.values()) - self.origin + 1
        self.relations = {
            source: RelationEvidence(source, frame, tuple(action for kind, action in actions if kind == source),
                                     self.hosts, self.origin, span)
            for source, frame in self.logs.items()
        }

    @staticmethod
    def typed_keys(logs):
        # Compact keys ordered by first appearance, with lexical identity breaking simultaneous arrivals.
        remapped = {name: frame.copy(deep=False) for name, frame in logs.items()}
        all_times = np.concatenate([frame["time"].to_numpy(dtype=np.int64) for frame in logs.values()])
        lengths = np.cumsum([len(frame) for frame in logs.values()])[:-1]
        for raw, key in (("user", "user_key"), ("pc", "host_key")):
            joined = pd.concat([frame[raw] for frame in logs.values()], ignore_index=True)
            codes, values = pd.factorize(joined, sort=False)
            first = np.full(len(values), np.iinfo(np.int64).max)
            np.minimum.at(first, codes, all_times)
            order = np.lexsort((values.to_numpy(), first))
            ranks = np.empty(len(order), dtype=np.int64)
            ranks[order] = np.arange(len(order))
            for frame, ids in zip(remapped.values(), np.split(ranks[codes], lengths), strict=True):
                frame[key] = ids
        hosts = 1 + max(int(frame["host_key"].max()) for frame in remapped.values())
        for frame in remapped.values():
            frame["pair_key"] = frame["user_key"] * hosts + frame["host_key"]
        return remapped

    @staticmethod
    def query(frame):
        return Query(*(frame[name].to_numpy(dtype=np.int64) for name in ("time", *ROLES)))

    def summarize(self, query):
        return MappingProxyType({name: relation.summarize(query) for name, relation in self.relations.items()})

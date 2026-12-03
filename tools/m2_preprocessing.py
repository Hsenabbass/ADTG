"""Strictly earlier structural, temporal and context history for M2.1."""

from dataclasses import dataclass

import numpy as np

from file_context import DAY, HOUR
from m2_preprocessing_groups import GroupSnapshots
from typed_evidence import Query, ScopedHistory
from typed_history_counts import GroupedTimeCounts, REFERENCE_WINDOWS


HISTORY_FAMILIES = ("structural", "temporal", "context")
FAMILIES = (*HISTORY_FAMILIES, "graph")
SCOPES = ("source", "target", "pair")
CERT_WINDOWS = (HOUR, DAY, 7 * DAY, 28 * DAY)
RECENT = 32
PRIOR_STRENGTH = 8


@dataclass(frozen=True)
class Settings:
    observation_start: int
    windows: tuple[int, ...] = CERT_WINDOWS  # Clock ticks, in increasing order.
    ticks_per_second: int = 1
    calendar: bool = True

    def __post_init__(self):
        if (len(self.windows) != 4 or tuple(sorted(set(self.windows))) != self.windows
                or self.windows[0] <= 0 or self.ticks_per_second <= 0):
            raise ValueError("Provide four increasing positive windows and a positive clock scale")


@dataclass(frozen=True)
class Mark:
    """One schema-declared context field. NaN in values means unobserved."""

    name: str
    relation: str
    values: np.ndarray
    categories: tuple[int, ...] = ()  # An empty tuple specifies a numeric field.


class Columns:
    def __init__(self):
        self.names = []
        self.values = []

    def add(self, name, value, available=True):
        self.names.append(name)
        self.values.append(np.where(available, value, np.nan).astype(np.float32))

    def matrix(self, size):
        return np.column_stack(self.values) if self.values else np.empty((size, 0), dtype=np.float32)


def sample_summary(samples):
    """Median and interquartile range of bounded row-wise samples, ignoring padding."""
    ordered = np.sort(samples, axis=1)
    support = np.isfinite(ordered).sum(axis=1)
    rows = np.arange(len(samples))

    def quantile(q):
        position = np.maximum(support - 1, 0) * q
        lower = position.astype(np.int64)
        fraction = position - lower
        a, b = ordered[rows, lower], ordered[rows, np.ceil(position).astype(np.int64)]
        return a * (1 - fraction) + b * fraction

    return quantile(0.5), quantile(0.75) - quantile(0.25), support


class WindowPartners:
    """Count distinct partners using the union of each pair's active intervals."""

    def __init__(self, query, host_count, windows, origin, span):
        pair = query.user * host_count + query.computer
        order = np.lexsort((query.time, pair))
        pair, time = pair[order], query.time[order]
        boundary = np.ones(min(1, len(pair)), dtype=bool)
        unique = np.r_[boundary, (pair[1:] != pair[:-1]) | (time[1:] != time[:-1])]
        pair, time = pair[unique], time[unique]
        roles = (pair // host_count, pair % host_count)
        same = pair[:-1] == pair[1:]
        gaps = np.diff(time)
        first = np.r_[boundary, ~same]
        self.lifetime = tuple(GroupedTimeCounts(role[first], time[first], origin, span) for role in roles)
        self.intervals = {}
        for width in windows:
            joins = same & (gaps <= width)
            starts, ends = np.r_[boundary, ~joins], np.r_[~joins, boundary]
            self.intervals[width] = tuple(
                (GroupedTimeCounts(role[starts], time[starts], origin, span),
                 GroupedTimeCounts(role[ends], time[ends] + width, origin, span))
                for role in roles
            )

    def count(self, key, time, side, width=None):
        if width is None:
            index = self.lifetime[side]
            return index.before(key, time, index.first(key))
        start, end = self.intervals[width][side]
        return start.before(key, time, start.first(key)) - end.before(key, time, end.first(key))


class History:
    def __init__(self, keys, times, origin, span, *, distinct_times=False):
        order = np.argsort(times, kind="stable")
        if distinct_times:
            order = np.lexsort((times, keys))
            a, b = order[:-1], order[1:]
            if len(order):
                order = order[np.r_[True, (keys[a] != keys[b]) | (times[a] != times[b])]]
        self.scoped = ScopedHistory(keys[order], times[order], np.arange(len(order)), origin, span)
        self.order = order
        self.times = times[order]

    def counts(self, key, time):
        first = self.scoped.index.first(key)
        return first, self.scoped.index.before(key, time, first)

    def recent_times(self, key, time, limit):
        rows = self.scoped.recent(key, time, limit)
        if not len(self.times):
            return np.zeros_like(rows), rows >= 0
        return self.times[np.maximum(rows, 0)], rows >= 0

    def recent_values(self, key, time, values):
        if not len(self.times):
            return np.full((len(time), RECENT), np.nan)
        rows = self.scoped.recent(key, time, RECENT)
        return np.where(rows >= 0, values[self.order[np.maximum(rows, 0)]], np.nan)


class RelationHistory:
    def __init__(self, records, index, settings):
        times = records.time
        self.settings = settings
        self.keys = index.keys(records)
        origin, span = index.origin, index.span
        self.events = tuple(History(key, times, origin, span) for key in self.keys)
        self.instants = tuple(History(key, times, origin, span, distinct_times=True) for key in self.keys)
        self.partners = WindowPartners(records, index.hosts, settings.windows, origin, span)
        if settings.calendar:
            hour = self.hour(times)
            self.hours = tuple(GroupedTimeCounts(key * 24 + hour, times, origin, span) for key in self.keys)
        else:
            self.hours = ()

    def hour(self, time):
        return (time // (HOUR * self.settings.ticks_per_second)) % 24

    def structural(self, name, keys, time, pooled, output):
        settings = self.settings
        observed = np.maximum(time - settings.observation_start, 0)
        coverage = observed > 0
        prefix = [history.counts(key, time) for history, key in zip(self.events, keys, strict=True)]
        total = [p[1] for p in prefix]
        for side, (scope, key, n, all_n) in enumerate(zip(SCOPES, keys, total, pooled[0], strict=True)):
            tag = f"{name}/{scope}"
            output.add(f"{tag}/cumulative", np.log1p(n), coverage)
            if name != "pooled":
                output.add(f"{tag}/cumulative_relation_share", n / np.maximum(all_n, 1), all_n > 0)
            if side < 2:
                output.add(f"{tag}/cumulative_partners", np.log1p(self.partners.count(key, time, side)), coverage)
        for side, scope in enumerate(SCOPES[:2]):
            output.add(f"{name}/pair/cumulative_share_of_{scope}", total[2] / np.maximum(total[side], 1),
                       total[side] > 0)
            output.add(f"{name}/{scope}/cumulative_other_partners_activity",
                       np.log1p(total[side] - total[2]), coverage)

        volumes = []
        for j, width in enumerate(settings.windows):
            exposure = np.minimum(observed, width)
            reference_windows = np.clip(observed // width - 1, 0, REFERENCE_WINDOWS)
            key_time = time - width
            reference_start = key_time - reference_windows * width
            counts = []
            for side, (scope, key, history) in enumerate(zip(SCOPES, keys, self.events, strict=True)):
                tag = f"{name}/{scope}/{width}"
                first, n = prefix[side]
                older = history.scoped.index.before(key, key_time, first)
                count = n - older
                counts.append(count)
                earlier = history.scoped.index.before(key, reference_start, first)
                expected = (older - earlier) / np.maximum(reference_windows, 1)
                hours = exposure / (settings.ticks_per_second * HOUR)
                output.add(f"{tag}/count", np.log1p(count), coverage)
                output.add(f"{tag}/rate_per_hour", np.log1p(count / np.where(coverage, hours, 1)), coverage)
                output.add(f"{tag}/reference", np.log1p(expected), reference_windows > 0)
                output.add(f"{tag}/relative", np.log1p(count) - np.log1p(expected), reference_windows > 0)
                if name != "pooled":
                    all_n = pooled[j + 1][side]
                    output.add(f"{tag}/relation_share", count / np.maximum(all_n, 1), all_n > 0)
                if side < 2:
                    distinct = self.partners.count(key, time, side, width)
                    output.add(f"{tag}/distinct_partners", np.log1p(distinct), coverage)
            for side, scope in enumerate(SCOPES[:2]):
                output.add(f"{name}/pair/{width}/share_of_{scope}",
                           counts[2] / np.maximum(counts[side], 1), counts[side] > 0)
                output.add(f"{name}/{scope}/{width}/other_partners_activity",
                           np.log1p(counts[side] - counts[2]), coverage)
            volumes.append(tuple(counts))
        return volumes

    def temporal(self, name, keys, time, output):
        for side, (scope, key, history) in enumerate(zip(SCOPES, keys, self.instants, strict=True)):
            tag = f"{name}/{scope}"
            times, known = history.recent_times(key, time, RECENT + 1)
            in_window = known & (times >= (time - self.settings.windows[-1])[:, None])
            gap_seconds = np.diff(times, axis=1) * (-1 / self.settings.ticks_per_second)
            gaps = np.log1p(np.where(in_window[:, 1:] & in_window[:, :-1], gap_seconds, np.nan))
            median, spread, n = sample_summary(gaps)
            age = np.log1p(np.where(known[:, 0], (time - times[:, 0]) / self.settings.ticks_per_second, 0))
            output.add(f"{tag}/log_last_age", age, known[:, 0])
            output.add(f"{tag}/log_gap_median", median, n > 0)
            output.add(f"{tag}/log_gap_iqr", spread, n > 1)
            output.add(f"{tag}/log_age_minus_gap_median", age - median, n > 0)
            output.add(f"{tag}/gap_support", n / RECENT, time > self.settings.observation_start)
            if self.hours:
                clock = self.hours[side]
                hour_key = key * 24 + self.hour(time)
                count = clock.before(hour_key, time, clock.first(hour_key))
                _, total = self.events[side].counts(key, time)
                probability = (count + PRIOR_STRENGTH / 24) / (total + PRIOR_STRENGTH)
                output.add(f"{tag}/current_hour_probability", probability, total > 0)
                output.add(f"{tag}/hour_support", np.log1p(total), time > self.settings.observation_start)

    def volumes(self, keys, time):
        prefix = [h.counts(key, time) for h, key in zip(self.events, keys, strict=True)]
        yield tuple(n for _, n in prefix)
        for width in self.settings.windows:
            yield tuple(n - h.scoped.index.before(key, time - width, start)
                        for h, key, (start, n) in zip(self.events, keys, prefix, strict=True))


def shrink(value, support, parent):
    """Borrow eight equivalent observations from a supported broader reference."""
    return np.where(support == 0, parent,
                    np.where(np.isfinite(parent), (value * support + PRIOR_STRENGTH * parent)
                             / (support + PRIOR_STRENGTH), value))


class MarkHistory:
    def __init__(self, mark, records, index):
        if mark.values.shape != records.time.shape or len(set(mark.categories)) != len(mark.categories):
            raise ValueError(f"Invalid context field schema for {mark.relation}/{mark.name}")
        self.mark = mark
        present = np.isfinite(mark.values)
        self.values = mark.values[present]
        if mark.categories and not np.isin(self.values, mark.categories).all():
            raise ValueError(f"Historical values exceed the declared vocabulary for {mark.name}")
        self.time = records.time[present]
        self.keys = tuple(key[present] for key in index.keys(records))
        self.indices = tuple(History(key, self.time, index.origin, index.span) for key in self.keys)
        self.categories = {}
        for category in mark.categories:
            selected = self.values == category
            self.categories[category] = (self.time[selected], tuple(
                GroupedTimeCounts(key[selected], self.time[selected], index.origin, index.span) for key in self.keys
            ))

    def categorical(self, keys, time, focal, tag, available, output):
        observed = np.searchsorted(self.time, time, side="left")
        parent = np.full(len(time), np.nan)
        hits = np.zeros((len(SCOPES), len(time)))
        for category, (stamps, references) in self.categories.items():
            use = available & (focal == category)
            output.add(f"{tag}/value/{category}", use, available)
            count = np.searchsorted(stamps, time, side="left")
            supported = use & (observed > 0)
            parent[supported] = (count[supported] + 1 / len(self.categories)) / (observed[supported] + 1)
            for side, (key, ref) in enumerate(zip(keys, references, strict=True)):
                hits[side, use] = ref.before(key[use], time[use], ref.first(key[use]))
        endpoint_probs = []
        for side, (scope, key, history) in enumerate(zip(SCOPES, keys, self.indices, strict=True)):
            _, n = history.counts(key, time)
            reference = parent if side < 2 else (endpoint_probs[0] + endpoint_probs[1]) / 2
            probability = shrink(hits[side] / np.maximum(n, 1), n, reference)
            if side < 2:
                endpoint_probs.append(probability)
            output.add(f"{tag}/{scope}/surprisal", -np.log(np.clip(probability, 1e-6, 1)), available)
            output.add(f"{tag}/{scope}/reference_support", np.log1p(n), available & (observed > 0))
        output.add(f"{tag}/relation/reference_support", np.log1p(observed), available)

    def numeric(self, keys, time, focal, tag, available, output):
        stop = np.searchsorted(self.time, time, side="left")
        recent = stop[:, None] - 1 - np.arange(RECENT)
        values = np.where(recent >= 0, self.values[np.maximum(recent, 0)], np.nan) if len(self.values) else (
            np.full(recent.shape, np.nan))
        parent_median, parent_iqr, parent_n = sample_summary(values)
        parent_iqr = np.where(parent_n > 1, parent_iqr, np.nan)
        endpoint_refs = []
        output.add(f"{tag}/value", np.arcsinh(focal), available)
        for side, (scope, key, history) in enumerate(zip(SCOPES, keys, self.indices, strict=True)):
            median, spread, n = sample_summary(history.recent_values(key, time, self.values))
            if side < 2:
                reference = parent_median, parent_iqr
            else:
                reference = tuple((a + b) / 2 for a, b in zip(*endpoint_refs, strict=True))
            midpoint = shrink(median, n, reference[0])
            width = shrink(spread, np.maximum(n - 1, 0), reference[1])
            if side < 2:
                endpoint_refs.append((midpoint, width))
            output.add(f"{tag}/{scope}/reference", np.arcsinh(midpoint), available)
            output.add(f"{tag}/{scope}/spread", np.log1p(width), available)
            output.add(f"{tag}/{scope}/residual", np.arcsinh((focal - midpoint) / np.maximum(width, 1e-6)),
                       available)
            output.add(f"{tag}/{scope}/reference_support", n / RECENT, available)

    def summarize(self, keys, time, focal, applicable, output):
        tag = f"{self.mark.relation}/{self.mark.name}"
        available = applicable & np.isfinite(focal)
        if self.mark.categories:
            known = np.isin(focal, self.mark.categories)
            self.categorical(keys, time, focal, tag, available & known, output)
            output.add(f"{tag}/out_of_vocabulary", ~known, available)
        else:
            self.numeric(keys, time, focal, tag, available, output)
        output.add(f"{tag}/available", available, applicable)


class TypedPreprocessing:
    """Share the baseline's role keys and event clock while keeping feature state separate."""

    def __init__(self, evidence, events, settings, marks=()):
        self.names = evidence.names
        if "pooled" in self.names:
            raise ValueError("'pooled' is reserved for the combined history")
        self.settings = settings
        self.hosts = evidence.hosts
        time, relations, _, sources, targets, _ = events
        observed = Query(time, sources, targets - evidence.users)
        self.origin = settings.observation_start - (REFERENCE_WINDOWS + 1) * settings.windows[-1]
        self.span = int(time[-1]) + settings.windows[-1] - self.origin + 1
        if time[0] < settings.observation_start:
            raise ValueError("Observation starts before the declared capture interval")
        # Large role namespaces can have many more possible pairs than observed pairs.
        # Compress only the address used for history lookup. No pair ID enters a feature.
        self.pair_keys = None
        users = max(int(evidence.users), int(sources.max()) + 1)
        limit = np.iinfo(np.int64).max // self.span
        if int(self.hosts) * users * 24 >= limit:
            if int(self.hosts) * users > np.iinfo(np.int64).max:
                raise ValueError("Role pair keys exceed the preprocessing index domain")
            raw_pairs = observed.user.astype(np.int64) * self.hosts + observed.computer
            self.pair_keys = np.unique(raw_pairs)
            if 24 * max(users, int(self.hosts), len(self.pair_keys) + 1) >= limit:
                raise ValueError("Observed role or pair keys exceed the preprocessing clock domain")
        self.records = {name: observed.take(relations == i) for i, name in enumerate(self.names)}
        self.layers = {name: RelationHistory(rows, self, settings) for name, rows in self.records.items()}
        self.layers["pooled"] = RelationHistory(observed, self, settings)
        if len({(mark.relation, mark.name) for mark in marks}) != len(marks):
            raise ValueError("Context field names must be distinct within each relation")
        self.marks = tuple(MarkHistory(mark, self.records[mark.relation], self) for mark in marks)
        self.alignments = {}
        for focal, rows in self.records.items():
            pair = self.keys(rows)[2]
            distinct = self.layers[focal].instants[2].order
            for previous in self.names:
                if focal == previous:
                    continue
                history = self.layers[previous].instants[2]
                stamps, known = history.recent_times(pair[distinct], rows.time[distinct], 1)
                usable = distinct[known[:, 0]]
                lags = (rows.time[usable] - stamps[known[:, 0], 0]) / settings.ticks_per_second
                self.alignments[focal, previous] = (History(pair[usable], rows.time[usable], self.origin, self.span),
                                                    np.log1p(lags))

        self.groups = GroupSnapshots(self.records, settings)

    def keys(self, query):
        source = query.user.astype(np.int64, copy=False)
        target = query.computer.astype(np.int64, copy=False)
        pairs = source * self.hosts + target
        if self.pair_keys is not None:
            ranks = np.searchsorted(self.pair_keys, pairs)
            safe = np.minimum(ranks, len(self.pair_keys) - 1)
            pairs = np.where(self.pair_keys[safe] == pairs, ranks, len(self.pair_keys))
        return source, target, pairs

    def summarize(self, query, focal_relation, focal_marks):
        """Replay the original four-family experiments, including experimental groups."""
        return self.summarize_history(query, focal_relation, focal_marks, include_groups=True)

    def summarize_history(self, query, focal_relation, focal_marks, *, include_groups=False):
        """Return the fixed history features, optionally adding group evidence."""
        time = query.time
        keys = self.keys(query)
        structural, temporal, context = (Columns() for _ in HISTORY_FAMILIES)
        observed = np.maximum(time - self.settings.observation_start, 0)
        for width in self.settings.windows:
            structural.add(f"{width}/exposure", np.minimum(observed / width, 1))
            n = np.clip(observed // width - 1, 0, REFERENCE_WINDOWS)
            structural.add(f"{width}/reference_windows", n / REFERENCE_WINDOWS)
        pooled = tuple(self.layers["pooled"].volumes(keys, time))
        recent = []
        for name, layer in self.layers.items():
            counts = layer.structural(name, keys, time, pooled, structural)
            if include_groups and name != "pooled":
                recent.append(counts[1][:2])
            layer.temporal(name, keys, time, temporal)

        for source, previous in enumerate(self.names):
            stamps, known = self.layers[previous].instants[2].recent_times(keys[2], time, 1)
            known = known[:, 0] & (focal_relation != source)
            age = np.log1p(np.where(known, (time - stamps[:, 0]) / self.settings.ticks_per_second, 0))
            reference = np.full(len(time), np.nan)
            spread = reference.copy()
            support = np.zeros(len(time))
            for i, focal in enumerate(self.names):
                if i == source:
                    continue
                use = (focal_relation == i)
                history, lags = self.alignments[focal, previous]
                matches = history.recent_values(keys[2][use], time[use], lags)
                reference[use], spread[use], support[use] = sample_summary(matches)
            tag = f"previous/{previous}/pair"
            temporal.add(f"{tag}/age", age, known)
            temporal.add(f"{tag}/lag_median", reference, known & (support > 0))
            temporal.add(f"{tag}/lag_iqr", spread, known & (support > 1))
            temporal.add(f"{tag}/age_minus_lag_median", age - reference, known & (support > 0))
            temporal.add(f"{tag}/lag_support", support / RECENT, focal_relation != source)

        for mark in self.marks:
            i = self.names.index(mark.mark.relation)
            mark.summarize(keys, time, focal_marks[mark.mark.name], focal_relation == i, context)
        blocks = [structural, temporal, context]
        if include_groups:
            graph = Columns()
            self.groups.summarize(query, focal_relation, recent, graph)
            blocks.append(graph)
        return (tuple(tuple(block.names) for block in blocks),
                tuple(block.matrix(len(time)) for block in blocks))

"""Hierarchically smoothed action surprise, evaluated on strictly earlier observations."""

from array import array
from bisect import bisect_left, bisect_right
from collections import defaultdict
from itertools import groupby
from math import log
from operator import itemgetter

import numpy as np

from src.models.base import StreamAnomalyDetector, validate_observed_event_dataframe


# Open-session age bands in minutes: [0, 15), [15, 60), [60, 240), [240, infinity).
AGE_BOUNDS_NS = tuple(minutes * 60_000_000_000 for minutes in (15, 60, 240))
EMPTY = (0, 0, 0, 0)
UNKNOWN, CLOSED = -2, -1


def action_counts():
    return [0, 0, 0, 0]


class ActionSurpriseDetector(StreamAnomalyDetector):
    def __init__(self, strength=10):
        if type(strength) is not int or strength <= 0:
            raise ValueError("Smoothing strength must be a positive integer")
        self.strength = strength
        self.reset_state()

    def get_config(self):
        return {"strength": self.strength, "session_age_minutes": [15, 60, 240],
                "connect_cap": 2, "global_pseudocount_per_action": 1}

    def fit(self, train, *, warmup=None, selection_hook=None):
        self.reset_state()
        if warmup is not None:
            self.update_state(warmup)
        self.update_state(train)
        if selection_hook is not None:
            selection_hook(self, checkpoint_id="action_surprise")

    def reset_state(self):
        self._reset_replay_guard()
        self.sessions = {}
        self.seen_users = set()
        self.global_counts = action_counts()
        self.population = defaultdict(action_counts)
        self.users = defaultdict(action_counts)
        self.pairs = defaultdict(action_counts)

    def _rows(self, batch):
        times = batch.timestamp.to_numpy(dtype="datetime64[ns]").view(np.int64)
        return zip(times, batch.src_id, batch.dst_id, batch.action_id, strict=True)

    def _contexts(self, rows):
        for time, user, computer, action in rows:
            pair = (user, computer)
            opened, previous, connects = self.sessions.get(pair, (UNKNOWN, -1, 0))
            age = bisect_right(AGE_BOUNDS_NS, time - opened) if opened >= 0 else opened
            yield (time, user, pair, action, (age, previous, connects))

    def _score(self, row, audit=None):
        _, user, pair, action, context = row
        p = (self.global_counts[action] + 1) / (sum(self.global_counts) + 4)
        levels = (self.population.get(context, EMPTY), self.users.get((user, context), EMPTY),
                  self.pairs.get((pair, context), EMPTY))
        for counts in levels:
            p = (counts[action] + self.strength * p) / (sum(counts) + self.strength)
        if audit is not None:
            audit.append((user not in self.seen_users, pair not in self.sessions,
                          sum(levels[1]), sum(levels[2])))
        return -log(p)

    def _commit(self, rows):
        # Each row already has its pre-group context. Apply transitions in canonical order.
        for time, user, pair, action, context in rows:
            self.global_counts[action] += 1
            self.population[context][action] += 1
            self.users[user, context][action] += 1
            self.pairs[pair, context][action] += 1
            self.seen_users.add(user)
            opened, _, connects = self.sessions.get(pair, (UNKNOWN, -1, 0))
            if action == 0:
                opened, connects = int(time), 0
            elif action == 1:
                opened, connects = CLOSED, 0
            elif action == 2 and opened >= 0:
                connects = min(2, connects + 1)
            self.sessions[pair] = (opened, action, connects)

    def _score_timestamp_group(self, group):
        return np.asarray([self._score(row) for row in self._contexts(self._rows(group))])

    def _update_timestamp_group(self, group):
        self._commit(list(self._contexts(self._rows(group))))

    def _replay(self, batch, *, score, audit=None):
        validate_observed_event_dataframe(batch, require_full_schema=True)
        self._check_replay_boundary(batch)
        values = []
        for _, simultaneous in groupby(self._rows(batch), key=itemgetter(0)):
            rows = list(self._contexts(simultaneous))
            if score:
                values.extend(self._score(row, audit) for row in rows)
            self._commit(rows)
        if len(batch):
            self._last_committed_timestamp = batch.timestamp.iloc[-1]
        return np.asarray(values, dtype=np.float64)

    def update_state(self, batch):
        self._replay(batch, score=False)

    def score_and_update(self, batch, *, audit=None):
        """Optional evaluator-side diagnostics contain prior support, in event order."""
        return self._replay(batch, score=True, audit=audit)


class _ActionTimes:
    """Posting lists for total and action-specific counts at arbitrary strict cutoffs."""

    def __init__(self):
        self.times = array("q")
        self.actions = [array("q") for _ in range(4)]

    def append(self, time, action):
        self.times.append(time)
        self.actions[action].append(time)

    def counts(self, time, action):
        return bisect_left(self.times, time), bisect_left(self.actions[action], time)


class ActionSurpriseIndex:
    """Read-only as-of lookups for genuine, time-altered and mixed-relation inputs."""

    def __init__(self, events, pairs):
        self.pairs = pairs
        self.global_times = _ActionTimes()
        self.pop_context = defaultdict(_ActionTimes)
        self.user_context = defaultdict(_ActionTimes)
        self.pair_context = defaultdict(_ActionTimes)
        for e in events:
            context = self.context(e)
            for posting in (self.global_times, self.pop_context[context],
                            self.user_context[e.user, context], self.pair_context[e.pair, context]):
                posting.append(e.time, e.action)

    def context(self, event, donor_relation=None, donor_pair=None, history_end=None):
        # Interpret the two relation streams as one history at the recipient time.
        def prefix(relation):
            swapped = relation == donor_relation
            pair = donor_pair if swapped else event.pair
            cutoff = min(history_end, event.time) if swapped and history_end is not None else event.time
            posting = self.pairs.get((relation, *pair))
            end = bisect_left(posting.times, cutoff) if posting is not None else 0
            return posting, end

        sessions, ns = prefix(0)
        devices, nd = prefix(1)
        session = sessions.events[ns - 1] if ns else None
        device = devices.events[nd - 1] if nd else None
        previous = session.action if session else -1
        if device and (session is None or device.time >= session.time):
            previous = device.action
        if session is None or session.action == 1:
            return (UNKNOWN if session is None else CLOSED, previous, 0)
        age = bisect_right(AGE_BOUNDS_NS, event.time - session.time)
        connects = 0
        if nd:
            # At a timestamp, session actions precede device actions in canonical order.
            start = bisect_left(devices.times, session.time, hi=nd)
            connects = min(2, devices.first_actions[nd] - devices.first_actions[start])
        return age, previous, connects

    def score(self, event, donor_relation=None, donor_pair=None, history_end=None):
        context = self.context(event, donor_relation, donor_pair, history_end)
        total, count = self.global_times.counts(event.time, event.action)
        p = (count + 1) / (total + 4)
        for posting in (self.pop_context.get(context), self.user_context.get((event.user, context)),
                        self.pair_context.get((event.pair, context))):
            if posting is not None:
                total, count = posting.counts(event.time, event.action)
                p = (count + 10 * p) / (total + 10)
        return -log(p)

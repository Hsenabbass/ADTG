"""As-of personal login-hour frequency and support at the start of a session."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from functools import lru_cache
from math import log1p

from src.models.history import NS

HOUR = 3600 * NS
DAY = 24 * HOUR


def weekend(day):
    return (day + 3) % 7 >= 5  # Unix day zero was Thursday.


class LoginHourIndex:
    def __init__(self, events, pairs):
        self.pairs = pairs
        self.by_day = defaultdict(list)
        self.by_user = defaultdict(list)
        self.by_day_type = defaultdict(list)
        for event in events:
            if event.action == 0:
                day = event.time // DAY
                kind = weekend(day)
                self.by_day[day].append(event.time)
                self.by_day_type[kind].append(event.time)
                self.by_user[event.user, kind].append(event.time)
        # Repeated epochs and session events query identical immutable prefixes.
        self.population_rate = lru_cache(maxsize=262144)(self._population_rate)
        self.at_login = lru_cache(maxsize=262144)(self._at_login)

    def _population_rate(self, time, cutoff):
        day, clock = divmod(time, DAY)
        kind = weekend(day)
        start = time - 28 * DAY
        population = self.by_day_type.get(kind, ())
        total = bisect_left(population, cutoff) - bisect_left(population, start)
        near = 0
        bands = [(max(0, clock - HOUR), min(DAY - 1, clock + HOUR))]
        if clock < HOUR:
            bands.append((DAY + clock - HOUR, DAY - 1))
        elif clock + HOUR >= DAY:
            bands.append((0, clock + HOUR - DAY))
        for prior_day in range(start // DAY, cutoff // DAY + 1):
            if weekend(prior_day) != kind:
                continue
            times = self.by_day.get(prior_day, ())
            midnight = prior_day * DAY
            for left, right in bands:
                lo = max(start, midnight + left)
                hi = min(cutoff - 1, midnight + right)
                if lo <= hi:
                    near += bisect_right(times, hi) - bisect_left(times, lo)
        # One uniform-clock pseudo-observation keeps the empty-prefix prior defined.
        return (near + 1 / 12) / (total + 1)

    def _at_login(self, user, time, cutoff):
        start = time - 28 * DAY
        if cutoff <= start:
            return (1 / 12, 0.0)
        day, clock = divmod(time, DAY)
        times = self.by_user.get((user, weekend(day)), ())
        lo, hi = bisect_left(times, start), bisect_left(times, cutoff)
        near = 0
        for previous in times[lo:hi]:
            distance = abs(clock - previous % DAY)
            near += min(distance, DAY - distance) <= HOUR
        n = hi - lo
        rate = (near + 10 * self.population_rate(time, cutoff)) / (n + 10)
        return rate, log1p(n)

    def features(self, event, donor_name=None, donor_pair=None, history_end=None):
        pair = donor_pair if donor_name == "session" else event.pair
        cutoff = event.time
        if donor_name == "session" and history_end is not None:
            cutoff = min(cutoff, history_end)
        if event.action == 0:
            return self.at_login(pair[0], event.time, cutoff)
        posting = self.pairs.get((0, *pair))
        end = bisect_left(posting.times, cutoff) if posting is not None else 0
        if end == 0 or posting.events[end - 1].action != 0:
            return (0.0, 0.0)
        opened = posting.times[end - 1]
        return self.at_login(pair[0], opened, opened)

"""Gate E taxonomy diagnostics over explicit earlier observations and reference counts."""

from collections.abc import Mapping
from dataclasses import dataclass

from src.models.history import NS, Event

SUPPORT_FLOOR = 32
Counts = Mapping[int, int]
ActionGroup = tuple[int, int, int]


@dataclass(frozen=True)
class ProbeTables:
    """Fixed outcome counts, from a synthetic fixture or a training-only source."""

    hours: Mapping[tuple[int, int], Counts]
    actions: Mapping[ActionGroup, Counts]
    actions_with_other_context: Mapping[ActionGroup, Counts]
    actions_by_alignment: Mapping[tuple[ActionGroup, int, int], Counts]


@dataclass(frozen=True)
class ProbeFlags:
    S: bool | None
    T: bool | None
    C: bool | None
    R: bool | None


def _smoothed(counts, outcome, cardinality):
    """Return the numerator and denominator, or None at insufficient support."""
    total = sum(counts.values())
    if total < SUPPORT_FLOOR:
        return None
    return counts.get(outcome, 0) + 1, total + cardinality


def lag_bin(lag_ns):
    if lag_ns <= 3600 * NS:
        return 0
    if lag_ns <= 86400 * NS:
        return 1
    return 2


def _alignment(event, earlier):
    pair = [row for row in earlier if row.relation != event.relation and row.pair == event.pair]
    if not pair:
        return None
    latest = max(row.time for row in pair)
    actions = {row.action for row in pair if row.time == latest}
    if len(actions) != 1:
        return None
    return next(iter(actions)), lag_bin(event.time - latest)


def taxonomy_flags(event: Event, observed, tables: ProbeTables) -> ProbeFlags:
    """Evaluate the E5 predicates by direct scan. None denotes unknown evidence."""
    earlier = [row for row in observed if row.time < event.time]
    own = [row for row in earlier if row.relation == event.relation]
    supported = (any(row.user == event.user for row in own)
                 and any(row.computer == event.computer for row in own))
    structure = not any(row.pair == event.pair for row in own) if supported else None

    # The source clock is timezone-naive. The Unix epoch began on Thursday.
    hour = (event.time // (3600 * NS) + 3 * 24) % 168
    time_mass = _smoothed(tables.hours.get((event.user, event.relation), {}), hour, 168)
    timing = 336 * time_mass[0] < time_mass[1] if time_mass is not None else None

    context = relation = None
    if min(event.role, event.department) >= 0:
        key = event.relation, event.role, event.department
        mass = _smoothed(tables.actions.get(key, {}), event.action, 2)
        if mass is not None:
            context = 10 * mass[0] < mass[1]

        alignment = _alignment(event, earlier)
        if alignment is not None:
            baseline = _smoothed(tables.actions_with_other_context.get(key, {}), event.action, 2)
            conditional = _smoothed(tables.actions_by_alignment.get((key, *alignment), {}),
                                    event.action, 2)
            if baseline is not None and conditional is not None:
                relation = 2 * conditional[0] * baseline[1] < baseline[0] * conditional[1]

    return ProbeFlags(structure, timing, context, relation)

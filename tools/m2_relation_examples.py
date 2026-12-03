"""Contrast two observed relation/mark signatures for the same typed endpoints at one cutoff."""

from dataclasses import replace

import numpy as np
import torch

from m2_preprocessing import History

STREAM_SEED = 23051
RECENT_EVENTS = 32


def mark_only_probe(actual, altered, cutoff, time):
    """Chronological paired test using a smoothed lookup on focal signatures only."""
    if not len(time):
        return {"fit": 0, "later": 0}
    n = len(time)
    signatures, codes = np.unique(np.vstack((actual, altered)), axis=0, return_inverse=True)
    pos, neg = codes[:n], codes[n:]
    train = time < cutoff
    a = np.bincount(pos[train], minlength=len(signatures))
    b = np.bincount(neg[train], minlength=len(signatures))
    odds = np.log((a+1)/(b+1))
    margin = odds[pos[~train]] - odds[neg[~train]]
    return {"fit": int(train.sum()), "later": len(margin),
            "paired_accuracy": float(((margin > 0)+.5*(margin == 0)).mean()) if len(margin) else None,
            "tie_fraction": float((margin == 0).mean()) if len(margin) else None}


def balance_directions(actual, altered, time, random):
    """Thin an overrepresented direction using only earlier available proposals, including rejected ones."""
    if not len(time):
        return np.zeros(0, dtype=bool)
    vocab, codes = np.unique(np.vstack((actual, altered)), axis=0, return_inverse=True)
    n = len(time)
    direction = codes[:n]*len(vocab) + codes[n:]
    reverse = codes[n:]*len(vocab) + codes[:n]
    accept = np.ones(n, dtype=bool)
    for key in np.unique(direction):
        which = direction == key
        t = time[which]
        earlier = np.searchsorted(t, t, side="left")
        opposite = np.searchsorted(time[direction == reverse[which][0]], t, side="left")
        accept[which] = random[which] < np.minimum(1, (opposite+8)/(earlier+8))
    return accept


def previous_relation_plan(genuine, plan, times, relation, first, stop, names, clock_width, *,
                           fraction=.5, seed=STREAM_SEED, balanced=True):
    if not 0 <= fraction <= 1 or clock_width < 0 or clock_width >= genuine.clock_marks.shape[1]:
        raise ValueError("Expected a fraction in [0,1] and a nonempty event-signature slice")
    ix = np.arange(first, stop)
    endpoints = genuine.endpoints
    compact = np.unique(endpoints, axis=0, return_inverse=True)[1]
    history = History(compact, times, int(times[0])-1, int(times[-1]-times[0])+3)
    eligible = plan.ordinary_valid & np.all(plan.ordinary.endpoints == endpoints[ix], axis=1)
    # Each target owns three draws. Extending the stream cannot shift an earlier target's draw.
    assign_draw, draw, balance_draw = np.random.default_rng(seed).random((len(ix), 3)).T
    assigned = eligible & (assign_draw < fraction)
    donor = np.full(len(ix), -1, dtype=np.int64)
    for start in range(0, len(ix), 4096):
        relative = np.flatnonzero(assigned[start:start+4096])+start
        if not len(relative):
            continue
        target = ix[relative]
        recent = history.scoped.recent(compact[target], times[target], RECENT_EVENTS)
        count = (recent >= 0).sum(axis=1)
        choose = (draw[relative] * count).astype(np.int64)
        has = count > 0
        donor[relative[has]] = history.order[recent[np.arange(len(relative))[has], choose[has]]]
    available = donor >= 0
    different_relation = available & (relation[np.maximum(donor, 0)] != relation[ix])
    marks = genuine.clock_marks[:, clock_width:].numpy()
    previous = marks[np.maximum(donor, 0)]
    visible = np.any(previous != marks[ix], axis=1)
    new_choice = np.any(previous != plan.ordinary.clock_marks[:, clock_width:].numpy(), axis=1)
    proposed = different_relation & visible & new_choice & np.isfinite(previous).all(axis=1)
    other = proposed.copy()
    cutoff = times[first+len(ix)*7//10]
    unbalanced_probe = mark_only_probe(marks[ix[proposed]], marks[donor[proposed]], cutoff, times[ix[proposed]])
    if balanced:
        alternate_ok = balance_directions(marks[ix[proposed]], marks[donor[proposed]], times[ix[proposed]],
                                          balance_draw[proposed])
        other[proposed] = alternate_ok
    accepted = np.flatnonzero(other)
    source = donor[accepted]
    if np.any(times[source] >= times[ix[accepted]]) or not np.array_equal(endpoints[source], endpoints[ix[accepted]]):
        raise ValueError("Cross-relation signature did not come from a strictly earlier event on the same pair")
    focal = plan.ordinary.clock_marks.clone()
    focal[accepted, clock_width:] = genuine.clock_marks[source, clock_width:]
    changed = torch.any(focal != plan.ordinary.clock_marks, dim=1).numpy()
    if not np.array_equal(changed, other):
        raise ValueError("The adapter must encode the focal relation in its event signature")
    result = replace(plan, ordinary=replace(plan.ordinary, clock_marks=focal))
    audit = {}
    for r, name in enumerate(names):
        rows = relation[ix] == r
        hit = rows & other
        audit[name] = dict(targets=int(rows.sum()), eligible_marks=int((rows & eligible).sum()),
            assigned=int((rows & assigned).sum()), no_prior=int((rows & assigned & ~available).sum()),
            sampled_same=int((rows & available & ~different_relation).sum()),
            unusable_signature=int((rows & different_relation & ~proposed).sum()),
            proposed=int((rows & proposed).sum()),
            balanced_away=int((rows & proposed & ~other).sum()), accepted=int(hit.sum()),
            alternate={n: int((relation[donor[hit]] == j).sum()) for j, n in enumerate(names)})
    age = times[ix[accepted]] - times[source]
    totals = dict(recent=RECENT_EVENTS, seed=seed, fraction=fraction, balanced=balanced,
        random_stream="three consecutive draws per chronological target",
        proposed=int(proposed.sum()), accepted=len(accepted), by_relation=audit, unbalanced_mark_only=unbalanced_probe,
        age_tick_quantiles=np.quantile(age,[.1,.5,.9]).tolist() if len(age) else [],
        mark_only=mark_only_probe(genuine.clock_marks[ix[accepted], clock_width:].numpy(),
            focal[accepted, clock_width:].numpy(), cutoff, times[ix[accepted]]))
    return result, totals


def previous_clock_plan(genuine, plan, times, relation, first, stop, names, day_ticks, *, seed=37019):
    """Replace a mark foil with a different observed daily phase at the same evidence cutoff."""
    if day_ticks <= 0 or genuine.clock_marks.shape[1] < 4 or stop <= first:
        raise ValueError("Expected a nonempty interval and an adapter with four calendar fields")
    target = np.arange(first, stop)
    fields = genuine.clock_marks.numpy()
    # The adapter supplies sin(phase), cos(phase), weekend and out-of-hours, followed by marks.
    # Include relation explicitly in case multiple relations share an encoded mark.
    key = np.column_stack((relation[:stop], fields[:stop, 2:]))
    _, group = np.unique(key, axis=0, return_inverse=True)
    eligible = plan.ordinary_valid & np.all(plan.ordinary.endpoints == genuine.endpoints[target], axis=1)
    assign, draw, keep = np.random.default_rng(seed).random((len(target), 3)).T
    assigned = eligible & (assign < .5)
    donors = np.full(len(target), -1, dtype=np.int64)
    for value in np.unique(group[target[assigned]]):
        candidates = np.flatnonzero(group == value)
        rows = np.flatnonzero(assigned & (group[target] == value))
        end_time = times[target[rows]]
        candidate_times = times[candidates]
        lower = np.searchsorted(candidate_times, end_time-7*day_ticks, side="left")
        upper = np.searchsorted(candidate_times, end_time-day_ticks, side="right")
        ok = upper > lower
        selected = lower[ok] + (draw[rows[ok]] * (upper[ok]-lower[ok])).astype(np.int64)
        donors[rows[ok]] = candidates[selected]
    available = donors >= 0
    past = np.maximum(donors, 0)
    difference = np.abs(times[target] % day_ticks - times[past] % day_ticks)
    phase_distance = np.minimum(difference, day_ticks-difference)
    proposed = available & (phase_distance >= day_ticks / 24)
    # Balance hour-to-hour directions separately for each coarse context and signature.
    hour = ((times[:stop] % day_ticks)*24//day_ticks).astype(np.int64)
    states = np.column_stack((group, hour))
    accepted = proposed.copy()
    accepted[proposed] = balance_directions(states[target[proposed]], states[past[proposed]],
                                              times[target[proposed]], keep[proposed])
    ix = np.flatnonzero(accepted)
    donor = donors[ix]
    if (not np.array_equal(group[target[ix]], group[donor])
            or np.any(times[donor] > times[target[ix]]-day_ticks)
            or np.any(times[donor] < times[target[ix]]-7*day_ticks)):
        raise ValueError("Calendar donor violates its earlier matching stratum")
    altered = plan.ordinary.clock_marks.clone()
    # The true histories, cutoff and endpoints stay fixed. Restore the actual full signature.
    altered[ix] = genuine.clock_marks[target[ix]]
    altered[ix, :2] = genuine.clock_marks[donor, :2]
    cutoff = times[first + len(target)*7//10]
    stratified = {}
    for r, name in enumerate(names):
        f = relation[target] == r
        stratified[name] = dict(eligible=int((f & eligible).sum()), assigned=int((f & assigned).sum()),
            has_earlier=int((f & available).sum()), proposed=int((f & proposed).sum()), accepted=int((f & accepted).sum()))
    audit = dict(seed=seed, by_relation=stratified, assigned=int(assigned.sum()), proposed=int(proposed.sum()),
        accepted=len(ix), minimum_phase_hours=1, min_history_days=1, max_history_days=7,
        phase_difference_hours=np.quantile(24*phase_distance[ix]/day_ticks, [.1,.5,.9]).tolist() if len(ix) else [],
        hour_only=mark_only_probe(states[target[ix]], states[donor], cutoff, times[target[ix]]),
        unbalanced_hour_only=mark_only_probe(states[target[proposed]],states[past[proposed]], cutoff, times[target[proposed]]))
    return replace(plan, ordinary=replace(plan.ordinary, clock_marks=altered)), audit

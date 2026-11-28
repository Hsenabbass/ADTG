"""Version 2 checks against observed-prefix and hand-enumerated contrast oracles."""

from dataclasses import replace
from math import log1p
from random import Random

import numpy as np
import pandas as pd
import pytest

from src.data.features import compute_causal_features
from src.models.history import NS
from src.models.one_hop import OneHopConfig, OneHopGroup, OneHopReplay, OneHopSampler, OneHopSampling
from tests.test_history_and_contrasts import direct_scopes, partitions, row


def assert_block(block, prefix, event, relation, config, pair=None):
    pair = event.pair if pair is None else pair
    scopes = direct_scopes(prefix, pair, relation, event.time)
    assert block.prefix_counts == tuple(map(len, scopes))
    assert block.latest_times == tuple(edges[-1].time if edges else None for edges in scopes)
    for i, (group, edges) in enumerate(zip(block.groups, scopes, strict=True)):
        retained = edges[-config.latest:]
        expected = [
            [int(j == i) for j in range(3)]
            + [log1p((event.time - edge.time) / (NS * 3600))]
            + [int(a == edge.action) for a in range(4)]
            for edge in retained
        ]
        assert group.rows.dtype == np.float32 and not group.rows.flags.writeable
        np.testing.assert_array_equal(group.rows, np.asarray(expected, dtype=np.float32).reshape(-1, 8))
        rolling = sum(edge.time >= event.time - config.window_seconds * NS for edge in edges)
        distinct = len({edge.computer if i == 1 else edge.user for edge in retained})
        values = [bool(retained), log1p(rolling), log1p(distinct)]
        if config.action_recency:
            for action in (2 * relation, 2 * relation + 1):
                previous = max((edge.time for edge in retained if edge.action == action), default=None)
                age = 0 if previous is None else log1p((event.time - previous) / (NS * 3600))
                values.extend((age, previous is not None))
        assert group.scalars == tuple(map(np.float32, values))
    for i, edges in enumerate((scopes[0], scopes[0] + scopes[1], scopes[0] + scopes[2])):
        previous = max((edge.time for edge in edges), default=None)
        expected = 0.0 if previous is None else float(np.float32(
            log1p((event.time - previous) / (NS * 3600)),
        ))
        assert block.elapsed[2 * i:2 * i + 2] == (expected, float(previous is not None))


@pytest.mark.parametrize("action_recency", [False, True])
def test_one_hop_matches_scan_and_m4_with_ties_dense_pairs_and_window_boundaries(action_recency):
    rows = [row(0, 0, 0, 0, split="warmup"), row(0, 0, 1, 2, split="warmup")]
    rng = Random(4)
    for i in range(100):
        u, v = (0, 0) if i % 7 else (rng.randrange(3), rng.randrange(3))
        rows.append(row(1 + i // 4, u, v, i % 4, raw=f"edge-{i:03}"))
    rows += [row(86400, 0, 0, 0), row(86400, 0, 0, 2), row(86430, 2, 1, 3)]
    warm, train, _ = partitions(rows)
    config = OneHopConfig(latest=3, relations=("device", "session"), action_recency=action_recency)
    replay = OneHopReplay(warm, train, config=config)
    observed = compute_causal_features(pd.concat((warm, train)))
    for _ in range(2):
        replay.reset()
        prefix = []
        while group := replay.next_group():
            for event in group:
                example = replay.build(event)
                assert tuple(block.name for block in example.relations) == config.relations
                for rid, block in zip((1, 0), example.relations, strict=True):
                    assert_block(block, prefix, event, rid, config)
                    original = observed.iloc[event.event_idx]
                    for i, scope in enumerate(("pair", "user", "computer")):
                        age = original[f"elapsed_{scope}_{block.name}_seconds"]
                        present = original[f"has_prior_{scope}_{block.name}"]
                        expected = np.float32(log1p(age / 3600)) if present else 0
                        assert block.elapsed[2*i:2*i + 2] == (expected, float(present))
                assert replay.committed == len(prefix)
            prefix.extend(group)
            replay.commit()


@pytest.mark.parametrize("active", [("S",), ("T",), ("C",)])
def test_masks_and_vocabularies_are_applied_before_projection(active):
    warm, train, val = partitions([
        row(0, 0, 0, 0, split="warmup", role=9, department=10),
        row(1, 0, 0, 2, role=2, department=3),
        row(2, 0, 0, 1, split="val", role=9, department=-1),
    ])
    replay = OneHopReplay(warm, train, val, config=OneHopConfig(views=active, action_recency=True))
    replay.commit()
    replay.commit()
    event, = replay.next_group()
    example = replay.build(event)
    assert replay.categories == ((2,), (3,))
    assert len(example.current) == 16
    assert example.current[-2:] == (1, 0)
    session, device = example.relations
    assert session.groups[0].scalars[0] == device.groups[0].scalars[0] == 1
    for slot in example.relations:
        assert all(group.scalars[3:] == (0.0,) * 4 for group in slot.groups)
        x = slot.groups[0].rows[0]
        if "S" not in active:
            assert np.all(x[:3] == 0) and slot.groups[0].scalars[2] == 0
        if "T" not in active:
            assert x[3] == 0 and slot.elapsed == (0.0,) * 6 and slot.groups[0].scalars[1] == 0
        if "C" not in active:
            assert np.all(x[4:] == 0) and example.current[4:-2] == (0.0,) * 10
    if active == ("C",):
        # Training role 2, missing and unknown. Department uses the same category policy.
        assert example.current[8:11] == (0, 0, 1)
        assert example.current[11:14] == (0, 1, 0)
    with pytest.raises(ValueError, match="current train"):
        OneHopSampler(replay).plan(event)


def training_fixture():
    return partitions([
        row(0, 0, 0, 0, split="warmup"),
        row(1, 0, 1, 1, split="warmup"),
        row(2, 1, 0, 1, split="warmup"),
        row(3, 1, 1, 2, split="warmup"),
        row(20, 1, 1, 3),
        row(30, 0, 0, 1),
        row(40, 0, 0, 2),
        row(40, 0, 0, 0),
    ])[:2]


@pytest.mark.parametrize("family,field", [("S", "computer"), ("T", "time"), ("C", "action")])
def test_event_alteration_keeps_the_other_fields_and_rebuilds_at_its_anchor(family, field):
    replay = OneHopReplay(*training_fixture(), config=OneHopConfig(views=(family,)))
    prefix = []
    while (group := replay.next_group()) and group[0].time != pd.Timestamp("2010-01-02 00:00:40").value:
        prefix.extend(group)
        replay.commit()
    event = next(e for e in group if e.action == 2)
    sampler = OneHopSampler(replay)
    plan = sampler.plan(event)
    candidate = plan.alteration
    assert plan.family == family and candidate.search.outcome == "accepted"
    altered = candidate.event
    assert altered == replace(event, **{field: getattr(altered, field)})
    assert getattr(event, field) != getattr(altered, field)
    assert candidate.input.visible() != plan.genuine.visible()
    assert candidate.search.attempts <= (1 if family == "C" else 8)
    if family == "C":
        assert altered.action == 3 and candidate.input.relations is plan.genuine.relations
    elif family == "T":
        assert altered.time in {e.time for e in prefix if e.split == "train"}
        assert altered.time < event.time
        assert all(t is None or t < altered.time for block in candidate.input.relations for t in block.latest_times)
    else:
        assert altered.computer in {e.computer for e in prefix}
        assert candidate.input.relations[0].prefix_counts == tuple(map(len, direct_scopes(
            prefix, altered.pair, 0, event.time,
        )))
    assert replay.committed == len(prefix)
    assert replay.next_group() == group
    with pytest.raises(ValueError, match="current train"):
        sampler.plan(altered)


def test_one_family_draw_is_repeatable_and_never_falls_back_after_failure():
    warm, train, _ = partitions([
        row(0, 0, 0, 0, split="warmup"),
        row(1, 0, 0, 2),
        row(2, 0, 1, 1),
    ])
    sampled = []
    for _ in range(2):
        replay = OneHopReplay(warm, train)
        replay.commit()
        event, = replay.next_group()
        sampler = OneHopSampler(replay, config=OneHopSampling(seed=9))
        results = [(p.family, p.alteration.search, p.swap.search)
                   for epoch in range(24) for p in (sampler.plan(event, epoch=epoch),)]
        assert replay.committed == 1
        sampled.append(results)
    assert sampled[0] == sampled[1]
    assert {f for f, _, _ in results} == {"S", "T", "C"}
    for family, event_audit, swap_audit in results:
        if family in ("S", "T"):
            assert event_audit.outcome == "empty_support"
            assert swap_audit.outcome == "event_ineligible"
        else:
            assert event_audit.outcome == "accepted"


def test_time_alteration_rejects_an_endpoint_first_seen_at_the_proposed_time():
    warm, train, _ = partitions([
        row(0, 0, 0, 0, split="warmup"),
        row(1, 0, 1, 2),
        row(2, 0, 1, 3),
    ])
    replay = OneHopReplay(warm, train, config=OneHopConfig(views=("T",)))
    replay.commit()
    replay.commit()
    event, = replay.next_group()
    plan = OneHopSampler(replay).plan(event)
    assert plan.alteration.input is None
    assert plan.alteration.search.outcome == "exhausted"
    assert plan.alteration.search.support == plan.alteration.search.attempts == 1
    assert plan.alteration.search.rejections == (("unseen_endpoint", 1),)
    assert plan.swap.search.outcome == "event_ineligible"
    assert replay.next_group() == (event,)


def test_donor_rejects_size_and_visible_shortcuts_and_replaces_only_other_block():
    warm, train, _ = partitions([
        row(0, 0, 0, 0, split="warmup"),
        row(0, 1, 1, 0, split="warmup"),  # Exactly the same visible session input.
        row(0, 2, 2, 1, split="warmup"),  # Compatible volume but a different action.
        row(0, 3, 3, 2, split="warmup"),  # No session context.
        row(1, 0, 0, 2),
        row(1, 2, 2, 0),  # Same-time session row cannot boost the donor's volume.
    ])

    class OrderedRandom:
        def sample(self, population, k):
            assert list(population) == [0, 1, 2]
            return [2, 0, 1][:k]

    class OrderedDonors(OneHopSampler):
        def _rng(self, event, epoch, stream, slot=None):
            return OrderedRandom() if stream == "donor" else super()._rng(event, epoch, stream, slot)

    config = OneHopConfig(relations=("device", "session"), views=("C",))
    replay = OneHopReplay(warm, train, config=config)
    replay.commit()
    event = next(e for e in replay.next_group() if e.action == 2)
    capped = OrderedDonors(replay, config=OneHopSampling(donor_attempts=2)).plan(event)
    assert capped.alteration.input is not None and capped.swap.input is None
    assert capped.swap.search.outcome == "cap_hit"
    assert dict(capped.swap.search.rejections) == {"signature": 1, "invisible": 1}
    plan = OrderedDonors(replay).plan(event)
    assert plan.swap.donor_pair == (2, 2) and plan.swap.search.attempts == 3
    assert plan.swap.input.current is plan.genuine.current
    own, original = plan.genuine.relations
    assert plan.swap.input.relations[0] is own
    donor = plan.swap.input.relations[1]
    assert donor.name == original.name == "session"
    assert donor.prefix_counts == original.prefix_counts == (1, 0, 0)
    assert donor.visible() != original.visible()
    assert replay.committed == 4
    assert replay.build(event).visible() == plan.genuine.visible()


def test_device_donor_limit_follows_target_relation(monkeypatch):
    rows = [row(0, 1, 1, action, split="warmup") for action in (0, 2)]
    rows += [row(1, 1, 1, action) for action in (0, 2)]
    warm, train, _ = partitions(rows)
    replay = OneHopReplay(warm, train, config=OneHopConfig(views=("C",)))
    replay.commit()
    calls = []
    original = replay.candidates

    def observe(family, event, rng, limit):
        calls.append((family, event.relation, limit))
        return original(family, event, rng, limit)

    monkeypatch.setattr(replay, "candidates", observe)
    for override in (None, 64):
        sampler = OneHopSampler(replay, config=OneHopSampling(device_donor_attempts=override))
        for target in replay.next_group():
            sampler.plan(target, epoch=1)
        assert sorted(calls) == [("donor", 0, 16), ("donor", 1, override or 16)]
        calls.clear()


def test_visible_mean_key_accounts_for_order_proportions_and_fixed_scalars():
    a = np.zeros(8, dtype=np.float32)
    b = np.ones(8, dtype=np.float32)
    original = OneHopGroup(np.stack([a, b]), (1.0, 0.0, 0.0))
    reordered_doubled = OneHopGroup(np.stack([b, a, b, a]), original.scalars)
    other_mix = OneHopGroup(np.stack([b, a, b]), original.scalars)
    assert original.visible() == reordered_doubled.visible()
    assert original.visible() != other_mix.visible()
    assert original.visible() != replace(original, scalars=(1.0, 1.0, 0.0)).visible()


def test_familiar_destination_sampler_uses_strict_prior_relation_and_source():
    warm, train, _ = partitions([
        row(0, 0, 1, 0, split="warmup"), row(1, 0, 2, 2, split="warmup"),
        row(2, 1, 3, 0, split="warmup"), row(3, 0, 1, 0, split="warmup"),
        row(5, 0, 0, 0), row(5, 0, 4, 0), row(5, 1, 2, 2),
    ])
    replay = OneHopReplay(warm, train, config=OneHopConfig(views=("S",)))
    replay._seek(len(warm))
    for event in replay.next_group():
        def alteration(probability):
            sampler = OneHopSampler(replay, config=OneHopSampling(familiar_probability=probability))
            return sampler.plan(event, include_swap=False).alteration

        size, values = replay.candidates("familiar_destination", event, Random(7), 8)
        default = OneHopSampler(replay).plan(event, include_swap=False).alteration
        assert alteration(0).event == default.event
        if event.user == 0:
            assert size == 1 and list(values) == [1]
            assert alteration(1).event == replace(event, computer=1)
            assert alteration(1).destination_route == "familiar"
        else:
            assert size == 0 and list(values) == []
            assert alteration(1).destination_route == "fallback_empty"
            assert alteration(1).event == default.event

"""Independent scan oracles and causal contrast/control fixtures for M5.2."""

from dataclasses import replace
from math import log1p
from random import Random

import numpy as np
import pandas as pd
import pytest

from src.data.features import compute_causal_features
from src.data.schema import CANONICAL_DTYPES
from src.models.contrasts import ContrastSampler, Coverage, SamplerConfig
from src.models.history import HistoryConfig, HistoryReplay, NS, stable_seed
from src.models.history_inputs import VIEWS, FeatureNode, ModelInput

BASE = pd.Timestamp("2010-01-02")


def partitions(rows):
    ordered = sorted(rows, key=lambda row: (row[0], row[3] // 2, row[3], row[6]))
    events = [
        (idx, raw, BASE + pd.Timedelta(seconds=t), user, pc, action // 2,
         action, split, role, department)
        for idx, (t, user, pc, action, split, role, raw, department) in enumerate(ordered)
    ]
    frame = pd.DataFrame(events, columns=list(CANONICAL_DTYPES)).astype(CANONICAL_DTYPES)
    return [frame[frame.split == split] for split in ("warmup", "train", "val")]


def row(t, user, pc, action, *, split="train", role=0, raw=None, department=-1):
    return t, user, pc, action, split, role, raw or f"{t}-{user}-{pc}-{action}", department


def direct_scopes(prefix, pair, relation, cutoff):
    u, v = pair
    eligible = [e for e in prefix if e.time < cutoff and e.relation == relation]
    return [
        [e for e in eligible if e.pair == pair],
        [e for e in eligible if e.user == u and e.computer != v],
        [e for e in eligible if e.computer == v and e.user != u],
    ]


def retained(rows, recent, older, seed):
    end = max(0, len(rows) - recent)
    sample = sorted(rows[:end], key=lambda e: (stable_seed("retention", seed, *e.key), e.event_idx))
    return sorted(rows[end:] + sample[:older], key=lambda e: e.event_idx)


def assert_summary(summary, expected, time, windows, scope, relation):
    assert summary.count == len(expected)
    assert summary.actions == tuple(sum(e.action == a for e in expected)
                                    for a in (2 * relation, 2 * relation + 1))
    assert summary.first == (expected[0].time if expected else None)
    assert summary.last == (expected[-1].time if expected else None)
    counterparts = {e.computer if scope == 1 else e.user for e in expected}
    assert summary.distinct == len(counterparts)
    assert summary.rolling == tuple(sum(e.time >= time - window * NS for e in expected)
                                    for window in windows)


def assert_context(context, prefix, config):
    for i, (scope, expected) in enumerate(zip(context.scopes, direct_scopes(
        prefix, context.source_pair, context.relation, context.cutoff,
    ))):
        assert_summary(scope.summary, expected, context.cutoff, config.windows, i, context.relation)
        assert [r.event for r in scope.records] == retained(
            expected, config.recent, config.older, config.seed,
        )
        for anchor in scope.records:
            event = anchor.event
            scopes = direct_scopes(prefix, event.pair, event.relation, event.time)
            adjacent = sorted(sum(scopes, []), key=lambda e: e.event_idx)
            assert [r.event for r in anchor.children] == retained(
                adjacent, config.child_recent, config.child_older, config.seed,
            )
            for record in (anchor, *anchor.children):
                edge = record.event
                for j, (summary, earlier) in enumerate(zip(record.summaries, direct_scopes(
                    prefix, edge.pair, edge.relation, edge.time,
                ))):
                    assert_summary(summary, earlier, edge.time, config.windows, j, edge.relation)
                assert record.previous == record.summaries[0].last


def test_scoped_replay_matches_independent_scan_and_m4():
    rng = Random(17)
    rows = [row(0, 0, 0, 0, split="warmup"), row(1, 0, 1, 1, split="warmup")]
    rows.extend(row(i // 3 + 2, rng.randrange(3), rng.randrange(4), rng.randrange(4), raw=f"x{i}")
                for i in range(54))
    rows.extend([row(3600, 0, 0, 0), row(3600, 0, 0, 2), row(604802, 0, 0, 3)])
    warm, train, _ = partitions(rows)
    m4 = compute_causal_features(pd.concat((warm, train)))
    config = HistoryConfig(recent=2, older=2, child_recent=1, child_older=2, seed=7)
    history = HistoryReplay(warm, train, config=config)
    prefix = []
    while group := history.next_group():
        before = history.committed
        for event in group:  # One target per chunk, with no commits between reads.
            example = ModelInput.build(history, event)
            for context in (example.own, example.other):
                assert_context(context, prefix, config)
                suffix = "session" if context.relation == 0 else "device"
                for name, summary in zip(("pair", "user", "computer"), context.inclusive_summaries()):
                    original = m4.iloc[event.event_idx]
                    assert original[f"has_prior_{name}_{suffix}"] == summary.available
                    if summary.available:
                        assert original[f"elapsed_{name}_{suffix}_seconds"] == summary.elapsed(event.time)
                    for i, window in enumerate((3600, 86400)):
                        assert original[f"count_{name}_{suffix}_{window}s"] == summary.rolling[i]
            assert history.committed == before
        prefix.extend(group)
        history.commit()
        assert history.committed == len(prefix)
    historical = prefix[-3]
    assert_context(history.context(historical, 0), prefix, config)
    assert history.context(prefix[-1], 0).scopes[0].summary.rolling[0] == 0
    assert history.context(prefix[-1], 0).scopes[0].records
    history.reset()
    assert history.committed == 0


def test_indexed_retention_matches_scan_across_blocks_rewinds_and_exclusions():
    rows = [row(t // 3, 0, t % 3, t % 2, split="warmup") for t in range(900)]
    rows += [row(t, 0, 0, 0) for t in (310, 330)]
    warm, train, _ = partitions(rows)
    config = HistoryConfig(recent=5, older=7, child_recent=2, child_older=2)
    replay = HistoryReplay(warm, train, config=config)
    for _ in range(2):
        replay.reset()
        prefix = []
        while group := replay.next_group():
            if group[0].split == "train":
                event = group[0]
                for source in ((0, 0), (0, 1)):
                    context = replay.context(event, 0, source_pair=source)
                    assert_context(context, prefix, config)
                    assert replay.context(event, 0, source_pair=source, match=context.signature) is context
            prefix.extend(group)
            replay.commit()


def donor_fixture():
    return [
        row(0, 0, 0, 0, split="warmup"),
        row(1, 0, 0, 2, split="warmup"),
        row(2, 1, 1, 1, split="warmup", role=1),
        row(3, 1, 1, 3, split="warmup", role=1),
        row(4, 2, 2, 0, split="warmup"),
        row(5, 2, 2, 3, split="warmup"),
        row(6, 2, 2, 0, role=1),
        row(8, 0, 0, 2),
        row(8, 0, 0, 0),  # Equal-time session row must not appear in the device context.
        row(10, 0, 0, 2, split="val"),
    ]


def test_fixed_input_reuse_preserves_rewound_epoch_plans():
    warmup, train, _ = partitions(donor_fixture())
    replay = HistoryReplay(warmup, train)
    reusable = ContrastSampler(replay, reuse_fixed=True)
    uncached = ContrastSampler(replay)
    for epoch in (1, 2):
        replay.reset()
        while group := replay.next_group():
            if group[0].split == "train":
                for event in group:
                    actual = reusable.event_plan(event, epoch=epoch)
                    expected = uncached.event_plan(event, epoch=epoch)
                    assert actual == expected
                    assert reusable.controls(actual) == uncached.controls(expected)
                    for example in (actual.genuine, *(example for _, example in actual.contrasts)):
                        assert example.comparison_keys(VIEWS, True) == (
                            example.visible(), example.visible(joint=True),
                        )
            replay.commit()
    assert reusable.fixed_hits == len(train)
    replay.reset()
    with pytest.raises(ValueError, match="current train group"):
        reusable.event_plan(actual.genuine.event, epoch=3)


def at(history, second, action):
    cutoff = BASE.value + second * NS
    while group := history.next_group():
        if group[0].time == cutoff:
            return next(event for event in group if event.action == action)
        history.commit()
    raise AssertionError("Fixture target is missing")


def test_matched_donors_whole_slot_and_shuffle_action_reuse():
    warm, train, val = partitions(donor_fixture())
    replay = HistoryReplay(warm, train, val)
    target = at(replay, 8, 2)
    sampler = ContrastSampler(replay, config=SamplerConfig(views=("C",)))
    plan = sampler.event_plan(target, epoch=1)
    controls = sampler.controls(plan)
    assert controls.auxiliary_eligible and controls.shuffle_available
    a, b, same = (candidate.input for candidate in (controls.other_a, controls.other_b, controls.same))
    assert a.event == b.event == same.event == target
    assert a.own is b.own is plan.genuine.own and same.other is plan.genuine.other
    assert a.other.source_pair != b.other.source_pair != target.pair
    assert a.other.signature == b.other.signature == plan.genuine.other.signature
    assert len({x.visible(("C",)) for x in (a, b, plan.genuine)}) == 3
    for changed in (a.other, b.other, same.own):
        for scope in changed.scopes:
            for record in scope.records:
                assert record.event.time < target.time
                assert changed.endpoints(record.event) == target.pair
    shuffled = dict(controls.shuffled_paths)
    assert shuffled["C"].input.other is shuffled["positive"].input.other is a.other
    assert shuffled["C"].input.event.action == 3
    assert sampler.controls(plan) == controls
    assert replay.committed == 7 and replay.next_group()[-1] == target

    coverage = Coverage()
    coverage.record(plan, controls)
    assert sum(n for key, n in coverage.counts.items() if key[-1] == "auxiliary_eligible") == 1
    replay.commit()
    val_target = replay.next_group()[0]
    with pytest.raises(ValueError, match="current train"):
        sampler.event_plan(val_target)
    genuine, replacement = sampler.inference_disruption(val_target)
    assert genuine.event == val_target
    assert replacement.search.outcome in {"accepted", "exhausted"}
    assert replay.committed == 9


def test_event_changes_and_future_rows_do_not_affect_earlier_plan():
    warm, train, val = partitions(donor_fixture() + [row(9, 0, 0, 3)])
    first = HistoryReplay(warm, train, val)
    changed_train = train.copy()
    future = changed_train.timestamp > BASE + pd.Timedelta(seconds=8)
    changed_train.loc[future, "src_id"] += 100
    changed_val = val.assign(src_id=val.src_id + 100)
    second = HistoryReplay(warm, changed_train, changed_val)
    target = at(first, 8, 2)
    assert at(second, 8, 2) == target
    first_sampler, second_sampler = ContrastSampler(first), ContrastSampler(second)
    plan = first_sampler.event_plan(target)
    second_plan = second_sampler.event_plan(target)
    assert plan == second_plan
    assert first_sampler.controls(plan) == second_sampler.controls(second_plan)
    assert tuple(f for f, _ in plan.contrasts) == ("S", "T", "C")
    for family, example in plan.contrasts:
        if family == "S":
            assert example.event.computer != target.computer
            assert first.endpoints_seen(example.event)
        if family == "T":
            assert example.event.time == BASE.value + 6 * NS
            assert first.endpoints_seen(example.event)
        if family == "C":
            assert example.own is plan.genuine.own
        assert example.visible() != plan.genuine.visible()
        assert example.visible(joint=True) != plan.genuine.visible(joint=True)
    assert plan.genuine.visible(("S", "T")) == dict(plan.contrasts)["C"].visible(("S", "T"))
    assert first.committed == second.committed == 7


def test_missing_donor_fails_full_shuffle_without_dropping_event():
    warm, train, _ = partitions([
        row(0, 0, 0, 0, split="warmup"), row(1, 0, 0, 2),
    ])
    history = HistoryReplay(warm, train)
    target = at(history, 1, 2)
    sampler = ContrastSampler(history)
    plan = sampler.event_plan(target)
    controls = sampler.controls(plan)
    assert plan.eligible and tuple(f for f, _ in plan.contrasts) == ("C",)
    assert not controls.auxiliary_eligible and not controls.shuffle_available
    assert controls.other_a.search.outcome == "empty_support"
    assert all(candidate.input is None for _, candidate in controls.shuffled_paths)
    assert history.next_group() == (target,)
    history.commit()
    assert history.committed == 2


def test_empty_history_is_scoreable_and_explicit():
    warm, train, _ = partitions([row(0, 0, 0, 0, split="warmup"), row(1, 1, 1, 2)])
    history = HistoryReplay(warm, train)
    target = at(history, 1, 2)
    sampler = ContrastSampler(history, config=SamplerConfig(views=("T",)))
    plan = sampler.event_plan(target)
    assert not plan.eligible
    controls = sampler.controls(plan)
    assert controls.shuffle_available and not controls.auxiliary_eligible
    assert dict(controls.shuffled_paths)["positive"].input is plan.genuine
    assert all(not scope.summary.available for scope in plan.genuine.own.scopes)


def test_scope_signatures_and_remapped_nonroot_identity():
    warm, train, _ = partitions([
        row(0, 0, 0, 0, split="warmup"),
        row(1, 5, 6, 0, split="warmup"), row(2, 5, 7, 0, split="warmup"),
        row(3, 5, 7, 1, split="warmup"), row(4, 8, 6, 0, split="warmup"),
        row(6, 0, 0, 2),
    ])
    history = HistoryReplay(warm, train)
    target = at(history, 6, 2)
    genuine = history.context(target, 0)
    assert history.context(target, 0, source_pair=(5, 6), match=genuine.signature) is None
    donor = history.context(target, 0, source_pair=(5, 6))
    pair, user, computer = (scope.records[-1].event for scope in donor.scopes)
    assert donor.endpoints(pair) == (0, 0)
    assert donor.endpoints(user) == (0, -8) and donor.endpoints(computer) == (-9, 0)
    assert user.pair == (5, 7)  # Original graph record is untouched.
    assert genuine.scopes[1].records == ()


def test_visibility_counts_multiplicity_and_joint_field_association():
    def node(structure, context):
        return FeatureNode(((structure,), (), (context,)), ((), (), ()), 0, 0, True)

    root = node(0, 0)
    left = replace(root, children=(node(0, 0), node(1, 1)))
    reordered = replace(left, children=left.children[::-1])
    crossed = replace(root, children=(node(0, 1), node(1, 0)))
    repeated = replace(left, children=left.children + (left.children[0],))
    assert left.visible((0, 2)) == reordered.visible((0, 2))
    assert left.visible((0, 2)) != repeated.visible((0, 2))
    assert left.visible((0,)) == crossed.visible((0,))
    assert left.visible((2,)) == crossed.visible((2,))
    assert left.visible((0, 2)) != crossed.visible((0, 2))


def test_replay_rejects_labels_mixed_preparations_gaps_and_uncommitted_cutoffs():
    warm, train, val = partitions(donor_fixture())
    with pytest.raises(ValueError, match="forbidden"):
        HistoryReplay(warm.assign(label=0), train)
    val.attrs["preparation"] = {"dataset": "pilot"}
    with pytest.raises(ValueError, match="Mixed"):
        HistoryReplay(warm, train, val)
    with pytest.raises(ValueError, match="contiguous"):
        HistoryReplay(warm, train.iloc[1:])
    replay = HistoryReplay(warm, train)
    target = replay.next_group()[0]
    with pytest.raises(ValueError, match="uncommitted"):
        replay.context(replace(target, time=target.time + 1), 0)
    with pytest.raises(ValueError, match="current train"):
        ContrastSampler(replay).event_plan(replace(target, split="train"))


def test_shuffle_rebuilds_time_and_rejects_unavailable_endpoint_path():
    warm, train, val = partitions(donor_fixture())
    replay = HistoryReplay(warm, train, val)
    sampler = ContrastSampler(replay)
    plan = sampler.event_plan(at(replay, 8, 2))
    controls = sampler.controls(plan)
    paths = dict(controls.shuffled_paths)
    assert paths["positive"].search.outcome == "accepted"
    assert paths["S"].search.outcome == "exhausted"
    assert paths["S"].input is None and not controls.shuffle_available
    assert paths["T"].search.outcome == "accepted"
    altered = dict(plan.contrasts)["T"]
    shifted = paths["T"].input
    assert shifted.event == altered.event and shifted.own is altered.own
    assert shifted.other.cutoff == altered.event.time < plan.genuine.event.time
    assert shifted.other.signature == altered.other.signature
    assert paths["C"].input.other is paths["positive"].input.other


def test_capped_time_search_and_label_free_collision_audit():
    warm, train, _ = partitions([
        row(0, 0, 0, 0, split="warmup"),
        row(1, 0, 0, 0),
        row(2, 1, 1, 1),
        row(3, 1, 1, 1),
        row(4, 1, 1, 1),
        row(5, 0, 0, 0), row(5, 0, 0, 1),
    ])
    replay = HistoryReplay(warm, train)
    unseen = at(replay, 2, 1)
    config = SamplerConfig(views=("T",), event_attempts=1)
    sampler = ContrastSampler(replay, config=config)
    result = dict(sampler.event_plan(unseen).families)["T"].search
    assert result.outcome == "exhausted" and result.rejections == (("unseen_endpoint", 1),)

    target = at(replay, 4, 1)
    searches = [dict(ContrastSampler(replay, config=replace(config, seed=seed))
                     .event_plan(target).families)["T"] for seed in range(12)]
    assert all(x.search.support == 3 and x.search.attempts == 1 for x in searches)
    assert {x.search.outcome for x in searches} == {"accepted", "cap_hit"}

    target = at(replay, 5, 0)
    sampler = ContrastSampler(replay)
    plan = sampler.event_plan(target)
    assert dict(plan.families)["C"].search.outcome == "accepted"
    with pytest.raises(ValueError, match="target group"):
        sampler.audit_collisions(plan)
    replay.commit()
    assert sampler.audit_collisions(plan)["C"]  # The flip was also a genuine equal-time row.


def test_retention_quotas_can_exclude_available_history():
    warm, train, _ = partitions([row(0, 0, 0, 0, split="warmup"), row(1, 0, 0, 2)])
    replay = HistoryReplay(warm, train, config=HistoryConfig(recent=0, older=0))
    event = at(replay, 1, 2)
    example = ModelInput.build(replay, event)
    scope = example.other.scopes[0]
    assert scope.summary.available and not scope.records
    _, _, _, (_, other) = example.features()
    assert other[0].available and not other[0].children
    assert other[0].summary_fields[0][0] == float(np.float32(log1p(1)))


class FirstCandidates:
    """Enumerate proposal ranks in order so tests can predict every attempt."""

    def sample(self, population, count):
        return list(population[:count])


def test_candidate_support_and_time_rejections_match_direct_scan(monkeypatch):
    warm, train, val = partitions([
        row(0, 0, 0, 0, split="warmup"),
        row(1, 0, 1, 0),
        row(2, 1, 1, 2), row(2, 1, 2, 0),
        row(3, 0, 2, 0),
        row(4, 1, 1, 2), row(4, 2, 3, 0),
        row(5, 2, 4, 1, split="val"),
        row(6, 2, 3, 0, split="val"),
    ])
    replay = HistoryReplay(warm, train, val)
    sampler = ContrastSampler(replay)
    monkeypatch.setattr(sampler, "_rng", lambda *args: FirstCandidates())
    observed = pd.concat((warm, train, val))
    prefix = []
    while group := replay.next_group():
        for event in group:
            earlier = observed[observed.timestamp.array.asi8 < event.time]
            supports = {
                "S": earlier.loc[earlier.dst_id != event.computer, "dst_id"],
                "T": earlier.loc[earlier.split == "train", "timestamp"].array.asi8,
                "donor": [pair for pair in zip(earlier.src_id, earlier.dst_id)
                          if pair != event.pair],
            }
            for family, observations in supports.items():
                expected = list(dict.fromkeys(observations))
                for cap in (2, len(prefix) + 1):
                    size, candidates = replay.candidates(family, event, FirstCandidates(), cap)
                    assert size == len(expected)
                    assert list(candidates) == expected[:cap]

            if event.time == BASE.value + 4 * NS and event.pair == (1, 1):
                plan = sampler.event_plan(event)
                results = dict(plan.families)
                assert results["S"].input.event.pair == (1, 0)
                assert results["T"].input.event.time == BASE.value + 3 * NS
                # The user first appears at second 2, so seconds 1 and 2 both fail.
                assert results["T"].search.rejections == (("unseen_endpoint", 2),)
                assert results["T"].search.attempts == 3
                assert results["C"].input.event.action == 3
                for _, example in plan.contrasts:
                    for context in (example.own, example.other):
                        assert_context(context, prefix, replay.config)
        prefix.extend(group)
        replay.commit()


@pytest.mark.parametrize("cap", [4, 5])
def test_donor_search_matches_hand_enumerated_candidates(monkeypatch, cap):
    warm, train, _ = partitions([
        *(row(t, 0, 0, 0, split="warmup") for t in range(3)),
        row(3, 0, 0, 2, split="warmup"),
        row(4, 1, 1, 3, split="warmup"),
        *(row(t, 2, 2, 0, split="warmup") for t in range(5, 8)),
        *(row(t, 3, 3, 1, split="warmup") for t in range(8, 13)),
        *(row(t, 4, 4, 1, split="warmup") for t in range(13, 18)),
        *(row(t, 5, 5, 0, role=1) for t in range(18, 21)),
        row(21, 0, 0, 2), row(21, 6, 6, 0),
    ])
    replay = HistoryReplay(warm, train)
    target = at(replay, 21, 2)
    sampler = ContrastSampler(replay, config=SamplerConfig(views=("C",), donor_attempts=cap))
    monkeypatch.setattr(sampler, "_rng", lambda *args: FirstCandidates())
    plan = sampler.event_plan(target)
    control = sampler.controls(plan)

    # Ordered pairs 1–5. Pair 1 has no session history. Pair 2 is identical to
    # the genuine slot in C. Pair 3 matches the volume bin and changes the action.
    # Pair 4 is C-equivalent to pair 3. Pair 5 changes the role.
    assert control.other_a.input.other.source_pair == (3, 3)
    assert plan.genuine.other.scopes[0].summary.count == 3
    assert control.other_a.input.other.scopes[0].summary.count == 5
    assert control.other_a.search.support == 5 and control.other_a.search.attempts == 3
    assert dict(control.other_a.search.rejections) == {"signature": 1, "invisible": 1}
    assert control.same.input.own.source_pair == (1, 1)
    assert dict(control.other_b.search.rejections) == {
        "signature": 1, "invisible": 2, "repeated_donor": 1,
    }
    assert control.other_b.search.attempts == cap
    assert control.shuffle_available
    if cap == 4:
        assert control.other_b.search.outcome == "cap_hit"
        assert control.other_b.input is None and not control.auxiliary_eligible
    else:
        assert control.other_b.input.other.source_pair == (5, 5)
        assert control.auxiliary_eligible

"""Verify the proposed R exercise through sampling, scoring, and training accounting."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.models.one_hop import OneHopConfig, OneHopReplay, OneHopSampler
from src.models.one_hop_training import OneHopDetector, OneHopTraining
from tests.test_history_and_contrasts import partitions, row


@pytest.mark.parametrize("relations,action", [(("session", "device"), 2), (("device", "session"), 0)])
def test_swap_only_changes_the_other_scored_block_and_audits_differences(relations, action):
    other_action = 2 - action
    warm, train, val = partitions(
        [row(t, 0, 0, other_action, split="warmup") for t in (0, 2, 4)]
        + [row(t, 1, 1, other_action + 1, split="warmup") for t in (0, 1, 2, 6)]
        + [row(10, 0, 0, action), row(10, 2, 2, action),
           row(11, 0, 0, action, split="val")],
    )
    history = OneHopConfig(relations=relations, views=("T", "C"))
    replay = OneHopReplay(warm, train, val, config=history)
    while replay.next_group()[0].split == "warmup":
        replay.commit()
    original_group = replay.next_group()
    event, cold = original_group
    sampler = OneHopSampler(replay)
    epoch = next(
        (i for i in range(20)
         if all(sampler._rng(target, i, "family").choice(history.views) == "C"
                for target in original_group)), None,
    )
    assert epoch is not None
    plan = sampler.plan(event, epoch=epoch)
    cold_plan = sampler.plan(cold, epoch=epoch)
    assert plan.swap.donor_pair == (1, 1)
    assert cold_plan.swap.search.outcome == "empty_context"
    assert replay.committed == len(warm)
    assert replay.next_group() == original_group
    assert replay.build(event).visible() == plan.genuine.visible()

    scoring = OneHopDetector(training=OneHopTraining(), history=history)
    scorer = scoring._new_model(replay.categories)
    genuine_features, swap_features = scorer.features([plan.genuine, plan.swap.input])
    current = len(plan.genuine.current)
    own = relations.index("device" if action == 2 else "session")
    other = 1 - own
    own_start, other_start = current + own * 63, current + other * 63
    torch.testing.assert_close(genuine_features[:current], swap_features[:current], rtol=0, atol=0)
    torch.testing.assert_close(genuine_features[own_start:own_start + 63],
                               swap_features[own_start:own_start + 63], rtol=0, atol=0)
    assert not torch.equal(genuine_features[other_start:other_start + 63],
                           swap_features[other_start:other_start + 63])
    original_other = plan.genuine.relations[other]
    replacement = plan.swap.input.relations[other]
    assert original_other.prefix_counts == (3, 0, 0)
    assert replacement.prefix_counts == (4, 0, 0)
    assert plan.genuine.relations[own] is plan.swap.input.relations[own]

    # The val event sees the two original committed targets and its own earlier relation counts.
    replay.commit()
    future, = replay.next_group()
    actual = replay.build(future)
    assert actual.relations[own].prefix_counts == (1, 0, 0)
    assert actual.relations[other].prefix_counts == (3, 0, 0)

    # Use a context-only setting so both event examples remain eligible during the real fit.
    fit_history = OneHopConfig(relations=relations, views=("C",))
    trainer = OneHopDetector(history=fit_history)
    trainer.fit(train, warmup=warm)
    stats = trainer.epoch_stats[0]
    assert (stats["event_eligible"], stats["cross_eligible"]) == (2, 1)
    report = stats["cross_audit"][relations[own]]
    assert report["outcomes_by_event_family"] == {"C": {"accepted": 1, "empty_context": 1}}
    assert report["fraction_of_targets"] == report["fraction_of_event_eligible"] == 0.5
    assert report["fraction_of_search_targets"] == 1.0 and report["candidate_attempts"] == 1
    assert report["scored_pairs"] == 1 and np.isfinite(report["mean_genuine_minus_swap_logit"])
    pair = report["accepted_pairs_by_scope"]["pair"]
    assert (pair["occupied_matches"], pair["empty_matches"]) == (1, 0)
    assert pair["prefix_count"]["mean_original"] == 3
    assert pair["retained_count"]["mean_replacement"] == 4
    assert pair["latest_age_seconds"]["mean_original"] == 6
    assert pair["latest_age_seconds"]["mean_replacement"] == 4
    assert pair["latest_age_seconds"]["mean_absolute_gap"] == 2
    empty = report["accepted_pairs_by_scope"]["user_remainder"]
    assert (empty["occupied_matches"], empty["empty_matches"]) == (0, 1)
    assert empty["latest_age_seconds"]["mean_original"] is None
    assert stats["cross_audit"][relations[other]]["fraction_of_targets"] is None


@pytest.mark.parametrize("views,outcome,event_terms", [(("C",), "empty_support", 1),
                                                       (("S",), "event_ineligible", 0)])
def test_absent_swap_contributes_zero_and_preserves_event_eligibility(views, outcome, event_terms):
    warm, train, _ = partitions([row(0, 0, 0, 0, split="warmup"), row(1, 0, 0, 2)])
    detector = OneHopDetector(history=OneHopConfig(views=views))
    detector.fit(train, warmup=warm)
    stats, = detector.epoch_stats
    assert stats["event_eligible"] == event_terms
    assert stats["optimizer_steps"] == event_terms
    assert stats["mean_cross_loss"] == stats["cross_eligible"] == 0
    device = stats["cross_audit"]["device"]
    assert device["outcomes_by_event_family"] == {views[0]: {outcome: 1}}
    assert device["search_targets"] == event_terms and device["candidate_attempts"] == 0
    assert device["fraction_of_targets"] == 0
    assert device["fraction_of_event_eligible"] == (0 if event_terms else None)
    assert device["mean_genuine_minus_swap_logit"] is None

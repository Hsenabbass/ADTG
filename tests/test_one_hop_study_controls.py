"""Control-specific history paths, support matching, and frozen intervention."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.eval.study import match_fits
from src.models.one_hop import OneHopConfig, OneHopReplay, OneHopSampler
from src.models.one_hop_controls import controlled_plan
from src.models.one_hop_training import OneHopDetector
from tests.test_history_and_contrasts import partitions, row


@pytest.fixture
def streams():
    rows = [row(2 * pair, pair, pair, action, split="warmup")
            for pair in range(4) for action in (pair % 2, 2 + pair % 2)]
    second_actions = (0, 1, 1, 0)
    rows += [row(8, pair, pair, action, split="warmup")
             for pair, action_flag in enumerate(second_actions) for action in (action_flag, 2 + action_flag)]
    rows += [row(10, pair, pair, action) for pair in range(4) for action in (0, 2)]
    rows += [row(10, 4, 4, 0)]  # This target has no matching donor.
    rows += [row(11, pair, pair, 3, split="val") for pair in range(1, 5)]
    rows += [row(20, 0, 0, 0, split="val"), row(20, 0, 0, 2, split="val")]
    return partitions(rows)


def test_controls_use_only_allowed_paths_with_genuine_commits(streams):
    warmup, train, val = streams
    replay = OneHopReplay(warmup, train, val, config=OneHopConfig(views=("T", "C")))
    replay._seek(len(warmup))
    event = replay.next_group()[0]
    sampler = OneHopSampler(replay)
    epoch = next(i for i in range(20) if sampler._rng(event, i, "family").choice(("T", "C")) == "C")
    ordinary = sampler.plan(event, epoch=epoch)
    assert ordinary.swap.input is not None

    same, _ = controlled_plan(sampler, ordinary, "same_relation")
    same_support, _ = controlled_plan(sampler, ordinary, "same_support_r_on")
    assert same.alteration is ordinary.alteration and same.genuine is ordinary.genuine
    assert same.swap.input.relations[1] is ordinary.genuine.relations[1]
    assert same.swap.input.relations[0].visible() != ordinary.genuine.relations[0].visible()
    assert same_support.swap is ordinary.swap

    shuffled, paths = controlled_plan(sampler, ordinary, "shuffled")
    shuffle_support, _ = controlled_plan(sampler, ordinary, "shuffle_support_r_on")
    assert shuffle_support == ordinary
    assert {name for name, _ in paths} == {"shuffle_positive", "shuffle_altered"}
    assert shuffled.swap is ordinary.swap
    assert shuffled.genuine.current == ordinary.genuine.current
    assert shuffled.alteration.input.current == ordinary.alteration.input.current
    assert shuffled.genuine.relations[0] is ordinary.genuine.relations[0]
    assert shuffled.alteration.input.relations[0] is ordinary.alteration.input.relations[0]
    assert shuffled.alteration.input.relations[1] is shuffled.genuine.relations[1]
    assert len({example.relations[1].visible()
                for example in (ordinary.genuine, shuffled.genuine, shuffled.swap.input)}) == 3
    assert replay.committed == len(warmup)
    assert replay.build(event).visible() == ordinary.genuine.visible()
    replay.commit()
    first_val = replay.next_group()[0]
    assert replay.build(first_val).relations[1].prefix_counts == (3, 0, 0)


def test_training_pair_restricts_the_same_support_in_both_arms(streams):
    warmup, train, _ = streams
    fits = {}
    for control in ("same_support_r_on", "same_relation", "shuffle_support_r_on", "shuffled"):
        model = OneHopDetector(history=OneHopConfig(views=("C",)), control=control)
        model.fit(train, warmup=warmup)
        fits[control] = {"initial_weights_sha256": model.initial_weights_sha256, "epochs": model.epoch_stats}
    assert match_fits(fits["same_support_r_on"], fits["same_relation"], common_support=True)
    assert match_fits(fits["shuffle_support_r_on"], fits["shuffled"], common_support=True)
    same, = fits["same_relation"]["epochs"]
    shuffled, = fits["shuffled"]["epochs"]
    assert same["event_eligible"] == 9 and same["cross_eligible"] == 8
    assert shuffled["event_eligible"] == shuffled["cross_eligible"] == 8
    assert shuffled["cross_audit"]["session"]["outcomes_by_event_family"]["C"]["common_support_miss"] == 1


def test_inference_disruption_uses_training_donors_and_same_frozen_weights(streams):
    warmup, train, val = streams
    model = OneHopDetector(history=OneHopConfig(views=("T", "C")))
    model.fit(train, warmup=warmup)
    checkpoint = model.checkpoint()
    clean = OneHopDetector.restore(checkpoint)
    disrupted = OneHopDetector.restore(checkpoint)
    for scorer in (clean, disrupted):
        scorer.bind_replay(warmup, train, val)
        if scorer is disrupted:
            scorer.enable_inference_disruption(17)
        scorer.update_state(warmup)
        scorer.update_state(train)
        scorer.score_and_update(val.iloc[:-2])
    event = disrupted.replay.next_group()[0]
    original = clean.replay.build(event)
    alternate = disrupted._inference_input(event)
    assert alternate.current == original.current
    assert alternate.relations[0].visible() == original.relations[0].visible()
    assert alternate.relations[1].visible() != original.relations[1].visible()
    assert all(t is None or t < disrupted.replay.training_end for t in alternate.relations[1].latest_times)
    for scorer in (clean, disrupted):
        assert np.isfinite(scorer.score_and_update(val.iloc[-2:])).all()
        assert scorer.replay.committed == len(warmup) + len(train) + len(val)
        for name, value in scorer.model.state_dict().items():
            torch.testing.assert_close(value, checkpoint["weights"][name], rtol=0, atol=0)
    assert disrupted.disruption_audit.report()["session"]["accepted"] > 0

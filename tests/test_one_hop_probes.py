"""Version 2 controlled dependency probe and integrated replay checks."""

from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.models.one_hop import OneHopConfig, OneHopReplay, OneHopSampler, OneHopSampling
from src.models.one_hop_training import OneHopDetector, OneHopTraining, _paired_sum
from tests.test_history_and_contrasts import partitions, row


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def paired_stream(*, rename=0, ages=(4020, 420)):
    """Open/close order agrees across the two histories on both genuine targets."""
    cutoff = 5400
    observations = []
    for cue in (0, 1):
        user, pc = rename + cue, rename + 10 + cue
        for first_action in (0, 2):
            actions = (first_action + cue, first_action + 1 - cue)
            observations.extend(row(cutoff - age, user, pc, action, split="warmup", department=1)
                                for age, action in zip(ages, actions, strict=True))
        observations.append(row(cutoff, user, pc, 2, department=1))
    # An earlier training timestamp for T, on a pair that cannot supply the matching R history.
    observations.append(row(cutoff - 60, rename + 2, rename + 12, 2, department=1))
    return partitions(observations)[:2]


def paired_inputs(parts, history=OneHopConfig()):
    replay = OneHopReplay(*parts, config=history)
    while replay.next_group()[0].time < parts[1].timestamp.iloc[-1].value:
        replay.commit()
    observed = tuple(replay.build(target) for target in replay.next_group())
    plans = tuple(OneHopSampler(replay).plan(target, epoch=1) for target in replay.next_group())
    return replay, observed, plans


def assert_no_single_history_shortcut(genuine, swapped):
    cases = (*genuine, *swapped)
    assert len({item.visible() for item in cases}) == 4
    assert len({item.current for item in cases}) == 1
    assert Counter((x.current, x.relations[1].visible()) for x in genuine) == Counter(
        (x.current, x.relations[1].visible()) for x in swapped)
    assert Counter(x.relations[0].visible() for x in genuine) == Counter(
        x.relations[0].visible() for x in swapped)

    def without_action(block):
        return (block.prefix_counts, block.latest_times, block.elapsed,
                tuple((group.scalars, tuple(map(tuple, group.rows[:, :4].tolist())),
                       tuple(sorted(map(tuple, group.rows[:, 4:].tolist()))))
                      for group in block.groups))

    assert len({tuple(without_action(block) for block in item.relations) for item in cases}) == 1


def score_logits(model, genuine, swapped):
    with torch.inference_mode():
        return model([*genuine, *swapped])


@pytest.mark.parametrize("seed,epochs", [(42, 1024), (43, 512), (44, 512), (45, 512)])
def test_balanced_pairing_uses_production_training_and_fresh_scores(seed, epochs):
    warm, train = paired_stream()
    replay, genuine, plans = paired_inputs((warm, train))
    swapped = tuple(p.swap.input for p in plans)
    assert all(replacement is not None for replacement in swapped)
    assert_no_single_history_shortcut(genuine, swapped)
    assert replay.committed == len(warm) + 1

    checkpoints = {}
    detector = OneHopDetector(training=OneHopTraining(epochs=epochs, first_target=1),
                             sampling=OneHopSampling(seed=seed))

    def save(epoch, snapshot):
        if epoch in (0, 192, 512, epochs):
            checkpoints[epoch] = snapshot

    detector.fit(train, warmup=warm, selection_hook=save)
    assert all(stats["event_eligible"] == stats["cross_eligible"] == 2 for stats in detector.epoch_stats)

    _, renamed, renamed_plans = paired_inputs(paired_stream(rename=30))
    renamed_swaps = tuple(p.swap.input for p in renamed_plans)
    assert [x.visible() for x in (*genuine, *swapped)] == [
        x.visible() for x in (*renamed, *renamed_swaps)
    ]
    # Rename entities and use two edge ages that were absent in the fitted examples.
    _, new_genuine, new_plans = paired_inputs(paired_stream(rename=30, ages=(4200, 540)))
    new_swapped = tuple(p.swap.input for p in new_plans)
    assert_no_single_history_shortcut(new_genuine, new_swapped)
    assert all(orig.visible() != new.visible() for orig, new in zip(genuine, new_genuine, strict=True))
    for epoch, checkpoint in checkpoints.items():
        fitted = OneHopDetector.restore(checkpoint).model
        final = score_logits(fitted, new_genuine, new_swapped)
        margins = (final[:2] - final[2:]).tolist()
        all_matches_first = min(final[:2]).item() > max(final[2:]).item()
        print(f"Seed {seed}, epoch {epoch}: margins {margins}, "
              f"all matches ranked first {all_matches_first}")
        assert np.isfinite(margins).all()
    assert detector.epoch_stats[-1]["mean_event_loss"] < detector.epoch_stats[0]["mean_event_loss"]

    # Intervene on one branch at a time with the same populated block on all four rows.
    for fixed in (0, 1):
        def fix(inputs):
            return tuple(replace(x, relations=tuple(new_genuine[0].relations[i] if i == fixed else b
                                                     for i, b in enumerate(x.relations)))
                         for x in inputs)

        scores = score_logits(fitted, fix(new_genuine), fix(new_swapped))
        torch.testing.assert_close(scores[:2].sort().values, scores[2:].sort().values, rtol=0, atol=1e-7)


def test_head_learns_balanced_pairing_when_the_encoder_exposes_the_order_cue():
    replay, genuine, plans = paired_inputs(paired_stream())
    swapped = tuple(p.swap.input for p in plans)
    model = OneHopDetector()._new_model(replay.categories)
    model.edge.requires_grad_(False)
    with torch.no_grad():
        for parameter in model.edge.parameters():
            parameter.zero_()
        edge = model.edge[0]
        edge.weight[0, 3] = -8  # Log age.
        edge.weight[0, 4] = edge.weight[0, 6] = 16  # Logon or Connect.
        edge.bias[0] = 3.2 - 16
        model.edge[2].weight[0, 0] = 1
    # Train the actual scoring head on the R penalty while keeping that cue fixed.
    weights = [p for p in model.head.parameters() if p.ndim == 2]
    biases = [p for p in model.head.parameters() if p.ndim == 1]
    optimizer = torch.optim.AdamW(
        [{"params": weights, "weight_decay": 0.0001}, {"params": biases, "weight_decay": 0.0}],
        lr=0.001, foreach=False,
    )
    _, new_genuine, new_plans = paired_inputs(paired_stream(rename=30, ages=(4200, 540)))
    new_swapped = tuple(p.swap.input for p in new_plans)
    initial = score_logits(model, new_genuine, new_swapped)
    for _ in range(192):
        optimizer.zero_grad(set_to_none=True)
        logits = model([*genuine, *swapped])
        (_paired_sum(logits[:2], logits[2:]) / 2).backward()
        torch.nn.utils.clip_grad_norm_(model.head.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    final = score_logits(model, new_genuine, new_swapped)
    margins = (final[:2] - final[2:]).tolist()
    print(f"Fixed cue: margins {(initial[:2] - initial[2:]).tolist()} -> {margins}; "
          f"fresh anomaly scores {torch.sigmoid(-final).tolist()}")
    assert min(final[:2]).item() > max(final[2:]).item()
    assert min(margins) > 0.1


@pytest.mark.parametrize("views", [("S", "C"), ("S", "T")])
def test_masking_age_or_action_makes_paired_orders_indistinguishable(views):
    history = OneHopConfig(views=views)
    replay, genuine, plans = paired_inputs(paired_stream(), history)
    assert genuine[0].visible() == genuine[1].visible()
    assert all(plan.alteration.input is not None for plan in plans)
    assert all(plan.swap.input is None and dict(plan.swap.search.rejections).get("invisible") == 1
               for plan in plans)
    model = OneHopDetector(history=history)._new_model(replay.categories)
    torch.testing.assert_close(*model(genuine).unbind(), rtol=0, atol=1e-7)


def test_action_alteration_can_coincide_with_another_observed_event():
    warm, train, _ = partitions([row(0, 0, 0, 0, split="warmup"),
                                row(2, 0, 0, 2), row(2, 0, 0, 3)])
    replay = OneHopReplay(warm, train, config=OneHopConfig(views=("C",)))
    replay.commit()
    first, second = replay.next_group()
    plan = OneHopSampler(replay).plan(first)
    assert plan.alteration.input.visible() == replay.build(second).visible()
    assert plan.alteration.input.visible() != plan.genuine.visible()
    assert replay.committed == len(warm)
    replay.commit()
    assert replay.observed_collision(plan.alteration.event)
    assert replay.committed == len(warm) + len(train)


def test_oversized_group_keeps_one_prefix_and_one_optimizer_step(monkeypatch):
    warm, train, _ = partitions([row(0, 0, 0, 0, split="warmup")]
                                + [row(2, 0, 0, 0, raw=f"target-{i:03d}") for i in range(257)])
    detector = OneHopDetector(history=OneHopConfig(views=("C",)))
    build = OneHopReplay.build
    seen = []

    def traced(replay, event):
        item = build(replay, event)
        seen.append((replay.committed, item.relations[0].prefix_counts))
        return item

    monkeypatch.setattr(OneHopReplay, "build", traced)
    detector.fit(train, warmup=warm)
    stats, = detector.epoch_stats
    assert seen == [(1, (1, 0, 0))] * 257
    assert (stats["targets"], stats["event_eligible"], stats["optimizer_steps"]) == (257, 257, 1)


def test_frozen_scores_exclude_simultaneous_future_and_evaluator_fields():
    past = [
        row(0, 0, 0, 2, split="warmup"), row(1, 0, 0, 0),
        row(5, 0, 0, 2, split="val"), row(5, 0, 0, 0, split="val", role=99),
        row(6, 0, 0, 3, split="val"),
    ]
    warm, train, base = partitions(past)
    _, _, changed = partitions(past[:3] + [
        row(5, 7, 8, 1, split="val", role=98), row(7, 5, 6, 2, split="val", department=97),
    ])
    detector = OneHopDetector()
    with pytest.raises(ValueError, match="forbidden"):
        detector.fit(train.assign(label=0), warmup=warm)
    detector.fit(train, warmup=warm)
    checkpoint = detector.checkpoint()

    def frozen_scores(frame, groups_separately):
        frozen = OneHopDetector.restore(checkpoint)
        frozen.bind_replay(warm, train, frame)
        frozen.update_state(warm)
        frozen.update_state(train)
        with pytest.raises(ValueError, match="Forbidden evaluator"):
            frozen.score_and_update(frame.assign(label=0))
        assert frozen.replay.committed == len(warm) + len(train)
        if groups_separately:
            return np.concatenate([frozen.score_and_update(g) for _, g in frame.groupby("timestamp")])
        return frozen.score_and_update(frame)

    expected = frozen_scores(base, groups_separately=True)
    np.testing.assert_allclose(expected, frozen_scores(base, groups_separately=False), rtol=0, atol=1e-7)
    np.testing.assert_allclose(expected[1], frozen_scores(changed, groups_separately=False)[1],
                               rtol=0, atol=1e-7)

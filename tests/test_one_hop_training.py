"""Version 2 training and scoring checks against direct calculations and M4 artifacts."""

from dataclasses import replace
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from src.data.pipeline import build_pipeline, sha256
from src.data.loaders import load_annotations
from src.eval.one_hop_runs import fit_prepared, score_prepared
from src.eval.reference_runs import RunLimits
from src.eval.runner import evaluate_predictions
from src.models.one_hop import OneHopConfig, OneHopReplay, OneHopSampler, OneHopSampling
from src.models.one_hop_training import OneHopDetector, OneHopScorer, OneHopTraining, _chunk_losses
from tests.test_data_pipeline import source_root
from tests.test_history_and_contrasts import donor_fixture, partitions, row


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _fit(parts, *, history=OneHopConfig(views=("C",)), **settings):
    detector = OneHopDetector(training=OneHopTraining(**settings), history=history)
    detector.fit(parts[1], warmup=parts[0])
    return detector


def _frozen(detector, parts, **kwargs):
    frozen = OneHopDetector.restore(detector.checkpoint())
    frozen.bind_replay(*parts, **kwargs)
    for prefix in parts[:-1] if not kwargs else parts:
        frozen.update_state(prefix)
    return frozen


def test_group_projection_and_joint_head_against_a_hand_calculation():
    warm, train, _ = partitions([
        row(0, 0, 0, 0, split="warmup"), row(0, 0, 0, 1, split="warmup"),
        row(1, 0, 0, 2),
    ])
    replay = OneHopReplay(warm, train)
    replay.commit()
    example = replay.build(replay.next_group()[0])
    config = OneHopTraining(edge_hidden=1, edge_output=1, score_hidden=1)
    model = OneHopScorer(replay.categories, replay.config.relations, config, 42)
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.edge[0].weight[0, 4] = 2  # Sign-in alone contributes.
        model.edge[2].weight.fill_(3)
        model.edge[2].bias.fill_(1)
        own_start = len(example.current)
        other_start = own_start + 18
        model.head[0].weight[0, own_start] = 2
        model.head[0].weight[0, other_start + 1] = 5
        model.head[2].weight.fill_(1)
    features = model.features([example])[0]
    assert features[own_start] == 4  # Mean of 7 and 1.
    assert features[own_start + 1] == 1
    assert features[other_start] == features[other_start + 1] == 0
    assert model([example]).item() == 8

    # Changing just the device block now makes both branches contribute to the score.
    changed = replace(example, relations=(
        example.relations[0], replace(example.relations[0], name="device"),
    ))
    assert model([changed]).item() == 13


@pytest.mark.parametrize("all_families", [False, True])
def test_chunk_matches_separate_bce_likelihoods_and_gradients(all_families):
    warm, train, _ = partitions(donor_fixture())
    views = ("S", "T", "C") if all_families else ("C",)
    replay = OneHopReplay(warm, train, config=OneHopConfig(views=views))
    sampler = OneHopSampler(replay, config=OneHopSampling(all_event_families=all_families))
    plans = []
    while group := replay.next_group():
        if group[0].split == "train":
            for event in group:
                plan = sampler.plan(event, epoch=1)
                plans.append(plan)
                if all_families:
                    original = OneHopSampler(replay).plan(event, epoch=1)
                    same_family = dict(plan.exercises)[original.family]
                    assert (same_family.event, same_family.search) == (
                        original.alteration.event, original.alteration.search)
                    if original.alteration.input is not None:
                        assert plan.swap.donor_pair == original.swap.donor_pair
                        assert plan.swap.search == original.swap.search
        replay.commit()
    # Mixed eligibility tests both the position mapping and the separate normalizations.
    assert all(plan.alteration.input is not None for plan in plans)
    assert any(plan.swap.input is not None for plan in plans)
    plans[0] = replace(plans[0], swap=replace(plans[0].swap, input=None))
    model = OneHopScorer(replay.categories, replay.config.relations, OneHopTraining(), 42)
    event, cross, _ = _chunk_losses(model, plans)
    bce = torch.nn.functional.binary_cross_entropy_with_logits

    def check_pair(a, b):
        a, b = model([a, b])
        return bce(a, torch.ones_like(a)) + bce(b, torch.zeros_like(b))

    valid = [[alt.input for _, alt in p.exercises if alt.input is not None] for p in plans]
    if all_families:
        assert all({f for f, _ in p.exercises} == set(views) for p in plans)
        assert len({len(alts) for alts in valid}) > 1
    expected_event = torch.stack([torch.stack([check_pair(p.genuine, alt) for alt in alts]).mean()
                                  for p, alts in zip(plans, valid, strict=True)])
    expected_cross = torch.stack([check_pair(p.genuine, p.swap.input) for p in plans
                                  if p.swap.input is not None])
    assert 0 < len(expected_cross) < len(expected_event)
    torch.testing.assert_close(event, expected_event.sum())
    torch.testing.assert_close(cross, expected_cross.sum())
    parameters = tuple(model.parameters())
    actual = torch.autograd.grad(event / len(plans) + cross * (0.5 / len(expected_cross)), parameters)
    expected = torch.autograd.grad(expected_event.mean() + 0.5 * expected_cross.mean(), parameters)
    for a, e in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, e, rtol=2e-5, atol=1e-7)


def test_blocks_include_a_whole_boundary_group_and_chunk_choice_preserves_weights(monkeypatch):
    parts = partitions(donor_fixture() + [row(9, 1, 1, 3)])
    original = OneHopDetector._step
    boundaries = []

    def capture(self, optimizer, plans, n_cross, cross_audit):
        boundaries.append(tuple(plan.event.event_idx for plan in plans))
        return original(self, optimizer, plans, n_cross, cross_audit)

    monkeypatch.setattr(OneHopDetector, "_step", capture)
    one = _fit(parts, epochs=2, block_targets=2, chunk_targets=1)
    several = _fit(parts, epochs=2, block_targets=2, chunk_targets=64)
    assert boundaries == [(6, 7, 8), (9,)] * 4
    assert all(epoch["cross_eligible"] > 0 for epoch in one.epoch_stats)
    for name, weight in one.model.state_dict().items():
        torch.testing.assert_close(weight, several.model.state_dict()[name], rtol=2e-5, atol=3e-6)


def test_training_window_is_causal_and_ineligible_block_skips_optimization():
    parts = partitions(donor_fixture())
    with pytest.raises(ValueError, match="complete timestamp"):
        _fit(parts, first_target=2)
    bounded = _fit(parts, first_target=1, stop_target=3)
    assert bounded.epoch_stats[0]["targets"] == 2
    assert bounded.epoch_stats[0]["cross_eligible"] == 2
    single = partitions([row(0, 0, 0, 0, split="warmup"), row(1, 0, 0, 0),
                         row(2, 0, 0, 0, split="val")])
    detector = _fit(single, history=OneHopConfig(views=("S",)))
    stats = detector.epoch_stats[0]
    assert (stats["empty_blocks"], stats["optimizer_steps"], stats["cross_eligible"]) == (1, 0, 0)
    assert np.isfinite(_frozen(detector, single).score_and_update(single[-1])).all()


def test_controlled_training_learns_and_scoring_matches_one_minus_compatibility():
    rows = [row(0, 0, 0, a, split="warmup") for a in (0, 2)]
    rows += [row(t, 0, 0, a) for t in range(1, 17) for a in (0, 2)]
    rows += [row(17, 0, 0, a, split="val") for a in (0, 2)]
    parts = partitions(rows)
    trainer = _fit(parts, epochs=24, block_targets=4)
    loss = [stats["mean_event_loss"] for stats in trainer.epoch_stats]
    assert loss[-1] < 0.7 * loss[0]
    frozen = _frozen(trainer, parts)
    inputs = [frozen.replay.build(event) for event in frozen.replay.next_group()]
    p = torch.sigmoid(frozen.model(inputs)).detach().numpy()
    scores = frozen.score_and_update(parts[-1])
    assert np.all(p > 0.5)
    np.testing.assert_allclose(scores, 1 - p, atol=1e-7, rtol=0)
    assert not frozen.model.training and not any(p.requires_grad for p in frozen.model.parameters())


def test_bad_scoring_batch_does_not_commit_even_after_an_earlier_group(monkeypatch):
    parts = partitions(donor_fixture() + [row(10, 7, 8, 0, split="val"),
                                         row(11, 0, 0, 2, split="val")])
    frozen = _frozen(_fit(parts, chunk_targets=1), parts)
    start = frozen.replay.committed
    with pytest.raises(ValueError, match="complete"):
        frozen.score_and_update(parts[-1].iloc[:1])
    original = frozen.model.forward
    calls = 0

    def fail_last(inputs):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise FloatingPointError("controlled nonfinite score")
        return original(inputs)

    with monkeypatch.context() as context:
        context.setattr(frozen.model, "forward", fail_last)
        with pytest.raises(FloatingPointError, match="nonfinite"):
            frozen.score_and_update(parts[-1])
    assert calls == 3 and frozen.replay.committed == start
    assert np.isfinite(frozen.score_and_update(parts[-1])).all()


def test_frozen_test_replay_requires_prior_validation_and_rejects_mixed_preparation():
    warm, train, val = partitions(donor_fixture())
    test = val.assign(split="test", event_idx=val.event_idx + 1,
                      timestamp=val.timestamp + pd.Timedelta(seconds=1), raw_id="held-out-fixture")
    test["split"] = test.split.astype("string")
    test["raw_id"] = test.raw_id.astype("string")
    detector = _fit((warm, train, val))
    frozen = OneHopDetector.restore(detector.checkpoint())
    changed = val.copy()
    changed.attrs["preparation"] = {"dataset": "different"}
    with pytest.raises(ValueError, match="Mixed preparation"):
        frozen.bind_replay(warm, train, changed)
    frozen.bind_replay(warm, train, val, test=test)
    frozen.update_state(warm)
    frozen.update_state(train)
    with pytest.raises(ValueError, match="next complete"):
        frozen.score_and_update(test)
    frozen.update_state(val)
    assert np.isfinite(frozen.score_and_update(test)).all()


def test_failed_epoch_cannot_publish_an_epoch_checkpoint(monkeypatch):
    warm, train, _ = partitions(donor_fixture())
    trainer = OneHopDetector()
    snapshots = {}

    def interrupted(*args):
        with torch.no_grad():
            next(trainer.model.parameters()).add_(1)
        raise RuntimeError("interrupted")

    monkeypatch.setattr(trainer, "_fit_epoch", interrupted)
    with pytest.raises(RuntimeError, match="interrupted"):
        trainer.fit(train, warmup=warm, selection_hook=snapshots.__setitem__)
    with pytest.raises(ValueError, match="completed epoch"):
        trainer.checkpoint()
    assert list(snapshots) == [0]
    assert not torch.equal(next(trainer.model.parameters()), snapshots[0]["weights"]["edge.0.weight"])


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple GPU unavailable")
def test_mps_one_hop_training_and_portable_restore():
    warm, train, val = partitions(donor_fixture())
    history = OneHopConfig(views=("C",))
    snapshots = {}
    for device in ("cpu", "mps"):
        trainer = OneHopDetector(history=history, device=device)
        trainer.fit(train, warmup=warm, selection_hook=lambda epoch, snapshot:
                    snapshots.update({(device, epoch): snapshot}))
        assert next(trainer.model.parameters()).device.type == device
        assert trainer.epoch_stats[0]["cross_eligible"] > 0
    for epoch in (0, 1):
        cpu, mps = (snapshots[(device, epoch)]["weights"] for device in ("cpu", "mps"))
        for name, value in cpu.items():
            torch.testing.assert_close(value, mps[name], rtol=2e-5, atol=3e-6)
    scores = []
    for device in ("cpu", "mps"):
        restored = OneHopDetector.restore(snapshots[("mps", 1)], device=device)
        restored.bind_replay(warm, train)
        restored.update_state(warm)
        scores.append(restored.score_and_update(train))
    np.testing.assert_allclose(*scores, rtol=0, atol=3e-6)


def test_prepared_run_scores_match_in_fresh_process(tmp_path, source_root, monkeypatch):
    prepared, trained, scored, fresh = (tmp_path / part for part in ("data", "fit", "scores", "fresh"))
    build_pipeline(source_root, prepared, verify_expected_counts=False)
    limits = RunLimits(90, 4096, 128, 4)
    from src.eval import one_hop_runs

    original = one_hop_runs.load_events
    accessed = []

    def capture(root, split, **kwargs):
        accessed.append(split)
        return original(root, split, **kwargs)

    monkeypatch.setattr(one_hop_runs, "load_events", capture)
    result = fit_prepared(prepared, trained, dataset="pilot", limits=limits)
    assert result["status"] == "complete", result
    assert accessed == ["warmup", "train"]
    checkpoint = trained / "epoch_1.pt"
    assert result["checkpoints"][-1]["sha256"] == sha256(checkpoint)
    first = score_prepared(prepared, scored, checkpoint, dataset="pilot", limits=limits)
    assert first["status"] == "complete", first
    assert first["scored"] == first["target_count"] > 0
    script = [sys.executable, "-B", "-m", "src.eval.one_hop_runs", "score", "--prepared",
              str(prepared), "--checkpoint", str(checkpoint), "--output", str(fresh),
              "--dataset", "pilot", "--threads", "1", "--free-disk-mib", "4"]
    subprocess.run(script, cwd=Path(__file__).resolve().parents[1], check=True, timeout=60)
    expected, actual = (pd.read_parquet(path / first["predictions"]) for path in (scored, fresh))
    np.testing.assert_array_equal(actual.event_idx, expected.event_idx)
    np.testing.assert_allclose(actual.score, expected.score, atol=1e-7, rtol=0)
    events = original(prepared, "val", dataset="pilot")
    annotations = load_annotations(prepared, "val", dataset="pilot")
    metrics = evaluate_predictions(actual, annotations, events)
    assert metrics["run_status"]["valid_for_primary_comparison"]

    wrong = score_prepared(prepared, tmp_path / "failed", trained / "missing.pt", dataset="pilot",
                           limits=limits)
    assert wrong["status"] == "failed" and wrong["scored"] == 0
    failed = pd.read_parquet(tmp_path / "failed" / wrong["predictions"])
    np.testing.assert_array_equal(failed.event_idx, actual.event_idx)
    assert failed.status.eq("error").all()
    assert not evaluate_predictions(failed, annotations, events)["run_status"]["valid_for_primary_comparison"]

"""Verify the Gate E auxiliary controls through the shared trainer and replay."""

import json

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from src.data.pipeline import build_pipeline
from src.eval.reference_runs import (
    RunLimits, evaluate_checkpoint, evaluate_inference_disruption, run_reference,
)
from src.models.contrasts import ContrastSampler
from src.models.history import HistoryReplay
from src.models.history_inputs import ModelInput
from src.models.reference import ReferenceEncoder
from src.models.reference_controls import VARIANTS, ShuffleUnavailable, training_inputs
from src.models.reference_training import ReferenceDetector, ReferenceSchedule
from tests.test_data_pipeline import source_root
from tests.test_history_and_contrasts import at, partitions, row


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def parts():
    # Every pair starts with one observation per relation, so endpoint and
    # time contrasts have several matching donor pairs with distinct content.
    warm = [row(2 * (3 * u + pc) + r, u, pc, 2 * r + ((u + pc) % 2), split="warmup", role=u)
            for u in range(3) for pc in range(3) for r in range(2)]
    rest = [row(30, 0, 0, 2), row(31, 0, 0, 3),
            row(32, 0, 0, 3, split="val"), row(33, 4, 4, 0, split="val")]
    return dict(zip(("warmup", "train", "val"), partitions(warm + rest)))


def _fit(parts, variant, *, initial=None, weight=None, device="cpu", capture=None, chunk_targets=1):
    detector = ReferenceDetector(ReferenceSchedule(1, (1,), chunk_targets=chunk_targets), variant=variant,
                                 aux_weight=weight, device=device)
    detector.fit(parts["train"], warmup=parts["warmup"], selection_hook=capture,
                 initial_checkpoint=initial)
    return detector


def _labels(parts):
    return pd.DataFrame({"event_idx": parts["val"].event_idx, "label": [1, 0]})


def test_all_variants_match_event_plans_steps_capacity_and_initial_weights(parts):
    def save_initial(epoch, checkpoint):
        if epoch == 0:
            initial.update(checkpoint)

    initial = {}
    detectors = {"reference": _fit(parts, "reference", capture=save_initial)}
    for variant in VARIANTS[1:]:
        def assert_initial(epoch, snapshot):
            if epoch == 0:
                for name, parameter in initial["weights"].items():
                    assert torch.equal(parameter, snapshot["weights"][name])
        detectors[variant] = _fit(parts, variant, initial=initial, capture=assert_initial)

    audits = [detector.training_audits[0].summary() for detector in detectors.values()]
    assert len({a["event_plan_sha256"] for a in audits}) == 1
    assert len({a["optimizer_steps_sha256"] for a in audits}) == 1
    assert len({a["common_auxiliary_plan_sha256"] for a in audits[1:]}) == 1
    assert all(a["complete"] and a["targets_committed"] == 2 for a in audits)
    assert all(a["auxiliary_difficulty"][1]["count"] == 2 for a in audits[1:])
    assert len({sum(p.numel() for p in d.model.parameters()) for d in detectors.values()}) == 1
    assert [d.epoch_stats[0]["auxiliary_targets"] for d in detectors.values()] == [0, 2, 2, 2]
    assert [d.epoch_stats[0]["optimizer_steps"] for d in detectors.values()] == [1, 1, 1, 1]
    assert detectors["proposed"].epoch_stats[0]["mean_event_loss"] == pytest.approx(
        detectors["reference"].epoch_stats[0]["mean_event_loss"], abs=1e-6,
    )
    score_changes = {}
    donor_pairs = set()
    for variant, detector in detectors.items():
        frozen = ReferenceDetector.restore(detector.checkpoint())
        assert frozen.variant == variant
        predictions, evaluation = evaluate_checkpoint(detector.checkpoint(), parts, _labels(parts))
        assert evaluation["run_status"]["valid_for_primary_comparison"]
        frozen.bind_replay(parts["warmup"], parts["train"], parts["val"])
        frozen.update_state(parts["warmup"])
        frozen.update_state(parts["train"])
        committed = frozen.replay.committed
        examples = [ModelInput.build(frozen.replay, e) for e in frozen.replay.next_group()]
        _, replacement = ContrastSampler(frozen.replay).inference_disruption(examples[0].event)
        assert replacement.search.outcome == "accepted"
        donor_pairs.add(replacement.input.other.source_pair)
        with torch.inference_mode():
            expected = torch.sigmoid(-frozen.model(examples)).cpu().numpy()
            altered = torch.sigmoid(-frozen.model([replacement.input])).item()
        np.testing.assert_allclose(predictions.score[:1], expected, atol=1e-7)
        score_changes[variant] = altered - float(expected[0])
        assert frozen.replay.committed == committed
    assert len(donor_pairs) == 1
    assert all(np.isfinite(delta) for delta in score_changes.values())
    print(f"Synthetic score changes under one matched replacement {score_changes}")


def test_zero_auxiliary_weight_reproduces_reference_bit_for_bit(parts):
    reference = _fit(parts, "reference")
    for variant in ("proposed", "same_relation"):
        zero = _fit(parts, variant, weight=0)
        for name, parameter in reference.model.state_dict().items():
            assert torch.equal(parameter, zero.model.state_dict()[name])
        assert zero.epoch_stats[0]["auxiliary_targets"] == 0


def test_shuffled_inputs_rebuild_endpoint_and_time_paths(parts):
    replay = HistoryReplay(parts["warmup"], parts["train"])
    target = at(replay, 31, 3)
    sampler = ContrastSampler(replay)
    plan = sampler.event_plan(target, epoch=1)
    controls = sampler.controls(plan)
    altered, pair = training_inputs(plan, controls, "shuffled")
    assert tuple(family for family, _ in plan.contrasts) == ("S", "T", "C")
    assert pair[0] is altered[0] is controls.other_a.input
    assert pair[1] is controls.other_b.input
    assert altered[3].other is altered[0].other
    for shuffled, original in zip(altered, (plan.genuine, *(e for _, e in plan.contrasts))):
        assert shuffled.event == original.event and shuffled.own is original.own
        assert shuffled.other.target_pair == original.event.pair
        assert shuffled.other.cutoff == original.event.time
        assert shuffled.other.source_pair != original.other.source_pair
    assert altered[2].event.time < altered[0].event.time
    assert replay.next_group() == (target,)


@pytest.mark.parametrize("chunk_targets", [1, 2])
def test_proposed_step_matches_direct_two_mean_oracle_with_mixed_eligibility(monkeypatch, chunk_targets):
    # The cold-start target has an event contrast and lacks auxiliary donors.
    warm = [row(2 * (3 * u + pc) + r, u, pc, 2 * r + ((u + pc) % 2), split="warmup", role=u)
            for u in range(3) for pc in range(3) for r in range(2)]
    rows = warm + [row(30, 0, 0, 2), row(31, 4, 4, 0)]
    mix = dict(zip(("warmup", "train", "val"), partitions(rows)))
    stepped_gradients = []
    optimizer_step = torch.optim.AdamW.step

    def capture_step(optimizer, *args, **kwargs):
        stepped_gradients.extend(p.grad.detach().clone() if p.grad is not None else None
                                 for group in optimizer.param_groups for p in group["params"])
        return optimizer_step(optimizer, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", capture_step)
    trained = _fit(mix, "proposed", chunk_targets=chunk_targets)
    stats = trained.epoch_stats[0]
    assert (stats["eligible_targets"], stats["auxiliary_targets"], stats["optimizer_steps"]) == (2, 1, 1)
    replay = HistoryReplay(mix["warmup"], mix["train"])
    at(replay, 30, 2)
    sampler = ContrastSampler(replay)
    manual = ReferenceEncoder(replay.categories, 3)
    event, auxiliary = [], []
    bce = torch.nn.functional.binary_cross_entropy_with_logits

    def loss(positive, negatives):
        p, n = manual([positive]), manual(negatives)
        return bce(p, torch.ones_like(p)) + bce(n, torch.zeros_like(n))

    while group := replay.next_group():
        for target in group:
            plan = sampler.event_plan(target, epoch=1)
            event.append(loss(plan.genuine, [example for _, example in plan.contrasts]))
            control = sampler.controls(plan, shuffle=False)
            if control.auxiliary_eligible:
                auxiliary.append(loss(plan.genuine, [control.other_a.input]))
        replay.commit()
    objective = torch.stack(event).mean() + 0.5 * torch.stack(auxiliary).mean()
    objective.backward()
    torch.nn.utils.clip_grad_norm_(manual.parameters(), 1.0)
    matrices = [p for p in manual.parameters() if p.ndim == 2]
    vectors = [p for p in manual.parameters() if p.ndim != 2]
    assert len(stepped_gradients) == len(matrices) + len(vectors)
    for actual, expected in zip(stepped_gradients, matrices + vectors):
        torch.testing.assert_close(actual, expected.grad, atol=1e-6, rtol=2e-5)


def test_shuffle_aborts_without_fallback_and_keeps_path_evidence():
    warm, train, _ = partitions([row(0, 0, 0, 0, split="warmup"), row(1, 0, 0, 2)])
    shuffled = ReferenceDetector(ReferenceSchedule(1, (1,)), variant="shuffled")
    with pytest.raises(ShuffleUnavailable, match="positive=empty_support"):
        shuffled.fit(train, warmup=warm)
    audit = shuffled.training_audits[0].summary()
    assert not audit["complete"] and audit["targets_committed"] == 0
    assert any(entry["key"][1:] == ("shuffle_positive", "empty_support") and entry["count"] == 1
               for entry in audit["coverage"])
    proposed = _fit({"warmup": warm, "train": train}, "proposed")
    assert proposed.epoch_stats[0]["optimizer_steps"] == 1
    assert proposed.epoch_stats[0]["auxiliary_targets"] == 0
    assert proposed.epoch_stats[0]["mean_auxiliary_loss"] == 0


def test_inference_disruption_is_repeatable_paired_and_commits_original(parts):
    trained = _fit(parts, "proposed")
    checkpoint = trained.checkpoint()
    ordinary, primary = evaluate_checkpoint(checkpoint, parts, _labels(parts), checkpoint_id="fixture")
    preserved = ordinary.copy(deep=True)
    _, paired, metrics, summary = evaluate_inference_disruption(
        checkpoint, parts, _labels(parts), ordinary, primary, checkpoint_id="fixture",
    )
    _, repeated, _, repeated_summary = evaluate_inference_disruption(
        checkpoint, parts, _labels(parts), ordinary, primary, checkpoint_id="fixture",
    )
    pd.testing.assert_frame_equal(ordinary, preserved)
    pd.testing.assert_frame_equal(paired, repeated)
    assert summary == repeated_summary
    assert paired.donor_outcome.tolist() == ["accepted", "empty_context"]
    assert summary["overall"]["coverage"] == 0.5
    assert summary["overall"]["matched"]["targets"] == 1
    assert paired.score_delta.iloc[1] == 0
    assert metrics["run_status"]["valid_for_primary_comparison"]
    assert summary["whole_split_metric_changes"]["ap_overall"]["original"] == primary["metrics"]["ap_overall"]
    with pytest.raises(ValueError, match="different checkpoint"):
        evaluate_inference_disruption(checkpoint, parts, _labels(parts), ordinary, primary,
                                     checkpoint_id="different")
    frozen = ReferenceDetector.restore(checkpoint)
    frozen.bind_replay(parts["warmup"], parts["train"], parts["val"])
    frozen.update_state(parts["warmup"])
    frozen.update_state(parts["train"])
    cursor = frozen.replay.committed
    genuine = frozen.replay.next_group()[0]
    frozen.score_disrupted_and_update(parts["val"].iloc[:1])
    assert frozen.replay.committed == cursor + 1
    next_target = frozen.replay.next_group()[0]
    # The update inserted the observed relation at the observed pair and time.
    own = frozen.replay.context(next_target, genuine.relation, source_pair=genuine.pair)
    assert any(r.event == genuine for r in own.scopes[0].records)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple GPU unavailable")
def test_auxiliary_step_on_apple_gpu(parts):
    cpu = _fit(parts, "proposed")
    gpu = _fit(parts, "proposed", device="mps")
    assert gpu.epoch_stats[0]["auxiliary_targets"] == cpu.epoch_stats[0]["auxiliary_targets"] == 2
    for key in ("mean_event_loss", "mean_auxiliary_loss"):
        assert gpu.epoch_stats[0][key] == pytest.approx(cpu.epoch_stats[0][key], abs=1e-4)


def test_development_run_writes_separate_post_selection_diagnostic(source_root, tmp_path):
    prepared, output = tmp_path / "prepared", tmp_path / "proposed"
    build_pipeline(source_root, prepared, verify_expected_counts=False)
    result = run_reference(
        prepared, output, dataset="pilot", schedule=ReferenceSchedule(1, (1,)),
        limits=RunLimits(90, 4096, 128, 64), variant="proposed", inference_disruption=True,
    )
    assert result["status"] == result["diagnostic_status"] == "completed", result
    ledger = json.loads((output / "validation_ledger.json").read_text())
    assert len(ledger) == 1 and ledger[0]["epoch"] == result["selected_epoch"]
    primary = pd.read_parquet(output / "epoch_1/predictions_proposed_val_seed42.parquet")
    paired = pd.read_parquet(output / "inference_disruption/paired_scores.parquet")
    np.testing.assert_array_equal(paired.original_score, primary.score)
    assert json.loads((output / "training_audit.json").read_text())[0]["complete"]

    failed_output = tmp_path / "shuffled"
    failed = run_reference(prepared, failed_output, dataset="pilot",
                           schedule=ReferenceSchedule(1, (1,)), limits=RunLimits(90, 4096, 128, 64),
                           variant="shuffled")
    assert failed["status"] == "failed" and failed["failure"].startswith("ShuffleUnavailable")
    assert not (failed_output / "validation_ledger.json").exists()
    assert not json.loads((failed_output / "training_audit.json").read_text())[0]["complete"]

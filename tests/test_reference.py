"""M5.3 synthetic checks for the event-only reference and its replay boundary."""

import json
from math import log
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from src.data.pipeline import build_pipeline
from src.eval.reference_runs import RunLimits, _selected_epoch, evaluate_checkpoint, run_reference
from src.models.contrasts import ContrastSampler, SamplerConfig
from src.models.history import HistoryConfig, HistoryReplay
from src.models.history_inputs import ModelInput
from src.models.reference import EncoderConfig, MultiHeadMessage, ReferenceEncoder
from src.models.reference_training import ReferenceDetector, ReferenceSchedule, event_loss_sum
from tests.test_data_pipeline import source_root
from tests.test_history_and_contrasts import at, donor_fixture, partitions, row


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _parts(rows=None):
    return dict(zip(("warmup", "train", "val"), partitions(rows or donor_fixture())))


def _fit(parts, *, epochs=1, chunk=2, block=256, views=("S", "T", "C"), hook=None, device="cpu"):
    detector = ReferenceDetector(
        ReferenceSchedule(epochs, (epochs,), chunk_targets=chunk, block_targets=block),
        history=HistoryConfig(recent=2, older=1, child_recent=1, child_older=1),
        encoder=EncoderConfig(views=views), sampler=SamplerConfig(views=views), device=device,
    )
    detector.fit(parts["train"], warmup=parts["warmup"], selection_hook=hook)
    return detector


def _annotations(parts):
    return pd.DataFrame({"event_idx": parts["val"].event_idx, "label": 0})


def test_attention_matches_hand_calculation_including_empty_and_bias():
    attention = MultiHeadMessage(1, 1)
    with torch.no_grad():
        for layer in (attention.query, attention.key, attention.value, attention.output):
            layer.weight.fill_(1)
        attention.output.bias.fill_(2)
    anchor = torch.ones((3, 1), requires_grad=True)
    nodes = torch.tensor([[[log(3)], [0], [100]]] * 3, requires_grad=True)
    valid = torch.tensor([[True, True, False], [False, False, False], [False, True, False]])
    values = attention(anchor, nodes, valid)
    torch.testing.assert_close(values[:, 0], torch.tensor([2 + 0.75 * log(3), 0, 2]))
    values.sum().backward()
    assert torch.isfinite(nodes.grad).all()
    assert nodes.grad[:, 2].count_nonzero().item() == 0
    assert nodes.grad[1].count_nonzero().item() == 0


def test_event_loss_and_gradient_weight_targets_not_contrast_rows():
    logits = torch.tensor([log(4), -log(4), 0, 0, 0, 9], requires_grad=True)
    loss = event_loss_sum(logits, (1, 2, 0))
    assert loss.item() == pytest.approx(2 * log(1.25) + 2 * log(2))
    loss.backward()
    torch.testing.assert_close(logits.grad, torch.tensor([-0.2, 0.2, -0.5, 0.25, 0.25, 0.0]))
    extremes = torch.tensor([1000.0, -1000.0, -1000.0, 1000.0], requires_grad=True)
    extreme_loss = event_loss_sum(extremes, (1, 1))
    assert extreme_loss.item() == 2000.0
    extreme_loss.backward()
    assert torch.isfinite(extremes.grad).all()
    assert event_loss_sum(torch.tensor([0.0, 1.0]), (0, 0)).item() == 0


def test_reference_head_routes_both_histories_and_masks_inactive_views():
    parts = _parts()
    replay = HistoryReplay(parts["warmup"], parts["train"])
    event = at(replay, 8, 2)
    example = ModelInput.build(replay, event)
    empty_replay = HistoryReplay(parts["warmup"], parts["train"])
    empty = ModelInput.build(empty_replay, empty_replay.next_group()[0])
    config = EncoderConfig(views=("S", "C"))
    model = ReferenceEncoder(replay.categories, 3, config=config)
    seen = []
    handle = model.head[0].register_forward_pre_hook(lambda layer, args: seen.append(args[0]))
    scores = model([example, empty])
    handle.remove()
    head = seen[0]
    assert head.shape == (2, 1430) and scores.shape == (2,)
    assert head[:, 64:128].count_nonzero().item() == 0
    assert head[1, 195:].count_nonzero().item() == 0
    for start in (195, 780):
        assert head[0, start:start + 192].count_nonzero().item() > 0
        assert head[0, start + 192:start + 384].count_nonzero().item() == 0
    assert head[0, -1].item() == 1
    gradient = torch.autograd.grad(scores.sum(), head)[0]
    assert gradient[0, 195:771].count_nonzero().item() > 0
    assert gradient[0, 780:1356].count_nonzero().item() > 0
    assert gradient[0, 1365:1429].count_nonzero().item() > 0


def test_chunking_keeps_whole_group_updates_and_epoch_prefix():
    parts = _parts()
    first = _fit(parts, epochs=2, chunk=1, block=1)
    second = _fit(parts, epochs=2, chunk=2, block=1)
    # Training has one single target group followed by two simultaneous targets.
    for a, b in zip(first.epoch_stats, second.epoch_stats):
        assert a["optimizer_steps"] == b["optimizer_steps"] == 2
        assert a["targets"] == b["targets"] == 3
        assert a["mean_event_loss"] == pytest.approx(b["mean_event_loss"], abs=2e-6)
    for name, parameter in first.model.state_dict().items():
        torch.testing.assert_close(parameter, second.model.state_dict()[name], atol=3e-6, rtol=2e-5)


def test_no_event_contrast_advances_history_without_optimizer_step():
    parts = _parts([row(0, 0, 0, 0, split="warmup"), row(1, 1, 1, 2)])
    checkpoints = {}
    detector = _fit(parts, views=("T",), hook=lambda epoch, state: checkpoints.update({epoch: state}))
    assert detector.epoch_stats[0]["optimizer_steps"] == 0
    assert detector.epoch_stats[0]["empty_blocks"] == 1
    assert detector.epoch_stats[0]["eligible_targets"] == 0
    assert detector.epoch_stats[0]["mean_event_loss"] is None
    for key in checkpoints[0]["weights"]:
        assert torch.equal(checkpoints[0]["weights"][key], checkpoints[1]["weights"][key])


def test_block_step_matches_single_mean_over_eligible_targets():
    parts = _parts()
    trained = _fit(parts, views=("T",), chunk=1)
    stats = trained.epoch_stats[0]
    assert (stats["targets"], stats["eligible_targets"], stats["optimizer_steps"]) == (3, 2, 1)
    replay = HistoryReplay(parts["warmup"], parts["train"], config=trained.history_config)
    sampler = ContrastSampler(replay, config=trained.sampler_config)
    manual = ReferenceEncoder(replay.categories, 3, config=trained.encoder_config)
    losses = []
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    while group := replay.next_group():
        for event in group:
            if event.split == "train":
                plan = sampler.event_plan(event, epoch=1)
                if plan.eligible:
                    positive = manual([plan.genuine])
                    negatives = manual([example for _, example in plan.contrasts])
                    losses.append(bce(positive, torch.ones_like(positive))
                                  + bce(negatives, torch.zeros_like(negatives)))
        replay.commit()
    torch.stack(losses).mean().backward()
    torch.nn.utils.clip_grad_norm_(manual.parameters(), 1.0)
    matrices = [p for p in manual.parameters() if p.ndim == 2]
    vectors = [p for p in manual.parameters() if p.ndim != 2]
    optimizer = torch.optim.AdamW([{"params": matrices, "weight_decay": 0.0001},
                                   {"params": vectors, "weight_decay": 0.0}], lr=0.001)
    optimizer.step()
    for name, parameter in manual.state_dict().items():
        torch.testing.assert_close(parameter, trained.model.state_dict()[name], atol=3e-6, rtol=2e-5)


def test_reference_learns_action_fixture_and_isolates_checkpoint_evaluation():
    parts = _parts(
        [row(0, 0, 0, 0, split="warmup"), row(0, 0, 0, 2, split="warmup")]
        + [row(t, 0, 0, a) for t in range(1, 9) for a in (0, 2)]
        + [row(9, 0, 0, a, split="val") for a in (0, 2)],
    )
    snapshots = {}
    trainer = _fit(parts, epochs=5, block=4, views=("C",),
                   hook=lambda epoch, snapshot: snapshots.update({epoch: snapshot}))
    losses = [stats["mean_event_loss"] for stats in trainer.epoch_stats]
    assert losses[-1] < 0.75 * losses[0]
    scores, result = evaluate_checkpoint(snapshots[5], parts, _annotations(parts))
    assert result["run_status"]["valid_for_primary_comparison"]
    assert result["metrics"]["ap_overall"] is None
    assert result["metrics"]["auroc_overall"] is None
    assert np.isfinite(scores.score).all()
    assert trainer.replay is None
    frozen = ReferenceDetector.restore(snapshots[5])
    assert not frozen.model.training and not any(p.requires_grad for p in frozen.model.parameters())
    for key, parameter in trainer.model.state_dict().items():
        assert torch.equal(parameter, snapshots[5]["weights"][key])
    changed = {**parts, "val": parts["val"].copy()}
    changed["val"].attrs["preparation"] = {"dataset": "different"}
    with pytest.raises(ValueError, match="Mixed preparation"):
        frozen.bind_replay(changed["warmup"], changed["train"], changed["val"])
    frozen.bind_replay(parts["warmup"], parts["train"], parts["val"])
    frozen.update_state(parts["warmup"])
    frozen.update_state(parts["train"])
    with pytest.raises(ValueError, match="complete"):
        frozen.score_and_update(parts["val"].iloc[:1])
    np.testing.assert_allclose(frozen.score_and_update(parts["val"]), scores.score, atol=1e-7)


def test_checkpoint_failure_preserves_prior_scores_and_remaining_event_ids(monkeypatch):
    parts = _parts(donor_fixture() + [row(11, 0, 0, 3, split="val")])
    detector = _fit(parts, chunk=1)
    original = ReferenceEncoder.forward
    calls = 0

    def nonfinite_second(model, examples):
        nonlocal calls
        calls += 1
        logits = original(model, examples)
        return logits if calls == 1 else torch.full_like(logits, float("inf"))

    monkeypatch.setattr(ReferenceEncoder, "forward", nonfinite_second)
    pred, result = evaluate_checkpoint(detector.checkpoint(), parts, _annotations(parts))
    assert pred.event_idx.tolist() == parts["val"].event_idx.tolist()
    assert pred.status.tolist() == ["ok", "error"]
    assert "nonfinite" in pred.error_reason.iloc[-1]
    assert not result["run_status"]["valid_for_primary_comparison"]
    assert result["metrics"]["ap_overall"] is None


def test_frozen_scoring_batches_groups_and_restores_cursor_on_failure(monkeypatch):
    parts = _parts(donor_fixture() + [row(11, 0, 0, 3, split="val")])
    frozen = ReferenceDetector.restore(_fit(parts, chunk=2).checkpoint())
    frozen.bind_replay(parts["warmup"], parts["train"], parts["val"])
    frozen.update_state(parts["warmup"])
    frozen.update_state(parts["train"])
    start = frozen.replay.committed
    original = frozen.model.forward
    calls = []

    def fail(examples):
        calls.append(len(examples))
        raise FloatingPointError("fixture failure")

    with monkeypatch.context() as patch:
        patch.setattr(frozen.model, "forward", fail)
        with pytest.raises(FloatingPointError, match="fixture failure"):
            frozen.score_and_update(parts["val"])
    assert calls == [2]
    assert frozen.replay.committed == start
    scores = frozen.score_and_update(parts["val"])
    frozen.reset_state()
    frozen.update_state(parts["warmup"])
    frozen.update_state(parts["train"])
    single = [frozen.score_and_update(parts["val"].iloc[i:i + 1])[0]
              for i in range(len(parts["val"]))]
    np.testing.assert_allclose(scores, single, rtol=1e-5, atol=1e-6)
    assert frozen.model.forward == original


def test_selection_uses_complete_both_class_candidates_and_earliest_tie():
    ledger = [
        {"epoch": 1, "status": "completed", "both_classes": True, "ap": 0.4},
        {"epoch": 2, "status": "completed", "both_classes": True, "ap": 0.4},
        {"epoch": 3, "status": "failed", "both_classes": True, "ap": 0.9},
        {"epoch": 4, "status": "completed", "both_classes": False, "ap": 1.0},
    ]
    assert _selected_epoch("full", ledger) == 1
    assert _selected_epoch("full", ledger[2:]) is None
    assert _selected_epoch("pilot", ledger[2:]) == 4


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple GPU unavailable")
def test_cpu_and_mps_fixture_logits_gradients_and_checkpoint_scores():
    parts = _parts()
    replay = HistoryReplay(parts["warmup"], parts["train"])
    example = ModelInput.build(replay, at(replay, 8, 2))
    cpu = ReferenceEncoder(replay.categories, 3)
    mps = ReferenceEncoder(replay.categories, 3).to("mps")
    cpu_logits, mps_logits = cpu([example]), mps([example])
    torch.testing.assert_close(cpu_logits, mps_logits.cpu(), rtol=1e-4, atol=1e-5)
    cpu_logits.sum().backward()
    mps_logits.sum().backward()
    for a, b in zip(cpu.parameters(), mps.parameters()):
        if a.grad is None:
            assert b.grad is None
        else:
            torch.testing.assert_close(a.grad, b.grad.cpu(), rtol=5e-4, atol=3e-5)
    fitted = _fit(parts)
    cpu_predictions, _ = evaluate_checkpoint(fitted.checkpoint(), parts, _annotations(parts))
    gpu_predictions, _ = evaluate_checkpoint(fitted.checkpoint(), parts, _annotations(parts), device="mps")
    np.testing.assert_allclose(cpu_predictions.score, gpu_predictions.score, rtol=1e-4, atol=1e-5)
    trained_on_gpu = _fit(parts, device="mps")
    assert trained_on_gpu.epoch_stats[0]["optimizer_steps"] == 1
    assert all(torch.isfinite(value).all() for value in trained_on_gpu.checkpoint()["weights"].values())


def test_manifest_pilot_artifacts_and_fresh_process_reload(source_root, tmp_path, monkeypatch):
    root, output = tmp_path / "prepared", tmp_path / "reference"
    build_pipeline(source_root, root, verify_expected_counts=False)
    result = run_reference(root, output, dataset="pilot", schedule=ReferenceSchedule(1, (1,)),
                           limits=RunLimits(90, 4096, 128, 64))
    assert result["status"] == "completed", result
    assert result["selected_epoch"] == 1 and not result["valid_for_primary_comparison"]
    ledger = json.loads((output / "validation_ledger.json").read_text())
    assert len(ledger) == 1 and ledger[0]["ap"] is None
    artifact = json.loads((output / "epoch_1/evaluation_reference_val_seed42.json").read_text())
    assert artifact["checkpoint_id"] == ledger[0]["checkpoint_sha256"]
    assert artifact["resources"]["environment"]["precision_mode"] == "float32"
    assert artifact["resources"]["sampled_peak_process_ram_mb"] > 0
    assert (output / "initial.pt").is_file()
    script = """
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from src.data.loaders import load_annotations, load_development
from src.eval.reference_runs import evaluate_checkpoint
torch.set_num_threads(1)
root, output = map(Path, sys.argv[1:])
checkpoint = torch.load(output / "epoch_1.pt", weights_only=True, map_location="cpu")
pred, result = evaluate_checkpoint(checkpoint, load_development(root, dataset="pilot"),
                                   load_annotations(root, "val", dataset="pilot"))
expected = pd.read_parquet(output / "epoch_1/predictions_reference_val_seed42.parquet")
np.testing.assert_array_equal(pred.event_idx, expected.event_idx)
np.testing.assert_allclose(pred.score, expected.score, rtol=0, atol=1e-7)
assert result["run_status"]["valid_for_primary_comparison"]
"""
    subprocess.run([sys.executable, "-B", "-c", script, str(root), str(output)], check=True,
                   cwd=Path(__file__).resolve().parents[1], timeout=60)

    def timed_out(*args):
        raise TimeoutError("Controlled timeout after the initial checkpoint")

    monkeypatch.setattr(ReferenceDetector, "_fit_epoch", timed_out)
    failed_output = tmp_path / "timed_out_reference"
    failed = run_reference(root, failed_output, dataset="pilot",
                           schedule=ReferenceSchedule(1, (1,)),
                           limits=RunLimits(90, 4096, 128, 64))
    assert failed["status"] == "failed" and failed["failure"].startswith("TimeoutError")
    assert not (failed_output / "validation_ledger.json").exists()
    failed_predictions = pd.read_parquet(
        failed_output / "failed/predictions_reference_val_seed42.parquet",
    )
    expected = pd.read_parquet(output / "epoch_1/predictions_reference_val_seed42.parquet")
    assert failed_predictions.event_idx.tolist() == expected.event_idx.tolist()
    assert failed_predictions.status.eq("error").all()

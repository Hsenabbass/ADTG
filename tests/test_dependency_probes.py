"""Integrated Gate E checks and synthetic S/T/C/R dependency probes."""

from collections import Counter
from dataclasses import replace
from itertools import product

import numpy as np
import pandas as pd
import pytest

from src.eval.dependency_probes import ProbeFlags, ProbeTables, lag_bin, taxonomy_flags
from src.models.history import NS, Event, HistoryReplay
from tests.test_history_and_contrasts import FirstCandidates, partitions, row

MONDAY = pd.Timestamp("2010-01-04 09:00").value
GROUP = (1, 0, 0)
BITS = list(product((False, True), repeat=4))


def event(index, time, action, *, user=0, pc=0, role=0, department=0):
    return Event(index, f"probe-{index}", time, user, pc, action // 2, action,
                 "train", role, department)


def tables():
    return ProbeTables(
        hours={(0, 1): {9: 1000}},
        actions={GROUP: {2: 50, 3: 950}},
        actions_with_other_context={GROUP: {2: 50, 3: 950}},
        actions_by_alignment={
            (GROUP, 0, 0): {2: 40},
            (GROUP, 1, 0): {3: 900},
            (GROUP, 1, 1): {2: 10, 3: 50},
        },
    )


def taxonomy_fixture(structure, timing, context, relation):
    cutoff = MONDAY + int(timing) * 3600 * NS
    # The uncommon action is Connect. Use the other action for the C-clear case.
    action = 2 if context else 3
    latest = int(context == relation)
    rows = [
        event(0, cutoff - 1800 * NS, 2, pc=1),
        event(1, cutoff - 1200 * NS, 3, user=1),
        event(2, cutoff - 900 * NS, 1 - latest),
        event(3, cutoff - 600 * NS, 2, user=int(structure)),
        event(4, cutoff - 300 * NS, latest),
    ]
    return event(5, cutoff, action), rows


@pytest.mark.parametrize("flags", BITS, ids=["".join(str(int(b)) for b in flags) for flags in BITS])
def test_taxonomy_flags_have_16_defined_fixture_witnesses(flags):
    target, rows = taxonomy_fixture(*flags)
    assert taxonomy_flags(target, rows, tables()) == ProbeFlags(*flags)


def test_taxonomy_single_relation_edit_and_coupled_time_edit():
    clear, aligned = taxonomy_fixture(False, False, True, False)
    flagged, disrupted = taxonomy_fixture(False, False, True, True)
    assert clear == flagged
    assert Counter(row.action for row in aligned) == Counter(row.action for row in disrupted)
    assert [row.time for row in aligned] == [row.time for row in disrupted]
    reference = tables()
    marginals = Counter()
    for outcomes in reference.actions_by_alignment.values():
        marginals.update(outcomes)
    assert marginals == reference.actions_with_other_context[GROUP]
    assert taxonomy_flags(clear, aligned, tables()) == ProbeFlags(False, False, True, False)
    assert taxonomy_flags(flagged, disrupted, tables()) == ProbeFlags(False, False, True, True)

    delayed = replace(flagged, time=flagged.time + 3600 * NS)
    assert taxonomy_flags(delayed, disrupted, tables()) == ProbeFlags(False, True, True, False)


def test_taxonomy_unknowns_strict_boundary_ties_and_support():
    target, rows = taxonomy_fixture(False, False, True, True)
    reference = tables()
    # A different action at the target timestamp cannot replace the earlier action.
    same_time = event(6, target.time, 0)
    assert taxonomy_flags(target, [*rows, same_time], reference).R is True
    conflict = replace(same_time, time=rows[-1].time)
    assert taxonomy_flags(target, [*rows, conflict], reference).R is None
    assert taxonomy_flags(target, [row for row in rows if row.relation == 1], reference).R is None
    assert taxonomy_flags(target, [], reference).S is None
    missing = taxonomy_flags(replace(target, department=-1), rows, reference)
    assert (missing.C, missing.R) == (None, None)
    low = ProbeTables(hours={(0, 1): {9: 31}}, actions={GROUP: {2: 31}},
                      actions_with_other_context=reference.actions_with_other_context,
                      actions_by_alignment={(GROUP, 1, 0): {3: 31}})
    flags = taxonomy_flags(target, rows, low)
    assert (flags.T, flags.C, flags.R) == (None, None, None)
    assert lag_bin(3600 * NS) == 0 and lag_bin(3600 * NS + 1) == 1
    assert lag_bin(86400 * NS) == 1 and lag_bin(86400 * NS + 1) == 2


@pytest.fixture
def torch_cpu():
    torch = pytest.importorskip("torch")
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield torch
    torch.set_num_threads(previous)


def balanced_inputs(*, rename=0, clock_shift=0):
    """Four cases with fixed marginal action, time and history distributions."""
    from src.models.history_inputs import ModelInput

    rows = []
    for order, actions in enumerate(((0, 1), (1, 0))):
        user, pc = rename + order, rename + 10 + order
        rows.extend(row(clock_shift + t, user, pc, a, split="warmup", department=0)
                    for t, a in zip((10, 15, 20, 25), (2, 3, *actions)))
        rows.extend(row(clock_shift + 30, user, pc, a, department=0) for a in (2, 3))
    warm, train, _ = partitions(rows)
    replay = HistoryReplay(warm, train)
    while replay.next_group()[0].split == "warmup":
        replay.commit()
    cases = []
    for target in replay.next_group():
        order = target.user - rename
        if target.action != 3 - order:
            continue
        genuine = ModelInput.build(replay, target)
        other_order = 1 - order
        donor = (rename + other_order, rename + 10 + other_order)
        disrupted = genuine.replace_context("other", replay.context(target, 0, source_pair=donor))
        cases.extend((genuine, disrupted))
    return replay, cases


def test_controlled_dependency_learns_with_matched_marginals(torch_cpu):
    from src.models.reference import ReferenceEncoder
    from src.models.reference_training import _optimizer, event_loss_sum

    torch = torch_cpu
    replay, cases = balanced_inputs()
    cursor = replay.committed
    views = ("S", "T", "C")
    inputs = [example.features() for example in cases]
    base = [(current, mask, rel, own) for current, mask, rel, (own, _) in inputs]
    other = [history[1] for _, _, _, history in inputs]
    assert base[0] == base[1] and base[2] == base[3]
    assert other[0] == other[3] and other[1] == other[2] and other[0] != other[1]
    assert len({example.visible(views) for example in cases}) == 4
    assert all(example.own is cases[i - 1].own for i, example in enumerate(cases) if i % 2)

    # Match exact scope volumes, record count, timing and attributes across orders.
    def shortcut_profile(example):
        return tuple(
            (scope.summary.count, scope.summary.rolling,
             tuple((record.event.time, record.event.role, record.event.department)
                   for record in scope.records))
            for history in (example.own, example.other) for scope in history.scopes
        )

    assert len({shortcut_profile(example) for example in cases}) == 1
    model = ReferenceEncoder(replay.categories, 3, seed=42)
    roots = []
    hook = model.views[2].root.register_forward_hook(lambda _layer, _args, result: roots.append(result))
    logit = model(cases[:1])
    hook.remove()
    root_grad = torch.autograd.grad(logit.sum(), roots[0])[0]
    assert root_grad[0].abs().sum() > 0 and root_grad[3].abs().sum() > 0
    assert root_grad[[1, 2, 4, 5]].count_nonzero() == 0
    optimizer = _optimizer(model)

    with torch.no_grad():
        initial_logits = model(cases)
        initial_loss = event_loss_sum(initial_logits, (1, 1)).item() / 2
    for _ in range(96):
        optimizer.zero_grad(set_to_none=True)
        loss = event_loss_sum(model(cases), (1, 1)) / 2
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()

    # Renamed endpoints exercise the same pairing on a separate observed prefix.
    _, renamed = balanced_inputs(rename=100)
    assert [x.visible(views) for x in renamed] == [x.visible(views) for x in cases]
    with torch.inference_mode():
        logits = model(renamed)
        final_loss = event_loss_sum(logits, (1, 1)).item() / 2
        initial_margins = (initial_logits[::2] - initial_logits[1::2]).tolist()
        margins = (logits[::2] - logits[1::2]).tolist()
    print(f"Balanced dependency loss {initial_loss:.6f} -> {final_loss:.6f}; "
          f"logit margins {initial_margins} -> {margins}")
    assert final_loss < initial_loss / 2
    assert min(margins) > 1.0
    assert replay.committed == cursor


def test_view_masks_exclude_explicit_time_and_action_fields(torch_cpu):
    from src.models.reference import EncoderConfig, ReferenceEncoder

    torch = torch_cpu
    replay, cases = balanced_inputs()
    _, shifted = balanced_inputs(clock_shift=3600)
    assert cases[0].visible(("S", "C")) == shifted[0].visible(("S", "C"))
    assert cases[0].visible() != shifted[0].visible()
    original = cases[0]
    changed = replace(original, event=replace(original.event, action=5 - original.event.action))
    assert original.visible(("S", "T")) == changed.visible(("S", "T"))
    assert original.visible() != changed.visible()
    with torch.inference_mode():
        for views, pair in ((("S", "C"), (cases[0], shifted[0])),
                            (("S", "T"), (original, changed))):
            scores = ReferenceEncoder(replay.categories, 3, config=EncoderConfig(views=views))(pair)
            torch.testing.assert_close(scores[0], scores[1], atol=1e-7, rtol=0)


def test_shortcut_audit_reports_residual_differences_and_observed_collision(monkeypatch):
    from src.models.contrasts import ContrastSampler, Coverage, SamplerConfig

    warm, train, _ = partitions(
        [row(0, 0, 0, 0, split="warmup", department=0),
         row(1, 0, 0, 2, split="warmup", department=0),
         row(2, 1, 1, 0, split="warmup"), row(3, 1, 1, 0, split="warmup"),
         row(10, 0, 0, 2, department=0), row(10, 0, 0, 3, department=0)]
    )
    replay = HistoryReplay(warm, train)
    while replay.next_group()[0].split == "warmup":
        replay.commit()
    sampler = ContrastSampler(replay, config=SamplerConfig(views=("C",)))
    monkeypatch.setattr(sampler, "_rng", lambda *args: FirstCandidates())
    plan = sampler.event_plan(replay.next_group()[0])
    controls = sampler.controls(plan, shuffle=False)
    assert plan.genuine.other.signature == controls.other_a.input.other.signature
    assert not controls.auxiliary_eligible
    replay.commit()
    coverage = Coverage()
    coverage.record(plan, controls, collisions=sampler.audit_collisions(plan))
    available = ((True, True), (False, False), (False, False))
    group = "train", 1, (available, available)
    assert coverage.counts[group, "event_C", "observed_collision"] == 1
    assert coverage.counts[group, "auxiliary_eligible"] == 0
    source = group, "other_a", "original", 0
    donor = group, "other_a", "replacement", 0
    for metric, expected in (("prefix_records", (1, 2)), ("retained_records", (1, 2)),
                             ("last_age_ns", (10 * NS, 7 * NS)), ("department_missing", (0, 2))):
        assert (coverage.counts[*source, metric], coverage.counts[*donor, metric]) == expected


def test_oversized_group_advances_once_and_uses_the_same_prefix(torch_cpu, monkeypatch):
    from src.models.contrasts import SamplerConfig
    from src.models.reference import EncoderConfig, ReferenceEncoder
    from src.models.reference_training import ReferenceDetector, ReferenceSchedule

    warm, train, _ = partitions(
        [row(0, 0, 0, 0, split="warmup"), row(1, 0, 0, 2)]
        + [row(2, 0, 0, 2, raw=f"big-{i:03}") for i in range(257)]
    )
    trainer = ReferenceDetector(ReferenceSchedule(1, (1,)), encoder=EncoderConfig(views=("C",)),
                                sampler=SamplerConfig(views=("C",)))
    original = ReferenceEncoder.forward
    snapshots = []

    def checked_forward(model, inputs):
        if inputs[0].event.time == train.timestamp.iloc[-1].value:
            snapshots.append(len(inputs))
            assert all(example.own.scopes[0].summary.count == 1 for example in inputs)
        return original(model, inputs)

    monkeypatch.setattr(ReferenceEncoder, "forward", checked_forward)
    trainer.fit(train, warmup=warm)
    assert snapshots == [64] * 8 + [2]
    assert trainer.epoch_stats[0]["optimizer_steps"] == 2
    assert trainer.training_audits[0].summary()["targets_committed"] == 258


def test_artificial_final_test_requires_genuine_validation_prefix(torch_cpu):
    from src.eval.runner import run_detector_evaluation
    from src.models.history_inputs import ModelInput
    from src.models.reference_training import ReferenceDetector, ReferenceSchedule

    torch = torch_cpu
    rows = [row(0, 0, 0, 0, split="warmup"), row(10, 0, 0, 3),
            row(20, 0, 0, 1, split="val"), row(30, 0, 0, 2, split="val"),
            row(40, 0, 0, 0, split="val"), row(40, 0, 0, 2, split="val")]
    warm, train, later = partitions(rows)
    validation, test = later.iloc[:2].copy(), later.iloc[2:].copy()
    test.loc[:, "split"] = "test"
    trainer = ReferenceDetector(ReferenceSchedule(1, (1,), chunk_targets=1))
    trainer.fit(train, warmup=warm)
    checkpoint = trainer.checkpoint()
    frozen = ReferenceDetector.restore(checkpoint)
    with pytest.raises(ValueError, match="genuine validation prefix"):
        frozen.bind_replay(warm, train, None, test=test)
    frozen.bind_replay(warm, train, validation, test=test)
    frozen.update_state(warm)
    frozen.update_state(train)
    with pytest.raises(ValueError, match="complete observed timestamp group"):
        frozen.score_and_update(test)

    frozen.update_state(validation)
    group = frozen.replay.next_group()
    with torch.inference_mode():
        inputs = [ModelInput.build(frozen.replay, e) for e in group]
        expected = [torch.sigmoid(-frozen.model([example])).item() for example in inputs]
    assert inputs[1].other.scopes[0].summary.last == validation.timestamp.iloc[0].value
    predictions, evaluation, _ = run_detector_evaluation(
        frozen, train_df=train, target_df=test,
        annotations_df=pd.DataFrame({"event_idx": test.event_idx, "label": [1, 0]}),
        warmup_df=warm, additional_prefix_dfs=(validation,), model_name="reference",
        split="test", fit_detector=False, checkpoint_id="synthetic",
    )
    assert evaluation["run_status"]["valid_for_primary_comparison"]
    assert evaluation["resources"]["environment"]["precision_mode"] == "float32"
    np.testing.assert_allclose(predictions.score, expected, rtol=0, atol=1e-7)
    for key, parameter in frozen.model.state_dict().items():
        assert torch.equal(parameter, checkpoint["weights"][key])


def test_frozen_validation_excludes_same_time_and_future_input(torch_cpu):
    from src.models.reference_training import ReferenceDetector, ReferenceSchedule

    warm, train, val = partitions(
        [row(0, 0, 0, 0, split="warmup"), row(10, 0, 0, 3),
         row(20, 0, 0, 0, split="val"), row(20, 0, 0, 2, split="val"),
         row(30, 0, 0, 3, split="val")]
    )
    trainer = ReferenceDetector(ReferenceSchedule(1, (1,), chunk_targets=1))
    trainer.fit(train, warmup=warm)
    changed = val.copy()
    changed.loc[changed.index[1], "action_id"] = 3
    changed.loc[changed.index[2], ["src_id", "dst_id"]] = 99

    def score(frame):
        frozen = ReferenceDetector.restore(trainer.checkpoint())
        frozen.bind_replay(warm, train, frame)
        frozen.update_state(warm)
        frozen.update_state(train)
        return frozen.score_and_update(frame)

    original, counterfactual = score(val), score(changed)
    assert np.isfinite(original).all() and np.isfinite(counterfactual).all()
    np.testing.assert_allclose(original[0], counterfactual[0], rtol=0, atol=1e-7)

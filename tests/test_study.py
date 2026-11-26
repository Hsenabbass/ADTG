"""M6.1 coverage, paired replay, and reservation recovery at the study entry point."""

from copy import deepcopy
import subprocess

import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from src.data.loaders import load_events
from src.data.pipeline import build_pipeline
from src.eval import study, study_worker
from src.eval.study_adapters import ADAPTERS
from tests.test_data_pipeline import source_root


def candidate(name, model, variant="standard", *, checkpoints=(1,), settings=None, **extra):
    return {"name": name, "model": model, "variant": variant, "settings": settings or {},
            "seeds": [42], "checkpoints": list(checkpoints), **extra}


def specification(*candidates, mode="validation", pairs=(), max_attempts=30):
    return {"dataset": "full", "mode": mode, "threads": 1, "batch_targets": 13,
            "limits": {"seconds": 45, "memory_mib": 4000, "new_disk_mib": 64, "free_disk_mib": 512},
            "study_seconds": 45 * max_attempts, "trial_seconds": 450,
            "max_attempts": max_attempts, "attempts_per_job": 2,
            "pairs": list(pairs), "candidates": list(candidates)}


@pytest.fixture
def prepared(tmp_path, source_root):
    output = tmp_path / "prepared"
    build_pipeline(source_root, output, verify_expected_counts=False)
    return output


def test_synthetic_fit_fresh_replay_retry_and_eligible_checkpoint(prepared, tmp_path, monkeypatch):
    launch = study._launch
    injected = False

    def fails_score_once(request, location, descriptor, timeout):
        nonlocal injected
        if request["candidate"] == "r_on" and request.get("step") == 1 and not injected:
            injected = True
            assert (location / "reservation.json").is_file()
            raise subprocess.TimeoutExpired("synthetic score", timeout)
        return launch(request, location, descriptor, timeout)

    monkeypatch.setattr(study, "_launch", fails_score_once)
    settings = {"training": {"epochs": 2}}
    plan = specification(
        candidate("r_on", "one_hop", "r_on", checkpoints=(1, 2), settings=settings),
        candidate("r_off", "one_hop", "r_off", checkpoints=(1, 2), settings=settings),
        candidate("memory", "edgebank"), pairs=(["r_on", "r_off"],),
    )
    output = tmp_path / "study"
    first = study.run_study(prepared, output, plan)
    assert not first["complete"] and first["attempt_count"] == 8
    assert study.eligible_selection(first, ["r_on", "r_off"], [42], [1, 2]).keys() == {2}
    failed = next(j for j in first["jobs"].values() if j["status"] == "failed")
    assert failed["failure"] == "deadline"
    failed_rows = pd.read_parquet(output / failed["attempt"] / "predictions.parquet")
    assert failed_rows.status.eq("error").all() and failed_rows.score.isna().all()

    recovered = study.run_study(prepared, output, plan)
    assert recovered["complete"] and recovered["attempt_count"] == 9
    assert recovered["matching"] == [{"arms": ["r_on", "r_off"], "seed": 42, "matched": True}]
    selected = study.eligible_selection(recovered, ["r_on", "r_off"], [42], [1, 2])
    assert selected.keys() == {1, 2}
    assert max(selected, key=selected.get) == 2
    targets = load_events(prepared, "val")
    for job in recovered["jobs"].values():
        if job["stage"] == "score":
            scores = pd.read_parquet(output / job["attempt"] / "predictions.parquet")
            pd.testing.assert_series_equal(scores.event_idx, targets.event_idx)
            assert scores.status.eq("ok").all() and job["fitted_signature"]
    assert study.run_study(prepared, output, plan) == recovered
    with pytest.raises(ValueError, match="Study plan"):
        study.run_study(prepared, output, {**plan, "batch_targets": 9})


def test_preflight_runs_classical_adapters_with_labels_and_holdout_absent(prepared, tmp_path):
    for annotations in prepared.glob("*/**/annotations/*.parquet"):
        annotations.unlink()
    for test_events in (prepared / "holdout").rglob("*.parquet"):
        test_events.unlink()
    plan = specification(
        candidate("midas", "midas_r"),
        candidate("forest", "iforest", settings={"n_estimators": 3, "rolling_windows_seconds": [86400]}),
        mode="preflight",
    )
    output = tmp_path / "study"
    summary = study.run_study(prepared, output, plan)
    assert summary["complete"] and summary["attempt_count"] == 4
    scored = [job for job in summary["jobs"].values() if job["stage"] == "score"]
    assert all(job["scored_events"] == job["target_events"] and "ap" not in job for job in scored)
    assert not list(output.rglob("evaluation.json"))
    with pytest.raises(ValueError, match="validation study"):
        study.eligible_selection(summary, ["midas"], [42], [1])


def test_hard_deadline_terminates_a_real_worker(prepared, tmp_path):
    plan = specification(candidate("memory", "edgebank"), max_attempts=1)
    plan["limits"]["seconds"] = 0.001
    summary = study.run_study(prepared, tmp_path / "study", plan)
    assert not summary["complete"] and summary["attempt_count"] == 1
    fit, = summary["jobs"].values()
    assert fit["failure"] == "deadline"


def test_resume_charges_uncommitted_fit_and_score_and_refuses_corrupt_artifact(prepared, tmp_path, monkeypatch):
    # Use the identical worker method in-process for these three fault injections.
    monkeypatch.setattr(torch, "set_num_interop_threads", lambda _: None)
    phase = "fit"

    def interrupt_before_commit(request, location, descriptor, timeout):
        assert (location / "reservation.json").is_file()
        code = study_worker.run_worker(location)
        if request["stage"] == phase:
            raise KeyboardInterrupt
        return code

    monkeypatch.setattr(study, "_launch", interrupt_before_commit)
    plan = specification(candidate("memory", "edgebank"), max_attempts=4)
    output = tmp_path / "study"
    with pytest.raises(KeyboardInterrupt):
        study.run_study(prepared, output, plan)
    assert len(list(output.rglob("reservation.json"))) == 1
    assert not list(output.rglob("result.json"))

    phase = "score"
    with pytest.raises(KeyboardInterrupt):
        study.run_study(prepared, output, plan)
    phase = None
    recovered = study.run_study(prepared, output, plan)
    assert recovered["complete"] and recovered["attempt_count"] == 4
    history = [study._read(path) for path in output.rglob("result.json")]
    interrupted = [attempt for attempt in history if attempt["failure"] == "interrupted"]
    assert {attempt["stage"] for attempt in interrupted} == {"fit", "score"}
    assert all(attempt["elapsed_seconds"] is None for attempt in interrupted)

    fit = next(job for job in recovered["jobs"].values() if job["stage"] == "fit")
    checkpoint, = fit["artifacts"]
    (output / fit["attempt"] / checkpoint).write_bytes(b"changed")
    blocked = study.run_study(prepared, output, plan)
    assert not blocked["complete"] and blocked["attempt_count"] == 4
    assert next(iter(blocked["jobs"].values()))["status"] == "blocked_budget"


def test_undefined_or_unsupported_selection_and_plan_mismatch(prepared, tmp_path):
    from src.data.pipeline import sha256

    manifest_path = prepared / study.MANIFEST
    manifest = study._read(manifest_path)
    part = manifest["datasets"]["full"]["partitions"]["val"]
    path = prepared / part["annotations_file"]
    labels = pd.read_parquet(path)
    labels["label"] = labels.label * 0
    labels["incident_ids"] = [[] for _ in range(len(labels))]
    labels["scenario_ids"] = [[] for _ in range(len(labels))]
    labels.to_parquet(path, index=False)
    part["positives"] = 0
    manifest["artifacts"][part["annotations_file"]]["sha256"] = sha256(path)
    study._write(manifest_path, manifest)

    result = study.run_study(prepared, tmp_path / "study", specification(candidate("memory", "edgebank")))
    assert result["complete"]
    score = next(job for job in result["jobs"].values() if job["stage"] == "score")
    assert score["ap"] is None
    assert study.eligible_selection(result, ["memory"], [42], [1]) == {}

    balanced = specification(candidate("left", "one_hop", "r_on"),
                             candidate("right", "one_hop", "r_off"), pairs=(["left", "right"],))
    unmatched = deepcopy(balanced)
    unmatched["candidates"][1]["settings"] = {"history": {"latest": 16}}
    with pytest.raises(ValueError, match="Matched settings"):
        study.normalize_plan(unmatched)
    with pytest.raises(ValueError, match="namespace"):
        study.normalize_plan({**balanced, "mode": "test"})


def test_registered_adapter_extension_uses_same_evaluator(prepared, tmp_path, monkeypatch):
    monkeypatch.setattr(torch, "set_num_interop_threads", lambda _: None)
    monkeypatch.setitem(ADAPTERS, "fixture_adapter", ADAPTERS["edgebank"])
    monkeypatch.setattr(study, "_launch", lambda request, location, fd, timeout: study_worker.run_worker(location))
    summary = study.run_study(prepared, tmp_path / "study", specification(candidate("fixture", "fixture_adapter")))
    assert summary["complete"] and study.eligible_selection(summary, ["fixture"], [42], [1])


@pytest.fixture
def development_window(monkeypatch):
    from src.eval.study_splits import DEVELOPMENT_WINDOWS

    monkeypatch.setitem(DEVELOPMENT_WINDOWS, "train_100k", (4, 12, 18))


def test_fixed_split_worker_routes_fit_replay_and_labels(prepared, tmp_path, monkeypatch, development_window):
    from src.data.loaders import load_annotations
    from src.eval import study_splits

    opened = []

    def events_only(root, split, **kwargs):
        opened.append(split)
        assert split in ("warmup", "train")
        return load_events(root, split, **kwargs)

    def labels_only(root, split, **kwargs):
        opened.append(f"annotations:{split}")
        assert split == "train"
        return load_annotations(root, split, **kwargs)

    monkeypatch.setattr(study_splits, "load_events", events_only)
    monkeypatch.setattr(study_splits, "load_annotations", labels_only)
    plan = study.normalize_plan({**specification(candidate("graph", "one_hop", "r_on"),
                                                 candidate("memory", "edgebank")),
                                 "split": "train_100k"})
    registered = study.Study(prepared, tmp_path, plan, None)
    fit_request = registered.base
    identity = {**fit_request["provenance"]["preparation"], "partitions": fit_request["partitions"]}
    fit = study_worker._load_frames(fit_request, prepared, identity, "fit")
    observations = load_events(prepared, "train")
    warmup = load_events(prepared, "warmup")
    assert set(fit) == {"train", "warmup"}
    assert fit["train"].event_idx.tolist() == observations.event_idx.iloc[4:12].tolist()
    assert fit["warmup"].event_idx.tolist() == warmup.event_idx.tolist() + observations.event_idx.iloc[:4].tolist()
    assert fit["warmup"].split.eq("warmup").all()
    assert fit["train"].split.eq("train").all()
    assert opened == ["warmup", "train"] * 2

    mismatched = deepcopy(identity)
    mismatched["partitions"]["train"]["membership_sha256"] = "changed"
    with pytest.raises(ValueError, match="Training or replay membership"):
        study_worker._load_frames(fit_request, prepared, mismatched, "fit")

    scoring = study_worker._load_frames(fit_request, prepared, identity, "score")
    pd.testing.assert_frame_equal(scoring["train"], fit["train"])
    pd.testing.assert_frame_equal(scoring["warmup"], fit["warmup"])
    val = scoring["val"]
    assert val.event_idx.tolist() == observations.event_idx.iloc[12:18].tolist()
    assert val.split.eq("val").all()
    assert fit_request["first_val_id"] == val.event_idx.iloc[0]
    labels = study_splits.load_study_annotations(prepared, "full", "train_100k", val)
    assert labels.event_idx.tolist() == val.event_idx.tolist()
    assert opened == ["warmup", "train"] * 4 + ["annotations:train"]
    with pytest.raises(ValueError, match="ordered study validation membership"):
        study_splits.load_study_annotations(prepared, "full", "train_100k", val.iloc[::-1])


def test_fixed_split_recodes_context_on_fit_rows_only(prepared, monkeypatch, development_window):
    import numpy as np
    from src.eval import study_splits

    train = load_events(prepared, "train")
    train.loc[train.index[:18], "role_id"] = np.array(
        [4, -1, 9, 2, 9, 2, -1, 9, 2, -1, 9, 2, 4, -1, 2, 9, -2, 4], dtype=np.int32
    )
    monkeypatch.setattr(study_splits, "load_events",
                        lambda root, split, **kwargs: train if split == "train" else load_events(root, split))
    frames = study_splits.load_study_frames(prepared, "full", "train_100k", include_validation=True)
    assert frames["warmup"].role_id.iloc[-4:].tolist() == [-2, -1, 1, 0]
    assert frames["train"].role_id.tolist() == [1, 0, -1, 1, 0, -1, 1, 0]
    assert frames["val"].role_id.tolist() == [-2, -1, 0, 1, -2, -2]
    assert train.role_id.iloc[0] == 4


def test_fixed_split_refuses_partial_training_and_split_timestamp(prepared, tmp_path, monkeypatch, development_window):
    from src.eval import study_splits

    partial = candidate("graph", "one_hop", "r_on", settings={"training": {"first_target": 2}})
    for split in ("canonical", "train_100k"):
        plan = study.normalize_plan({**specification(partial), "split": split})
        with pytest.raises(ValueError, match="Fit every row"):
            study.Study(prepared, tmp_path, plan, None)
    plan = study.normalize_plan({**specification(candidate("memory", "edgebank")), "split": "train_100k"})
    with pytest.raises(ValueError, match="registered development split"):
        study.normalize_plan({**plan, "dataset": "pilot"})
    monkeypatch.setitem(study_splits.DEVELOPMENT_WINDOWS, "train_100k", (4, 12, 19))
    with pytest.raises(ValueError, match="whole timestamp groups"):
        study.Study(prepared, tmp_path, plan, None)


def test_canonical_split_keeps_original_validation(prepared, tmp_path):
    plan = study.normalize_plan(specification(candidate("memory", "edgebank")))
    registered = study.Study(prepared, tmp_path, plan, None)
    base = registered.base
    identity = {**base["provenance"]["preparation"], "partitions": base["partitions"]}
    frames = study_worker._load_frames(base, prepared, identity, "score")
    assert base["split"] == "canonical"
    for name in ("warmup", "train", "val"):
        pd.testing.assert_frame_equal(frames[name], load_events(prepared, name))

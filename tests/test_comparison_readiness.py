"""Synthetic unit tests for Task 6.1A (Independent Comparison Preparation)."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.eval.comparison_readiness import (
    BASELINE_BOUNDED_SEARCH_AXES,
    BASELINE_M4_FIXED_SETTINGS,
    DETERMINISTIC_SEEDS,
    MODEL_DETERMINISM_MAP,
    STOCHASTIC_SEEDS,
    CumulativeTrialLedger,
    TrialLedgerEntry,
    align_predictions_for_paired_comparison,
    build_m4_initial_trial_ledger,
    build_pre_test_freeze_manifest,
    canonicalize_model_config,
    check_m4_trial_reuse_eligibility,
    compute_config_id,
    compute_trial_id,
    expand_classical_candidate_grid,
    run_aligned_paired_comparison,
    validate_pre_test_freeze_manifest,
    verify_held_out_run_against_freeze,
)
from src.models import EdgeBankDetector, IsolationForestDetector, MidasRDetector
from tests.fixtures.synthetic_stream import generate_synthetic_stream


# ---------------------------------------------------------------------------
# 1. Baseline Configuration Inventory & Bounded Candidate Search Tests
# ---------------------------------------------------------------------------


def test_baseline_m4_fixed_settings_match_adapter_defaults() -> None:
    """Verify M4 fixed settings match actual default detector configurations."""
    eb = EdgeBankDetector()
    eb_canonical = canonicalize_model_config("edgebank", eb.get_config())
    assert eb_canonical == canonicalize_model_config(
        "edgebank", BASELINE_M4_FIXED_SETTINGS["edgebank"]
    )

    midas = MidasRDetector(seed=42)
    midas_canonical = canonicalize_model_config("midas_r", midas.get_config())
    assert midas_canonical == canonicalize_model_config(
        "midas_r", BASELINE_M4_FIXED_SETTINGS["midas_r"]
    )
    assert "seed" not in midas_canonical

    iforest = IsolationForestDetector(seed=42, n_jobs=1)
    iforest_canonical = canonicalize_model_config("iforest", iforest.get_config())
    assert iforest_canonical == canonicalize_model_config(
        "iforest", BASELINE_M4_FIXED_SETTINGS["iforest"]
    )
    assert "seed" not in iforest_canonical
    assert "n_jobs" not in iforest_canonical


def test_config_id_invariance_to_seed_and_key_order() -> None:
    """Verify compute_config_id is deterministic and invariant to seed/key order."""
    cfg_a = {
        "num_buckets": 2719,
        "num_rows": 2,
        "decay_factor": 0.5,
        "tick_width_seconds": 60,
        "seed": 42,
    }
    cfg_b = {
        "tick_width_seconds": 60.0,
        "decay_factor": 0.5,
        "num_rows": 2,
        "num_buckets": 2719,
        "seed": 999,
    }
    assert compute_config_id("midas_r", cfg_a) == compute_config_id("midas_r", cfg_b)

    if_a = {
        "n_estimators": 150,
        "max_samples": "auto",
        "contamination": "auto",
        "rolling_windows_seconds": (3600, 86400),
        "seed": 42,
        "n_jobs": 1,
    }
    if_b = {
        "rolling_windows_seconds": [3600.0, 86400.0],
        "contamination": "auto",
        "max_samples": "auto",
        "n_estimators": 150,
        "seed": 44,
        "n_jobs": 4,
    }
    assert compute_config_id("iforest", if_a) == compute_config_id("iforest", if_b)

    # Unused window_span_fraction when window_seconds is specified must normalize to None
    eb_win_a = {
        "mode": "windowed",
        "window_seconds": 86400.0,
        "window_span_fraction": 0.10,
        "scoring": "binary",
        "key_mode": "directed_pair",
    }
    eb_win_b = {
        "mode": "windowed",
        "window_seconds": 86400.0,
        "window_span_fraction": None,
        "scoring": "binary",
        "key_mode": "directed_pair",
    }
    assert compute_config_id("edgebank", eb_win_a) == compute_config_id(
        "edgebank", eb_win_b
    )
    assert (
        canonicalize_model_config("edgebank", eb_win_a)["window_span_fraction"] is None
    )


def test_protocol_guardrails_reject_disallowed_baseline_overrides() -> None:
    """Primary EdgeBank must use directed_pair; IForest must use contamination='auto'."""
    with pytest.raises(ValueError, match="directed_pair"):
        canonicalize_model_config(
            "edgebank",
            {"mode": "infinite", "scoring": "binary", "key_mode": "typed_pair"},
        )

    with pytest.raises(ValueError, match="window_seconds"):
        canonicalize_model_config(
            "edgebank",
            {
                "mode": "windowed",
                "window_seconds": None,
                "window_span_fraction": None,
                "scoring": "binary",
                "key_mode": "directed_pair",
            },
        )

    with pytest.raises(ValueError, match="contamination"):
        canonicalize_model_config(
            "iforest",
            {"n_estimators": 150, "contamination": 0.01},
        )


def test_expand_classical_candidate_grid_preserves_m4_trial_zero_first() -> None:
    """Verify bounded candidate grid expansion places M4 Trial-0 at index 0."""
    eb_grid = expand_classical_candidate_grid("edgebank", max_candidates=8)
    assert len(eb_grid) == 8
    assert compute_config_id("edgebank", eb_grid[0]) == compute_config_id(
        "edgebank", BASELINE_M4_FIXED_SETTINGS["edgebank"]
    )
    assert all(c["key_mode"] == "directed_pair" for c in eb_grid)
    assert MODEL_DETERMINISM_MAP["edgebank"] is True

    midas_grid = expand_classical_candidate_grid("midas_r", max_candidates=8)
    assert len(midas_grid) == 8
    assert compute_config_id("midas_r", midas_grid[0]) == compute_config_id(
        "midas_r", BASELINE_M4_FIXED_SETTINGS["midas_r"]
    )
    assert MODEL_DETERMINISM_MAP["midas_r"] is False

    if_grid = expand_classical_candidate_grid("iforest", max_candidates=8)
    assert len(if_grid) == 8
    assert compute_config_id("iforest", if_grid[0]) == compute_config_id(
        "iforest", BASELINE_M4_FIXED_SETTINGS["iforest"]
    )
    assert all(c["rolling_windows_seconds"] == [3600.0, 86400.0] for c in if_grid)


# ---------------------------------------------------------------------------
# 2. Cumulative Trial Budget Ledger & M4 Provenance Audit Tests
# ---------------------------------------------------------------------------


def test_build_m4_initial_trial_ledger_from_issue44_verification() -> None:
    """Verify M4 verification JSON populates Trial-0 ledger records accurately."""
    issue44_path = Path("verification/issue44_verification.json")
    assert issue44_path.exists(), "verification/issue44_verification.json must exist"

    ledger = build_m4_initial_trial_ledger(
        issue44_path, max_validation_trials_per_family=8
    )
    ledger_dict = ledger.to_dict()

    # 3 full-val Trial-0 configurations + 3 pilot mechanics configurations = 6 entries
    assert len(ledger.entries) == 6

    for family in ("edgebank", "midas_r", "iforest"):
        fam_budget = ledger_dict["budget_summary_by_family"][family]
        assert fam_budget["consumed_validation_trials"] == 1
        assert fam_budget["remaining_validation_trials"] == 7

    eb_sel = ledger.select_best_trial("edgebank")
    eb_best = eb_sel["selected_trial"]
    assert eb_best["is_deterministic"] is True
    assert eb_best["completed_seeds"] == [42]
    assert pytest.approx(eb_best["mean_ap_overall"], rel=1e-9) == 0.005190700531694344
    assert eb_best["std_ap_overall"] == 0.0

    midas_sel = ledger.select_best_trial("midas_r")
    midas_best = midas_sel["selected_trial"]
    assert midas_best["is_deterministic"] is False
    assert midas_best["completed_seeds"] == [42, 43, 44]
    assert pytest.approx(midas_best["mean_ap_overall"], rel=1e-6) == 0.0049892872

    if_sel = ledger.select_best_trial("iforest")
    if_best = if_sel["selected_trial"]
    assert if_best["is_deterministic"] is False
    assert if_best["completed_seeds"] == [42, 43, 44]
    assert pytest.approx(if_best["mean_ap_overall"], rel=1e-6) == 0.0037256064


def test_m4_trial_reuse_eligibility_checks() -> None:
    """Verify reuse-eligibility check detects manifest, config, or protocol drift."""
    eb_cfg = BASELINE_M4_FIXED_SETTINGS["edgebank"]
    manifest_sha = "373220e61f7ca69fa6e4568638686e8278826d4890e3b02f48eea1c48ee5e592"

    ok = check_m4_trial_reuse_eligibility(
        model_family="edgebank",
        candidate_config=eb_cfg,
        current_manifest_sha256=manifest_sha,
    )
    assert ok["reusable"] is True
    assert ok["counts_toward_validation_budget"] is True
    assert ok["reasons"] == []

    bad_manifest = check_m4_trial_reuse_eligibility(
        model_family="edgebank",
        candidate_config=eb_cfg,
        current_manifest_sha256="0" * 64,
    )
    assert bad_manifest["reusable"] is False
    assert "split_manifest_sha256_mismatch" in bad_manifest["reasons"]

    bad_config = check_m4_trial_reuse_eligibility(
        model_family="edgebank",
        candidate_config={
            "mode": "windowed",
            "window_seconds": 86400.0,
            "scoring": "binary",
            "key_mode": "directed_pair",
        },
        current_manifest_sha256=manifest_sha,
    )
    assert bad_config["reusable"] is False
    assert "hyperparameter_config_id_mismatch" in bad_config["reasons"]


def test_ledger_budget_cap_failure_exclusion_and_tie_breaking() -> None:
    """Verify trial cap enforcement, exclusion of failed trials, and tie-breaking."""
    ledger = CumulativeTrialLedger(
        max_validation_trials_per_family=3, time_cap_seconds_per_run=100
    )

    def make_seed_eval(ap: float, wall_sec: float, valid: bool = True) -> dict[int, dict]:
        return {
            42: {
                "model": "edgebank",
                "split": "val",
                "seed": 42,
                "checkpoint_id": "state_free",
                "run_status": {
                    "status": "ok" if valid else "failed",
                    "valid_for_primary_comparison": valid,
                    "reasons": [] if valid else ["nan_scores"],
                },
                "metrics": {
                    "ap_overall": ap,
                    "auroc_overall": 0.60,
                    "micro_precision_at_k": 0.01,
                    "micro_recall_at_k": 0.05,
                    "incident_recall_at_k": 0.25,
                },
                "resources": {
                    "train_time_sec": 0.0,
                    "prefix_replay_sec": wall_sec * 0.5,
                    "target_inference_sec": wall_sec * 0.5,
                    "peak_ram_mb": 256.0,
                },
            }
        }

    # Pilot trial does not consume selection budget
    ledger.register_trial_from_seed_evaluations(
        stage="M6.1_pilot",
        model_family="edgebank",
        config={"mode": "infinite", "scoring": "binary", "key_mode": "directed_pair"},
        dataset="pilot",
        manifest_sha256="a" * 64,
        code_commit="7327406",
        seed_evaluations=make_seed_eval(0.0, 5.0),
    )
    assert ledger.count_consumed_trials("edgebank") == 0

    # Two valid trials with identical AP (0.010), different wall time (25s vs 15s)
    ledger.register_trial_from_seed_evaluations(
        stage="M6.2_tune",
        model_family="edgebank",
        config={
            "mode": "windowed",
            "window_seconds": 86400.0,
            "scoring": "binary",
            "key_mode": "directed_pair",
        },
        dataset="full",
        manifest_sha256="a" * 64,
        code_commit="7327406",
        seed_evaluations=make_seed_eval(0.010, 25.0),
    )
    ledger.register_trial_from_seed_evaluations(
        stage="M6.2_tune",
        model_family="edgebank",
        config={
            "mode": "windowed",
            "window_seconds": 604800.0,
            "scoring": "binary",
            "key_mode": "directed_pair",
        },
        dataset="full",
        manifest_sha256="a" * 64,
        code_commit="7327406",
        seed_evaluations=make_seed_eval(0.010, 15.0),
    )

    # Registering a duplicate (model_family, config_id) on full validation must raise ValueError
    with pytest.raises(ValueError, match="Duplicate configuration"):
        ledger.register_trial_from_seed_evaluations(
            stage="M6.2_tune_dup",
            model_family="edgebank",
            config={
                "mode": "windowed",
                "window_seconds": 86400.0,
                "scoring": "binary",
                "key_mode": "directed_pair",
            },
            dataset="full",
            manifest_sha256="a" * 64,
            code_commit="7327406",
            seed_evaluations=make_seed_eval(0.015, 12.0),
        )

    # Third selection trial exceeds time cap (150s > 100s) -> status == 'timeout'
    t3 = ledger.register_trial_from_seed_evaluations(
        stage="M6.2_tune",
        model_family="edgebank",
        config={
            "mode": "windowed",
            "window_seconds": 2592000.0,
            "scoring": "binary",
            "key_mode": "directed_pair",
        },
        dataset="full",
        manifest_sha256="a" * 64,
        code_commit="7327406",
        seed_evaluations=make_seed_eval(0.999, 150.0),
    )
    assert t3.status == "timeout"
    assert t3.valid_for_selection is False
    assert ledger.count_consumed_trials("edgebank") == 3

    # Fourth selection trial must fail budget cap (max=3)
    with pytest.raises(RuntimeError, match="Validation trial budget exhausted"):
        ledger.register_trial_from_seed_evaluations(
            stage="M6.2_tune",
            model_family="edgebank",
            config={
                "mode": "infinite",
                "scoring": "inverse_count",
                "key_mode": "directed_pair",
            },
            dataset="full",
            manifest_sha256="a" * 64,
            code_commit="7327406",
            seed_evaluations=make_seed_eval(0.020, 10.0),
        )

    # Selection must ignore timed-out trial 3 and break tie between 1 and 2 by faster wall_sec (15.0s)
    sel = ledger.select_best_trial("edgebank")
    winner = sel["selected_trial"]
    assert winner["mean_wall_time_sec"] == 15.0
    assert sel["excluded_failed_or_timeout_trials_count"] == 1


# ---------------------------------------------------------------------------
# 3. Deterministic-to-Stochastic Alignment & Paired Bootstrap Tests
# ---------------------------------------------------------------------------


def test_deterministic_to_stochastic_broadcast_alignment_and_paired_bootstrap() -> None:
    """Verify Claim 6.1A-4 on synthetic stream predictions."""
    bundle = generate_synthetic_stream(num_events=400, seed=42)
    warmup_df = bundle.warmup
    train_df = bundle.train
    val_df = bundle.val
    ann_df = bundle.annotations[
        bundle.annotations["event_idx"].isin(val_df["event_idx"])
    ].reset_index(drop=True)

    # 1 deterministic run of EdgeBank (seed 42)
    eb = EdgeBankDetector()
    eb.fit(train_df, warmup=warmup_df)
    eb.reset_state()
    eb.update_state(warmup_df)
    eb.update_state(train_df)
    eb_scores = eb.score_and_update(val_df)
    eb_pred = val_df[["event_idx", "timestamp"]].copy()
    eb_pred["score"] = eb_scores
    eb_pred["status"] = "ok"
    eb_pred["error_reason"] = None

    # 3 stochastic runs of MIDAS-R (seeds 42, 43, 44)
    midas_preds: dict[int, pd.DataFrame] = {}
    for seed in STOCHASTIC_SEEDS:
        det = MidasRDetector(seed=seed, num_rows=2, num_buckets=64)
        det.fit(train_df, warmup=warmup_df)
        det.reset_state()
        det.update_state(warmup_df)
        det.update_state(train_df)
        scores = det.score_and_update(val_df)
        df_s = val_df[["event_idx", "timestamp"]].copy()
        df_s["score"] = scores
        df_s["status"] = "ok"
        df_s["error_reason"] = None
        midas_preds[seed] = df_s

    aligned_a, aligned_b, policy = align_predictions_for_paired_comparison(
        {42: eb_pred},
        midas_preds,
        is_model_a_deterministic=True,
        is_model_b_deterministic=False,
    )
    assert policy == "broadcast_deterministic_model_a_to_stochastic_model_b_seeds"
    assert set(aligned_a.keys()) == {"42", "43", "44"}
    assert set(aligned_b.keys()) == {"42", "43", "44"}

    res = run_aligned_paired_comparison(
        {42: eb_pred},
        midas_preds,
        ann_df,
        is_model_a_deterministic=True,
        is_model_b_deterministic=False,
        n_replicates=100,
        seed=42,
        include_sensitivity=False,
    )
    assert (
        res["seed_alignment_policy"]
        == "broadcast_deterministic_model_a_to_stochastic_model_b_seeds"
    )
    assert "delta_ap_overall" in res["metrics"]

    # Self-comparison of deterministic model must yield exact zero difference
    self_res = run_aligned_paired_comparison(
        {42: eb_pred},
        {42: eb_pred},
        ann_df,
        is_model_a_deterministic=True,
        is_model_b_deterministic=True,
        n_replicates=50,
        seed=42,
        include_sensitivity=False,
    )
    assert self_res["seed_alignment_policy"] == "single_deterministic_pair"
    for m_info in self_res["metrics"].values():
        if m_info["observed_delta"] is not None:
            assert m_info["observed_delta"] == 0.0
            assert m_info["ci_95_lower"] == 0.0
            assert m_info["ci_95_upper"] == 0.0


# ---------------------------------------------------------------------------
# 4. Pre-Test Freeze Manifest & Held-Out Traceability Gate Tests
# ---------------------------------------------------------------------------


def test_pre_test_freeze_manifest_and_held_out_verification_gate() -> None:
    """Verify freeze manifest validation and held-out execution gate checks."""
    issue44_path = Path("verification/issue44_verification.json")
    ledger = build_m4_initial_trial_ledger(issue44_path)
    eb_selected = ledger.select_best_trial("edgebank")["selected_trial"]

    selected = {"edgebank": eb_selected}
    comparisons = [
        {
            "comparison_id": "primary_hypothesis",
            "proposed": "ctdg_proposed_lambda_pos",
            "reference": "ctdg_reference_lambda0",
            "primary_metric": "ap_overall",
        }
    ]

    # 1. Provisional freeze (review_accepted=False, provisional M5 items remaining)
    provisional_freeze = build_pre_test_freeze_manifest(
        created_at_utc="2026-11-07T18:00:00Z",
        code_commit="732740692d6310f911450e26c2eabe3142c7fc43",
        split_manifest_sha256="373220e61f7ca69fa6e4568638686e8278826d4890e3b02f48eea1c48ee5e592",
        preprocessing_sha256="pre_sha256_1",
        selected_models=selected,
        planned_comparisons=comparisons,
        trial_ledger=ledger,
        reviewer_id="reviewer_b",
        review_accepted=False,
        provisional_m5_items=("ctdg_history_horizon_H_max", "ctdg_checkpoints"),
    )
    assert provisional_freeze["held_out_test_access_permitted"] is False
    validate_pre_test_freeze_manifest(provisional_freeze, require_accepted_for_test=False)

    with pytest.raises(PermissionError, match="Held-out test evaluation blocked"):
        validate_pre_test_freeze_manifest(
            provisional_freeze, require_accepted_for_test=True
        )

    # 2. Accepted freeze with all M5 provisional items resolved
    accepted_freeze = build_pre_test_freeze_manifest(
        created_at_utc="2026-11-07T19:00:00Z",
        code_commit="732740692d6310f911450e26c2eabe3142c7fc43",
        split_manifest_sha256="373220e61f7ca69fa6e4568638686e8278826d4890e3b02f48eea1c48ee5e592",
        preprocessing_sha256="pre_sha256_1",
        selected_models=selected,
        planned_comparisons=comparisons,
        trial_ledger=ledger,
        reviewer_id="reviewer_b",
        review_accepted=True,
        provisional_m5_items=(),
    )
    assert accepted_freeze["held_out_test_access_permitted"] is True
    validate_pre_test_freeze_manifest(accepted_freeze, require_accepted_for_test=True)

    # Tampering with freeze content must invalidate freeze_manifest_sha256
    tampered = copy.deepcopy(accepted_freeze)
    tampered["code_commit"] = "0000000"
    with pytest.raises(ValueError, match="SHA-256 integrity check failed"):
        validate_pre_test_freeze_manifest(tampered, require_accepted_for_test=False)

    # 3. Verify compliant held-out run record against accepted freeze
    compliant_run = {
        "model": "edgebank",
        "split": "test",
        "seed": 42,
        "code_commit": "732740692d6310f911450e26c2eabe3142c7fc43",
        "split_manifest": {
            "sha256": "373220e61f7ca69fa6e4568638686e8278826d4890e3b02f48eea1c48ee5e592"
        },
        "config": eb_selected["canonical_config"],
        "checkpoint_id": eb_selected["checkpoint_ids_by_seed"]["42"],
        "run_status": {
            "status": "ok",
            "valid_for_primary_comparison": True,
            "reasons": [],
        },
    }
    verify_held_out_run_against_freeze(
        accepted_freeze, compliant_run, model_family="edgebank"
    )

    # Drift in checkpoint_id must be rejected
    bad_run = copy.deepcopy(compliant_run)
    bad_run["checkpoint_id"] = "drifted_ckpt"
    with pytest.raises(ValueError, match="checkpoint_id"):
        verify_held_out_run_against_freeze(
            accepted_freeze, bad_run, model_family="edgebank"
        )

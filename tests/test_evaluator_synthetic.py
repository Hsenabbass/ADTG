"""Synthetic verification suite for Issue 4.3: Triage Evaluation Engine & Provenance Logger.

Verifies every mathematical formula and protocol guard in ``src/eval/`` to machine precision
(``atol=1e-12``):
1. Exact analytical pooled and per-relation AP and AUROC with shared-threshold ties and
   tie-order permutation invariance.
2. Undefined-slice handling (0 positives, 0 negatives, empty slice) returning ``None``
   with explicit machine-readable reasons and strict RFC 8259 JSON compliance.
3. Analytical hypergeometric expectation at rank $k_d$ vs. naive ``event_idx`` tie-breaking
   bias (both full boundary ties and partial boundary ties).
4. Peaceful days ($P_d = 0$), empty days ($N_d = 0$), and small days ($N_d < K$) across
   all daily precision, recall, and false-alarm volume aggregations.
5. Scenario / incident-level Recall@$K$ across strictly-above, strictly-below, and
   hypergeometric boundary-tied events (plus multi-day scenario aggregation).
6. 2,000-replicate paired moving-block temporal bootstrap (7d primary, 1d/14d sensitivity),
   bit-for-bit determinism, self-comparison identity, repeated-day semantics, and the
   `< 95%` valid-replicate reliability guard without redrawing undefined replicates.
7. ``evaluate_predictions``, ``ResourceTracker``, and ``run_detector_evaluation`` validation
   guards and end-to-end integration with ``EdgeBankDetector``, ``MidasRDetector``, and
   ``IsolationForestDetector`` on ``generate_synthetic_stream()``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.eval import (
    ResourceTracker,
    build_evaluation_filename,
    compute_daily_triage_metrics,
    compute_daily_triage_metrics_for_k,
    compute_ranking_metrics,
    derive_calendar_days,
    evaluate_predictions,
    run_bootstrap_with_sensitivity,
    run_detector_evaluation,
    run_paired_block_bootstrap,
    save_evaluation_json,
    summarize_multi_seed_runs,
)
from src.models import (
    EdgeBankDetector,
    IsolationForestDetector,
    MidasRDetector,
    build_predictions_filename,
    format_predictions_table,
)
from tests.fixtures.synthetic_stream import generate_synthetic_stream


# ---------------------------------------------------------------------------
# 1. Ranking Metrics: Exact Analytical Values & Shared-Threshold Tie Rule
# ---------------------------------------------------------------------------


def test_ranking_metrics_exact_analytical_and_shared_threshold_ties() -> None:
    """Verify overall and per-relation AP and AUROC against hand-calculated fractions to 1e-12."""
    df = pd.DataFrame(
        {
            "event_idx": np.arange(8, dtype=np.int64),
            "relation_id": np.array([0, 1, 0, 0, 1, 1, 0, 1], dtype=np.int8),
            "score": np.array(
                [0.90, 0.80, 0.50, 0.50, 0.50, 0.30, 0.10, 0.10], dtype=np.float64
            ),
            "label": np.array([1, 1, 1, 0, 0, 1, 0, 0], dtype=np.int8),
        }
    )

    res = compute_ranking_metrics(df)

    # Hand-calculated exact analytical expectations:
    # Overall (8 events, 4 pos, 4 neg):
    # Thresholds:
    #   0.90 -> TP=1, FP=0, Prec=1/1, Rec=1/4, dR=1/4
    #   0.80 -> TP=2, FP=0, Prec=2/2, Rec=2/4, dR=1/4
    #   0.50 -> TP=3, FP=2, Prec=3/5, Rec=3/4, dR=1/4
    #   0.30 -> TP=4, FP=2, Prec=4/6, Rec=4/4, dR=1/4
    # AP_overall = 0.25 * (1.0 + 1.0 + 0.6 + 2/3) = 49 / 60
    # AUROC_overall = (4 + 4 + 3 + 2) / 16 = 13 / 16 = 0.8125
    expected_ap_overall = 49.0 / 60.0
    expected_auroc_overall = 13.0 / 16.0

    # Session (relation_id == 0: scores [0.90, 0.50, 0.50, 0.10], labels [1, 1, 0, 0]):
    # AP_session = 0.5 * 1.0 + 0.5 * (2/3) = 5 / 6
    # AUROC_session = (2.0 + 1.5) / 4 = 7 / 8 = 0.875
    expected_ap_session = 5.0 / 6.0
    expected_auroc_session = 7.0 / 8.0

    # Device (relation_id == 1: scores [0.80, 0.50, 0.30, 0.10], labels [1, 0, 1, 0]):
    # AP_device = 0.5 * 1.0 + 0.5 * (2/3) = 5 / 6
    # AUROC_device = (2.0 + 1.0) / 4 = 3 / 4 = 0.75
    expected_ap_device = 5.0 / 6.0
    expected_auroc_device = 3.0 / 4.0

    np.testing.assert_allclose(res["ap_overall"], expected_ap_overall, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        res["auroc_overall"], expected_auroc_overall, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(res["ap_session"], expected_ap_session, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        res["auroc_session"], expected_auroc_session, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(res["ap_device"], expected_ap_device, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        res["auroc_device"], expected_auroc_device, rtol=0, atol=1e-12
    )

    # Permuting row order and event_idx of tied events must not change AP or AUROC by 1e-15
    rng = np.random.default_rng(12345)
    for _ in range(10):
        perm = rng.permutation(len(df))
        df_perm = df.iloc[perm].copy()
        df_perm["event_idx"] = np.arange(len(df), dtype=np.int64)
        res_perm = compute_ranking_metrics(df_perm)
        for key in (
            "ap_overall",
            "ap_session",
            "ap_device",
            "auroc_overall",
            "auroc_session",
            "auroc_device",
        ):
            np.testing.assert_allclose(res_perm[key], res[key], rtol=0, atol=1e-15)


# ---------------------------------------------------------------------------
# 2. Undefined Slice Guard (0 Positives, 0 Negatives, Empty Slice)
# ---------------------------------------------------------------------------


def test_undefined_slices_handled_without_crash_or_nan() -> None:
    """Verify undefined AP/AUROC slices return None with explicit reasons and pass strict JSON serialization."""
    # Case A: 0 positive labels in DEVICE_EVENT (relation_id == 1)
    df_no_dev_pos = pd.DataFrame(
        {
            "event_idx": np.arange(6, dtype=np.int64),
            "relation_id": np.array([0, 0, 0, 1, 1, 1], dtype=np.int8),
            "score": np.array([0.9, 0.4, 0.1, 0.8, 0.5, 0.2], dtype=np.float64),
            "label": np.array([1, 0, 0, 0, 0, 0], dtype=np.int8),
        }
    )
    res_a = compute_ranking_metrics(df_no_dev_pos)
    assert res_a["ap_session"] == 1.0
    assert res_a["auroc_session"] == 1.0
    assert res_a["ap_device"] is None
    assert res_a["auroc_device"] is None
    assert res_a["reasons"]["ap_device"] == "no_positive_labels"
    assert res_a["reasons"]["auroc_device"] == "no_positive_labels"
    assert res_a["metric_status"]["ap_device"]["reason"] == "no_positive_labels"

    # Case B: All positive labels in SESSION_EVENT (0 negative labels), and 0 total events in DEVICE_EVENT
    df_all_pos_no_dev = pd.DataFrame(
        {
            "event_idx": np.arange(3, dtype=np.int64),
            "relation_id": np.array([0, 0, 0], dtype=np.int8),
            "score": np.array([0.9, 0.7, 0.2], dtype=np.float64),
            "label": np.array([1, 1, 1], dtype=np.int8),
        }
    )
    res_b = compute_ranking_metrics(df_all_pos_no_dev)
    np.testing.assert_allclose(res_b["ap_overall"], 1.0, rtol=0, atol=1e-12)
    assert res_b["auroc_overall"] is None
    assert res_b["reasons"]["auroc_overall"] == "no_negative_labels"

    np.testing.assert_allclose(res_b["ap_session"], 1.0, rtol=0, atol=1e-12)
    assert res_b["auroc_session"] is None
    assert res_b["reasons"]["auroc_session"] == "no_negative_labels"

    assert res_b["ap_device"] is None
    assert res_b["auroc_device"] is None
    assert res_b["reasons"]["ap_device"] == "empty_slice"
    assert res_b["reasons"]["auroc_device"] == "empty_slice"

    # Strict JSON check: allow_nan=False must succeed without error
    serialized_a = json.dumps(res_a, allow_nan=False)
    serialized_b = json.dumps(res_b, allow_nan=False)
    assert "NaN" not in serialized_a and "Infinity" not in serialized_a
    assert "NaN" not in serialized_b and "Infinity" not in serialized_b


# ---------------------------------------------------------------------------
# 3. Hypergeometric Tie-Breaking at Rank K vs. Row-Order Bias
# ---------------------------------------------------------------------------


def test_hypergeometric_tie_breaking_at_rank_k_vs_row_order_bias() -> None:
    """Verify exact hypergeometric expectation for EdgeBank tie blocks and partial boundary ties."""
    # Single day with N_d = 10,000 events:
    # 200 events tied at score = 1.0 (containing 10 positives) + 9,800 events at score = 0.0
    n_total = 10_000
    n_tied_one = 200
    n_positives = 10
    budget_k = 50

    scores = np.zeros(n_total, dtype=np.float64)
    scores[:n_tied_one] = 1.0
    timestamps = pd.date_range("2010-01-15 00:00:00", periods=n_total, freq="5s")

    # Case A (Late Attack): 10 positives at the end of the 200 tied events (indices 190..199)
    labels_late = np.zeros(n_total, dtype=np.int8)
    labels_late[n_tied_one - n_positives : n_tied_one] = 1
    df_late = pd.DataFrame(
        {
            "event_idx": np.arange(n_total, dtype=np.int64),
            "timestamp": timestamps,
            "relation_id": np.zeros(n_total, dtype=np.int8),
            "score": scores,
            "label": labels_late,
        }
    )

    # Case B (Early Attack): 10 positives at the start of the 200 tied events (indices 0..9)
    labels_early = np.zeros(n_total, dtype=np.int8)
    labels_early[:n_positives] = 1
    df_early = pd.DataFrame(
        {
            "event_idx": np.arange(n_total, dtype=np.int64),
            "timestamp": timestamps,
            "relation_id": np.zeros(n_total, dtype=np.int8),
            "score": scores,
            "label": labels_early,
        }
    )

    res_late = compute_daily_triage_metrics_for_k(df_late, budget_k=budget_k)
    res_early = compute_daily_triage_metrics_for_k(df_early, budget_k=budget_k)

    # Naive deterministic sorting by (-score, +event_idx) swings from 0.0 (Late) to 0.20 / 1.0 (Early)
    np.testing.assert_allclose(
        res_late["deterministic_macro_precision_at_k_all_days"], 0.0, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        res_late["deterministic_macro_recall_at_k_positive_days"], 0.0, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        res_early["deterministic_macro_precision_at_k_all_days"], 0.20, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        res_early["deterministic_macro_recall_at_k_positive_days"], 1.0, rtol=0, atol=1e-12
    )

    # Analytical hypergeometric expectation is completely invariant and unbiased across both cases:
    # E[TP] = 50 * (10 / 200) = 2.5
    # Precision@50 = 2.5 / 50 = 0.05
    # Recall@50 = 2.5 / 10 = 0.25
    # Expected False Alarms = 50 - 2.5 = 47.5
    # num_tied_at_cutoff = 200
    for res in (res_late, res_early):
        np.testing.assert_allclose(
            res["expected_true_positives"], 2.5, rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(
            res["macro_precision_at_k_all_days"], 0.05, rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(
            res["macro_precision_at_k_positive_days"], 0.05, rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(res["micro_precision_at_k"], 0.05, rtol=0, atol=1e-12)
        np.testing.assert_allclose(
            res["macro_recall_at_k_positive_days"], 0.25, rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(res["micro_recall_at_k"], 0.25, rtol=0, atol=1e-12)
        np.testing.assert_allclose(
            res["expected_false_alarms"], 47.5, rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(
            res["mean_false_alarms_per_day"], 47.5, rtol=0, atol=1e-12
        )
        assert res["max_tied_at_cutoff"] == 200
        assert res["per_day"][0]["num_tied_at_cutoff"] == 200
        assert res["per_day"][0]["has_boundary_tie"] is True

    # Partial boundary tie test:
    # n_> = 30 events at score = 2.0 (p_> = 4 positives)
    # n_= = 40 events at score = 1.0 (p_= = 8 positives)
    # n_< = 30 events at score = 0.0 (0 positives)
    # Budget K = 50 -> r_d = 50 - 30 = 20 slots filled from the 40 tied events
    # E[TP_d(50)] = 4 + 20 * (8 / 40) = 8.0
    # Precision@50 = 8.0 / 50 = 0.16
    # Recall@50 = 8.0 / 12 = 2/3
    partial_scores = np.concatenate(
        [np.full(30, 2.0), np.full(40, 1.0), np.full(30, 0.0)]
    )
    partial_labels = np.zeros(100, dtype=np.int8)
    partial_labels[:4] = 1  # 4 positives in S_>
    partial_labels[30:38] = 1  # 8 positives in S_=
    df_partial = pd.DataFrame(
        {
            "event_idx": np.arange(100, dtype=np.int64),
            "timestamp": pd.date_range("2010-01-16 08:00:00", periods=100, freq="1min"),
            "relation_id": np.zeros(100, dtype=np.int8),
            "score": partial_scores,
            "label": partial_labels,
        }
    )
    res_partial = compute_daily_triage_metrics_for_k(df_partial, budget_k=50)
    np.testing.assert_allclose(
        res_partial["expected_true_positives"], 8.0, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        res_partial["macro_precision_at_k_all_days"], 0.16, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        res_partial["macro_recall_at_k_positive_days"], 2.0 / 3.0, rtol=0, atol=1e-12
    )
    assert res_partial["per_day"][0]["num_strictly_above"] == 30
    assert res_partial["per_day"][0]["num_tied_at_cutoff"] == 40
    assert res_partial["per_day"][0]["remaining_slots_at_cutoff"] == 20


# ---------------------------------------------------------------------------
# 4. Peaceful Days, Empty Days, and Small Days (N_d < K) Triage
# ---------------------------------------------------------------------------


def test_peaceful_days_empty_days_and_small_days_triage() -> None:
    """Verify exact precision, recall, and false-alarm aggregations across heterogeneous days."""
    # Day 1 (2010-01-01): Positive day, N_1 = 100 >= K=50, P_1 = 10, 5 positives in top 50
    scores_d1 = np.linspace(1.0, 0.01, 100)
    labels_d1 = np.zeros(100, dtype=np.int8)
    labels_d1[:5] = 1  # 5 positives in top 50
    labels_d1[60:65] = 1  # 5 positives below top 50
    ts_d1 = pd.date_range("2010-01-01 01:00:00", periods=100, freq="5min")

    # Day 2 (2010-01-02): Peaceful day, N_2 = 80 >= K=50, P_2 = 0
    scores_d2 = np.linspace(0.9, 0.1, 80)
    labels_d2 = np.zeros(80, dtype=np.int8)
    ts_d2 = pd.date_range("2010-01-02 01:00:00", periods=80, freq="5min")

    # Day 3 (2010-01-03): Small positive day, N_3 = 10 < K=50, P_3 = 2, both caught in k_3 = 10
    scores_d3 = np.linspace(0.95, 0.05, 10)
    labels_d3 = np.zeros(10, dtype=np.int8)
    labels_d3[:2] = 1
    ts_d3 = pd.date_range("2010-01-03 01:00:00", periods=10, freq="5min")

    # Day 4 (2010-01-04): Empty day, N_4 = 0
    df = pd.DataFrame(
        {
            "event_idx": np.arange(190, dtype=np.int64),
            "timestamp": np.concatenate([ts_d1, ts_d2, ts_d3]),
            "relation_id": np.zeros(190, dtype=np.int8),
            "score": np.concatenate([scores_d1, scores_d2, scores_d3]),
            "label": np.concatenate([labels_d1, labels_d2, labels_d3]),
        }
    )

    res = compute_daily_triage_metrics(
        df,
        budgets=(20, 50, 100),
        primary_k=50,
        expected_days=["2010-01-01", "2010-01-02", "2010-01-03", "2010-01-04"],
    )

    assert res["total_calendar_days"] == 4
    assert res["evaluated_days_count"] == 3
    assert res["empty_days_count"] == 1
    assert res["positive_days_count"] == 2
    assert res["peaceful_days_count"] == 1

    # Hand-calculated exact values at K = 50:
    # Day 1: Prec_1 = 5/50 = 0.10, Rec_1 = 5/10 = 0.50, FP_1 = 45.0
    # Day 2: Prec_2 = 0/50 = 0.00, Rec_2 = None,        FP_2 = 50.0
    # Day 3: Prec_3 = 2/10 = 0.20, Rec_3 = 2/2  = 1.00, FP_3 = 8.0
    # Day 4: Empty (N_4 = 0), skipped in denominators
    np.testing.assert_allclose(
        res["macro_precision_at_k_all_days"], (0.10 + 0.0 + 0.20) / 3.0, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        res["macro_precision_at_k_positive_days"], (0.10 + 0.20) / 2.0, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        res["micro_precision_at_k"], 7.0 / 110.0, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        res["macro_recall_at_k_positive_days"], (0.50 + 1.0) / 2.0, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        res["micro_recall_at_k"], 7.0 / 12.0, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        res["mean_false_alarms_peaceful_days"], 50.0, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        res["mean_false_alarms_per_day"], (45.0 + 50.0 + 8.0) / 3.0, rtol=0, atol=1e-12
    )


# ---------------------------------------------------------------------------
# 5. Scenario / Incident-Level Recall@K (Exact & Hypergeometric Tied)
# ---------------------------------------------------------------------------


def test_scenario_incident_level_recall_at_k_exact_and_tied() -> None:
    """Verify analytical hypergeometric Scenario-Recall@K across 3 scenarios to 1e-12."""
    # Budget K = 5 on a 2-day stream:
    # Day 1 (10 events):
    #   - Scenario 1 has 3 positive events: 1 strictly above cutoff (score 0.99), 2 below cutoff (score 0.10)
    #     -> P(detect Scenario 1) = 1.0
    #   - Scenario 2 has 2 positive events, both strictly below cutoff (score 0.05)
    #     -> P(detect Scenario 2) = 0.0
    #   - 5 background events filling top-5 (scores 0.90, 0.85, 0.80, 0.75) and bottom (0.01)
    d1_scores = np.array(
        [0.99, 0.90, 0.85, 0.80, 0.75, 0.10, 0.10, 0.05, 0.05, 0.01], dtype=np.float64
    )
    d1_labels = np.array([1, 0, 0, 0, 0, 1, 1, 1, 1, 0], dtype=np.int8)
    d1_scenarios = np.array([1, -1, -1, -1, -1, 1, 1, 2, 2, -1], dtype=np.int64)
    d1_ts = pd.date_range("2010-02-01 09:00:00", periods=10, freq="1min")

    # Day 2 (10 events) with budget K = 5:
    #   - 3 background events strictly above cutoff (scores 0.95, 0.92, 0.91) -> n_> = 3, so r_d = 5 - 3 = 2 slots left
    #   - 5 events tied at cutoff score = 0.50 (n_= = 5), of which m = 2 belong to Scenario 3!
    #   - 2 background events strictly below cutoff (score = 0.10)
    #   -> P(miss Scenario 3 on Day 2) = C(5 - 2, 2) / C(5, 2) = 3 / 10 = 0.30
    #   -> P(detect Scenario 3) = 1 - 0.30 = 0.70
    d2_scores = np.array(
        [0.95, 0.92, 0.91, 0.50, 0.50, 0.50, 0.50, 0.50, 0.10, 0.10], dtype=np.float64
    )
    d2_labels = np.array([0, 0, 0, 0, 0, 0, 1, 1, 0, 0], dtype=np.int8)
    d2_scenarios = np.array([-1, -1, -1, -1, -1, -1, 3, 3, -1, -1], dtype=np.int64)
    d2_ts = pd.date_range("2010-02-02 09:00:00", periods=10, freq="1min")

    df = pd.DataFrame(
        {
            "event_idx": np.arange(20, dtype=np.int64),
            "timestamp": np.concatenate([d1_ts, d2_ts]),
            "relation_id": np.zeros(20, dtype=np.int8),
            "score": np.concatenate([d1_scores, d2_scores]),
            "label": np.concatenate([d1_labels, d2_labels]),
            "scenario_id": np.concatenate([d1_scenarios, d2_scenarios]),
        }
    )

    res = compute_daily_triage_metrics_for_k(df, budget_k=5)

    assert res["active_scenarios_count"] == 3
    np.testing.assert_allclose(
        res["per_scenario_detection_prob"]["1"], 1.0, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        res["per_scenario_detection_prob"]["2"], 0.0, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        res["per_scenario_detection_prob"]["3"], 0.70, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        res["scenario_recall_at_k"], (1.0 + 0.0 + 0.70) / 3.0, rtol=0, atol=1e-12
    )


# ---------------------------------------------------------------------------
# 6. Paired Moving-Block Bootstrap & Multi-Seed Aggregation
# ---------------------------------------------------------------------------


def test_paired_moving_block_bootstrap_determinism_and_reliability_guard() -> None:
    """Verify 2,000-replicate 7d/1d/14d paired block bootstrap, determinism, and <95% reliability flag."""
    # Construct a 21-day synthetic stream (20 events per day = 420 events)
    n_days = 21
    events_per_day = 20
    n_total = n_days * events_per_day

    timestamps = []
    labels = np.zeros(n_total, dtype=np.int8)
    for d in range(n_days):
        day_start = pd.Timestamp("2010-03-01 08:00:00") + pd.Timedelta(days=d)
        for e in range(events_per_day):
            timestamps.append(day_start + pd.Timedelta(minutes=15 * e))
        # Inject 2 positives on every other day (11 positive days out of 21)
        if d % 2 == 0:
            labels[d * events_per_day] = 1
            labels[d * events_per_day + 1] = 1

    annot_df = pd.DataFrame(
        {
            "event_idx": np.arange(n_total, dtype=np.int64),
            "timestamp": timestamps,
            "relation_id": np.tile(np.array([0, 1], dtype=np.int8), n_total // 2),
            "label": labels,
        }
    )

    # Create 3 aligned seeds for Model A (strong detector) and Model B (weaker detector)
    preds_a: dict[int, pd.DataFrame] = {}
    preds_b: dict[int, pd.DataFrame] = {}
    eval_dicts_a: dict[int, dict[str, object]] = {}

    for seed_val in (101, 202, 303):
        rng_s = np.random.default_rng(seed_val)
        scores_a = rng_s.uniform(0.05, 0.45, size=n_total) + labels * 0.50
        scores_b = rng_s.uniform(0.10, 0.70, size=n_total) + labels * 0.15

        preds_a[seed_val] = pd.DataFrame(
            {"event_idx": annot_df["event_idx"], "score": scores_a}
        )
        preds_b[seed_val] = pd.DataFrame(
            {"event_idx": annot_df["event_idx"], "score": scores_b}
        )
        eval_dicts_a[seed_val] = evaluate_predictions(
            preds_a[seed_val], annot_df, model_name="model_a", split="test", seed=seed_val
        )

    # 1. Verify multi-seed summary aggregation (sample mean and ddof=1 sample std)
    seed_summary = summarize_multi_seed_runs(eval_dicts_a)
    assert seed_summary["n_seeds"] == 3
    assert seed_summary["ddof"] == 1
    ap_vals = [
        eval_dicts_a[s]["metrics"]["ap_overall"] for s in (101, 202, 303)  # type: ignore[index]
    ]
    np.testing.assert_allclose(
        seed_summary["means"]["ap_overall"], np.mean(ap_vals), rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        seed_summary["stds"]["ap_overall"], np.std(ap_vals, ddof=1), rtol=0, atol=1e-12
    )
    # Single-seed summary uses ddof=0 -> std == 0.0
    single_seed_summary = summarize_multi_seed_runs({101: eval_dicts_a[101]})
    assert single_seed_summary["stds"]["ap_overall"] == 0.0

    # 2. Run 2,000-replicate paired moving-block bootstrap with sensitivity checks (7d, 1d, 14d)
    boot_bundle = run_bootstrap_with_sensitivity(
        preds_a,
        preds_b,
        annot_df,
        n_replicates=2000,
        primary_block_days=7,
        sensitivity_block_days=(1, 14),
        seed=42,
        budget_k=5,
        model_a_name="proposed_ctdg",
        model_b_name="ref_ctdg",
    )
    boot_7d = boot_bundle["primary_7d"]
    assert boot_7d["n_replicates"] == 2000
    assert boot_7d["evaluation_duration_days"] == 21
    assert boot_7d["available_moving_blocks"] == 15  # 21 - 7 + 1
    assert boot_7d["interval_reliable"] is True
    assert boot_7d["delta_ap_overall"]["observed_delta"] > 0.0
    assert boot_7d["delta_ap_overall"]["ci_95_lower"] > 0.0
    assert "1d" in boot_bundle["sensitivity"]
    assert "14d" in boot_bundle["sensitivity"]

    # 3. Bit-for-bit determinism when run a second time with the same seed
    boot_7d_repeat = run_paired_block_bootstrap(
        preds_a,
        preds_b,
        annot_df,
        n_replicates=2000,
        block_length_days=7,
        seed=42,
        budget_k=5,
        model_a_name="proposed_ctdg",
        model_b_name="ref_ctdg",
    )
    for m_key in (
        "delta_ap_overall",
        "delta_macro_precision_at_k_all_days",
        "delta_macro_precision_at_k_positive_days",
        "delta_micro_precision_at_k",
        "delta_recall_at_k",
    ):
        np.testing.assert_allclose(
            boot_7d["metrics"][m_key]["ci_95"],
            boot_7d_repeat["metrics"][m_key]["ci_95"],
            rtol=0,
            atol=1e-15,
        )
        np.testing.assert_allclose(
            boot_7d["metrics"][m_key]["bootstrap_mean"],
            boot_7d_repeat["metrics"][m_key]["bootstrap_mean"],
            rtol=0,
            atol=1e-15,
        )

    # 4. Self-comparison (Model A vs. Model A) yields exact 0.0 deltas and [0.0, 0.0] CIs
    boot_self = run_paired_block_bootstrap(
        preds_a,
        preds_a,
        annot_df,
        n_replicates=2000,
        block_length_days=7,
        seed=42,
        budget_k=5,
    )
    for m_key in (
        "delta_ap_overall",
        "delta_macro_precision_at_k_all_days",
        "delta_micro_precision_at_k",
        "delta_recall_at_k",
    ):
        np.testing.assert_allclose(
            boot_self["metrics"][m_key]["observed_delta"], 0.0, rtol=0, atol=1e-15
        )
        np.testing.assert_allclose(
            boot_self["metrics"][m_key]["ci_95"], [0.0, 0.0], rtol=0, atol=1e-15
        )

    # 5. Sparse-positive reliability guard (< 95% valid replicates):
    # Only Day 0 has a positive label out of 21 days -> only 1 of the 15 7-day blocks (B_0)
    # contains a positive event! In 3 draws from 15 blocks, P(no positive block) = (14/15)^3 ~= 81.3% > 5%.
    sparse_annot = annot_df.copy()
    sparse_labels = np.zeros(n_total, dtype=np.int8)
    sparse_labels[0] = 1
    sparse_annot["label"] = sparse_labels

    boot_sparse = run_paired_block_bootstrap(
        preds_a,
        preds_b,
        sparse_annot,
        n_replicates=2000,
        block_length_days=7,
        seed=42,
        budget_k=5,
    )
    # Undefined replicates are NEVER redrawn: valid + undefined == 2000
    ap_sparse_rec = boot_sparse["delta_ap_overall"]
    assert ap_sparse_rec["valid_replicates"] + ap_sparse_rec["undefined_replicates"] == 2000
    assert ap_sparse_rec["undefined_replicates"] > 100
    assert ap_sparse_rec["valid_fraction"] < 0.95
    assert ap_sparse_rec["interval_reliable"] is False
    assert boot_sparse["interval_reliable"] is False


# ---------------------------------------------------------------------------
# 7. Runner Validation Guards & End-to-End Integration on Synthetic Stream
# ---------------------------------------------------------------------------


def test_runner_validation_guards_and_end_to_end_synthetic_fixture(
    tmp_path: Path,
) -> None:
    """Verify runner failure guards and full end-to-end integration with Issue 4.2 baselines."""
    bundle = generate_synthetic_stream(num_events=600, seed=2026)
    val_df = bundle.val
    annot_df = bundle.annotations

    # Construct a valid prediction table first
    good_scores = np.linspace(0.1, 0.9, len(val_df))
    good_pred = format_predictions_table(val_df, good_scores)

    # 1. Missing event_idx row
    missing_pred = good_pred.iloc[:-1].copy()
    eval_missing = evaluate_predictions(
        missing_pred, annot_df, events_df=val_df, strict=False
    )
    assert eval_missing["run_status"]["status"] == "failed"
    assert eval_missing["run_status"]["valid_for_primary_comparison"] is False
    assert eval_missing["counts"]["unmatched_events"] == 1
    assert eval_missing["metrics"]["ap_overall"] is None
    with pytest.raises(ValueError, match="missing_target_predictions"):
        evaluate_predictions(missing_pred, annot_df, events_df=val_df, strict=True)

    # 2. Duplicate event_idx row
    dup_pred = pd.concat([good_pred, good_pred.iloc[[0]]], ignore_index=True)
    eval_dup = evaluate_predictions(dup_pred, annot_df, events_df=val_df, strict=False)
    assert eval_dup["run_status"]["valid_for_primary_comparison"] is False
    assert "duplicate_event_idx" in eval_dup["run_status"]["reasons"]
    with pytest.raises(ValueError, match="duplicate_event_idx"):
        evaluate_predictions(dup_pred, annot_df, events_df=val_df, strict=True)

    # 3. Error status row
    err_pred = good_pred.copy()
    err_pred.loc[0, "status"] = "error"
    err_pred.loc[0, "score"] = np.nan
    err_pred.loc[0, "error_reason"] = "timeout"
    eval_err = evaluate_predictions(err_pred, annot_df, events_df=val_df, strict=False)
    assert eval_err["run_status"]["valid_for_primary_comparison"] is False
    assert eval_err["counts"]["failed_events"] == 1
    with pytest.raises(ValueError, match="error_status_rows"):
        evaluate_predictions(err_pred, annot_df, events_df=val_df, strict=True)

    # 4. Non-finite (NaN / Inf) score with status == "ok"
    inf_pred = good_pred.copy()
    inf_pred.loc[0, "score"] = np.inf
    eval_inf = evaluate_predictions(inf_pred, annot_df, events_df=val_df, strict=False)
    assert eval_inf["run_status"]["valid_for_primary_comparison"] is False
    with pytest.raises(ValueError, match="nonfinite_scores"):
        evaluate_predictions(inf_pred, annot_df, events_df=val_df, strict=True)

    # 5. Verify optional decomposed score columns and UNIX epoch timestamp support
    epoch_days = derive_calendar_days(pd.Series([0, 86400, 172800], dtype="int64"))
    assert list(epoch_days) == ["1970-01-01", "1970-01-02", "1970-01-03"]

    decomp_pred = good_pred.copy()
    decomp_pred["score_struct"] = good_scores * 0.4
    decomp_pred["score_temp"] = good_scores * 0.3
    decomp_pred["score_context"] = good_scores * 0.2
    decomp_pred["score_cross"] = good_scores * 0.1
    eval_decomp = evaluate_predictions(
        decomp_pred, annot_df, events_df=val_df, strict=True
    )
    assert eval_decomp["decomposed_scores"] is not None
    assert eval_decomp["decomposed_scores"]["all_finite"] is True
    assert set(eval_decomp["decomposed_scores"]["present_columns"]) == {
        "score_struct",
        "score_temp",
        "score_context",
        "score_cross",
    }

    # 6. End-to-end integration across EdgeBank, MIDAS-R, and Isolation Forest
    detectors = [
        ("edgebank", EdgeBankDetector(mode="infinite", scoring="binary"), False),
        ("midas_r", MidasRDetector(num_rows=2, num_buckets=512, seed=42), False),
        ("iforest", IsolationForestDetector(n_estimators=50, seed=42), True),
    ]

    required_top_keys = {
        "model",
        "split",
        "seed",
        "protocol_version",
        "code_commit",
        "data_version",
        "split_manifest",
        "checkpoint_id",
        "config",
        "run_status",
        "counts",
        "metrics",
        "evaluation_settings",
        "history_coverage",
        "resources",
    }

    for model_name, det, train_applicable in detectors:
        pred_df, eval_dict, tracker = run_detector_evaluation(
            det,
            train_df=bundle.train,
            target_df=bundle.val,
            annotations_df=bundle.annotations,
            warmup_df=bundle.warmup,
            model_name=model_name,
            split="val",
            seed=42,
            batch_size=100,
            train_applicable=train_applicable,
            output_dir=tmp_path,
            config={"detector": model_name},
        )

        assert len(pred_df) == len(bundle.val)
        assert eval_dict["run_status"]["status"] == "ok"
        assert eval_dict["run_status"]["valid_for_primary_comparison"] is True
        assert required_top_keys.issubset(eval_dict.keys())

        # Check saved Parquet and JSON artifacts
        pred_path = tmp_path / build_predictions_filename(model_name, "val", 42)
        eval_path = tmp_path / build_evaluation_filename(model_name, "val", 42)
        assert pred_path.exists()
        assert eval_path.exists()

        raw_json_text = eval_path.read_text(encoding="utf-8")
        assert "NaN" not in raw_json_text
        assert "Infinity" not in raw_json_text
        loaded_json = json.loads(raw_json_text)

        assert loaded_json["counts"]["expected_events"] == len(bundle.val)
        assert loaded_json["counts"]["scored_events"] == len(bundle.val)
        assert loaded_json["counts"]["failed_events"] == 0
        assert loaded_json["resources"]["infer_ms_per_1k"] > 0.0
        assert loaded_json["resources"]["peak_ram_mb"] > 0.0
        assert loaded_json["history_coverage"]["total_events"] == len(bundle.val)


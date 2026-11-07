"""Comprehensive causality, batch-equivalence, and contract unit tests for Issue 4.2.

Covers ``StreamAnomalyDetector``, ``EdgeBankDetector``, ``MidasRDetector``, and
``IsolationForestDetector`` against all requirements in:
- ``docs/protocol/03-3-Interface-Spec.md``
- ``docs/protocol/03-2-Evaluation-and-Comparisons.md``
- ``docs/protocol/03-1-Task-and-Splits.md``
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models import (
    ACTION_CONNECT,
    ACTION_DISCONNECT,
    ACTION_LOGOFF,
    ACTION_LOGON,
    AVAILABILITY_MASK_COLUMNS,
    ELAPSED_TIME_COLUMNS,
    OBSERVED_EVENT_COLUMNS,
    RELATION_DEVICE_EVENT,
    RELATION_SESSION_EVENT,
    CausalHistoryFeatureTracker,
    EdgeBankDetector,
    IsolationForestDetector,
    MidasRDetector,
    StreamAnomalyDetector,
    assert_valid_feature_names,
    build_predictions_filename,
    format_predictions_table,
    iter_consecutive_timestamp_groups,
    iter_timestamp_group_batches,
    save_predictions_parquet,
    validate_observed_event_dataframe,
    validate_predictions_table,
)
from tests.fixtures.synthetic_stream import (
    SyntheticStreamBundle,
    compute_causal_elapsed_features,
    generate_synthetic_stream,
)


@pytest.mark.parametrize('factory', [EdgeBankDetector, MidasRDetector,
    lambda: IsolationForestDetector(n_estimators=8)])
@pytest.mark.parametrize('first_method,next_method', [
    ('update_state', 'update_state'), ('update_state', 'score_and_update'),
    ('score_and_update', 'update_state'), ('score_and_update', 'score_and_update')])
def test_replay_boundaries_between_calls(factory, first_method, next_method, synthetic_bundle):
    model = factory()
    model.fit(synthetic_bundle.train, warmup=synthetic_bundle.warmup)
    model.reset_state()
    model.update_state(synthetic_bundle.warmup)
    model.update_state(synthetic_bundle.train)
    groups = list(iter_consecutive_timestamp_groups(synthetic_bundle.val))
    getattr(model, first_method)(groups[1])
    for invalid in (groups[0], groups[1]):
        with pytest.raises(ValueError, match='advance strictly'):
            getattr(model, next_method)(invalid)
    # Rejection must not commit anything; the next strictly later group is valid.
    getattr(model, next_method)(groups[2])
    model.reset_state()
    model.update_state(synthetic_bundle.warmup)


@pytest.mark.parametrize('factory', [EdgeBankDetector, MidasRDetector,
    lambda: IsolationForestDetector(n_estimators=8)])
@pytest.mark.parametrize('offset', [0, 1])
def test_fit_rejects_equal_or_future_warmup(factory, offset, synthetic_bundle):
    warm = synthetic_bundle.warmup.iloc[-1:].copy()
    warm['timestamp'] = synthetic_bundle.train.timestamp.iloc[0] + pd.Timedelta(seconds=offset)
    with pytest.raises(ValueError):
        factory().fit(synthetic_bundle.train, warmup=warm)


@pytest.mark.parametrize('factory', [EdgeBankDetector, MidasRDetector,
    lambda: IsolationForestDetector(n_estimators=8)])
def test_simultaneous_group_cannot_be_split_between_calls(factory, synthetic_bundle):
    model = factory()
    model.fit(synthetic_bundle.train, warmup=synthetic_bundle.warmup)
    # The validation fixture has single-event timestamps; add a distinct simultaneous event.
    group = pd.concat([synthetic_bundle.val.iloc[:1]]*2, ignore_index=True)
    group.loc[1, 'raw_id'] = str(group.loc[0, 'raw_id']) + '_COPY'
    group.loc[1, 'event_idx'] += 100000
    model.score_and_update(group.iloc[:1])
    with pytest.raises(ValueError, match='advance strictly'):
        model.score_and_update(group.iloc[1:])


def test_isolation_forest_agrees_with_41_features(synthetic_bundle):
    from src.data.features import compute_causal_features, count_columns
    events = synthetic_bundle.events.drop(columns=[*ELAPSED_TIME_COLUMNS, *AVAILABILITY_MASK_COLUMNS])
    prepared = compute_causal_features(events)
    tracker = CausalHistoryFeatureTracker()
    for group in iter_consecutive_timestamp_groups(prepared):
        elapsed, masks, counts = tracker.extract_group_history_features(group, use_precomputed_elapsed=False)
        np.testing.assert_allclose(elapsed, group[list(ELAPSED_TIME_COLUMNS)], rtol=0, atol=0, equal_nan=True)
        np.testing.assert_array_equal(masks, group[list(AVAILABILITY_MASK_COLUMNS)])
        np.testing.assert_array_equal(counts, group[list(count_columns())])
        tracker.update_group(group)
    parts = {s: prepared[prepared.split == s] for s in ('warmup', 'train', 'val')}
    predictions = []
    for precomputed in (True, False):
        model = IsolationForestDetector(n_estimators=8, seed=42, use_precomputed_elapsed=precomputed)
        model.fit(parts['train'], warmup=parts['warmup'])
        with pytest.raises(ValueError, match='advance strictly'):
            model.score_and_update(parts['train'])  # fit leaves end-of-training state
        predictions.append(model.score_and_update(parts['val']))
    np.testing.assert_array_equal(*predictions)


def test_failure_artifacts_save_by_default_but_fail_primary_validation(tmp_path):
    predictions = format_predictions_table([1, 2, 3], [0.2, np.nan, np.inf])
    path = save_predictions_parquet(predictions, tmp_path / 'failed.parquet')
    saved = pd.read_parquet(path)
    assert saved.status.tolist() == ['ok', 'error', 'error']
    assert saved.loc[1:, 'score'].isna().all()
    assert saved.loc[1:, 'error_reason'].tolist() == ['nonfinite_score']*2
    with pytest.raises(ValueError, match='failed event'):
        validate_predictions_table(saved)
    custom = format_predictions_table([1], [0.1], status=['error'], error_reason=['scoring failed'])
    assert custom.error_reason.iloc[0] == 'scoring failed'
    bad = format_predictions_table([1], [0.1])
    bad.loc[0, 'error_reason'] = 'should be null'
    with pytest.raises(ValueError, match='null error_reason'):
        validate_predictions_table(bad)
    custom.loc[0, 'score'] = np.inf
    with pytest.raises(ValueError, match='null/NaN'):
        validate_predictions_table(custom, require_all_ok=False)


@pytest.fixture(scope="module")
def synthetic_bundle() -> SyntheticStreamBundle:
    """Reusable deterministic synthetic stream fixture (~800 events across 4 splits)."""
    return generate_synthetic_stream(num_events=800, seed=2026)


def _make_all_detectors() -> list[tuple[str, StreamAnomalyDetector]]:
    """Construct representative instances of all three baseline detector tiers."""
    return [
        (
            "edgebank_inf_binary",
            EdgeBankDetector(mode="infinite", scoring="binary"),
        ),
        (
            "edgebank_win_invcount",
            EdgeBankDetector(
                mode="windowed",
                window_seconds=3 * 86400.0,
                scoring="inverse_count",
            ),
        ),
        (
            "midas_r_raw",
            MidasRDetector(
                num_rows=2,
                num_buckets=2719,
                tick_width_seconds=60.0,
                decay_factor=0.5,
                use_log1p=False,
                seed=42,
            ),
        ),
        (
            "midas_r_log1p",
            MidasRDetector(
                num_rows=3,
                num_buckets=1031,
                tick_width_seconds=60.0,
                decay_factor=0.5,
                use_log1p=True,
                seed=42,
            ),
        ),
        (
            "iforest_onehot_precomp",
            IsolationForestDetector(
                n_estimators=32,
                categorical_encoding="one_hot",
                missing_elapsed_strategy="zero",
                use_precomputed_elapsed=True,
                seed=42,
                n_jobs=1,
            ),
        ),
        (
            "iforest_freq_dynamic",
            IsolationForestDetector(
                n_estimators=32,
                categorical_encoding="frequency",
                missing_elapsed_strategy="train_median",
                use_precomputed_elapsed=False,
                seed=42,
                n_jobs=1,
            ),
        ),
    ]


# ---------------------------------------------------------------------------
# 1. Synthetic Fixture, Schema, and Forbidden-Column Guard Tests
# ---------------------------------------------------------------------------


def test_synthetic_stream_fixture_completeness(
    synthetic_bundle: SyntheticStreamBundle,
) -> None:
    """Verify the synthetic stream satisfies all 03-3 completion check properties."""
    events = synthetic_bundle.events
    annotations = synthetic_bundle.annotations

    assert 600 <= len(events) <= 1000
    assert len(annotations) == len(events)

    # Check all required columns exist in observed events and evaluator annotations
    for col in (*OBSERVED_EVENT_COLUMNS, *ELAPSED_TIME_COLUMNS, *AVAILABILITY_MASK_COLUMNS):
        assert col in events.columns
    for forbidden in ("label", "incident_ids", "scenario_ids"):
        assert forbidden not in events.columns
        assert forbidden in annotations.columns

    # Verify non-empty splits and that timestamp groups are never split across boundaries
    for sp in ("warmup", "train", "val", "test"):
        part = getattr(synthetic_bundle, sp)
        assert len(part) > 0, f"Split '{sp}' must not be empty."

    split_boundaries = [
        (synthetic_bundle.warmup, synthetic_bundle.train),
        (synthetic_bundle.train, synthetic_bundle.val),
        (synthetic_bundle.val, synthetic_bundle.test),
    ]
    for left_df, right_df in split_boundaries:
        assert left_df["timestamp"].iloc[-1] < right_df["timestamp"].iloc[0]

    # Verify all 4 actions across both relations appear
    assert set(events["relation_id"].unique().tolist()) == {
        RELATION_SESSION_EVENT,
        RELATION_DEVICE_EVENT,
    }
    assert set(events["action_id"].unique().tolist()) == {
        ACTION_LOGON,
        ACTION_LOGOFF,
        ACTION_CONNECT,
        ACTION_DISCONNECT,
    }

    # Verify cold-start users and computers in val and test
    seen_before_val_users = set(
        pd.concat([synthetic_bundle.warmup, synthetic_bundle.train])["src_id"].unique()
    )
    val_users = set(synthetic_bundle.val["src_id"].unique())
    assert len(val_users - seen_before_val_users) > 0, "Expected cold-start users in val."

    seen_before_test_users = seen_before_val_users | val_users
    test_users = set(synthetic_bundle.test["src_id"].unique())
    assert len(test_users - seen_before_test_users) > 0, "Expected cold-start users in test."

    # Verify absent cross-relation history exists
    assert (~events["has_prior_user_device"]).any()
    assert (~events["has_prior_user_session"]).any()

    # Verify simultaneous timestamp groups (>= 3 events sharing exact timestamp) exist
    ts_counts = events["timestamp"].value_counts()
    assert (ts_counts >= 6).sum() >= 4

    # Verify precomputed elapsed features match CausalHistoryFeatureTracker bit-for-bit
    tracker = CausalHistoryFeatureTracker()
    for group in iter_consecutive_timestamp_groups(events):
        el_dyn, mk_dyn, _ = tracker.extract_group_history_features(
            group, use_precomputed_elapsed=False
        )
        el_pre, mk_pre, _ = tracker.extract_group_history_features(
            group, use_precomputed_elapsed=True
        )
        np.testing.assert_array_equal(mk_dyn, mk_pre)
        np.testing.assert_allclose(el_dyn, el_pre, rtol=0, atol=1e-9, equal_nan=True)
        tracker.update_group(group)


@pytest.mark.parametrize("forbidden_col", ["label", "incident_ids", "scenario_ids", "file_tree"])
def test_forbidden_columns_guard_raises_across_all_detectors(
    synthetic_bundle: SyntheticStreamBundle,
    forbidden_col: str,
) -> None:
    """Verify passing evaluator-only or prohibited columns into model methods raises ValueError."""
    train_bad = synthetic_bundle.train.copy()
    train_bad[forbidden_col] = 0

    for name, detector in _make_all_detectors():
        with pytest.raises(ValueError, match="Forbidden"):
            detector.fit(train_bad)

        detector.fit(synthetic_bundle.train, warmup=synthetic_bundle.warmup)
        with pytest.raises(ValueError, match="Forbidden"):
            detector.update_state(train_bad.iloc[:5])
        with pytest.raises(ValueError, match="Forbidden"):
            detector.score_and_update(train_bad.iloc[:5])

    with pytest.raises(ValueError, match="Prohibited"):
        assert_valid_feature_names(["role_id", forbidden_col if forbidden_col != "file_tree" else "event_idx"])


def test_schema_sort_and_relation_action_validation_guards(
    synthetic_bundle: SyntheticStreamBundle,
) -> None:
    """Verify invalid relation/action pairs and out-of-order rows fail validation."""
    df_valid = synthetic_bundle.train.iloc[:20].copy().reset_index(drop=True)
    validate_observed_event_dataframe(df_valid, require_full_schema=True)

    # 1. Illegal (relation_id=0, action_id=2 [Connect])
    df_bad_pair = df_valid.copy()
    df_bad_pair.loc[0, "relation_id"] = np.int8(RELATION_SESSION_EVENT)
    df_bad_pair.loc[0, "action_id"] = np.int8(ACTION_CONNECT)
    with pytest.raises(ValueError, match="Invalid \\(relation_id, action_id\\)"):
        validate_observed_event_dataframe(df_bad_pair)

    # 2. Out-of-order timestamps
    df_unsorted = df_valid.iloc[::-1].reset_index(drop=True)
    with pytest.raises(ValueError, match="not sorted chronologically"):
        validate_observed_event_dataframe(df_unsorted)

    # 3. Equal-timestamp tie-break violation on raw_id
    t_same = pd.Timestamp("2010-01-10 12:00:00")
    df_tie_bad = df_valid.iloc[:2].copy().reset_index(drop=True)
    df_tie_bad["timestamp"] = t_same
    df_tie_bad["relation_id"] = np.int8(RELATION_SESSION_EVENT)
    df_tie_bad["action_id"] = np.int8(ACTION_LOGON)
    df_tie_bad.loc[0, "raw_id"] = "SESS_ZZZ"
    df_tie_bad.loc[1, "raw_id"] = "SESS_AAA"
    with pytest.raises(ValueError, match="tie-break order violated"):
        validate_observed_event_dataframe(df_tie_bad)


def test_predictions_artifact_formatting_and_parquet_io(
    synthetic_bundle: SyntheticStreamBundle,
    tmp_path: Path,
) -> None:
    """Verify predictions_<model>_<split>_seed<S>.parquet formatting and validation."""
    val_df = synthetic_bundle.val

    for name, detector in _make_all_detectors():
        detector.fit(synthetic_bundle.train, warmup=synthetic_bundle.warmup)
        detector.reset_state()
        detector.update_state(synthetic_bundle.warmup)
        detector.update_state(synthetic_bundle.train)

        scores = detector.score_and_update(val_df)
        assert scores.dtype == np.float64
        assert scores.shape == (len(val_df),)
        assert np.all(np.isfinite(scores))

        pred_df = format_predictions_table(val_df, scores)
        assert list(pred_df.columns) == ["event_idx", "score", "status", "error_reason"]
        assert (pred_df["status"] == "ok").all()
        assert pred_df["error_reason"].isna().all()

        fname = build_predictions_filename(name, "val", seed=42)
        out_path = save_predictions_parquet(
            pred_df,
            tmp_path / fname,
            expected_event_idx=val_df["event_idx"],
        )
        assert out_path.exists()

        reloaded = pd.read_parquet(out_path)
        validate_predictions_table(reloaded, expected_event_idx=val_df["event_idx"])
        np.testing.assert_allclose(reloaded["score"].to_numpy(), scores, rtol=0, atol=1e-15)

    # Verify nonfinite score triggers status='error' and fails require_all_ok=True
    bad_scores = np.zeros(len(val_df), dtype=np.float64)
    bad_scores[3] = np.nan
    with pytest.raises(ValueError, match="failed event"):
        format_predictions_table(val_df, bad_scores, require_all_ok=True)

    err_df = format_predictions_table(val_df, bad_scores, require_all_ok=False)
    assert err_df.loc[3, "status"] == "error"
    assert pd.isna(err_df.loc[3, "score"])
    assert err_df.loc[3, "error_reason"] == "nonfinite_score"


# ---------------------------------------------------------------------------
# 2. Strict Score-Before-Update (No Lookahead) Check
# ---------------------------------------------------------------------------


def test_strict_score_before_update_no_future_leakage(
    synthetic_bundle: SyntheticStreamBundle,
) -> None:
    """Perturbing future timestamp groups must never alter scores at earlier timestamps."""
    val_orig = synthetic_bundle.val.copy().reset_index(drop=True)
    groups = list(iter_consecutive_timestamp_groups(val_orig))
    assert len(groups) >= 10

    # Cut point after the first half of timestamp groups
    cutoff_group_idx = len(groups) // 2
    cutoff_ts = groups[cutoff_group_idx - 1]["timestamp"].iloc[0]
    prefix_mask = (val_orig["timestamp"] <= cutoff_ts).to_numpy(dtype=bool)
    n_prefix = int(prefix_mask.sum())
    assert 10 <= n_prefix < len(val_orig)

    # Construct heavily perturbed copy of events strictly after cutoff_ts
    val_perturbed = val_orig.copy()
    future_slice = val_perturbed.index >= n_prefix
    val_perturbed.loc[future_slice, "src_id"] = 99999
    val_perturbed.loc[future_slice, "dst_id"] = 88888
    val_perturbed.loc[future_slice, "relation_id"] = np.int8(RELATION_DEVICE_EVENT)
    val_perturbed.loc[future_slice, "action_id"] = np.int8(ACTION_DISCONNECT)
    val_perturbed.loc[future_slice, "role_id"] = np.int32(777)
    val_perturbed.loc[future_slice, "dept_id"] = np.int32(777)

    # Recompute exact causal elapsed features on the combined warmup+train+val_perturbed stream
    combined_perturbed = pd.concat(
        [synthetic_bundle.warmup, synthetic_bundle.train, val_perturbed],
        ignore_index=True,
    )
    combined_perturbed = compute_causal_elapsed_features(combined_perturbed)
    val_perturbed = combined_perturbed.iloc[
        len(synthetic_bundle.warmup) + len(synthetic_bundle.train) :
    ].reset_index(drop=True)

    for name, detector in _make_all_detectors():
        detector.fit(synthetic_bundle.train, warmup=synthetic_bundle.warmup)

        # Run 1 on original val
        detector.reset_state()
        detector.update_state(synthetic_bundle.warmup)
        detector.update_state(synthetic_bundle.train)
        scores_orig = detector.score_and_update(val_orig)

        # Run 2 on future-perturbed val
        detector.reset_state()
        detector.update_state(synthetic_bundle.warmup)
        detector.update_state(synthetic_bundle.train)
        scores_pert = detector.score_and_update(val_perturbed)

        np.testing.assert_array_equal(
            scores_orig[:n_prefix],
            scores_pert[:n_prefix],
            err_msg=f"Future perturbation leaked into earlier scores for {name}",
        )


# ---------------------------------------------------------------------------
# 3. Simultaneous-Timestamp Independence Check
# ---------------------------------------------------------------------------


def test_simultaneous_timestamp_independence_and_subsequent_visibility(
    synthetic_bundle: SyntheticStreamBundle,
) -> None:
    """Simultaneous identical new edges must get identical pre-update scores, and t+1s sees both."""
    u_star = 77777
    v_star = 88888
    t_sim = pd.Timestamp("2010-01-25 10:00:00")
    t_next = pd.Timestamp("2010-01-25 10:00:01")

    probe_raw = pd.DataFrame(
        [
            {
                "event_idx": 900001,
                "raw_id": "SESS_PROBE_01",
                "timestamp": t_sim,
                "src_id": u_star,
                "dst_id": v_star,
                "relation_id": RELATION_SESSION_EVENT,
                "action_id": ACTION_LOGON,
                "split": "val",
                "role_id": 1,
                "dept_id": 10,
            },
            {
                "event_idx": 900002,
                "raw_id": "SESS_PROBE_02",
                "timestamp": t_sim,
                "src_id": u_star,
                "dst_id": v_star,
                "relation_id": RELATION_SESSION_EVENT,
                "action_id": ACTION_LOGON,
                "split": "val",
                "role_id": 1,
                "dept_id": 10,
            },
            {
                "event_idx": 900003,
                "raw_id": "SESS_PROBE_03",
                "timestamp": t_next,
                "src_id": u_star,
                "dst_id": v_star,
                "relation_id": RELATION_SESSION_EVENT,
                "action_id": ACTION_LOGON,
                "split": "val",
                "role_id": 1,
                "dept_id": 10,
            },
        ]
    )
    probe_df = compute_causal_elapsed_features(probe_raw)

    # Verify causal elapsed precomputation on the probe group
    assert not probe_df.loc[0, "has_prior_pair_session"]
    assert not probe_df.loc[1, "has_prior_pair_session"]
    assert probe_df.loc[2, "has_prior_pair_session"]
    assert probe_df.loc[2, "elapsed_pair_session_seconds"] == pytest.approx(1.0)

    # 1. EdgeBank (binary & inverse_count)
    eb_bin = EdgeBankDetector(mode="infinite", scoring="binary")
    eb_bin.fit(synthetic_bundle.train, warmup=synthetic_bundle.warmup)
    s_bin = eb_bin.score_and_update(probe_df)
    assert s_bin[0] == 1.0
    assert s_bin[1] == 1.0  # e_1 must NOT update memory before e_2 is scored!
    assert s_bin[2] == 0.0  # e_3 at t + 1s sees the edge in memory

    eb_inv = EdgeBankDetector(mode="infinite", scoring="inverse_count")
    eb_inv.fit(synthetic_bundle.train, warmup=synthetic_bundle.warmup)
    s_inv = eb_inv.score_and_update(probe_df)
    assert s_inv[0] == pytest.approx(1.0)
    assert s_inv[1] == pytest.approx(1.0)
    # e_3 sees BOTH prior events (prior_count == 2 -> score == 1 / (1 + 2) = 1/3)
    assert s_inv[2] == pytest.approx(1.0 / 3.0)

    # 2. MIDAS-R
    midas = MidasRDetector(tick_width_seconds=60.0, decay_factor=0.5, seed=42)
    midas.fit(synthetic_bundle.train, warmup=synthetic_bundle.warmup)
    s_midas = midas.score_and_update(probe_df)
    assert s_midas[0] == pytest.approx(s_midas[1], abs=1e-15)
    # At t + 1s (same 60s tick), prior count in tick is now 2, so e_3 hastilde{a}=3 > 1
    assert s_midas[2] > s_midas[0]

    # 3. Isolation Forest (both precomputed and dynamic tracker modes)
    for use_pre in (True, False):
        iforest = IsolationForestDetector(
            n_estimators=64,
            use_precomputed_elapsed=use_pre,
            seed=42,
        )
        iforest.fit(synthetic_bundle.train, warmup=synthetic_bundle.warmup)
        s_if = iforest.score_and_update(probe_df)
        assert s_if[0] == pytest.approx(s_if[1], abs=1e-15)
        assert s_if[2] != pytest.approx(s_if[0], abs=1e-6)


# ---------------------------------------------------------------------------
# 4. Batch-Size Invariance Check (Sequential vs. Mini-Batch Equivalence)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("batch_size", [1, 3, 25, 200, 500])
def test_batch_size_invariance_across_all_detectors(
    synthetic_bundle: SyntheticStreamBundle,
    batch_size: int,
) -> None:
    """Sequential timestamp-group scoring and mini-batch scoring must be bit-for-bit identical."""
    val_df = synthetic_bundle.val

    # First verify that iter_timestamp_group_batches never splits equal timestamps
    # and allows oversized groups when batch_size=3 < group size (6)
    batches = list(iter_timestamp_group_batches(val_df, batch_size=batch_size))
    assert sum(len(b) for b in batches) == len(val_df)
    for b_left, b_right in zip(batches[:-1], batches[1:], strict=True):
        assert b_left["timestamp"].iloc[-1] < b_right["timestamp"].iloc[0]

    for name, detector in _make_all_detectors():
        detector.fit(synthetic_bundle.train, warmup=synthetic_bundle.warmup)

        # Reference: 1 timestamp group at a time
        detector.reset_state()
        detector.update_state(synthetic_bundle.warmup)
        detector.update_state(synthetic_bundle.train)
        seq_scores_list = [
            detector.score_and_update(g)
            for g in iter_consecutive_timestamp_groups(val_df)
        ]
        scores_seq = np.concatenate(seq_scores_list)

        # Batched: mini-batches from iter_timestamp_group_batches
        detector.reset_state()
        detector.update_state(synthetic_bundle.warmup)
        detector.update_state(synthetic_bundle.train)
        batch_scores_list = [
            detector.score_and_update(b)
            for b in iter_timestamp_group_batches(val_df, batch_size=batch_size)
        ]
        scores_batched = np.concatenate(batch_scores_list)

        np.testing.assert_allclose(
            scores_seq,
            scores_batched,
            rtol=0,
            atol=1e-12,
            err_msg=f"Batch-size invariance failed for {name} at batch_size={batch_size}",
        )


# ---------------------------------------------------------------------------
# 5. Frozen-Checkpoint Prefix Replay Determinism Check
# ---------------------------------------------------------------------------


def test_frozen_checkpoint_prefix_replay_determinism(
    synthetic_bundle: SyntheticStreamBundle,
) -> None:
    """Replaying warmup + train after reset_state() must reproduce identical validation scores."""
    val_df = synthetic_bundle.val
    test_df = synthetic_bundle.test

    for name, detector in _make_all_detectors():
        detector.fit(synthetic_bundle.train, warmup=synthetic_bundle.warmup)

        # Snapshot IsolationForest fitted parameters to ensure evaluation never mutates them
        if isinstance(detector, IsolationForestDetector):
            assert detector._scaler is not None
            mean_before = detector._scaler.mean_.copy()
            scale_before = detector._scaler.scale_.copy()
            fill_before = detector._elapsed_fill_values.copy()

        # Pass 1: clean prefix replay -> score val
        detector.reset_state()
        detector.update_state(synthetic_bundle.warmup)
        detector.update_state(synthetic_bundle.train)
        val_scores_1 = detector.score_and_update(val_df)

        # Pollute dynamic state with test split events
        _ = detector.score_and_update(test_df)

        # Pass 2: reset_state -> replay warmup + train -> score val
        detector.reset_state()
        detector.update_state(synthetic_bundle.warmup)
        detector.update_state(synthetic_bundle.train)
        val_scores_2 = detector.score_and_update(val_df)

        np.testing.assert_array_equal(
            val_scores_1,
            val_scores_2,
            err_msg=f"Prefix replay determinism failed for {name}",
        )

        if isinstance(detector, IsolationForestDetector):
            assert detector._scaler is not None
            np.testing.assert_array_equal(detector._scaler.mean_, mean_before)
            np.testing.assert_array_equal(detector._scaler.scale_, scale_before)
            np.testing.assert_array_equal(detector._elapsed_fill_values, fill_before)


# ---------------------------------------------------------------------------
# 6. Sanity Behavioral Checks on Known Synthetic Anomalies
# ---------------------------------------------------------------------------


def test_sanity_edgebank_infinite_and_windowed_behavior(
    synthetic_bundle: SyntheticStreamBundle,
) -> None:
    """Verify EdgeBank scores unseen pairs higher than seen pairs and respects window expiry."""
    t0 = pd.Timestamp("2010-02-01 00:00:00")
    t1 = t0 + pd.Timedelta(hours=1)
    t2 = t0 + pd.Timedelta(hours=10)  # 9 hours after t1 (> 4h window)

    events = pd.DataFrame(
        [
            {
                "event_idx": 1,
                "raw_id": "S_1",
                "timestamp": t0,
                "src_id": 10,
                "dst_id": 200,
                "relation_id": RELATION_SESSION_EVENT,
                "action_id": ACTION_LOGON,
                "split": "train",
                "role_id": 1,
                "dept_id": 1,
            },
            {
                "event_idx": 2,
                "raw_id": "S_2",
                "timestamp": t1,
                "src_id": 10,
                "dst_id": 200,  # seen 1h ago
                "relation_id": RELATION_SESSION_EVENT,
                "action_id": ACTION_LOGON,
                "split": "val",
                "role_id": 1,
                "dept_id": 1,
            },
            {
                "event_idx": 3,
                "raw_id": "S_3",
                "timestamp": t1,
                "src_id": 99,
                "dst_id": 999,  # brand-new pair at t1
                "relation_id": RELATION_SESSION_EVENT,
                "action_id": ACTION_LOGON,
                "split": "val",
                "role_id": 1,
                "dept_id": 1,
            },
            {
                "event_idx": 4,
                "raw_id": "S_4",
                "timestamp": t2,
                "src_id": 10,
                "dst_id": 200,  # last seen at t1 (9h ago > 4h window)
                "relation_id": RELATION_SESSION_EVENT,
                "action_id": ACTION_LOGON,
                "split": "val",
                "role_id": 1,
                "dept_id": 1,
            },
        ]
    )

    eb_inf = EdgeBankDetector(mode="infinite", scoring="binary")
    eb_inf.fit(events.iloc[:1])
    eb_inf.reset_state()
    scores_inf = eb_inf.score_and_update(events)
    np.testing.assert_array_equal(scores_inf, [1.0, 0.0, 1.0, 0.0])

    # Windowed mode with W = 4 hours (14,400 seconds)
    eb_win = EdgeBankDetector(
        mode="windowed", window_seconds=4 * 3600.0, scoring="binary"
    )
    eb_win.fit(events.iloc[:1])
    eb_win.reset_state()
    scores_win = eb_win.score_and_update(events)
    # At t2 (9h after t1), edge (10, 200) has expired from the 4h window -> score 1.0
    np.testing.assert_array_equal(scores_win, [1.0, 0.0, 1.0, 1.0])


def test_sanity_midas_r_burst_detection() -> None:
    """Verify MidasRDetector assigns much higher score to a 50-edge burst than routine activity."""
    base_ts = pd.Timestamp("2010-02-01 08:00:00")
    rows: list[dict[str, object]] = []
    idx = 0

    # 20 ticks (1 minute each) of calm routine traffic: 1 event per minute
    for minute in range(20):
        idx += 1
        rows.append(
            {
                "event_idx": idx,
                "raw_id": f"SESS_{idx:05d}",
                "timestamp": base_ts + pd.Timedelta(minutes=minute),
                "src_id": 100 + (minute % 5),
                "dst_id": 1000 + (minute % 5),
                "relation_id": RELATION_SESSION_EVENT,
                "action_id": ACTION_LOGON,
                "split": "train",
                "role_id": 1,
                "dept_id": 1,
            }
        )

    # Routine single event at minute 25
    idx += 1
    rows.append(
        {
            "event_idx": idx,
            "raw_id": f"SESS_{idx:05d}",
            "timestamp": base_ts + pd.Timedelta(minutes=25),
            "src_id": 100,
            "dst_id": 1000,
            "relation_id": RELATION_SESSION_EVENT,
            "action_id": ACTION_LOGON,
            "split": "val",
            "role_id": 1,
            "dept_id": 1,
        }
    )
    routine_pos = len(rows) - 1

    # Sudden burst of 50 identical edges within tick minute 30 (spaced by 1 second)
    burst_start = base_ts + pd.Timedelta(minutes=30)
    for b_i in range(50):
        idx += 1
        rows.append(
            {
                "event_idx": idx,
                "raw_id": f"DEV_{idx:05d}",
                "timestamp": burst_start + pd.Timedelta(seconds=b_i),
                "src_id": 101,
                "dst_id": 1001,
                "relation_id": RELATION_DEVICE_EVENT,
                "action_id": ACTION_CONNECT,
                "split": "val",
                "role_id": 1,
                "dept_id": 1,
            }
        )

    df = pd.DataFrame(rows)
    midas = MidasRDetector(tick_width_seconds=60.0, decay_factor=0.5, seed=42)
    midas.fit(df.iloc[:20])
    midas.reset_state()
    scores = midas.score_and_update(df)

    routine_score = scores[routine_pos]
    max_burst_score = float(np.max(scores[routine_pos + 1 :]))
    assert max_burst_score > routine_score * 20.0
    assert max_burst_score > 100.0

    # Explicitly verify MIDAS-R sketch decay semantics across a 1-tick transition:
    # Total sketch count \hat{s} remains un-decayed (1.0), while current-tick sketch
    # count \hat{a} decays by decay_factor (0.5) before the new arrival is added.
    midas_decay = MidasRDetector(tick_width_seconds=60.0, decay_factor=0.5, seed=42)
    two_tick_df = pd.DataFrame(
        [
            {
                "event_idx": 1,
                "raw_id": "SESS_T1",
                "timestamp": base_ts,
                "src_id": 555,
                "dst_id": 5555,
                "relation_id": RELATION_SESSION_EVENT,
                "action_id": ACTION_LOGON,
                "split": "val",
                "role_id": 1,
                "dept_id": 1,
            },
            {
                "event_idx": 2,
                "raw_id": "SESS_T2",
                "timestamp": base_ts + pd.Timedelta(seconds=60),  # tick 2 (advanced by 1 tick)
                "src_id": 555,
                "dst_id": 5555,
                "relation_id": RELATION_SESSION_EVENT,
                "action_id": ACTION_LOGON,
                "split": "val",
                "role_id": 1,
                "dept_id": 1,
            },
        ]
    )
    # Process tick 1 event
    _ = midas_decay.score_and_update(two_tick_df.iloc[:1])
    u_probe = np.array([555], dtype=np.int64)
    v_probe = np.array([5555], dtype=np.int64)
    assert float(midas_decay._edge_total.query_2d(u_probe, v_probe)[0]) == pytest.approx(1.0)
    assert float(midas_decay._edge_current.query_2d(u_probe, v_probe)[0]) == pytest.approx(1.0)

    # At tick 2 (before adding the second event), pre-update \hat{s} is 1.0 (un-decayed)
    # and pre-update \hat{a} is 0.5 (decayed by 0.5^1).
    tick_k, decay_mult = midas_decay._compute_tick_and_decay(
        int(two_tick_df.iloc[1]["timestamp"].value)
    )
    assert tick_k == 2
    assert decay_mult == pytest.approx(0.5)
    s_hat = float(midas_decay._edge_total.query_2d(u_probe, v_probe)[0])
    a_hat = float(midas_decay._edge_current.query_2d(u_probe, v_probe)[0] * decay_mult)
    assert s_hat == pytest.approx(1.0)
    assert a_hat == pytest.approx(0.5)

    # After committing the tick 2 event, total count is 1.0 + 1.0 = 2.0 and
    # current-tick count is 0.5 + 1.0 = 1.5.
    _ = midas_decay.score_and_update(two_tick_df.iloc[1:2])
    assert float(midas_decay._edge_total.query_2d(u_probe, v_probe)[0]) == pytest.approx(2.0)
    assert float(midas_decay._edge_current.query_2d(u_probe, v_probe)[0]) == pytest.approx(1.5)


def test_sanity_isolation_forest_outlier_ranking(
    synthetic_bundle: SyntheticStreamBundle,
) -> None:
    """Verify IsolationForestDetector ranks extreme burst/context outliers above normal events."""
    iforest = IsolationForestDetector(
        n_estimators=100,
        categorical_encoding="one_hot",
        missing_elapsed_strategy="zero",
        use_precomputed_elapsed=True,
        seed=42,
    )
    iforest.fit(synthetic_bundle.train, warmup=synthetic_bundle.warmup)
    iforest.reset_state()
    iforest.update_state(synthetic_bundle.warmup)
    iforest.update_state(synthetic_bundle.train)

    # Normal validation events from regular users
    normal_slice = synthetic_bundle.val.iloc[:30].copy().reset_index(drop=True)
    normal_scores = iforest.score_and_update(normal_slice)

    # Construct an extreme out-of-distribution event:
    # unseen role/dept (999), weekend 03:30 AM timestamp, huge elapsed time on user session,
    # missing device history, preceded by a rapid burst of 25 device events in 25 seconds
    last_ts = normal_slice["timestamp"].iloc[-1]
    outlier_base_ts = pd.Timestamp("2010-01-31 03:30:00")  # Sunday 03:30 AM
    assert outlier_base_ts > last_ts

    burst_rows: list[dict[str, object]] = []
    for k in range(25):
        burst_rows.append(
            {
                "event_idx": 800000 + k,
                "raw_id": f"DEV_OUTLIER_{k:03d}",
                "timestamp": outlier_base_ts + pd.Timedelta(seconds=k),
                "src_id": 9999,
                "dst_id": 99999,
                "relation_id": RELATION_DEVICE_EVENT,
                "action_id": ACTION_DISCONNECT,
                "split": "val",
                "role_id": 999,
                "dept_id": 999,
                "elapsed_user_session_seconds": 1e7,
                "has_prior_user_session": True,
                "elapsed_user_device_seconds": 1.0 if k > 0 else np.nan,
                "has_prior_user_device": k > 0,
                "elapsed_computer_session_seconds": 1e7,
                "has_prior_computer_session": True,
                "elapsed_computer_device_seconds": 1.0 if k > 0 else np.nan,
                "has_prior_computer_device": k > 0,
                "elapsed_pair_session_seconds": np.nan,
                "has_prior_pair_session": False,
                "elapsed_pair_device_seconds": 1.0 if k > 0 else np.nan,
                "has_prior_pair_device": k > 0,
            }
        )
    outlier_df = pd.DataFrame(burst_rows)
    outlier_scores = iforest.score_and_update(outlier_df)

    # The extreme burst outlier should score strictly higher than the median normal validation event
    assert float(outlier_scores[-1]) > float(np.median(normal_scores))
    assert float(outlier_scores[-1]) > float(np.percentile(normal_scores, 90))

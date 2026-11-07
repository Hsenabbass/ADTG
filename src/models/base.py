"""Detector base contract, schema validation, causal batching, and prediction I/O.

Implements the shared interface specification from ``docs/protocol/03-3-Interface-Spec.md``
and ``docs/protocol/03-1-Task-and-Splits.md``:
- Canonical Observed-Event Table column definitions and dtypes
- Scoped elapsed-time features and availability masks
- Strict separation guard forbidding evaluator-only columns in model inputs
- Deterministic ordering and tie-breaking validation: ``(timestamp, relation_id, action_id, raw_id)``
- Chronological timestamp-group batching without splitting simultaneous events
- Abstract ``StreamAnomalyDetector`` enforcing intra-batch score-before-update causality
- Standardized prediction artifact formatting, validation, and Parquet serialization
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 1. Canonical Stream Schema Constants (03-3 §2 & 03-1 §2-3)
# ---------------------------------------------------------------------------

RELATION_SESSION_EVENT: int = 0
RELATION_DEVICE_EVENT: int = 1

ACTION_LOGON: int = 0
ACTION_LOGOFF: int = 1
ACTION_CONNECT: int = 2
ACTION_DISCONNECT: int = 3

VALID_RELATIONS: frozenset[int] = frozenset({RELATION_SESSION_EVENT, RELATION_DEVICE_EVENT})
VALID_ACTIONS_BY_RELATION: dict[int, frozenset[int]] = {
    RELATION_SESSION_EVENT: frozenset({ACTION_LOGON, ACTION_LOGOFF}),
    RELATION_DEVICE_EVENT: frozenset({ACTION_CONNECT, ACTION_DISCONNECT}),
}

VALID_SPLITS: frozenset[str] = frozenset({"warmup", "train", "val", "test"})

OBSERVED_EVENT_COLUMNS: tuple[str, ...] = (
    "event_idx",
    "raw_id",
    "timestamp",
    "src_id",
    "dst_id",
    "relation_id",
    "action_id",
    "split",
    "role_id",
    "dept_id",
)

OBSERVED_EVENT_DTYPES: dict[str, str] = {
    "event_idx": "int64",
    "raw_id": "string",
    "timestamp": "datetime64[ns]",
    "src_id": "int64",
    "dst_id": "int64",
    "relation_id": "int8",
    "action_id": "int8",
    "split": "string",
    "role_id": "int32",
    "dept_id": "int32",
}

SORT_KEY_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "relation_id",
    "action_id",
    "raw_id",
)

ELAPSED_TIME_COLUMNS: tuple[str, ...] = (
    "elapsed_user_session_seconds",
    "elapsed_user_device_seconds",
    "elapsed_computer_session_seconds",
    "elapsed_computer_device_seconds",
    "elapsed_pair_session_seconds",
    "elapsed_pair_device_seconds",
)

AVAILABILITY_MASK_COLUMNS: tuple[str, ...] = (
    "has_prior_user_session",
    "has_prior_user_device",
    "has_prior_computer_session",
    "has_prior_computer_device",
    "has_prior_pair_session",
    "has_prior_pair_device",
)

ELAPSED_TO_MASK_MAP: dict[str, str] = dict(
    zip(ELAPSED_TIME_COLUMNS, AVAILABILITY_MASK_COLUMNS, strict=True)
)

# Evaluator-only columns that must NEVER appear in model-facing DataFrames (03-3 §2)
FORBIDDEN_EVALUATOR_COLUMNS: frozenset[str] = frozenset(
    {
        "label",
        "incident_ids",
        "scenario_ids",
    }
)

# Administrative/join columns that may reside in observed-event tables for
# ordering/alignment, but must NEVER be consumed as predictive model features (03-3 §2)
FORBIDDEN_FEATURE_COLUMNS: frozenset[str] = FORBIDDEN_EVALUATOR_COLUMNS | frozenset(
    {
        "event_idx",
        "raw_id",
        "split",
        "file_tree",
    }
)

PREDICTION_COLUMNS: tuple[str, ...] = (
    "event_idx",
    "score",
    "status",
    "error_reason",
)


# ---------------------------------------------------------------------------
# 2. Validation Guards
# ---------------------------------------------------------------------------


def assert_no_forbidden_columns(
    df: pd.DataFrame,
    *,
    context: str = "model input",
) -> None:
    """Raise ValueError if evaluator-only or prohibited columns are present in ``df``.

    Per ``03-3`` §2: 'Only the evaluator loads this table. Model-facing event
    batches contain no labels, incident IDs or scenario IDs.' Also excludes
    ``file_tree`` from model inputs.
    """
    present_forbidden = FORBIDDEN_EVALUATOR_COLUMNS.intersection(df.columns)
    if present_forbidden:
        sorted_cols = ", ".join(sorted(present_forbidden))
        raise ValueError(
            f"Forbidden evaluator-only column(s) [{sorted_cols}] passed into {context}. "
            "Labels, incident_ids, and scenario_ids must never enter model-facing methods."
        )
    if "file_tree" in df.columns:
        raise ValueError(
            f"Forbidden column 'file_tree' passed into {context}. "
            "Per 03-3 §2, exclude file_tree from model inputs."
        )


def assert_valid_feature_names(
    feature_names: Sequence[str],
    *,
    context: str = "feature matrix",
) -> None:
    """Raise ValueError if identifier, split, or evaluator columns are used as features.

    Per ``03-3`` §2: 'Model inputs exclude label, incident_ids, scenario_ids,
    raw_id, event_idx and split.'
    """
    illegal = FORBIDDEN_FEATURE_COLUMNS.intersection(feature_names)
    if illegal:
        sorted_cols = ", ".join(sorted(illegal))
        raise ValueError(
            f"Prohibited column(s) [{sorted_cols}] selected as predictive features in {context}. "
            "Identifiers (event_idx, raw_id), split, file_tree, and evaluator annotations "
            "must never be used as model features."
        )


def validate_relation_action_pairs(df: pd.DataFrame) -> None:
    """Verify that every row has a legal ``(relation_id, action_id)`` combination.

    - ``relation_id == 0`` (SESSION_EVENT) allows ``action_id in {0 (Logon), 1 (Logoff)}``
    - ``relation_id == 1`` (DEVICE_EVENT) allows ``action_id in {2 (Connect), 3 (Disconnect)}``
    """
    if len(df) == 0:
        return
    if "relation_id" not in df.columns:
        return

    rel = df["relation_id"].to_numpy()
    invalid_rel_mask = ~np.isin(rel, [RELATION_SESSION_EVENT, RELATION_DEVICE_EVENT])
    if np.any(invalid_rel_mask):
        bad_vals = np.unique(rel[invalid_rel_mask]).tolist()
        raise ValueError(
            f"Invalid relation_id value(s) {bad_vals}; expected 0 (SESSION_EVENT) or 1 (DEVICE_EVENT)."
        )

    if "action_id" in df.columns:
        act = df["action_id"].to_numpy()
        valid_session = (rel == RELATION_SESSION_EVENT) & np.isin(
            act, [ACTION_LOGON, ACTION_LOGOFF]
        )
        valid_device = (rel == RELATION_DEVICE_EVENT) & np.isin(
            act, [ACTION_CONNECT, ACTION_DISCONNECT]
        )
        invalid_pair_mask = ~(valid_session | valid_device)
        if np.any(invalid_pair_mask):
            first_bad_idx = int(np.flatnonzero(invalid_pair_mask)[0])
            raise ValueError(
                f"Invalid (relation_id, action_id) combination "
                f"({int(rel[first_bad_idx])}, {int(act[first_bad_idx])}) at positional row {first_bad_idx}. "
                "SESSION_EVENT (0) requires action_id in {0, 1}; "
                "DEVICE_EVENT (1) requires action_id in {2, 3}."
            )


def validate_sort_and_tiebreak_order(
    df: pd.DataFrame,
    *,
    check_unique_keys: bool = True,
) -> None:
    """Verify that events are sorted by ``(timestamp, relation_id, action_id, raw_id)``.

    Also checks for null/NaT timestamps and duplicate ``(relation_id, raw_id)`` keys
    when those columns are present.
    """
    if "timestamp" not in df.columns:
        raise ValueError("Observed-event DataFrame is missing required column 'timestamp'.")

    if len(df) == 0:
        return

    ts_series = df["timestamp"]
    if ts_series.isna().any():
        raise ValueError("Observed-event DataFrame contains invalid (NaT/null) timestamps.")
    if not pd.api.types.is_datetime64_any_dtype(ts_series.dtype):
        raise ValueError(
            f"Column 'timestamp' must have datetime64 dtype, got '{ts_series.dtype}'."
        )

    if check_unique_keys and "relation_id" in df.columns and "raw_id" in df.columns:
        if df.duplicated(subset=["relation_id", "raw_id"]).any():
            raise ValueError(
                "Duplicate (relation_id, raw_id) keys detected in observed-event table."
            )

    if len(df) <= 1:
        return

    ts_ns = ts_series.to_numpy(dtype="datetime64[ns]").view(np.int64)
    ts_diff = np.diff(ts_ns)
    if np.any(ts_diff < 0):
        bad_pos = int(np.flatnonzero(ts_diff < 0)[0])
        raise ValueError(
            f"Events are not sorted chronologically by 'timestamp' at positional row {bad_pos + 1}."
        )

    # Check tie-breaking within equal timestamps when tie-break columns are present
    tie_indices = np.flatnonzero(ts_diff == 0)
    if len(tie_indices) == 0:
        return

    has_rel = "relation_id" in df.columns
    has_act = "action_id" in df.columns
    has_raw = "raw_id" in df.columns

    rel_arr = df["relation_id"].to_numpy() if has_rel else None
    act_arr = df["action_id"].to_numpy() if has_act else None
    raw_arr = df["raw_id"].astype(str).to_numpy() if has_raw else None

    for i in tie_indices:
        if has_rel:
            r_curr, r_next = int(rel_arr[i]), int(rel_arr[i + 1])
            if r_curr > r_next:
                raise ValueError(
                    f"Equal-timestamp tie-break order violated on 'relation_id' at row {i + 1}: "
                    f"{r_curr} > {r_next}."
                )
            if r_curr < r_next:
                continue

        if has_act:
            a_curr, a_next = int(act_arr[i]), int(act_arr[i + 1])
            if a_curr > a_next:
                raise ValueError(
                    f"Equal-timestamp tie-break order violated on 'action_id' at row {i + 1}: "
                    f"{a_curr} > {a_next}."
                )
            if a_curr < a_next:
                continue

        if has_raw:
            id_curr, id_next = str(raw_arr[i]), str(raw_arr[i + 1])
            if id_curr > id_next:
                raise ValueError(
                    f"Equal-timestamp tie-break order violated on 'raw_id' at row {i + 1}: "
                    f"'{id_curr}' > '{id_next}'."
                )


def validate_observed_event_dataframe(
    df: pd.DataFrame,
    *,
    context: str = "model input",
    require_full_schema: bool = False,
    check_unique_keys: bool = True,
) -> None:
    """Run all model-facing contract checks on an incoming observed-event DataFrame."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected pandas.DataFrame for {context}, got {type(df).__name__}.")

    assert_no_forbidden_columns(df, context=context)

    required_cols = (
        OBSERVED_EVENT_COLUMNS
        if require_full_schema
        else ("timestamp", "src_id", "dst_id")
    )
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required column(s) {missing} in {context}."
        )

    validate_relation_action_pairs(df)
    validate_sort_and_tiebreak_order(df, check_unique_keys=check_unique_keys)


# ---------------------------------------------------------------------------
# 3. Chronological Timestamp-Group Batching Utilities (03-3 §3)
# ---------------------------------------------------------------------------


def timestamp_group_boundaries(df: pd.DataFrame) -> np.ndarray:
    """Return integer boundary indices ``[0, b_1, b_2, ..., len(df)]`` for equal timestamps.

    Assumes ``df`` is already sorted chronologically by ``timestamp``.
    Each slice ``df.iloc[boundaries[i]:boundaries[i + 1]]`` contains all contiguous
    events sharing a single timestamp $t_i$.
    """
    n = len(df)
    if n == 0:
        return np.zeros(1, dtype=np.int64)
    ts_ns = df["timestamp"].to_numpy(dtype="datetime64[ns]").view(np.int64)
    change_positions = np.flatnonzero(ts_ns[1:] != ts_ns[:-1]) + 1
    boundaries = np.empty(len(change_positions) + 2, dtype=np.int64)
    boundaries[0] = 0
    boundaries[1:-1] = change_positions
    boundaries[-1] = n
    return boundaries


def iter_consecutive_timestamp_groups(
    df: pd.DataFrame,
    *,
    validate: bool = True,
) -> Iterator[pd.DataFrame]:
    """Yield contiguous equal-timestamp groups $G_{t_1}, G_{t_2}, \\dots$ in chronological order."""
    if validate:
        validate_observed_event_dataframe(
            df, context="iter_consecutive_timestamp_groups", check_unique_keys=False
        )
    if len(df) == 0:
        return
    boundaries = timestamp_group_boundaries(df)
    for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
        yield df.iloc[int(start) : int(end)]


def iter_timestamp_group_batches(
    df: pd.DataFrame,
    batch_size: int = 500,
    *,
    validate: bool = True,
) -> Iterator[pd.DataFrame]:
    """Yield chronological mini-batches of target size ``batch_size`` without splitting timestamp groups.

    Follows ``03-3`` §3 ('Chronological batching'):
    - Batches contain complete timestamp groups and are processed in chronological order.
    - Never split an equal-timestamp group across two batches.
    - If a single timestamp group exceeds ``batch_size``, yield an oversized batch
      containing that complete timestamp group so all events sharing timestamp $t$
      remain together.

    Parameters
    ----------
    df : pd.DataFrame
        Chronologically sorted observed-event table.
    batch_size : int, default=500
        Target maximum number of events per batch (protocol recommends 200-1000).
        Must be a positive integer.
    validate : bool, default=True
        Whether to run schema, forbidden-column, and sort-order validation before iterating.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
    if validate:
        validate_observed_event_dataframe(df, context="iter_timestamp_group_batches")

    n = len(df)
    if n == 0:
        return

    boundaries = timestamp_group_boundaries(df)
    num_groups = len(boundaries) - 1

    batch_start = int(boundaries[0])
    batch_end = batch_start

    for g_idx in range(num_groups):
        g_start = int(boundaries[g_idx])
        g_end = int(boundaries[g_idx + 1])
        g_len = g_end - g_start

        current_len = batch_end - batch_start
        if current_len == 0:
            # Start a new batch with this timestamp group (even if g_len > batch_size)
            batch_start = g_start
            batch_end = g_end
        elif current_len + g_len <= batch_size:
            # Accumulate this complete timestamp group into the current batch
            batch_end = g_end
        else:
            # Yield the accumulated batch and start a new one with the current group
            yield df.iloc[batch_start:batch_end]
            batch_start = g_start
            batch_end = g_end

    if batch_end > batch_start:
        yield df.iloc[batch_start:batch_end]


# ---------------------------------------------------------------------------
# 4. Abstract Detector Contract (03-3 §3)
# ---------------------------------------------------------------------------


class StreamAnomalyDetector(ABC):
    """Abstract base class for all baseline and CTDG anomaly detectors.

    Enforces the lifecycle and causal timestamp-group semantics specified in
    ``docs/protocol/03-3-Interface-Spec.md`` §3:
    - ``fit(train, *, warmup=None, selection_hook=None) -> None``
    - ``reset_state() -> None``
    - ``update_state(timestamp_group) -> None``
    - ``score_and_update(batch) -> np.ndarray``

    Subclasses implement:
    - ``_score_timestamp_group(timestamp_group: pd.DataFrame) -> np.ndarray``
      which MUST compute anomaly scores for a single equal-timestamp group $G_t$
      using strictly prior historical state ($\\mathcal{H}^{<t}$) without mutating
      persistent state.
    - ``_update_timestamp_group(timestamp_group: pd.DataFrame) -> None``
      which commits the observed events of $G_t$ into persistent state in
      deterministic tie-break order.
    """

    @abstractmethod
    def fit(
        self,
        train: pd.DataFrame,
        *,
        warmup: pd.DataFrame | None = None,
        selection_hook: Callable[..., Any] | None = None,
    ) -> None:
        """Fit preprocessing and model parameters using training targets only.

        ``warmup`` may supply initial historical context prior to ``train``
        but is never treated as a set of training targets or used to fit
        preprocessing scalers/vocabularies.
        """

    @abstractmethod
    def reset_state(self) -> None:
        """Clear dynamic memory, historical counts, and temporal caches.

        Preserves fitted model parameters, scalers, encoders, and configuration.
        """

    @abstractmethod
    def _score_timestamp_group(self, timestamp_group: pd.DataFrame) -> np.ndarray:
        """Score a single equal-timestamp group $G_t$ without modifying persistent state.

        Must return a 1D ``np.ndarray`` of ``float64`` scores with length
        ``len(timestamp_group)``, where larger values indicate greater anomaly.
        """

    @abstractmethod
    def _update_timestamp_group(self, timestamp_group: pd.DataFrame) -> None:
        """Commit one equal-timestamp group $G_t$ into persistent state without parameter optimization."""

    def _reset_replay_guard(self) -> None:
        self._last_committed_timestamp = None

    def _check_replay_boundary(self, batch: pd.DataFrame) -> None:
        last = getattr(self, '_last_committed_timestamp', None)
        if len(batch) and last is not None and batch['timestamp'].iloc[0] <= last:
            raise ValueError('History must advance strictly beyond the last committed timestamp; '
                             'do not repeat events or split a timestamp group between calls.')

    def update_state(self, timestamp_group: pd.DataFrame) -> None:
        """Incorporate observed event(s) into dynamic history without parameter optimization.

        Supports both a single timestamp group $G_t$ and chronological prefix replay
        (e.g., passing ``warmup`` or ``train`` during frozen-checkpoint replay).
        When multiple timestamps are present, groups are committed sequentially in
        chronological order.
        """
        validate_observed_event_dataframe(
            timestamp_group, context=f"{self.__class__.__name__}.update_state"
        )
        if len(timestamp_group) == 0:
            return
        self._check_replay_boundary(timestamp_group)
        boundaries = timestamp_group_boundaries(timestamp_group)
        for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
            group = timestamp_group.iloc[int(start) : int(end)]
            self._update_timestamp_group(group)
            self._last_committed_timestamp = group['timestamp'].iloc[0]

    def score_and_update(self, batch: pd.DataFrame) -> np.ndarray:
        """Score a chronological batch of events and causally update observed history.

        Enforces the exact intra-batch timestamp-group loop mandated by ``03-3`` §3:
        1. Validate that ``batch`` contains no forbidden evaluator columns and is
           sorted by ``(timestamp, relation_id, action_id, raw_id)``.
        2. Partition ``batch`` into contiguous equal-timestamp groups $G_{t_1}, \\dots, G_{t_m}$.
        3. For each group $G_t$:
           a. Score all events in $G_t$ via ``_score_timestamp_group(G_t)`` against
              strictly earlier history $\\mathcal{H}^{<t}$ (simultaneous events never
              influence one another's scores).
           b. Commit $G_t$ into persistent history via ``_update_timestamp_group(G_t)``
              before advancing to $G_{t_{i+1}}$.
        4. Return a 1D ``np.ndarray`` of ``float64`` scores aligned 1-to-1 with ``batch``.
        """
        validate_observed_event_dataframe(
            batch, context=f"{self.__class__.__name__}.score_and_update"
        )
        n = len(batch)
        if n == 0:
            return np.empty(0, dtype=np.float64)
        self._check_replay_boundary(batch)
        boundaries = timestamp_group_boundaries(batch)
        scores_out = np.empty(n, dtype=np.float64)

        for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
            s_idx = int(start)
            e_idx = int(end)
            group = batch.iloc[s_idx:e_idx]

            group_scores = np.asarray(self._score_timestamp_group(group), dtype=np.float64)
            if group_scores.ndim != 1 or len(group_scores) != (e_idx - s_idx):
                raise ValueError(
                    f"{self.__class__.__name__}._score_timestamp_group returned shape "
                    f"{group_scores.shape}, expected ({e_idx - s_idx},)."
                )
            scores_out[s_idx:e_idx] = group_scores

            # Commit observed events only after every event in the timestamp group is scored
            self._update_timestamp_group(group)
            self._last_committed_timestamp = group['timestamp'].iloc[0]

        return scores_out


# ---------------------------------------------------------------------------
# 5. Prediction Artifact Formatter, Validator & Parquet Writer (03-3 §4)
# ---------------------------------------------------------------------------


def format_predictions_table(
    events_or_indices: pd.DataFrame | pd.Series | Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    *,
    status: Sequence[str] | None = None,
    error_reason: Sequence[str | None] | None = None,
    validate: bool = True,
    require_all_ok: bool = False,
) -> pd.DataFrame:
    """Construct a standardized prediction table matching ``03-3`` §4.

    Schema for ``predictions_<model>_<split>_seed<S>.parquet``:
    - ``event_idx``: ``int64``
    - ``score``: ``float64`` (nullable; ``NaN`` when ``status == "error"``)
    - ``status``: ``string`` (``"ok"`` or ``"error"``)
    - ``error_reason``: ``string`` (nullable; non-empty when ``status == "error"``)

    Preserve failed rows by default so they can be saved. Use
    ``validate_predictions_table`` (strict by default) for comparison eligibility.
    """
    if isinstance(events_or_indices, pd.DataFrame):
        assert_no_forbidden_columns(events_or_indices, context="format_predictions_table")
        if "event_idx" not in events_or_indices.columns:
            raise ValueError("Input DataFrame must contain 'event_idx' column.")
        event_idx_arr = events_or_indices["event_idx"].to_numpy(dtype=np.int64)
    else:
        event_idx_arr = np.asarray(events_or_indices, dtype=np.int64)

    scores_arr = np.asarray(scores, dtype=np.float64)
    if event_idx_arr.ndim != 1 or scores_arr.ndim != 1:
        raise ValueError("event_idx and scores must both be 1-dimensional.")
    if len(event_idx_arr) != len(scores_arr):
        raise ValueError(
            f"Length mismatch between event_idx ({len(event_idx_arr)}) and scores ({len(scores_arr)})."
        )

    n = len(event_idx_arr)
    finite_mask = np.isfinite(scores_arr)

    if status is None:
        status_list = ["ok" if is_fin else "error" for is_fin in finite_mask]
    else:
        if len(status) != n:
            raise ValueError(f"Length mismatch for status ({len(status)} != {n}).")
        status_list = [str(s) for s in status]

    if error_reason is None:
        reason_list: list[str | None] = [
            None if st == "ok" else "nonfinite_score" for st in status_list
        ]
    else:
        if len(error_reason) != n:
            raise ValueError(
                f"Length mismatch for error_reason ({len(error_reason)} != {n})."
            )
        reason_list = [None if r is None or pd.isna(r) else str(r) for r in error_reason]

    clean_scores = scores_arr.copy()
    for i, st in enumerate(status_list):
        if st == "error":
            clean_scores[i] = np.nan

    pred_df = pd.DataFrame(
        {
            "event_idx": pd.Series(event_idx_arr, dtype="int64"),
            "score": pd.Series(clean_scores, dtype="float64"),
            "status": pd.Series(status_list, dtype="string"),
            "error_reason": pd.Series(reason_list, dtype="string"),
        }
    )

    if validate:
        validate_predictions_table(
            pred_df,
            expected_event_idx=event_idx_arr,
            require_all_ok=require_all_ok,
        )

    return pred_df


def validate_predictions_table(
    pred_df: pd.DataFrame,
    *,
    expected_event_idx: pd.Series | Sequence[int] | np.ndarray | None = None,
    require_all_ok: bool = True,
) -> None:
    """Validate a predictions DataFrame against all ``03-3`` §4 requirements.

    Checks:
    1. Exact columns ``(event_idx, score, status, error_reason)`` and no forbidden label columns.
    2. No null or duplicate ``event_idx`` keys.
    3. Exact 1-to-1 coverage of ``expected_event_idx`` when provided.
    4. ``status`` values restricted to ``{"ok", "error"}``.
    5. Every ``status == "ok"`` row has a finite ``float64`` score and null ``error_reason``.
    6. Every ``status == "error"`` row has a null/NaN score and a non-empty ``error_reason``.
    7. If ``require_all_ok=True``, raises ``ValueError`` if any row has ``status != "ok"``.
    """
    assert_no_forbidden_columns(pred_df, context="predictions artifact")

    missing_cols = [c for c in PREDICTION_COLUMNS if c not in pred_df.columns]
    if missing_cols:
        raise ValueError(f"Predictions table is missing required column(s): {missing_cols}.")

    extra_cols = [c for c in pred_df.columns if c not in PREDICTION_COLUMNS]
    if extra_cols:
        raise ValueError(
            f"Predictions table contains unexpected extra column(s): {extra_cols}. "
            f"Expected exact columns {PREDICTION_COLUMNS}."
        )

    if pred_df["event_idx"].isna().any():
        raise ValueError("Predictions table contains null event_idx values.")

    if pred_df["event_idx"].duplicated().any():
        raise ValueError("Predictions table contains duplicate event_idx values.")

    if expected_event_idx is not None:
        exp_arr = np.asarray(expected_event_idx, dtype=np.int64)
        got_arr = pred_df["event_idx"].to_numpy(dtype=np.int64)
        if len(got_arr) != len(exp_arr) or not np.array_equal(got_arr, exp_arr):
            raise ValueError(
                "Predictions table event_idx does not match target split event_idx 1-to-1."
            )

    statuses = pred_df["status"]
    if statuses.isna().any() or not statuses.isin(["ok", "error"]).all():
        raise ValueError("Column 'status' must contain only 'ok' or 'error'.")

    ok_mask = (statuses == "ok").to_numpy(dtype=bool)
    err_mask = ~ok_mask

    scores_arr = pred_df["score"].to_numpy(dtype=np.float64, na_value=np.nan)
    if np.any(ok_mask & ~np.isfinite(scores_arr)):
        bad_count = int(np.sum(ok_mask & ~np.isfinite(scores_arr)))
        raise ValueError(
            f"Found {bad_count} row(s) with status=='ok' but non-finite (NaN/Inf) score."
        )

    if np.any(err_mask & ~np.isnan(scores_arr)):
        raise ValueError(
            "Rows with status=='error' must have a null/NaN score."
        )

    reasons = pred_df["error_reason"]
    if reasons[ok_mask].notna().any():
        raise ValueError("Rows with status=='ok' must have a null error_reason.")
    if np.any(err_mask):
        err_reasons = reasons[err_mask]
        if err_reasons.isna().any() or (err_reasons.str.strip() == "").any():
            raise ValueError(
                "Rows with status=='error' must include a non-empty error_reason."
            )

    if require_all_ok and np.any(err_mask):
        err_count = int(np.sum(err_mask))
        raise ValueError(
            f"Predictions table contains {err_count} failed event(s) (status=='error'). "
            "Per 03-3 §4, a run with failed or missing target scores is invalid for primary comparisons."
        )


def build_predictions_filename(model_name: str, split: str, seed: int) -> str:
    """Return canonical filename ``predictions_<model>_<split>_seed<S>.parquet``."""
    clean_model = model_name.strip().lower().replace(" ", "_")
    clean_split = split.strip().lower()
    if clean_split not in VALID_SPLITS:
        raise ValueError(f"Invalid split '{split}'; expected one of {sorted(VALID_SPLITS)}.")
    return f"predictions_{clean_model}_{clean_split}_seed{int(seed)}.parquet"


def save_predictions_parquet(
    pred_df: pd.DataFrame,
    output_path: str | Path,
    *,
    expected_event_idx: pd.Series | Sequence[int] | np.ndarray | None = None,
    require_all_ok: bool = False,
) -> Path:
    """Validate and save all target rows, including failures by default.

    Saving an error artifact does not make the run valid for comparison.
    """
    validate_predictions_table(
        pred_df,
        expected_event_idx=expected_event_idx,
        require_all_ok=require_all_ok,
    )
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_parquet(path, index=False)
    return path


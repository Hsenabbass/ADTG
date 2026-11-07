"""Tier 3 Baseline: Fair Non-Graph ML (Isolation Forest) with shared causal features.

Implements ``CausalHistoryFeatureTracker`` and ``IsolationForestDetector`` following
``docs/protocol/03-2-Evaluation-and-Comparisons.md`` §4 and
``docs/protocol/03-3-Interface-Spec.md`` §2-3:
- Consumes the same underlying static context (``relation_id``, ``action_id``, ``role_id``,
  ``dept_id``), source-calendar cyclical features, 6 scoped elapsed-time features with
  6 availability masks, and causal rolling window counts across both relations
  (``SESSION_EVENT`` and ``DEVICE_EVENT``).
- Fits all categorical encodings, imputation statistics, ``StandardScaler`` parameters,
  and ``IsolationForest`` trees strictly on the ``train`` partition (after replaying
  ``warmup`` into historical context).
- ``reset_state()`` clears dynamic rolling/elapsed history trackers while keeping all
  fitted preprocessors and estimators frozen for prefix replay and evaluation.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Callable, Literal, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.models.base import (
    AVAILABILITY_MASK_COLUMNS,
    ELAPSED_TIME_COLUMNS,
    RELATION_DEVICE_EVENT,
    RELATION_SESSION_EVENT,
    StreamAnomalyDetector,
    assert_valid_feature_names,
    iter_consecutive_timestamp_groups,
    validate_observed_event_dataframe,
)


class CausalHistoryFeatureTracker:
    """Causal tracker for the 6 scoped elapsed times, 6 masks, and rolling window counts.

    Tracks strictly earlier events ($t' < t$) across both relation families:
    - ``SESSION_EVENT`` (``relation_id == 0``)
    - ``DEVICE_EVENT`` (``relation_id == 1``)

    Scopes tracked per relation:
    1. User (``src_id``)
    2. Computer (``dst_id``)
    3. User-Computer pair (``(src_id, dst_id)``)
    """

    def __init__(
        self,
        rolling_windows_seconds: Sequence[float] = (3600.0, 86400.0),
    ) -> None:
        for w in rolling_windows_seconds:
            if w <= 0.0:
                raise ValueError(f"Rolling window seconds must be > 0, got {w}.")
        self.rolling_windows_seconds: tuple[float, ...] = tuple(
            float(w) for w in rolling_windows_seconds
        )
        self._window_ns: tuple[int, ...] = tuple(
            int(round(w * 1e9)) for w in self.rolling_windows_seconds
        )

        # Last seen timestamp (in nanoseconds) per scope and relation
        self._last_user_ns: dict[int, dict[int, int]] = {
            RELATION_SESSION_EVENT: {},
            RELATION_DEVICE_EVENT: {},
        }
        self._last_comp_ns: dict[int, dict[int, int]] = {
            RELATION_SESSION_EVENT: {},
            RELATION_DEVICE_EVENT: {},
        }
        self._last_pair_ns: dict[int, dict[tuple[int, int], int]] = {
            RELATION_SESSION_EVENT: {},
            RELATION_DEVICE_EVENT: {},
        }

        # Per-window timestamp deques for rolling counts: window_idx -> relation -> key -> deque[ts_ns]
        num_w = len(self.rolling_windows_seconds)
        self._win_user_q: list[dict[int, dict[int, deque[int]]]] = [
            {RELATION_SESSION_EVENT: {}, RELATION_DEVICE_EVENT: {}} for _ in range(num_w)
        ]
        self._win_comp_q: list[dict[int, dict[int, deque[int]]]] = [
            {RELATION_SESSION_EVENT: {}, RELATION_DEVICE_EVENT: {}} for _ in range(num_w)
        ]
        self._win_pair_q: list[dict[int, dict[tuple[int, int], deque[int]]]] = [
            {RELATION_SESSION_EVENT: {}, RELATION_DEVICE_EVENT: {}} for _ in range(num_w)
        ]

    def reset(self) -> None:
        """Clear all dynamic history state."""
        for rel in (RELATION_SESSION_EVENT, RELATION_DEVICE_EVENT):
            self._last_user_ns[rel].clear()
            self._last_comp_ns[rel].clear()
            self._last_pair_ns[rel].clear()
            for w_idx in range(len(self.rolling_windows_seconds)):
                self._win_user_q[w_idx][rel].clear()
                self._win_comp_q[w_idx][rel].clear()
                self._win_pair_q[w_idx][rel].clear()

    @staticmethod
    def _count_in_window(
        store: dict[Any, deque[int]],
        key: Any,
        cutoff_ns: int,
    ) -> int:
        dq = store.get(key)
        if dq is None:
            return 0
        while dq and dq[0] < cutoff_ns:
            dq.popleft()
        return len(dq)

    @staticmethod
    def _append_to_window(
        store: dict[Any, deque[int]],
        key: Any,
        ts_ns: int,
        cutoff_ns: int,
    ) -> None:
        dq = store.get(key)
        if dq is None:
            dq = deque()
            store[key] = dq
        while dq and dq[0] < cutoff_ns:
            dq.popleft()
        dq.append(ts_ns)

    def extract_group_history_features(
        self,
        timestamp_group: pd.DataFrame,
        *,
        use_precomputed_elapsed: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute (elapsed_seconds, masks, rolling_counts) for a single timestamp group $G_t$.

        Does NOT mutate internal state. All simultaneous events in $G_t$ observe the
        exact same prior history $\\mathcal{H}^{<t}$.

        Returns
        -------
        elapsed_sec : np.ndarray of shape (N, 6), dtype float64
            Elapsed seconds for the 6 scopes (NaN where mask is False).
        masks : np.ndarray of shape (N, 6), dtype bool
            Availability masks ``has_prior_{user,computer,pair}_{session,device}``.
        rolling_counts : np.ndarray of shape (N, 6 * num_windows), dtype float64
            Rolling counts over each configured window for the 6 scopes.
        """
        n = len(timestamp_group)
        num_w = len(self.rolling_windows_seconds)
        if n == 0:
            return (
                np.empty((0, 6), dtype=np.float64),
                np.empty((0, 6), dtype=bool),
                np.empty((0, 6 * num_w), dtype=np.float64),
            )

        ts_ns = int(
            timestamp_group["timestamp"].to_numpy(dtype="datetime64[ns]").view(np.int64)[0]
        )
        u_arr = timestamp_group["src_id"].to_numpy(dtype=np.int64)
        v_arr = timestamp_group["dst_id"].to_numpy(dtype=np.int64)

        has_all_precomputed = use_precomputed_elapsed and all(
            col in timestamp_group.columns
            for col in (*ELAPSED_TIME_COLUMNS, *AVAILABILITY_MASK_COLUMNS)
        )

        elapsed_sec = np.full((n, 6), np.nan, dtype=np.float64)
        masks = np.zeros((n, 6), dtype=bool)

        if has_all_precomputed:
            for c_idx, (el_col, mk_col) in enumerate(
                zip(ELAPSED_TIME_COLUMNS, AVAILABILITY_MASK_COLUMNS, strict=True)
            ):
                mk_vals = timestamp_group[mk_col].to_numpy(dtype=bool)
                el_vals = timestamp_group[el_col].to_numpy(dtype=np.float64, na_value=np.nan)
                valid_mask = mk_vals & np.isfinite(el_vals)
                masks[:, c_idx] = valid_mask
                elapsed_sec[valid_mask, c_idx] = np.maximum(el_vals[valid_mask], 0.0)
        else:
            # Compute exact causal elapsed times and availability masks from tracker state
            last_u_sess = self._last_user_ns[RELATION_SESSION_EVENT]
            last_u_dev = self._last_user_ns[RELATION_DEVICE_EVENT]
            last_c_sess = self._last_comp_ns[RELATION_SESSION_EVENT]
            last_c_dev = self._last_comp_ns[RELATION_DEVICE_EVENT]
            last_p_sess = self._last_pair_ns[RELATION_SESSION_EVENT]
            last_p_dev = self._last_pair_ns[RELATION_DEVICE_EVENT]

            for i in range(n):
                u = int(u_arr[i])
                v = int(v_arr[i])
                pair = (u, v)

                prev_list = (
                    last_u_sess.get(u),
                    last_u_dev.get(u),
                    last_c_sess.get(v),
                    last_c_dev.get(v),
                    last_p_sess.get(pair),
                    last_p_dev.get(pair),
                )
                for c_idx, prev_ns in enumerate(prev_list):
                    if prev_ns is not None and prev_ns < ts_ns:
                        masks[i, c_idx] = True
                        elapsed_sec[i, c_idx] = max((ts_ns - prev_ns) / 1e9, 0.0)

        # Compute causal rolling window counts across all 6 scopes for each window
        rolling_counts = np.zeros((n, 6 * num_w), dtype=np.float64)
        for w_idx, win_ns in enumerate(self._window_ns):
            cutoff_ns = ts_ns - win_ns
            base_col = w_idx * 6
            u_sess_q = self._win_user_q[w_idx][RELATION_SESSION_EVENT]
            u_dev_q = self._win_user_q[w_idx][RELATION_DEVICE_EVENT]
            c_sess_q = self._win_comp_q[w_idx][RELATION_SESSION_EVENT]
            c_dev_q = self._win_comp_q[w_idx][RELATION_DEVICE_EVENT]
            p_sess_q = self._win_pair_q[w_idx][RELATION_SESSION_EVENT]
            p_dev_q = self._win_pair_q[w_idx][RELATION_DEVICE_EVENT]

            for i in range(n):
                u = int(u_arr[i])
                v = int(v_arr[i])
                pair = (u, v)
                rolling_counts[i, base_col + 0] = self._count_in_window(
                    u_sess_q, u, cutoff_ns
                )
                rolling_counts[i, base_col + 1] = self._count_in_window(
                    u_dev_q, u, cutoff_ns
                )
                rolling_counts[i, base_col + 2] = self._count_in_window(
                    c_sess_q, v, cutoff_ns
                )
                rolling_counts[i, base_col + 3] = self._count_in_window(
                    c_dev_q, v, cutoff_ns
                )
                rolling_counts[i, base_col + 4] = self._count_in_window(
                    p_sess_q, pair, cutoff_ns
                )
                rolling_counts[i, base_col + 5] = self._count_in_window(
                    p_dev_q, pair, cutoff_ns
                )

        return elapsed_sec, masks, rolling_counts

    def update_group(self, timestamp_group: pd.DataFrame) -> None:
        """Commit all events in ``timestamp_group`` into elapsed-time and rolling-window state."""
        n = len(timestamp_group)
        if n == 0:
            return

        timestamps = timestamp_group["timestamp"].to_numpy(dtype="datetime64[ns]").view(np.int64)
        u_arr = timestamp_group["src_id"].to_numpy(dtype=np.int64)
        v_arr = timestamp_group["dst_id"].to_numpy(dtype=np.int64)
        rel_arr = timestamp_group["relation_id"].to_numpy(dtype=np.int64)

        for i in range(n):
            ts_ns = int(timestamps[i])
            u = int(u_arr[i])
            v = int(v_arr[i])
            rel = int(rel_arr[i])
            pair = (u, v)

            self._last_user_ns[rel][u] = ts_ns
            self._last_comp_ns[rel][v] = ts_ns
            self._last_pair_ns[rel][pair] = ts_ns

            for w_idx, win_ns in enumerate(self._window_ns):
                cutoff_ns = ts_ns - win_ns
                self._append_to_window(self._win_user_q[w_idx][rel], u, ts_ns, cutoff_ns)
                self._append_to_window(self._win_comp_q[w_idx][rel], v, ts_ns, cutoff_ns)
                self._append_to_window(self._win_pair_q[w_idx][rel], pair, ts_ns, cutoff_ns)


class IsolationForestDetector(StreamAnomalyDetector):
    """Fair non-graph tabular baseline (Isolation Forest) with causal cross-relation summaries.

    Parameters
    ----------
    n_estimators : int, default=150
        Number of base isolation trees.
    max_samples : int | float | str, default="auto"
        Number of samples to draw from $X_{\\text{train}}$ to train each base estimator.
    contamination : str | float, default="auto"
        Contamination parameter for ``sklearn.ensemble.IsolationForest`` (does not affect
        ``score_samples`` ranking).
    rolling_windows_seconds : Sequence[float], default=(3600.0, 86400.0)
        Causal rolling count lookback windows in seconds (default 1 hour and 24 hours).
    categorical_encoding : {"one_hot", "frequency"}, default="one_hot"
        Train-only encoding method for ``relation_id``, ``action_id``, ``role_id``, ``dept_id``.
        Both modes include explicit unknown-category indicators for ``role_id`` and ``dept_id``.
    missing_elapsed_strategy : {"zero", "train_median"}, default="zero"
        Imputation value for ``log1p(elapsed_seconds)`` when ``has_prior_* == False``.
        Per ``03-2`` §4 and ``03-3`` §2, the binary ``has_prior_*`` availability mask is
        always retained alongside the imputed continuous value.
    use_precomputed_elapsed : bool, default=True
        If ``True`` and all 6 ``elapsed_*`` and 6 ``has_prior_*`` columns exist on the input
        DataFrame, consume them directly; otherwise compute them via ``CausalHistoryFeatureTracker``.
    seed : int, default=42
        Random seed for ``IsolationForest``.
    n_jobs : int, default=1
        Number of parallel jobs for ``IsolationForest`` (default 1 for deterministic execution).
    """

    CATEGORICAL_COLUMNS: tuple[str, ...] = (
        "relation_id",
        "action_id",
        "role_id",
        "dept_id",
    )

    def __init__(
        self,
        *,
        n_estimators: int = 150,
        max_samples: int | float | str = "auto",
        contamination: str | float = "auto",
        rolling_windows_seconds: Sequence[float] = (3600.0, 86400.0),
        categorical_encoding: Literal["one_hot", "frequency"] = "one_hot",
        missing_elapsed_strategy: Literal["zero", "train_median"] = "zero",
        use_precomputed_elapsed: bool = True,
        seed: int = 42,
        n_jobs: int = 1,
    ) -> None:
        if categorical_encoding not in ("one_hot", "frequency"):
            raise ValueError(
                f"categorical_encoding must be 'one_hot' or 'frequency', got '{categorical_encoding}'."
            )
        if missing_elapsed_strategy not in ("zero", "train_median"):
            raise ValueError(
                "missing_elapsed_strategy must be 'zero' or 'train_median', "
                f"got '{missing_elapsed_strategy}'."
            )

        self.n_estimators = int(n_estimators)
        self.max_samples = max_samples
        self.contamination = contamination
        self.rolling_windows_seconds = tuple(float(w) for w in rolling_windows_seconds)
        self.categorical_encoding = categorical_encoding
        self.missing_elapsed_strategy = missing_elapsed_strategy
        self.use_precomputed_elapsed = bool(use_precomputed_elapsed)
        self.seed = int(seed)
        self.n_jobs = int(n_jobs)

        # Verify that all candidate input columns obey the forbidden-feature guard
        candidate_inputs = (
            *self.CATEGORICAL_COLUMNS,
            "timestamp",
            *ELAPSED_TIME_COLUMNS,
            *AVAILABILITY_MASK_COLUMNS,
        )
        assert_valid_feature_names(candidate_inputs, context="IsolationForestDetector")

        # Causal state tracker (reset on reset_state())
        self._tracker = CausalHistoryFeatureTracker(
            rolling_windows_seconds=self.rolling_windows_seconds
        )

        # Train-only fitted preprocessing and estimator artifacts (preserved across reset_state())
        self._ohe: OneHotEncoder | None = None
        self._freq_maps: dict[str, dict[int, float]] = {}
        self._known_categories: dict[str, frozenset[int]] = {}
        self._elapsed_fill_values: np.ndarray = np.zeros(6, dtype=np.float64)
        self._scaler: StandardScaler | None = None
        self._clf: IsolationForest | None = None
        self._feature_names: tuple[str, ...] = ()
        self._is_fitted: bool = False

    @property
    def is_fitted(self) -> bool:
        """Return ``True`` if the detector has been fitted on training data."""
        return self._is_fitted

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Return ordered tuple of engineered feature names produced by the preprocessor."""
        return self._feature_names

    def get_config(self) -> dict[str, Any]:
        """Return serializable configuration dictionary for evaluation artifacts."""
        return {
            "model": "IsolationForestDetector",
            "n_estimators": self.n_estimators,
            "max_samples": self.max_samples,
            "contamination": self.contamination,
            "rolling_windows_seconds": list(self.rolling_windows_seconds),
            "categorical_encoding": self.categorical_encoding,
            "missing_elapsed_strategy": self.missing_elapsed_strategy,
            "use_precomputed_elapsed": self.use_precomputed_elapsed,
            "seed": self.seed,
            "n_jobs": self.n_jobs,
            "num_engineered_features": len(self._feature_names),
        }

    def reset_state(self) -> None:
        """Clear dynamic history tracker while preserving fitted scalers, encoders, and trees."""
        self._reset_replay_guard()
        self._tracker.reset()

    def update_state(self, events):
        # Replay has no scoring queries: commit the chronological arrays directly.
        validate_observed_event_dataframe(events)
        self._check_replay_boundary(events)
        self._tracker.update_group(events)
        if len(events): self._last_committed_timestamp = events.timestamp.iloc[-1]

    def score_and_update(self, batch):
        # Build each timestamp group's features causally; the frozen forest can
        # then score the resulting feature rows together without changing history.
        if not self._is_fitted:
            raise RuntimeError('IsolationForestDetector must be fitted before scoring')
        validate_observed_event_dataframe(batch)
        self._check_replay_boundary(batch)
        if not len(batch): return np.empty(0, dtype=float)
        blocks = self._collect_causal_raw_blocks(batch, use_precomputed_elapsed=False)
        result = -self._clf.score_samples(self._transform_blocks(*blocks))
        self._last_committed_timestamp = batch.timestamp.iloc[-1]
        return result

    @staticmethod
    def _extract_calendar_features(timestamps: pd.Series) -> np.ndarray:
        """Extract 5 cyclical and weekend calendar features from ``timestamp`` Series."""
        dt = timestamps.dt
        hour_frac = (
            dt.hour.to_numpy(dtype=np.float64)
            + dt.minute.to_numpy(dtype=np.float64) / 60.0
            + dt.second.to_numpy(dtype=np.float64) / 3600.0
        )
        dow = dt.day_of_week.to_numpy(dtype=np.float64)

        two_pi = 2.0 * np.pi
        hour_sin = np.sin(two_pi * hour_frac / 24.0)
        hour_cos = np.cos(two_pi * hour_frac / 24.0)
        dow_sin = np.sin(two_pi * dow / 7.0)
        dow_cos = np.cos(two_pi * dow / 7.0)
        is_weekend = (dow >= 5.0).astype(np.float64)

        return np.column_stack([hour_sin, hour_cos, dow_sin, dow_cos, is_weekend])

    @classmethod
    def _extract_categorical_array(cls, df: pd.DataFrame) -> np.ndarray:
        """Extract ``(N, 4)`` int64 array for ``(relation_id, action_id, role_id, dept_id)``.

        If optional context columns (e.g. ``action_id``, ``role_id``, ``dept_id``) are absent
        or contain nulls, fills with ``-1`` (explicit missing category).
        """
        n = len(df)
        cat_mat = np.full((n, len(cls.CATEGORICAL_COLUMNS)), -1, dtype=np.int64)
        for idx, col in enumerate(cls.CATEGORICAL_COLUMNS):
            if col in df.columns:
                s = df[col]
                if s.isna().any():
                    cat_mat[:, idx] = s.fillna(-1).to_numpy(dtype=np.int64)
                else:
                    cat_mat[:, idx] = s.to_numpy(dtype=np.int64)
        return cat_mat

    def _collect_causal_raw_blocks(
        self,
        df: pd.DataFrame,
        *, use_precomputed_elapsed=None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Iterate timestamp groups in ``df``, extracting raw feature blocks and updating tracker."""
        n = len(df)
        num_w = len(self.rolling_windows_seconds)
        if n == 0:
            return (
                np.empty((0, 4), dtype=np.int64),
                np.empty((0, 5), dtype=np.float64),
                np.empty((0, 6), dtype=np.float64),
                np.empty((0, 6), dtype=bool),
                np.empty((0, 6 * num_w), dtype=np.float64),
            )

        cat_all = self._extract_categorical_array(df)
        cal_all = self._extract_calendar_features(df["timestamp"])
        elapsed_all = np.empty((n, 6), dtype=np.float64)
        masks_all = np.empty((n, 6), dtype=bool)
        counts_all = np.empty((n, 6 * num_w), dtype=np.float64)

        count_cols = [f'count_{scope}_{int(w)}s' for w in self.rolling_windows_seconds
                      for scope in ('user_session', 'user_device', 'computer_session',
                                    'computer_device', 'pair_session', 'pair_device')]
        # Cached TRAIN features are allowed, but scoring still constructs counts
        # from live history so inference timings include that causal work.
        if (getattr(self, "_collecting_fit_features", False) and self.use_precomputed_elapsed and df.split.eq('train').all()
                and all(c in df for c in (*ELAPSED_TIME_COLUMNS, *AVAILABILITY_MASK_COLUMNS, *count_cols))):
            self._tracker.update_group(df)
            return (cat_all, cal_all, df[list(ELAPSED_TIME_COLUMNS)].to_numpy(dtype=float),
                    df[list(AVAILABILITY_MASK_COLUMNS)].to_numpy(dtype=bool),
                    df[count_cols].to_numpy(dtype=float))

        offset = 0
        for group in iter_consecutive_timestamp_groups(df, validate=False):
            g_len = len(group)
            el_g, mk_g, cnt_g = self._tracker.extract_group_history_features(
                group,
                use_precomputed_elapsed=(self.use_precomputed_elapsed if use_precomputed_elapsed is None
                                         else use_precomputed_elapsed),
            )
            elapsed_all[offset : offset + g_len] = el_g
            masks_all[offset : offset + g_len] = mk_g
            counts_all[offset : offset + g_len] = cnt_g

            self._tracker.update_group(group)
            offset += g_len

        return cat_all, cal_all, elapsed_all, masks_all, counts_all

    def _transform_blocks(
        self,
        cat_mat: np.ndarray,
        cal_mat: np.ndarray,
        elapsed_sec: np.ndarray,
        masks: np.ndarray,
        rolling_counts: np.ndarray,
    ) -> np.ndarray:
        """Transform raw feature blocks into the scaled numerical matrix using frozen parameters."""
        if not self._is_fitted or self._scaler is None:
            raise RuntimeError("IsolationForestDetector must be fitted before transforming features.")

        n = len(cat_mat)
        if n == 0:
            return np.empty((0, len(self._feature_names)), dtype=np.float64)

        # 1. Categorical encoding + explicit unknown-category flags
        unknown_flags = np.zeros((n, len(self.CATEGORICAL_COLUMNS)), dtype=np.float64)
        for c_idx, col in enumerate(self.CATEGORICAL_COLUMNS):
            known = self._known_categories[col]
            col_vals = cat_mat[:, c_idx]
            unknown_flags[:, c_idx] = (~np.isin(col_vals, list(known))).astype(np.float64)

        if self.categorical_encoding == "one_hot":
            assert self._ohe is not None
            cat_encoded = np.asarray(self._ohe.transform(cat_mat), dtype=np.float64)
        else:
            cat_encoded = np.zeros((n, len(self.CATEGORICAL_COLUMNS)), dtype=np.float64)
            for c_idx, col in enumerate(self.CATEGORICAL_COLUMNS):
                fmap = self._freq_maps[col]
                col_vals = cat_mat[:, c_idx]
                cat_encoded[:, c_idx] = [fmap.get(int(val), 0.0) for val in col_vals]

        # 2. Continuous features: log1p(elapsed_seconds) with train-only imputation + log1p(rolling_counts)
        log_elapsed = np.empty_like(elapsed_sec, dtype=np.float64)
        for c_idx in range(6):
            valid = masks[:, c_idx] & np.isfinite(elapsed_sec[:, c_idx])
            log_elapsed[valid, c_idx] = np.log1p(np.maximum(elapsed_sec[valid, c_idx], 0.0))
            log_elapsed[~valid, c_idx] = self._elapsed_fill_values[c_idx]

        log_counts = np.log1p(np.maximum(rolling_counts, 0.0))
        continuous_raw = np.hstack([log_elapsed, log_counts])
        continuous_scaled = self._scaler.transform(continuous_raw)

        # 3. Concatenate all feature blocks:
        # [cat_encoded, unknown_flags, cal_mat, masks_float, continuous_scaled]
        masks_float = masks.astype(np.float64)
        return np.hstack(
            [cat_encoded, unknown_flags, cal_mat, masks_float, continuous_scaled]
        )

    def fit(
        self,
        train: pd.DataFrame,
        *,
        warmup: pd.DataFrame | None = None,
        selection_hook: Callable[..., Any] | None = None,
    ) -> None:
        """Fit preprocessors and ``IsolationForest`` strictly on ``train`` targets.

        Replays ``warmup`` first (if provided) so ``train`` events have accurate prior
        context, but ``warmup`` rows are never included in $X_{\\text{train}}$.
        """
        validate_observed_event_dataframe(train, context="IsolationForestDetector.fit(train)")
        if len(train) == 0:
            raise ValueError("IsolationForestDetector.fit requires a non-empty train DataFrame.")

        if warmup is not None:
            validate_observed_event_dataframe(
                warmup, context="IsolationForestDetector.fit(warmup)"
            )
            if len(warmup) > 0 and warmup["timestamp"].iloc[-1] >= train["timestamp"].iloc[0]:
                raise ValueError("Warmup must end strictly before training starts.")

        self.reset_state()

        # 1. Replay warmup through the causal tracker without collecting training targets
        if warmup is not None and len(warmup) > 0:
            self.update_state(warmup)

        # 2. Collect causal raw feature blocks over train targets while advancing tracker
        self._collecting_fit_features = True
        try:
            cat_mat, cal_mat, elapsed_sec, masks, rolling_counts = self._collect_causal_raw_blocks(train)
        finally:
            self._collecting_fit_features = False

        # 3. Fit categorical encoders strictly on train
        self._known_categories.clear()
        self._freq_maps.clear()
        for c_idx, col in enumerate(self.CATEGORICAL_COLUMNS):
            vals, counts = np.unique(cat_mat[:, c_idx], return_counts=True)
            self._known_categories[col] = frozenset(int(v) for v in vals)
            total = float(len(cat_mat))
            self._freq_maps[col] = {
                int(v): float(cnt) / total for v, cnt in zip(vals, counts, strict=True)
            }

        cat_feature_names: list[str] = []
        if self.categorical_encoding == "one_hot":
            self._ohe = OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
                dtype=np.float64,
            )
            self._ohe.fit(cat_mat)
            for col, cats in zip(self.CATEGORICAL_COLUMNS, self._ohe.categories_, strict=True):
                for cat_val in cats:
                    cat_feature_names.append(f"ohe_{col}_{int(cat_val)}")
        else:
            self._ohe = None
            for col in self.CATEGORICAL_COLUMNS:
                cat_feature_names.append(f"freq_{col}")

        unknown_feature_names = [f"is_unknown_{col}" for col in self.CATEGORICAL_COLUMNS]
        cal_feature_names = [
            "cal_hour_sin",
            "cal_hour_cos",
            "cal_dow_sin",
            "cal_dow_cos",
            "cal_is_weekend",
        ]

        # 4. Fit elapsed-time imputation statistics strictly on train
        self._elapsed_fill_values = np.zeros(6, dtype=np.float64)
        log_elapsed = np.empty_like(elapsed_sec, dtype=np.float64)
        for c_idx in range(6):
            valid = masks[:, c_idx] & np.isfinite(elapsed_sec[:, c_idx])
            obs_log = np.log1p(np.maximum(elapsed_sec[valid, c_idx], 0.0))
            if self.missing_elapsed_strategy == "train_median" and len(obs_log) > 0:
                fill_val = float(np.median(obs_log))
            else:
                fill_val = 0.0
            self._elapsed_fill_values[c_idx] = fill_val
            log_elapsed[valid, c_idx] = obs_log
            log_elapsed[~valid, c_idx] = fill_val

        # 5. Fit StandardScaler strictly on train continuous features
        log_counts = np.log1p(np.maximum(rolling_counts, 0.0))
        continuous_raw = np.hstack([log_elapsed, log_counts])
        self._scaler = StandardScaler()
        self._scaler.fit(continuous_raw)

        # Build feature names catalog and verify against forbidden feature guard
        cont_feature_names = [f"scaled_log1p_{col}" for col in ELAPSED_TIME_COLUMNS]
        scope_names = (
            "user_session",
            "user_device",
            "computer_session",
            "computer_device",
            "pair_session",
            "pair_device",
        )
        for w_sec in self.rolling_windows_seconds:
            w_tag = f"{int(w_sec)}s"
            for sc in scope_names:
                cont_feature_names.append(f"scaled_log1p_count_{sc}_{w_tag}")

        all_names = (
            *cat_feature_names,
            *unknown_feature_names,
            *cal_feature_names,
            *AVAILABILITY_MASK_COLUMNS,
            *cont_feature_names,
        )
        assert_valid_feature_names(all_names, context="IsolationForestDetector.feature_names")
        self._feature_names = all_names
        self._is_fitted = True

        # 6. Transform X_train and fit IsolationForest
        x_train = self._transform_blocks(
            cat_mat, cal_mat, elapsed_sec, masks, rolling_counts
        )
        self._clf = IsolationForest(
            n_estimators=self.n_estimators,
            max_samples=self.max_samples,
            contamination=self.contamination,
            random_state=self.seed,
            n_jobs=self.n_jobs,
        )
        self._clf.fit(x_train)
        self._last_committed_timestamp = train["timestamp"].iloc[-1]

        if selection_hook is not None:
            selection_hook(self, checkpoint_id=f"iforest_seed{self.seed}")

    def _score_timestamp_group(self, timestamp_group: pd.DataFrame) -> np.ndarray:
        """Score a single equal-timestamp group $G_t$ without mutating persistent history."""
        if not self._is_fitted or self._clf is None:
            raise RuntimeError(
                "IsolationForestDetector must be fitted via fit(train, ...) before scoring."
            )
        n = len(timestamp_group)
        if n == 0:
            return np.empty(0, dtype=np.float64)

        cat_mat = self._extract_categorical_array(timestamp_group)
        cal_mat = self._extract_calendar_features(timestamp_group["timestamp"])
        elapsed_sec, masks, rolling_counts = self._tracker.extract_group_history_features(
            timestamp_group,
            use_precomputed_elapsed=self.use_precomputed_elapsed,
        )
        x_group = self._transform_blocks(
            cat_mat, cal_mat, elapsed_sec, masks, rolling_counts
        )

        # In sklearn IsolationForest, lower score_samples(X) means more abnormal.
        # Negating yields positive anomaly scores where larger values = more anomalous.
        scores = -np.asarray(self._clf.score_samples(x_group), dtype=np.float64)
        return scores

    def _update_timestamp_group(self, timestamp_group: pd.DataFrame) -> None:
        """Update internal causal feature tracker with ``timestamp_group``."""
        self._tracker.update_group(timestamp_group)


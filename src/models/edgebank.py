"""Tier 1 Baseline: EdgeBank memory heuristic for temporal link anomaly detection.

Implements ``EdgeBankDetector`` following ``docs/protocol/03-2-Evaluation-and-Comparisons.md`` §4,
``docs/protocol/03-3-Interface-Spec.md`` §3, and Poštuvan et al. (TMLR 2024):
- Memorizes observed endpoint pairs ``(src_id, dst_id)`` across both streams without
  using ``action_id``, ``role_id``, ``dept_id``, or semantic relation context by default
  (optional ``key_mode="typed_pair"`` includes ``relation_id`` for diagnostic comparison).
- Supports ``mode="infinite"`` ($\\text{EdgeBank}_{\\infty}$) and ``mode="windowed"``
  ($\\text{EdgeBank}_{\\text{tw}}$) with configurable window duration $W$.
- Supports ``scoring="binary"`` ($1.0$ if unseen in active memory, $0.0$ if seen) and
  ``scoring="inverse_count"`` ($1 / (1 + c_{uv}^{<t})$).
- Strictly obeys score-before-update and equal-timestamp group independence.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Callable, Literal

import numpy as np
import pandas as pd

from src.models.base import (
    StreamAnomalyDetector,
    assert_valid_feature_names,
    validate_observed_event_dataframe,
)

EdgeKey = tuple[int, int] | tuple[int, int, int]


class EdgeBankDetector(StreamAnomalyDetector):
    """Streaming EdgeBank baseline detector.

    Parameters
    ----------
    mode : {"infinite", "windowed"}, default="infinite"
        Memory retention policy:
        - ``"infinite"``: retains all edges observed strictly prior to $t$ ($\\mathcal{H}^{<t}$).
        - ``"windowed"``: retains edges observed within $[t - W, t)$, where $W$ is
          ``window_seconds`` (or derived from training span if ``window_seconds=None``).
    window_seconds : float | None, default=604800.0
        Time window duration $W$ in seconds when ``mode="windowed"`` (default 7 days = 604,800s).
        If ``None`` and ``mode="windowed"``, $W$ is set during ``fit`` to
        ``window_span_fraction`` of the ``train`` duration (minimum 1.0s).
    window_span_fraction : float, default=0.10
        Fraction of the ``train`` time span used when ``mode="windowed"`` and
        ``window_seconds=None`` (following Poštuvan et al.'s 10% train-span convention).
    scoring : {"binary", "inverse_count"}, default="binary"
        Anomaly score formulation (higher = more anomalous):
        - ``"binary"``: $s(e) = 0.0$ if active prior count $c^{<t} > 0$, else $1.0$.
        - ``"inverse_count"``: $s(e) = \\frac{1}{1 + c^{<t}} \\in (0, 1]$.
    key_mode : {"directed_pair", "typed_pair"}, default="directed_pair"
        Edge key representation:
        - ``"directed_pair"``: ``(src_id, dst_id)`` (protocol default per ``03-2`` §4).
        - ``"typed_pair"``: ``(src_id, dst_id, relation_id)``.
    """

    def __init__(
        self,
        *,
        mode: Literal["infinite", "windowed"] = "infinite",
        window_seconds: float | None = 7 * 86400.0,
        window_span_fraction: float = 0.10,
        scoring: Literal["binary", "inverse_count"] = "binary",
        key_mode: Literal["directed_pair", "typed_pair"] = "directed_pair",
    ) -> None:
        if mode not in ("infinite", "windowed"):
            raise ValueError(f"mode must be 'infinite' or 'windowed', got '{mode}'.")
        if scoring not in ("binary", "inverse_count"):
            raise ValueError(f"scoring must be 'binary' or 'inverse_count', got '{scoring}'.")
        if key_mode not in ("directed_pair", "typed_pair"):
            raise ValueError(
                f"key_mode must be 'directed_pair' or 'typed_pair', got '{key_mode}'."
            )
        if window_seconds is not None and window_seconds <= 0.0:
            raise ValueError(f"window_seconds must be > 0 when specified, got {window_seconds}.")
        if not (0.0 < window_span_fraction <= 1.0):
            raise ValueError(
                f"window_span_fraction must be in (0, 1], got {window_span_fraction}."
            )

        self.mode = mode
        self.window_seconds = float(window_seconds) if window_seconds is not None else None
        self.window_span_fraction = float(window_span_fraction)
        self.scoring = scoring
        self.key_mode = key_mode

        # Validate permitted feature inputs against protocol guard
        used_cols = (
            ("src_id", "dst_id")
            if self.key_mode == "directed_pair"
            else ("src_id", "dst_id", "relation_id")
        )
        assert_valid_feature_names(used_cols, context="EdgeBankDetector")

        # Fitted parameter (only relevant when mode="windowed" and window_seconds is None)
        self._effective_window_ns: int = (
            int(round(self.window_seconds * 1e9))
            if self.window_seconds is not None
            else int(7 * 86400 * 1_000_000_000)
        )
        self._is_fitted: bool = False

        # Dynamic historical state (cleared by reset_state)
        self._edge_counts: dict[EdgeKey, int] = {}
        self._edge_last_seen_ns: dict[EdgeKey, int] = {}
        self._edge_window_timestamps_ns: dict[EdgeKey, deque[int]] = {}
        self._total_events_observed: int = 0

    @property
    def effective_window_seconds(self) -> float | None:
        """Return active window duration $W$ in seconds when ``mode=='windowed'``, else ``None``."""
        if self.mode != "windowed":
            return None
        return self._effective_window_ns / 1e9

    def get_config(self) -> dict[str, Any]:
        """Return serializable configuration dictionary for evaluation artifacts."""
        return {
            "model": "EdgeBankDetector",
            "mode": self.mode,
            "window_seconds": self.effective_window_seconds,
            "window_span_fraction": self.window_span_fraction if self.mode == "windowed" else None,
            "scoring": self.scoring,
            "key_mode": self.key_mode,
        }

    def reset_state(self) -> None:
        """Clear dynamic edge memory while preserving configuration and fitted window span."""
        self._reset_replay_guard()
        self._edge_counts.clear()
        self._edge_last_seen_ns.clear()
        self._edge_window_timestamps_ns.clear()
        self._total_events_observed = 0

    def fit(
        self,
        train: pd.DataFrame,
        *,
        warmup: pd.DataFrame | None = None,
        selection_hook: Callable[..., Any] | None = None,
    ) -> None:
        """Configure EdgeBank from ``train`` and replay ``warmup`` + ``train`` into state.

        If ``mode == "windowed"`` and ``window_seconds is None``, computes the window
        duration $W$ strictly from the ``train`` partition timestamp span.
        """
        validate_observed_event_dataframe(train, context="EdgeBankDetector.fit(train)")
        if warmup is not None:
            validate_observed_event_dataframe(warmup, context="EdgeBankDetector.fit(warmup)")
            if len(warmup) > 0 and len(train) > 0:
                max_warmup_ts = warmup["timestamp"].iloc[-1]
                min_train_ts = train["timestamp"].iloc[0]
                if max_warmup_ts >= min_train_ts:
                    raise ValueError(
                        f"Warmup last timestamp ({max_warmup_ts}) overlaps train first timestamp ({min_train_ts})."
                    )

        if self.mode == "windowed" and self.window_seconds is None:
            if len(train) >= 2:
                t_min_ns = int(train["timestamp"].iloc[0].value)
                t_max_ns = int(train["timestamp"].iloc[-1].value)
                span_ns = max(t_max_ns - t_min_ns, int(1e9))
                self._effective_window_ns = max(
                    int(round(span_ns * self.window_span_fraction)),
                    int(1e9),
                )
            else:
                self._effective_window_ns = int(7 * 86400 * 1_000_000_000)

        self.reset_state()
        if warmup is not None and len(warmup) > 0:
            self.update_state(warmup)
        if len(train) > 0:
            self.update_state(train)

        self._is_fitted = True

        if selection_hook is not None:
            selection_hook(self, checkpoint_id="edgebank_fitted")

    def _extract_keys(self, group: pd.DataFrame) -> list[EdgeKey]:
        """Build tuple edge keys for all rows in ``group``."""
        src = group["src_id"].to_numpy(dtype=np.int64)
        dst = group["dst_id"].to_numpy(dtype=np.int64)
        if self.key_mode == "directed_pair":
            return [(int(u), int(v)) for u, v in zip(src, dst, strict=True)]

        if "relation_id" not in group.columns:
            raise ValueError(
                "EdgeBankDetector with key_mode='typed_pair' requires column 'relation_id'."
            )
        rel = group["relation_id"].to_numpy(dtype=np.int64)
        return [(int(u), int(v), int(r)) for u, v, r in zip(src, dst, rel, strict=True)]

    def _active_prior_count(self, key: EdgeKey, current_ts_ns: int) -> int:
        """Return number of active prior observations for ``key`` strictly before ``current_ts_ns``."""
        if self.mode == "infinite":
            return self._edge_counts.get(key, 0)

        # Windowed mode: retain observations with current_ts_ns - t_obs <= W
        cutoff_ns = current_ts_ns - self._effective_window_ns
        if self.scoring == "binary":
            last_ns = self._edge_last_seen_ns.get(key)
            if last_ns is None or last_ns < cutoff_ns:
                return 0
            return 1

        # Windowed + inverse_count: prune expired timestamps from front of deque
        dq = self._edge_window_timestamps_ns.get(key)
        if dq is None:
            return 0
        while dq and dq[0] < cutoff_ns:
            dq.popleft()
        return len(dq)

    def _score_timestamp_group(self, timestamp_group: pd.DataFrame) -> np.ndarray:
        """Score all simultaneous events in ``timestamp_group`` against strictly prior state."""
        n = len(timestamp_group)
        if n == 0:
            return np.empty(0, dtype=np.float64)

        current_ts_ns = int(
            timestamp_group["timestamp"].to_numpy(dtype="datetime64[ns]").view(np.int64)[0]
        )
        keys = self._extract_keys(timestamp_group)
        scores = np.empty(n, dtype=np.float64)

        if self.scoring == "binary":
            for i, key in enumerate(keys):
                prior_cnt = self._active_prior_count(key, current_ts_ns)
                scores[i] = 0.0 if prior_cnt > 0 else 1.0
        else:
            for i, key in enumerate(keys):
                prior_cnt = self._active_prior_count(key, current_ts_ns)
                scores[i] = 1.0 / (1.0 + float(prior_cnt))

        return scores

    def _update_timestamp_group(self, timestamp_group: pd.DataFrame) -> None:
        """Commit all events in ``timestamp_group`` into dynamic edge memory."""
        n = len(timestamp_group)
        if n == 0:
            return

        current_ts_ns = int(
            timestamp_group["timestamp"].to_numpy(dtype="datetime64[ns]").view(np.int64)[0]
        )
        keys = self._extract_keys(timestamp_group)

        for key in keys:
            self._edge_counts[key] = self._edge_counts.get(key, 0) + 1
            self._edge_last_seen_ns[key] = current_ts_ns
            if self.mode == "windowed" and self.scoring == "inverse_count":
                dq = self._edge_window_timestamps_ns.get(key)
                if dq is None:
                    dq = deque()
                    self._edge_window_timestamps_ns[key] = dq
                cutoff_ns = current_ts_ns - self._effective_window_ns
                while dq and dq[0] < cutoff_ns:
                    dq.popleft()
                dq.append(current_ts_ns)

        self._total_events_observed += n


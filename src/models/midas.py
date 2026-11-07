"""Tier 2 Baseline: MIDAS-R streaming sketch detector for temporal graph bursts.

Implements ``MidasRDetector`` from scratch in Python/NumPy based on Bhatia et al.
(AAAI 2020, *MIDAS: Microcluster-Based Detector of Anomalies in Edge Streams*) and
adapted to the strict causal timestamp-group protocol in
``docs/protocol/03-2-Evaluation-and-Comparisons.md`` §4 and
``docs/protocol/03-3-Interface-Spec.md`` §3.

Protocol Adaptation Note (03-2 §4)
----------------------------------
In the original C++ MIDAS-R implementation, each arriving edge immediately mutates the
current-tick and total Count-Min Sketches before computing its chi-squared score, which
causes order-dependent scoring among simultaneous events sharing timestamp $t$.

Under our strict score-before-update and timestamp-group independence protocol:
1. During ``_score_timestamp_group(G_t)`` at integer tick $k \\ge 1$, all simultaneous
   events in $G_t$ read the strictly prior sketch counts $\\hat{s}$ (un-decayed cumulative
   total prior count across ticks $1 \\dots k$) and $\\hat{a}$ (current-tick prior count,
   scaled by $\\alpha^{\\Delta k}$ when advancing by $\\Delta k = k - k_{\\text{current}}$
   ticks) without mutating persistent state.
2. Each candidate event $(u, v) \\in G_t$ is evaluated using hypothetical post-arrival
   counts $\\tilde{a} = \\hat{a} + 1$ and $\\tilde{s} = \\hat{s} + 1$ across all three
   relational scopes (edge $(u,v)$, source $u$, destination $v$) **without mutating
   the sketches**. Consequently, simultaneous identical edges in $G_t$ receive identical
   scores regardless of row permutation.
3. Chi-squared scores are only computed when $\\tilde{a} > \\tilde{s} / k$, ensuring
   the detector only flags upward burst anomalies exceeding historical rates.
4. Only inside ``_update_timestamp_group(G_t)`` are state transitions committed:
   if $k > k_{\\text{current}}$, current-tick sketches $A$ are decayed by $\\alpha^{\\Delta k}$
   (while cumulative total sketches $S$ remain un-decayed); then all events in $G_t$
   increment both $S$ and $A$.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd

from src.models.base import (
    StreamAnomalyDetector,
    assert_valid_feature_names,
    validate_observed_event_dataframe,
)

# Large prime modulus (2^31 - 1) so 64-bit integer products never overflow int64
_HASH_PRIME: int = 2_147_483_647


class _CountMinSketch:
    """Pairwise-independent Count-Min Sketch supporting 1-tuple and 2-tuple integer keys."""

    def __init__(
        self,
        num_rows: int,
        num_buckets: int,
        *,
        arity: int,
        rng: np.random.Generator,
    ) -> None:
        if num_rows < 1:
            raise ValueError(f"num_rows must be >= 1, got {num_rows}.")
        if num_buckets < 2:
            raise ValueError(f"num_buckets must be >= 2, got {num_buckets}.")
        if arity not in (1, 2):
            raise ValueError(f"arity must be 1 or 2, got {arity}.")

        self.num_rows = int(num_rows)
        self.num_buckets = int(num_buckets)
        self.arity = int(arity)

        # Universal hash parameters in [1, _HASH_PRIME - 1] and [0, _HASH_PRIME - 1]
        self._a1 = rng.integers(1, _HASH_PRIME, size=(self.num_rows, 1), dtype=np.int64)
        self._a2 = (
            rng.integers(1, _HASH_PRIME, size=(self.num_rows, 1), dtype=np.int64)
            if self.arity == 2
            else None
        )
        self._b = rng.integers(0, _HASH_PRIME, size=(self.num_rows, 1), dtype=np.int64)
        self._row_idx = np.arange(self.num_rows, dtype=np.int64)[:, None]

        self.table = np.zeros((self.num_rows, self.num_buckets), dtype=np.float64)

    def clear(self) -> None:
        """Reset all sketch cells to zero while keeping fixed hash parameters."""
        self.table.fill(0.0)

    def scale(self, factor: float) -> None:
        """Multiply all sketch cells in-place by ``factor``."""
        if factor == 0.0:
            self.table.fill(0.0)
        elif factor != 1.0:
            self.table *= factor

    def _buckets_1d(self, keys: np.ndarray) -> np.ndarray:
        """Return bucket indices of shape ``(num_rows, N)`` for 1D integer key array."""
        k_mod = np.mod(keys[None, :], _HASH_PRIME)
        hashed = np.mod(self._a1 * k_mod + self._b, _HASH_PRIME)
        return np.mod(hashed, self.num_buckets)

    def _buckets_2d(self, keys_u: np.ndarray, keys_v: np.ndarray) -> np.ndarray:
        """Return bucket indices of shape ``(num_rows, N)`` for 2D integer key arrays."""
        u_mod = np.mod(keys_u[None, :], _HASH_PRIME)
        v_mod = np.mod(keys_v[None, :], _HASH_PRIME)
        assert self._a2 is not None
        hashed = np.mod(self._a1 * u_mod + self._a2 * v_mod + self._b, _HASH_PRIME)
        return np.mod(hashed, self.num_buckets)

    def query_1d(self, keys: np.ndarray) -> np.ndarray:
        """Return minimum sketch estimates across rows for 1D keys ``(N,)``."""
        buckets = self._buckets_1d(keys)
        vals = self.table[self._row_idx, buckets]
        return np.min(vals, axis=0)

    def query_2d(self, keys_u: np.ndarray, keys_v: np.ndarray) -> np.ndarray:
        """Return minimum sketch estimates across rows for 2D keys ``(N,)``."""
        buckets = self._buckets_2d(keys_u, keys_v)
        vals = self.table[self._row_idx, buckets]
        return np.min(vals, axis=0)

    def add_1d(self, keys: np.ndarray, weight: float = 1.0) -> None:
        """Increment sketch cells for all observations in ``keys``."""
        buckets = self._buckets_1d(keys)
        for r in range(self.num_rows):
            np.add.at(self.table[r], buckets[r], weight)

    def add_2d(self, keys_u: np.ndarray, keys_v: np.ndarray, weight: float = 1.0) -> None:
        """Increment sketch cells for all edge observations ``(keys_u, keys_v)``."""
        buckets = self._buckets_2d(keys_u, keys_v)
        for r in range(self.num_rows):
            np.add.at(self.table[r], buckets[r], weight)


def _midas_chi_squared(
    a_tilde: np.ndarray,
    s_tilde: np.ndarray,
    tick_k: int,
    eps: float = 1e-12,
) -> np.ndarray:
    """Compute Bhatia et al. two-bucket chi-squared burst score at integer tick ``tick_k``.

    For tick $k > 1$ and hypothetical total count $\\tilde{s} > 0$:
    $$\\chi^2(\\tilde{a}, \\tilde{s}, k) =
      \\left(\\tilde{a} - \\frac{\\tilde{s}}{k}\\right)^2 \\frac{k^2}{\\tilde{s}(k - 1)}$$
    Returns 0.0 when $k \\le 1$ or $(\\tilde{a} - \\tilde{s}/k) \\le \\epsilon$.
    """
    n = len(a_tilde)
    scores = np.zeros(n, dtype=np.float64)
    if tick_k <= 1 or n == 0:
        return scores

    k_float = float(tick_k)
    mean_per_tick = s_tilde / k_float
    denom = s_tilde * (k_float - 1.0)
    valid = (s_tilde > eps) & ((a_tilde - mean_per_tick) > eps) & (denom > eps)

    if np.any(valid):
        diff = a_tilde[valid] - mean_per_tick[valid]
        scores[valid] = (diff * diff) * (k_float * k_float) / denom[valid]

    return scores


class MidasRDetector(StreamAnomalyDetector):
    """Streaming MIDAS-R detector adapted to causal timestamp-group evaluation.

    Parameters
    ----------
    num_rows : int, default=2
        Number of hash functions / rows ($d$) in each Count-Min Sketch.
    num_buckets : int, default=2719
        Number of columns / buckets ($b$) per row in each Count-Min Sketch.
    tick_width_seconds : float, default=60.0
        Duration in seconds of each discrete time tick $k = \\lfloor (t - t_0) / \\Delta t \\rfloor + 1$.
    decay_factor : float, default=0.5
        Multiplicative decay factor $\\alpha \\in [0, 1]$ applied to current-tick sketches
        per elapsed tick step (while total sketches remain un-decayed).
    use_log1p : bool, default=False
        If ``True``, applies $\\log(1 + s)$ to the raw $\\max(\\chi^2_{\\text{edge}},
        \\chi^2_{\\text{src}}, \\chi^2_{\\text{dst}})$ score for numerical compression.
    seed : int, default=42
        Random seed used to initialize the pairwise-independent universal hash functions.
    """

    def __init__(
        self,
        *,
        num_rows: int = 2,
        num_buckets: int = 2719,
        tick_width_seconds: float = 60.0,
        decay_factor: float = 0.5,
        use_log1p: bool = False,
        seed: int = 42,
    ) -> None:
        if num_rows < 1:
            raise ValueError(f"num_rows must be >= 1, got {num_rows}.")
        if num_buckets < 2:
            raise ValueError(f"num_buckets must be >= 2, got {num_buckets}.")
        if tick_width_seconds <= 0.0:
            raise ValueError(
                f"tick_width_seconds must be > 0, got {tick_width_seconds}."
            )
        if not (0.0 <= decay_factor <= 1.0):
            raise ValueError(f"decay_factor must be in [0, 1], got {decay_factor}.")

        self.num_rows = int(num_rows)
        self.num_buckets = int(num_buckets)
        self.tick_width_seconds = float(tick_width_seconds)
        self.decay_factor = float(decay_factor)
        self.use_log1p = bool(use_log1p)
        self.seed = int(seed)

        # Permitted inputs per 03-2 §4: endpoints and time only
        assert_valid_feature_names(("src_id", "dst_id", "timestamp"), context="MidasRDetector")

        self._tick_width_ns: int = max(int(round(self.tick_width_seconds * 1e9)), 1)

        rng = np.random.default_rng(self.seed)
        # Edge (u, v) sketches: total S_uv and current-tick A_uv
        self._edge_total = _CountMinSketch(num_rows, num_buckets, arity=2, rng=rng)
        self._edge_current = _CountMinSketch(num_rows, num_buckets, arity=2, rng=rng)

        # Source node u sketches: total S_u and current-tick A_u
        self._src_total = _CountMinSketch(num_rows, num_buckets, arity=1, rng=rng)
        self._src_current = _CountMinSketch(num_rows, num_buckets, arity=1, rng=rng)

        # Destination node v sketches: total S_v and current-tick A_v
        self._dst_total = _CountMinSketch(num_rows, num_buckets, arity=1, rng=rng)
        self._dst_current = _CountMinSketch(num_rows, num_buckets, arity=1, rng=rng)

        # Dynamic temporal state (cleared in reset_state)
        self._origin_ts_ns: int | None = None
        self._current_tick: int = 0
        self._is_fitted: bool = False

    def get_config(self) -> dict[str, Any]:
        """Return serializable configuration dictionary for evaluation artifacts."""
        return {
            "model": "MidasRDetector",
            "num_rows": self.num_rows,
            "num_buckets": self.num_buckets,
            "tick_width_seconds": self.tick_width_seconds,
            "decay_factor": self.decay_factor,
            "use_log1p": self.use_log1p,
            "seed": self.seed,
            "causal_adaptation": "score_before_update_hypothetical_plus_one",
        }

    def reset_state(self) -> None:
        """Clear all Count-Min Sketch tables and tick counters while keeping hash functions."""
        self._reset_replay_guard()
        self._edge_total.clear()
        self._edge_current.clear()
        self._src_total.clear()
        self._src_current.clear()
        self._dst_total.clear()
        self._dst_current.clear()
        self._origin_ts_ns = None
        self._current_tick = 0

    def fit(
        self,
        train: pd.DataFrame,
        *,
        warmup: pd.DataFrame | None = None,
        selection_hook: Callable[..., Any] | None = None,
    ) -> None:
        """Validate ``train`` (and ``warmup``), reset state, and replay ``warmup`` + ``train``."""
        validate_observed_event_dataframe(train, context="MidasRDetector.fit(train)")
        if warmup is not None:
            validate_observed_event_dataframe(warmup, context="MidasRDetector.fit(warmup)")
            if len(warmup) > 0 and len(train) > 0:
                if warmup["timestamp"].iloc[-1] >= train["timestamp"].iloc[0]:
                    raise ValueError("Warmup must end strictly before training starts.")

        self.reset_state()
        if warmup is not None and len(warmup) > 0:
            self.update_state(warmup)
        if len(train) > 0:
            self.update_state(train)

        self._is_fitted = True

        if selection_hook is not None:
            selection_hook(self, checkpoint_id="midas_r_fitted")

    def _compute_tick_and_decay(self, group_ts_ns: int) -> tuple[int, float]:
        """Compute 1-based tick index $k \\ge 1$ and pending decay factor without mutating state."""
        if self._origin_ts_ns is None:
            return 1, 1.0

        delta_ns = max(group_ts_ns - self._origin_ts_ns, 0)
        tick_k = int(delta_ns // self._tick_width_ns) + 1
        if self._current_tick == 0:
            return tick_k, 1.0

        tick_steps = max(tick_k - self._current_tick, 0)
        if tick_steps == 0:
            decay_mult = 1.0
        elif self.decay_factor == 0.0:
            decay_mult = 0.0
        else:
            decay_mult = float(self.decay_factor ** tick_steps)
        return tick_k, decay_mult

    def _score_timestamp_group(self, timestamp_group: pd.DataFrame) -> np.ndarray:
        """Score simultaneous events in ``timestamp_group`` without mutating sketches."""
        n = len(timestamp_group)
        if n == 0:
            return np.empty(0, dtype=np.float64)

        group_ts_ns = int(
            timestamp_group["timestamp"].to_numpy(dtype="datetime64[ns]").view(np.int64)[0]
        )
        tick_k, decay_mult = self._compute_tick_and_decay(group_ts_ns)

        # At the very first tick (k <= 1), historical rate comparison has k - 1 = 0
        if tick_k <= 1:
            return np.zeros(n, dtype=np.float64)

        u = timestamp_group["src_id"].to_numpy(dtype=np.int64)
        v = timestamp_group["dst_id"].to_numpy(dtype=np.int64)

        # Pre-update sketch queries (total sketches S are un-decayed; current-tick sketches A
        # are scaled by decay_mult without mutating sketch tables in-place)
        s_uv = self._edge_total.query_2d(u, v)
        a_uv = self._edge_current.query_2d(u, v) * decay_mult

        s_u = self._src_total.query_1d(u)
        a_u = self._src_current.query_1d(u) * decay_mult

        s_v = self._dst_total.query_1d(v)
        a_v = self._dst_current.query_1d(v) * decay_mult

        # Hypothetical post-arrival counts (+1 for each candidate event independently)
        chi2_edge = _midas_chi_squared(a_uv + 1.0, s_uv + 1.0, tick_k)
        chi2_src = _midas_chi_squared(a_u + 1.0, s_u + 1.0, tick_k)
        chi2_dst = _midas_chi_squared(a_v + 1.0, s_v + 1.0, tick_k)

        raw_scores = np.maximum(np.maximum(chi2_edge, chi2_src), chi2_dst)
        if self.use_log1p:
            return np.log1p(np.maximum(raw_scores, 0.0))
        return raw_scores

    def _update_timestamp_group(self, timestamp_group: pd.DataFrame) -> None:
        """Advance tick decay and commit all events in ``timestamp_group`` to sketches."""
        n = len(timestamp_group)
        if n == 0:
            return

        group_ts_ns = int(
            timestamp_group["timestamp"].to_numpy(dtype="datetime64[ns]").view(np.int64)[0]
        )
        if self._origin_ts_ns is None:
            self._origin_ts_ns = group_ts_ns
            self._current_tick = 1
        else:
            tick_k, decay_mult = self._compute_tick_and_decay(group_ts_ns)
            if tick_k > self._current_tick:
                self._edge_current.scale(decay_mult)
                self._src_current.scale(decay_mult)
                self._dst_current.scale(decay_mult)
                self._current_tick = tick_k

        u = timestamp_group["src_id"].to_numpy(dtype=np.int64)
        v = timestamp_group["dst_id"].to_numpy(dtype=np.int64)

        self._edge_total.add_2d(u, v, 1.0)
        self._edge_current.add_2d(u, v, 1.0)

        self._src_total.add_1d(u, 1.0)
        self._src_current.add_1d(u, 1.0)

        self._dst_total.add_1d(v, 1.0)
        self._dst_current.add_1d(v, 1.0)


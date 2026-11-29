"""Multi-Expert Self-Normalized RS-Mem-CTDG (v3) stream anomaly detector."""

from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.base import (
    ACTION_CONNECT,
    ACTION_DISCONNECT,
    ACTION_LOGOFF,
    ACTION_LOGON,
    RELATION_DEVICE_EVENT,
    RELATION_SESSION_EVENT,
    StreamAnomalyDetector,
    assert_no_forbidden_columns,
    validate_relation_action_pairs,
    validate_sort_and_tiebreak_order,
)

# 6 continuous-time horizons: 10m, 1h, 24h, 7d, 28d, 84d
TAUS_V3 = (600.0, 3600.0, 86400.0, 604800.0, 2419200.0, 7257600.0)


@dataclass(frozen=True)
class RSMemConfig:
    memory_dim: int = 16
    edge_dim: int = 10
    hidden_dim: int = 32
    cross_rank: int = 8
    role_embed_dim: int = 8
    dept_embed_dim: int = 8
    tau_lse: float = 1.0
    lse_mode: str = "lse"
    cal_mode: str = "robust_z"
    cross_weight: float = 0.5
    dropout: float = 0.1
    lse_beta: float = 1.0
    self_norm_strength: float = 1.0


@dataclass(frozen=True)
class RSMemSampling:
    taus: tuple[float, ...] = TAUS_V3
    ewma_halflife: float = 604800.0
    prior_alpha: float = 1.0
    max_dwell_seconds: float = 86400.0
    max_donor_attempts: int = 32
    peer_cap: int = 64


@dataclass(frozen=True)
class RSMemTraining:
    epochs: int = 10
    batch_targets: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float = 2.0
    balance_relations: bool = True
    seed: int = 42
    threads: int = 4


def _decay_vec(prev_t: float, cur_t: float, taus: np.ndarray) -> np.ndarray:
    dt = max(0.0, cur_t - prev_t)
    if dt == 0.0:
        return np.ones_like(taus, dtype=np.float64)
    return np.exp(-dt / taus)


def _volume_bin(n: int) -> int:
    if n <= 0:
        return 0
    return int(math.floor(math.log2(1.0 + n)))


def _kl_bernoulli(p: float, q: float) -> float:
    p_c = min(max(p, 1e-6), 1.0 - 1e-6)
    q_c = min(max(q, 1e-6), 1.0 - 1e-6)
    return p_c * math.log(p_c / q_c) + (1.0 - p_c) * math.log((1.0 - p_c) / (1.0 - q_c))


def _signed_kl_deviance(p_fast: float, p_base: float, n_eff: float) -> float:
    if n_eff <= 0.0:
        return 0.0
    kl = max(0.0, _kl_bernoulli(p_fast, p_base))
    dev = math.sqrt(2.0 * n_eff * kl)
    if p_fast < p_base:
        dev = -dev
    return max(-10.0, min(10.0, dev)) / 4.0


class CausalStreamEngine:
    """Strict causal 6-horizon O(1)-decay, peer-context, and Gate-E2 donor-bucket engine."""

    def __init__(self, sampling: RSMemSampling | None = None, self_norm_strength: float = 1.0) -> None:
        self.sampling = sampling or RSMemSampling()
        self.self_norm_strength = float(self_norm_strength)
        self.taus = np.asarray(self.sampling.taus, dtype=np.float64)
        self.n_taus = len(self.taus)
        self.ewma_decay_tau = self.sampling.ewma_halflife / math.log(2.0)
        self.reset()

    def reset(self) -> None:
        # 6-horizon decayed counts in float64
        self.src_rel_counts: dict[tuple[int, int], tuple[float, np.ndarray]] = {}
        self.dst_rel_counts: dict[tuple[int, int], tuple[float, np.ndarray]] = {}
        self.pair_rel_counts: dict[tuple[int, int, int], tuple[float, np.ndarray]] = {}

        # Exact cumulative integer counts for Gate-E2 3-scope availability & volume-bin signatures
        self.src_rel_total: dict[tuple[int, int], int] = {}
        self.dst_rel_total: dict[tuple[int, int], int] = {}
        self.pair_rel_total: dict[tuple[int, int, int], int] = {}

        self.src_last_rel_t: dict[tuple[int, int], float] = {}
        self.dst_last_rel_t: dict[tuple[int, int], float] = {}
        self.pair_last_rel_t: dict[tuple[int, int, int], float] = {}

        self.src_action_counts: dict[int, tuple[float, np.ndarray]] = {}
        self.global_action_counts = np.zeros(4, dtype=np.float64)
        self.global_rel_counts = np.zeros(2, dtype=np.float64)

        self.src_burst_ewma: dict[int, tuple[float, float, float, float]] = {}
        self.src_offhours_ewma: dict[int, tuple[float, float, float]] = {}
        self.src_new_pair_ewma: dict[int, tuple[float, float]] = {}
        self.src_dev_actions: dict[int, tuple[float, np.ndarray]] = {}
        self.src_total_events: dict[int, int] = {}

        self.pair_session_open_t: dict[tuple[int, int], float] = {}
        self.pair_usb_open_t: dict[tuple[int, int], float] = {}

        # Causal per-computer peer role/dept LRU (matching peer_context.py)
        self.dst_peers: dict[int, OrderedDict[int, tuple[int, int]]] = {}
        self.peer_offhours_by_role: dict[int, list[float]] = {}

        # Causal structural & cadence donor pools (per relation)
        self.dst_by_rel: dict[int, deque[int]] = {0: deque(maxlen=4096), 1: deque(maxlen=4096)}
        self.src_pcs_by_rel: dict[tuple[int, int], list[int]] = {}
        self.recent_clock_by_rel: dict[int, deque[tuple[float, float]]] = {
            0: deque(maxlen=2048),
            1: deque(maxlen=2048),
        }
        self.recent_cadence_by_rel: dict[int, deque[tuple[np.ndarray, float, float]]] = {
            0: deque(maxlen=2048),
            1: deque(maxlen=2048),
        }

        # Gate-E2 exact 3-scope prefix-signature donor buckets: (other_r, sig) -> deque of (src, dst)
        self.sig_buckets: dict[tuple[int, tuple[int, int, int]], deque[tuple[int, int]]] = {}
        self.pair_indexed_sig: dict[tuple[int, int, int], tuple[int, int, int]] = {}

    def _get_decayed_counts(
        self, store: dict[Any, tuple[float, np.ndarray]], key: Any, cur_t: float
    ) -> np.ndarray:
        entry = store.get(key)
        if entry is None:
            return np.zeros(self.n_taus, dtype=np.float64)
        prev_t, vec = entry
        return vec * _decay_vec(prev_t, cur_t, self.taus)

    def _update_decayed_counts(
        self, store: dict[Any, tuple[float, np.ndarray]], key: Any, cur_t: float
    ) -> None:
        vec = self._get_decayed_counts(store, key, cur_t) + 1.0
        store[key] = (cur_t, vec)

    def other_rel_signature(self, s: int, d: int, other_r: int) -> tuple[int, tuple[int, int, int]]:
        """Exact 3-scope availability + floor(log2(1+n)) volume-bin signature in relation other_r."""
        n_pair = self.pair_rel_total.get((s, d, other_r), 0)
        n_user_rem = max(0, self.src_rel_total.get((s, other_r), 0) - n_pair)
        n_pc_rem = max(0, self.dst_rel_total.get((d, other_r), 0) - n_pair)
        total = n_pair + n_user_rem + n_pc_rem
        return total, (_volume_bin(n_pair), _volume_bin(n_user_rem), _volume_bin(n_pc_rem))

    def _peer_context_feats(self, s: int, d: int, role_raw: int, dept_raw: int) -> tuple[float, ...]:
        """Causal per-computer peer role/dept profile matching peer_context.py."""
        peers = self.dst_peers.get(d)
        if not peers:
            return (0.5, 0.0, 0.5, 0.0, 0.5, 0.0)
        other_vals = [vals for uid, vals in peers.items() if uid != s]
        out: list[float] = []
        attrs = (role_raw, dept_raw)
        for indices in ((0,), (1,), (0, 1)):
            obs = [vals for vals in other_vals if all(vals[j] >= 0 and attrs[j] >= 0 for j in indices)]
            hits = sum(all(vals[j] == attrs[j] for j in indices) for vals in obs)
            out.extend(((hits + 0.5) / (len(obs) + 1.0), len(obs) / 64.0))
        return tuple(out)

    def _compute_mix_and_lifts(
        self,
        s: int,
        d: int,
        r: int,
        t: float,
        s_own: np.ndarray,
        d_own: np.ndarray,
        p_own: np.ndarray,
        s_oth: np.ndarray,
        d_oth: np.ndarray,
        p_oth: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute hierarchical lagged 84d-vs-7d/24h/1h mix deviance & rate lifts for r and 1-r."""
        other_r = 1 - r
        tot_g = float(self.global_rel_counts.sum())
        p_glob_r = (self.global_rel_counts[r] + 0.5) / (tot_g + 1.0)
        p_glob_o = 1.0 - p_glob_r

        def _scope_stats(c_r: np.ndarray, c_o: np.ndarray, p_prior_r: float) -> tuple[float, np.ndarray]:
            # Horizons: 0=10m, 1=1h, 2=24h, 3=7d, 4=28d, 5=84d
            base_r = max(0.0, float(c_r[5] - c_r[3]))
            base_o = max(0.0, float(c_o[5] - c_o[3]))
            p_base = (base_r + 4.0 * p_prior_r) / (base_r + base_o + 4.0)

            p_24h = (float(c_r[2]) + 2.0 * p_base) / (float(c_r[2] + c_o[2]) + 2.0)
            p_7d = (float(c_r[3]) + 2.0 * p_base) / (float(c_r[3] + c_o[3]) + 2.0)

            dev_24h = _signed_kl_deviance(p_24h, p_base, float(c_r[2] + c_o[2]))
            dev_7d = _signed_kl_deviance(p_7d, p_base, float(c_r[3] + c_o[3]))
            lift_7d = math.log((1.0 + float(c_r[3]) / 7.0) / (1.0 + base_r / 77.0)) / 3.0
            lift_1h = math.log((1.0 + float(c_r[1])) / (1.0 + float(c_r[4]) / 672.0)) / 3.0
            return p_base, np.array([dev_24h, dev_7d, lift_7d, lift_1h], dtype=np.float32)

        # Own relation (r)
        p_u_r, u_own_f = _scope_stats(s_own, s_oth, p_glob_r)
        p_v_r, v_own_f = _scope_stats(d_own, d_oth, p_glob_r)
        _, p_own_f = _scope_stats(p_own, p_oth, 0.5 * (p_u_r + p_v_r))
        own_mix = np.concatenate([p_own_f, u_own_f, v_own_f])  # 12 dims

        # Other relation (1 - r)
        p_u_o, u_oth_f = _scope_stats(s_oth, s_own, p_glob_o)
        p_v_o, v_oth_f = _scope_stats(d_oth, d_own, p_glob_o)
        _, p_oth_f = _scope_stats(p_oth, p_own, 0.5 * (p_u_o + p_v_o))
        oth_mix = np.concatenate([p_oth_f, u_oth_f, v_oth_f])  # 12 dims

        return own_mix, oth_mix

    def _extract_single_event_features(
        self,
        s: int,
        d: int,
        r: int,
        a: int,
        t: float,
        role_raw: int,
        dept_raw: int,
        hour: float,
        dow: float,
        *,
        override_short_counts: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """Compute strictly causal (struct, temp, burst, cross, edge_msg, has_other) for one event."""
        other_r = 1 - r
        sn = self.self_norm_strength

        s_own = self._get_decayed_counts(self.src_rel_counts, (s, r), t)
        d_own = self._get_decayed_counts(self.dst_rel_counts, (d, r), t)
        p_own = self._get_decayed_counts(self.pair_rel_counts, (s, d, r), t)
        s_oth = self._get_decayed_counts(self.src_rel_counts, (s, other_r), t)
        d_oth = self._get_decayed_counts(self.dst_rel_counts, (d, other_r), t)
        p_oth = self._get_decayed_counts(self.pair_rel_counts, (s, d, other_r), t)

        if override_short_counts is not None:
            # Transplant real causal donor short-window cadence (10m, 1h, 24h, 7d) onto slow 28d/84d baseline
            s_own = s_own.copy()
            p_own = p_own.copy()
            s_own[0:4] = override_short_counts[0:4]
            p_own[0:4] = np.minimum(override_short_counts[0:4], p_own[4:6].max() + override_short_counts[0:4])

        s_last = self.src_last_rel_t.get((s, r))
        d_last = self.dst_last_rel_t.get((d, r))
        p_last = self.pair_last_rel_t.get((s, d, r))

        has_s = 1.0 if s_last is not None else 0.0
        has_d = 1.0 if d_last is not None else 0.0
        has_p = 1.0 if p_last is not None else 0.0

        log_dt_s = math.log1p(max(0.0, t - s_last)) / 12.0 if s_last is not None else 0.0
        log_dt_d = math.log1p(max(0.0, t - d_last)) / 12.0 if d_last is not None else 0.0
        log_dt_p = math.log1p(max(0.0, t - p_last)) / 12.0 if p_last is not None else 0.0

        sess_t = self.pair_session_open_t.get((s, d))
        usb_t = self.pair_usb_open_t.get((s, d))
        sess_open = 1.0 if sess_t is not None else 0.0
        usb_open = 1.0 if usb_t is not None else 0.0
        sess_dwell = (
            math.log1p(min(max(0.0, t - sess_t), self.sampling.max_dwell_seconds)) / 12.0
            if sess_t is not None
            else 0.0
        )
        usb_dwell = (
            math.log1p(min(max(0.0, t - usb_t), self.sampling.max_dwell_seconds)) / 12.0
            if usb_t is not None
            else 0.0
        )
        in_session_usb = 1.0 if (r == RELATION_DEVICE_EVENT and sess_t is not None) else 0.0
        orphaned_usb = 1.0 if (r == RELATION_DEVICE_EVENT and sess_t is None) else 0.0

        angle = 2.0 * math.pi * (hour / 24.0)
        tod_sin = math.sin(angle)
        tod_cos = math.cos(angle)
        weekend = 1.0 if dow >= 5.0 else 0.0
        is_offhours = 1.0 if (hour < 7.0 or hour >= 19.0 or weekend > 0.5) else 0.0

        off_entry = self.src_offhours_ewma.get(s)
        if off_entry is not None and off_entry[2] >= 2.0:
            _, off_rate, off_cnt = off_entry
            shrink = off_cnt / (off_cnt + self.sampling.prior_alpha)
            expected_off = shrink * off_rate + (1.0 - shrink) * 0.25
            offhours_surprise = sn * (is_offhours - expected_off) * shrink
        else:
            offhours_surprise = 0.0

        peer_vals = self.peer_offhours_by_role.get(role_raw)
        peer_off = (sum(peer_vals) + 0.5) / (len(peer_vals) + 1.0) if peer_vals else 0.25

        # Self-normalized burst (using 10m + 1h kernels)
        raw_burst = math.log1p(s_own[0]) + math.log1p(s_own[1])
        pair_burst = math.log1p(p_own[0]) + math.log1p(p_own[1])
        ewma = self.src_burst_ewma.get(s)
        if ewma is not None and ewma[3] >= 3.0:
            _, mu_b, var_b, cnt_b = ewma
            shrink_b = cnt_b / (cnt_b + 3.0)
            std_b = math.sqrt(max(var_b, 0.05))
            z_burst_s = max(-5.0, min(5.0, sn * shrink_b * ((raw_burst - mu_b) / std_b)))
            z_burst_p = max(-5.0, min(5.0, sn * shrink_b * ((pair_burst - 0.5 * mu_b) / std_b)))
        else:
            z_burst_s = 0.0
            z_burst_p = 0.0

        act_entry = self.src_action_counts.get(s)
        if act_entry is not None:
            prev_at, avec = act_entry
            decayed_a = avec * math.exp(-max(0.0, t - prev_at) / 86400.0)
        else:
            decayed_a = np.zeros(4, dtype=np.float64)
        tot_a = float(decayed_a.sum())
        if tot_a >= 2.0:
            p_a = (decayed_a[a] + 0.5) / (tot_a + 2.0)
            action_surprise = min(4.0, -math.log(max(p_a, 1e-3)) - 1.0) * (tot_a / (tot_a + 2.0))
        else:
            action_surprise = 0.0

        dev_entry = self.src_dev_actions.get(s)
        if dev_entry is not None:
            prev_dt, dvec = dev_entry
            decayed_d = dvec * math.exp(-max(0.0, t - prev_dt) / 21600.0)
            conn_disc_diff = math.log1p(abs(decayed_d[0] - decayed_d[1]))
        else:
            conn_disc_diff = 0.0

        user_prior_log = math.log1p(self.src_total_events.get(s, 0)) / 10.0
        np_entry = self.src_new_pair_ewma.get(s)
        if np_entry is not None and np_entry[1] >= 2.0:
            np_rate, np_cnt = np_entry
            np_shrink = np_cnt / (np_cnt + self.sampling.prior_alpha)
            expected_np = np_shrink * np_rate + (1.0 - np_shrink) * 0.1
            new_pair_surprise = sn * ((1.0 - has_p) - expected_np) * np_shrink
        else:
            new_pair_surprise = 0.0

        action_oh = [1.0 if a == k else 0.0 for k in range(4)]
        peer_ctx = self._peer_context_feats(s, d, role_raw, dept_raw)
        own_mix, oth_mix = self._compute_mix_and_lifts(s, d, r, t, s_own, d_own, p_own, s_oth, d_oth, p_oth)

        # struct: 4(act_oh) + 1(r) + 3(has) + 6(p_own 6taus) + 3(s_84d, d_84d, new_pair) + 6(peer_ctx) = 23 dims
        struct_f = np.zeros(23, dtype=np.float32)
        struct_f[0:4] = action_oh
        struct_f[4] = float(r)
        struct_f[5:8] = [has_s, has_d, has_p]
        struct_f[8:14] = np.log1p(p_own).astype(np.float32) / 5.0
        struct_f[14:17] = [math.log1p(s_own[5]) / 5.0, math.log1p(d_own[5]) / 5.0, new_pair_surprise]
        struct_f[17:23] = peer_ctx

        # temp: 15 dims (strictly own-relation / session-USB lifecycle & clock)
        temp_f = np.array([
            log_dt_s, log_dt_d, log_dt_p, has_s, has_d, has_p,
            sess_open, sess_dwell, usb_open, usb_dwell, in_session_usb,
            tod_sin, tod_cos, offhours_surprise, peer_off,
        ], dtype=np.float32)

        # burst: 2(z) + 6(s_own 6taus) + 6(p_own 6taus) + 3(act_surp, conn_disc, prior) + 12(own_mix) = 29 dims
        burst_f = np.zeros(29, dtype=np.float32)
        burst_f[0:2] = [z_burst_s, z_burst_p]
        burst_f[2:8] = np.log1p(s_own).astype(np.float32) / 5.0
        burst_f[8:14] = np.log1p(p_own).astype(np.float32) / 5.0
        burst_f[14:17] = [action_surprise, conn_disc_diff, user_prior_log]
        burst_f[17:29] = own_mix

        # cross: 6(s_oth 6taus) + 6(p_oth 6taus) + 12(oth_mix) + 3(in_sess, orph, has_other) = 27 dims
        other_tot, _ = self.other_rel_signature(s, d, other_r)
        has_other = 1.0 if other_tot > 0 else 0.0
        cross_f = np.zeros(27, dtype=np.float32)
        cross_f[0:6] = np.log1p(s_oth).astype(np.float32) / 5.0
        cross_f[6:12] = np.log1p(p_oth).astype(np.float32) / 5.0
        cross_f[12:24] = oth_mix
        cross_f[24:27] = [in_session_usb, orphaned_usb, has_other]

        edge_msg = np.array([
            action_oh[0], action_oh[1], action_oh[2], action_oh[3],
            float(r), log_dt_s, log_dt_p, z_burst_s / 5.0, sess_open, is_offhours,
        ], dtype=np.float32)

        return struct_f, temp_f, burst_f, cross_f, edge_msg, has_other

    def extract_wave_features(
        self,
        src_arr: np.ndarray,
        dst_arr: np.ndarray,
        rel_arr: np.ndarray,
        act_arr: np.ndarray,
        ts_arr: np.ndarray,
        role_arr: np.ndarray,
        dept_arr: np.ndarray,
        hour_arr: np.ndarray,
        dow_arr: np.ndarray,
        start: int,
        end: int,
    ) -> dict[str, np.ndarray]:
        n = end - start
        struct_feats = np.zeros((n, 23), dtype=np.float32)
        temp_feats = np.zeros((n, 15), dtype=np.float32)
        burst_feats = np.zeros((n, 29), dtype=np.float32)
        cross_feats = np.zeros((n, 27), dtype=np.float32)
        edge_msgs = np.zeros((n, 10), dtype=np.float32)
        has_other_arr = np.zeros(n, dtype=np.float32)

        for idx in range(n):
            i = start + idx
            sf, tf, bf, cf, em, ho = self._extract_single_event_features(
                int(src_arr[i]), int(dst_arr[i]), int(rel_arr[i]), int(act_arr[i]),
                float(ts_arr[i]), int(role_arr[i]), int(dept_arr[i]),
                float(hour_arr[i]), float(dow_arr[i]),
            )
            struct_feats[idx] = sf
            temp_feats[idx] = tf
            burst_feats[idx] = bf
            cross_feats[idx] = cf
            edge_msgs[idx] = em
            has_other_arr[idx] = ho

        return {
            "struct": struct_feats,
            "temp": temp_feats,
            "burst": burst_feats,
            "cross": cross_feats,
            "edge_msg": edge_msgs,
            "has_other": has_other_arr,
        }

    def extract_wave_edge_msg_only(
        self,
        src_arr: np.ndarray,
        dst_arr: np.ndarray,
        rel_arr: np.ndarray,
        act_arr: np.ndarray,
        ts_arr: np.ndarray,
        hour_arr: np.ndarray,
        dow_arr: np.ndarray,
        start: int,
        end: int,
    ) -> np.ndarray:
        """Fast edge-message extraction for warmup/train replay (skips struct/temp/burst/cross/peer)."""
        n = end - start
        edge_msgs = np.zeros((n, 10), dtype=np.float32)
        sn = self.self_norm_strength
        for idx in range(n):
            i = start + idx
            s = int(src_arr[i])
            d = int(dst_arr[i])
            r = int(rel_arr[i])
            a = int(act_arr[i])
            t = float(ts_arr[i])
            hour = float(hour_arr[i])
            dow = float(dow_arr[i])

            s_own = self._get_decayed_counts(self.src_rel_counts, (s, r), t)
            s_last = self.src_last_rel_t.get((s, r))
            p_last = self.pair_last_rel_t.get((s, d, r))
            log_dt_s = math.log1p(max(0.0, t - s_last)) / 12.0 if s_last is not None else 0.0
            log_dt_p = math.log1p(max(0.0, t - p_last)) / 12.0 if p_last is not None else 0.0
            raw_burst = math.log1p(s_own[0]) + math.log1p(s_own[1])
            ewma = self.src_burst_ewma.get(s)
            if ewma is not None and ewma[3] >= 3.0:
                _, mu_b, var_b, cnt_b = ewma
                shrink_b = cnt_b / (cnt_b + 3.0)
                std_b = math.sqrt(max(var_b, 0.05))
                z_burst_s = max(-5.0, min(5.0, sn * shrink_b * ((raw_burst - mu_b) / std_b)))
            else:
                z_burst_s = 0.0
            sess_open = 1.0 if (s, d) in self.pair_session_open_t else 0.0
            is_off = 1.0 if (hour < 7.0 or hour >= 19.0 or dow >= 5.0) else 0.0

            edge_msgs[idx, a] = 1.0
            edge_msgs[idx, 4] = float(r)
            edge_msgs[idx, 5] = log_dt_s
            edge_msgs[idx, 6] = log_dt_p
            edge_msgs[idx, 7] = z_burst_s / 5.0
            edge_msgs[idx, 8] = sess_open
            edge_msgs[idx, 9] = is_off
        return edge_msgs

    def update_wave(
        self,
        src_arr: np.ndarray,
        dst_arr: np.ndarray,
        rel_arr: np.ndarray,
        act_arr: np.ndarray,
        ts_arr: np.ndarray,
        role_arr: np.ndarray,
        dept_arr: np.ndarray,
        hour_arr: np.ndarray,
        dow_arr: np.ndarray,
        start: int,
        end: int,
    ) -> None:
        """Advance causal state after scoring wave [start:end]."""
        for i in range(start, end):
            s = int(src_arr[i])
            d = int(dst_arr[i])
            r = int(rel_arr[i])
            a = int(act_arr[i])
            t = float(ts_arr[i])
            role_raw = int(role_arr[i])
            dept_raw = int(dept_arr[i])
            hour = float(hour_arr[i])
            dow = float(dow_arr[i])

            s_own = self._get_decayed_counts(self.src_rel_counts, (s, r), t)
            raw_burst = math.log1p(s_own[0]) + math.log1p(s_own[1])

            # Record real causal cadence & clock snapshots for protocol-clean T contrasts
            self.recent_clock_by_rel[r].append((hour, dow))
            self.recent_cadence_by_rel[r].append((s_own[0:4].copy(), 0.0, 1.0 if (s, d) in self.pair_session_open_t else 0.0))

            ewma = self.src_burst_ewma.get(s)
            if ewma is None:
                self.src_burst_ewma[s] = (t, raw_burst, 0.25, 1.0)
            else:
                prev_t, mu, var, cnt = ewma
                alpha = max(0.01, min(0.2, 1.0 - math.exp(-max(1.0, t - prev_t) / self.ewma_decay_tau)))
                diff = raw_burst - mu
                self.src_burst_ewma[s] = (t, mu + alpha * diff, (1.0 - alpha) * var + alpha * (diff * diff), cnt + 1.0)

            is_off = 1.0 if (hour < 7.0 or hour >= 19.0 or dow >= 5.0) else 0.0
            off_e = self.src_offhours_ewma.get(s)
            if off_e is None:
                self.src_offhours_ewma[s] = (t, is_off, 1.0)
            else:
                _, rate, cnt = off_e
                self.src_offhours_ewma[s] = (t, 0.95 * rate + 0.05 * is_off, cnt + 1.0)

            if role_raw >= 0:
                lst = self.peer_offhours_by_role.setdefault(role_raw, [])
                if len(lst) < 256:
                    lst.append(is_off)

            is_new_pair = 0.0 if (s, d, r) in self.pair_last_rel_t else 1.0
            np_e = self.src_new_pair_ewma.get(s)
            if np_e is None:
                self.src_new_pair_ewma[s] = (is_new_pair, 1.0)
            else:
                self.src_new_pair_ewma[s] = (0.95 * np_e[0] + 0.05 * is_new_pair, np_e[1] + 1.0)

            self._update_decayed_counts(self.src_rel_counts, (s, r), t)
            self._update_decayed_counts(self.dst_rel_counts, (d, r), t)
            self._update_decayed_counts(self.pair_rel_counts, (s, d, r), t)

            self.src_rel_total[(s, r)] = self.src_rel_total.get((s, r), 0) + 1
            self.dst_rel_total[(d, r)] = self.dst_rel_total.get((d, r), 0) + 1
            self.pair_rel_total[(s, d, r)] = self.pair_rel_total.get((s, d, r), 0) + 1

            self.src_last_rel_t[(s, r)] = t
            self.dst_last_rel_t[(d, r)] = t
            self.pair_last_rel_t[(s, d, r)] = t

            act_entry = self.src_action_counts.get(s)
            if act_entry is None:
                avec = np.zeros(4, dtype=np.float64)
            else:
                prev_at, old_avec = act_entry
                avec = old_avec * math.exp(-max(0.0, t - prev_at) / 86400.0)
            avec[a] += 1.0
            self.src_action_counts[s] = (t, avec)
            self.global_action_counts[a] += 1.0
            self.global_rel_counts[r] += 1.0
            self.src_total_events[s] = self.src_total_events.get(s, 0) + 1

            if a in (ACTION_CONNECT, ACTION_DISCONNECT):
                dev_entry = self.src_dev_actions.get(s)
                if dev_entry is None:
                    dvec = np.zeros(2, dtype=np.float64)
                else:
                    prev_dt, old_dvec = dev_entry
                    dvec = old_dvec * math.exp(-max(0.0, t - prev_dt) / 21600.0)
                dvec[0 if a == ACTION_CONNECT else 1] += 1.0
                self.src_dev_actions[s] = (t, dvec)

            if a == ACTION_LOGON:
                self.pair_session_open_t[(s, d)] = t
            elif a == ACTION_LOGOFF:
                self.pair_session_open_t.pop((s, d), None)
            elif a == ACTION_CONNECT:
                self.pair_usb_open_t[(s, d)] = t
            elif a == ACTION_DISCONNECT:
                self.pair_usb_open_t.pop((s, d), None)

            # Update causal per-computer peer LRU
            peers = self.dst_peers.get(d)
            if peers is None:
                peers = OrderedDict()
                self.dst_peers[d] = peers
            peers[s] = (role_raw, dept_raw)
            peers.move_to_end(s)
            if len(peers) > self.sampling.peer_cap:
                peers.popitem(last=False)

            # Update structural donor pools & Gate-E2 signature bucket
            self.dst_by_rel[r].append(d)
            pcs = self.src_pcs_by_rel.setdefault((s, r), [])
            if d not in pcs and len(pcs) < 64:
                pcs.append(d)

            _, new_sig = self.other_rel_signature(s, d, r)
            prev_sig = self.pair_indexed_sig.get((s, d, r))
            if prev_sig != new_sig:
                self.pair_indexed_sig[(s, d, r)] = new_sig
                self.sig_buckets.setdefault((r, new_sig), deque(maxlen=512)).append((s, d))

    def sample_structural_dst(self, rng: np.random.Generator, s: int, d: int, r: int) -> int:
        """Sample a causal endpoint d' != d strictly from observed computers in relation r."""
        pcs = self.src_pcs_by_rel.get((s, r), [])
        other_pcs = [x for x in pcs if x != d]
        if other_pcs and rng.random() < 0.3:
            return other_pcs[int(rng.integers(0, len(other_pcs)))]
        pool = self.dst_by_rel.get(r)
        if pool:
            for _ in range(min(16, self.sampling.max_donor_attempts)):
                cand = pool[int(rng.integers(0, len(pool)))]
                if cand != d:
                    return cand
        return 0 if d != 0 else 0

    def sample_gate_e2_cross_donor(
        self,
        rng: np.random.Generator,
        s: int,
        d: int,
        r: int,
        a: int,
        t: float,
        role_raw: int,
        dept_raw: int,
        hour: float,
        dow: float,
        target_cross_f: np.ndarray,
    ) -> tuple[str, int, int, np.ndarray | None]:
        """Strict Gate-E2 donor lookup: match 3-scope availability + log2 volume bins in other_r."""
        other_r = 1 - r
        total_other, sig = self.other_rel_signature(s, d, other_r)
        if total_other == 0:
            return "empty_other_history", s, d, None

        bucket = self.sig_buckets.get((other_r, sig))
        if not bucket:
            return "bucket_miss", s, d, None

        b_len = len(bucket)
        attempts = min(b_len, int(self.sampling.max_donor_attempts))
        start_idx = int(rng.integers(0, b_len))
        for offset in range(attempts):
            cs, cd = bucket[(start_idx + offset) % b_len]
            if (cs, cd) == (s, d):
                continue
            _, live_sig = self.other_rel_signature(cs, cd, other_r)
            if live_sig != sig:
                continue
            _, _, _, donor_cross_f, _, _ = self._extract_single_event_features(
                cs, cd, r, a, t, role_raw, dept_raw, hour, dow
            )
            if not np.allclose(donor_cross_f, target_cross_f, atol=1e-5):
                return "accepted", cs, cd, donor_cross_f

        return "bucket_miss", s, d, None


def _make_mlp(in_dim: int, hidden_dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, hidden_dim // 2),
        nn.GELU(),
        nn.Linear(hidden_dim // 2, 1),
    )


class RSMemCTDGNet(nn.Module):
    """Multi-Expert Self-Normalized RS-Mem-CTDG v3 with strict H_same/H_other isolation."""

    def __init__(
        self,
        num_src: int,
        num_dst: int,
        num_roles: int,
        num_depts: int,
        config: RSMemConfig,
    ) -> None:
        super().__init__()
        self.num_src = max(1, int(num_src))
        self.num_dst = max(1, int(num_dst))
        self.num_roles = max(1, int(num_roles))
        self.num_depts = max(1, int(num_depts))
        self.config = config
        m_dim = config.memory_dim
        e_dim = config.edge_dim
        h_dim = config.hidden_dim

        # Relation-separated GRU cells (SESSION=0, DEVICE=1)
        self.src_gru_0 = nn.GRUCell(e_dim, m_dim)
        self.dst_gru_0 = nn.GRUCell(e_dim, m_dim)
        self.src_gru_1 = nn.GRUCell(e_dim, m_dim)
        self.dst_gru_1 = nn.GRUCell(e_dim, m_dim)

        # Train-only role/dept embeddings (used strictly in E_struct)
        self.role_emb = nn.Embedding(self.num_roles, config.role_embed_dim)
        self.dept_emb = nn.Embedding(self.num_depts, config.dept_embed_dim)

        # Specialist 1: Structural + Peer Context (H_same ONLY: s_rel, d_rel, role_emb, dept_emb, struct_f)
        self.expert_struct = _make_mlp(
            2 * m_dim + config.role_embed_dim + config.dept_embed_dim + 23, h_dim, config.dropout
        )
        # Specialist 2: Temporal / Session-Dwell Expert
        self.expert_temp = _make_mlp(15, h_dim, config.dropout)
        # Specialist 3: Self-Normalized Burst & Multi-Scale Mix Expert
        self.expert_burst = _make_mlp(29, h_dim, config.dropout)

        # Specialist 4: Low-Rank Bilinear Cross-Relation Expert (H_other coupling)
        k = config.cross_rank
        self.proj_s0 = nn.Linear(m_dim, k, bias=False)
        self.proj_s1 = nn.Linear(m_dim, k, bias=False)
        self.proj_d0 = nn.Linear(m_dim, k, bias=False)
        self.proj_d1 = nn.Linear(m_dim, k, bias=False)
        self.expert_cross = _make_mlp(2 * k + 27, h_dim, config.dropout)

        self.rel_bias = nn.Parameter(torch.zeros(2, dtype=torch.float32))

        for rel in (0, 1):
            self.register_buffer(f"src_mem_{rel}", torch.zeros(self.num_src, m_dim), persistent=False)
            self.register_buffer(f"dst_mem_{rel}", torch.zeros(self.num_dst, m_dim), persistent=False)
            self.register_buffer(f"src_msg_{rel}", torch.zeros(self.num_src, e_dim), persistent=False)
            self.register_buffer(f"dst_msg_{rel}", torch.zeros(self.num_dst, e_dim), persistent=False)
            self.register_buffer(f"has_src_msg_{rel}", torch.zeros(self.num_src, dtype=torch.bool), persistent=False)
            self.register_buffer(f"has_dst_msg_{rel}", torch.zeros(self.num_dst, dtype=torch.bool), persistent=False)

    def reset_memories(self) -> None:
        for rel in (0, 1):
            getattr(self, f"src_mem_{rel}").zero_()
            getattr(self, f"dst_mem_{rel}").zero_()
            getattr(self, f"src_msg_{rel}").zero_()
            getattr(self, f"dst_msg_{rel}").zero_()
            getattr(self, f"has_src_msg_{rel}").zero_()
            getattr(self, f"has_dst_msg_{rel}").zero_()

    def _materialize_table(
        self, idx: torch.Tensor, mem: torch.Tensor, msg: torch.Tensor, has_msg: torch.Tensor, gru: nn.GRUCell
    ) -> torch.Tensor:
        base = mem[idx]
        active = has_msg[idx]
        if not torch.any(active):
            return base
        updated = gru(msg[idx[active]], base[active])
        out = base.clone()
        out[active] = updated
        return out

    def read_memories_isolated(
        self,
        src_idx: torch.Tensor,
        dst_idx: torch.Tensor,
        rel_idx: torch.Tensor,
        oth_src_idx: torch.Tensor | None = None,
        oth_dst_idx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Read own-relation (src_idx, dst_idx) and optionally swapped other-relation (oth_src_idx, oth_dst_idx)."""
        os_idx = src_idx if oth_src_idx is None else oth_src_idx
        od_idx = dst_idx if oth_dst_idx is None else oth_dst_idx

        s0_same = self._materialize_table(src_idx, self.src_mem_0, self.src_msg_0, self.has_src_msg_0, self.src_gru_0)
        d0_same = self._materialize_table(dst_idx, self.dst_mem_0, self.dst_msg_0, self.has_dst_msg_0, self.dst_gru_0)
        s1_same = self._materialize_table(src_idx, self.src_mem_1, self.src_msg_1, self.has_src_msg_1, self.src_gru_1)
        d1_same = self._materialize_table(dst_idx, self.dst_mem_1, self.dst_msg_1, self.has_dst_msg_1, self.dst_gru_1)

        if oth_src_idx is None and oth_dst_idx is None:
            s0_oth, d0_oth, s1_oth, d1_oth = s0_same, d0_same, s1_same, d1_same
        else:
            s0_oth = self._materialize_table(os_idx, self.src_mem_0, self.src_msg_0, self.has_src_msg_0, self.src_gru_0)
            d0_oth = self._materialize_table(od_idx, self.dst_mem_0, self.dst_msg_0, self.has_dst_msg_0, self.dst_gru_0)
            s1_oth = self._materialize_table(os_idx, self.src_mem_1, self.src_msg_1, self.has_src_msg_1, self.src_gru_1)
            d1_oth = self._materialize_table(od_idx, self.dst_mem_1, self.dst_msg_1, self.has_dst_msg_1, self.dst_gru_1)

        is_dev = (rel_idx == 1).unsqueeze(-1)
        s_rel = torch.where(is_dev, s1_same, s0_same)
        d_rel = torch.where(is_dev, d1_same, d0_same)

        # For cross-relation bilinear product, own-rel comes from (src_idx, dst_idx), other-rel from (os_idx, od_idx)
        s0_c = torch.where(is_dev, s0_oth, s0_same)
        d0_c = torch.where(is_dev, d0_oth, d0_same)
        s1_c = torch.where(is_dev, s1_same, s1_oth)
        d1_c = torch.where(is_dev, d1_same, d1_oth)
        return s_rel, d_rel, s0_c, d0_c, s1_c, d1_c

    def commit_memories_wave(
        self, src_idx: torch.Tensor, dst_idx: torch.Tensor, rel_idx: torch.Tensor, edge_msg: torch.Tensor
    ) -> None:
        with torch.no_grad():
            for rel, s_mem, d_mem, s_msg, d_msg, s_has, d_has, s_gru, d_gru in (
                (0, self.src_mem_0, self.dst_mem_0, self.src_msg_0, self.dst_msg_0,
                 self.has_src_msg_0, self.has_dst_msg_0, self.src_gru_0, self.dst_gru_0),
                (1, self.src_mem_1, self.dst_mem_1, self.src_msg_1, self.dst_msg_1,
                 self.has_src_msg_1, self.has_dst_msg_1, self.src_gru_1, self.dst_gru_1),
            ):
                mask = rel_idx == rel
                if not torch.any(mask):
                    continue
                s_sub = src_idx[mask]
                d_sub = dst_idx[mask]
                m_sub = edge_msg[mask]

                if len(s_sub) == 1:
                    si = int(s_sub[0].item())
                    if s_has[si]:
                        s_mem[si : si + 1] = s_gru(s_msg[si : si + 1], s_mem[si : si + 1])
                    di = int(d_sub[0].item())
                    if d_has[di]:
                        d_mem[di : di + 1] = d_gru(d_msg[di : di + 1], d_mem[di : di + 1])
                else:
                    u_s = torch.unique(s_sub)
                    act_s = s_has[u_s]
                    if torch.any(act_s):
                        fs = u_s[act_s]
                        s_mem[fs] = s_gru(s_msg[fs], s_mem[fs])
                    u_d = torch.unique(d_sub)
                    act_d = d_has[u_d]
                    if torch.any(act_d):
                        fd = u_d[act_d]
                        d_mem[fd] = d_gru(d_msg[fd], d_mem[fd])

                s_msg[s_sub] = m_sub
                d_msg[d_sub] = m_sub
                s_has[s_sub] = True
                d_has[d_sub] = True

    def forward_experts(
        self,
        src_idx: torch.Tensor,
        dst_idx: torch.Tensor,
        rel_idx: torch.Tensor,
        role_idx: torch.Tensor,
        dept_idx: torch.Tensor,
        struct_f: torch.Tensor,
        temp_f: torch.Tensor,
        burst_f: torch.Tensor,
        cross_f: torch.Tensor,
        *,
        oth_src_idx: torch.Tensor | None = None,
        oth_dst_idx: torch.Tensor | None = None,
        has_other: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (raw_lse_anomaly_score, soft_bounded_experts) with strict H_same/H_other isolation."""
        s_rel, d_rel, s0_c, d0_c, s1_c, d1_c = self.read_memories_isolated(
            src_idx, dst_idx, rel_idx, oth_src_idx=oth_src_idx, oth_dst_idx=oth_dst_idx
        )
        r_emb = self.role_emb(role_idx)
        d_emb = self.dept_emb(dept_idx)

        e_struct = self.expert_struct(torch.cat([s_rel, d_rel, r_emb, d_emb, struct_f], dim=-1)).squeeze(-1)
        e_temp = self.expert_temp(temp_f).squeeze(-1)
        e_burst = self.expert_burst(burst_f).squeeze(-1)

        if self.config.cross_weight > 0.0:
            bilin_s = self.proj_s0(s0_c) * self.proj_s1(s1_c)
            bilin_d = self.proj_d0(d0_c) * self.proj_d1(d1_c)
            e_cross = self.expert_cross(torch.cat([bilin_s, bilin_d, cross_f], dim=-1)).squeeze(-1)
            if has_other is not None:
                e_cross = torch.where(has_other > 0.5, e_cross, torch.zeros_like(e_cross))
        else:
            e_cross = torch.zeros_like(e_struct)

        experts = torch.stack([e_struct, e_temp, e_burst, e_cross], dim=-1)
        experts = 5.0 * torch.tanh(experts / 5.0)
        if self.config.cross_weight <= 0.0:
            experts = torch.cat([experts[:, :3], torch.zeros_like(experts[:, 3:4])], dim=-1)

        base = self.rel_bias[rel_idx]
        tau = max(1e-3, float(self.config.tau_lse))
        if self.config.lse_mode == "weighted_sum":
            if self.config.cross_weight > 0.0:
                w = torch.tensor([1.0, 1.0, 1.0, float(self.config.cross_weight)], dtype=experts.dtype, device=experts.device)
                agg = (experts * w).sum(dim=-1) / w.sum()
            else:
                agg = experts[:, :3].mean(dim=-1)
        else:
            if self.config.cross_weight > 0.0:
                log_w = torch.tensor([0.0, 0.0, 0.0, math.log(float(self.config.cross_weight))], dtype=experts.dtype, device=experts.device)
                if has_other is not None:
                    use_cross = has_other > 0.5
                    lse4 = tau * torch.logsumexp(experts / tau + log_w, dim=-1) - tau * math.log(3.0 + float(self.config.cross_weight))
                    lse3 = tau * torch.logsumexp(experts[:, :3] / tau, dim=-1) - tau * math.log(3.0)
                    agg = torch.where(use_cross, lse4, lse3)
                else:
                    agg = tau * torch.logsumexp(experts / tau + log_w, dim=-1) - tau * math.log(3.0 + float(self.config.cross_weight))
            else:
                agg = tau * torch.logsumexp(experts[:, :3] / tau, dim=-1) - tau * math.log(3.0)

        return base + float(self.config.lse_beta) * agg, experts


class RSMemCTDGDetector(StreamAnomalyDetector):
    """StreamAnomalyDetector implementation for Multi-Expert Self-Normalized RS-Mem-CTDG v3."""

    def __init__(
        self,
        config: RSMemConfig | None = None,
        sampling: RSMemSampling | None = None,
        training: RSMemTraining | None = None,
        preparation: dict[str, Any] | None = None,
    ) -> None:
        self.config = config or RSMemConfig()
        self.sampling = sampling or RSMemSampling()
        self.training = training or RSMemTraining()
        self.preparation = preparation

        self.src_vocab: dict[int, int] = {}
        self.dst_vocab: dict[int, int] = {}
        self.role_vocab: dict[int, int] = {}
        self.dept_vocab: dict[int, int] = {}
        self.model: RSMemCTDGNet | None = None
        self.engine = CausalStreamEngine(self.sampling, self_norm_strength=self.config.self_norm_strength)
        self.calibration: dict[str, Any] = {}
        self.last_cross_audit: dict[str, Any] = {}
        self.fitted = False

    def get_config(self) -> dict[str, Any]:
        return {
            "config": asdict(self.config),
            "sampling": asdict(self.sampling),
            "training": asdict(self.training),
        }

    def _configure_torch_threads(self) -> None:
        torch.set_num_threads(max(1, int(self.training.threads)))
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

    def _prepare_arrays(self, frame: pd.DataFrame) -> dict[str, np.ndarray]:
        assert_no_forbidden_columns(frame)
        validate_relation_action_pairs(frame)
        validate_sort_and_tiebreak_order(frame)
        ts_dt = pd.to_datetime(frame["timestamp"], utc=True)
        ts = (ts_dt - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy(dtype=np.float64)
        hour = ts_dt.dt.hour.to_numpy(dtype=np.float64) + ts_dt.dt.minute.to_numpy(dtype=np.float64) / 60.0
        dow = ts_dt.dt.dayofweek.to_numpy(dtype=np.float64)

        src_raw = frame["src_id"].to_numpy(dtype=np.int64)
        dst_raw = frame["dst_id"].to_numpy(dtype=np.int64)
        src_idx = np.array([self.src_vocab.get(int(x), 0) for x in src_raw], dtype=np.int64)
        dst_idx = np.array([self.dst_vocab.get(int(x), 0) for x in dst_raw], dtype=np.int64)

        role_raw = (
            frame["role_id"].to_numpy(dtype=np.int64)
            if "role_id" in frame.columns
            else np.full(len(frame), -1, dtype=np.int64)
        )
        dept_raw = (
            frame["dept_id"].to_numpy(dtype=np.int64)
            if "dept_id" in frame.columns
            else np.full(len(frame), -1, dtype=np.int64)
        )
        role_idx = np.array([self.role_vocab.get(int(x), 0) if x >= 0 else 0 for x in role_raw], dtype=np.int64)
        dept_idx = np.array([self.dept_vocab.get(int(x), 0) if x >= 0 else 0 for x in dept_raw], dtype=np.int64)

        return {
            "src": np.ascontiguousarray(src_idx).copy(),
            "dst": np.ascontiguousarray(dst_idx).copy(),
            "rel": np.ascontiguousarray(frame["relation_id"].to_numpy(dtype=np.int64)).copy(),
            "act": np.ascontiguousarray(frame["action_id"].to_numpy(dtype=np.int64)).copy(),
            "ts": np.ascontiguousarray(ts).copy(),
            "role_raw": np.ascontiguousarray(role_raw).copy(),
            "dept_raw": np.ascontiguousarray(dept_raw).copy(),
            "role_idx": np.ascontiguousarray(role_idx).copy(),
            "dept_idx": np.ascontiguousarray(dept_idx).copy(),
            "hour": np.ascontiguousarray(hour).copy(),
            "dow": np.ascontiguousarray(dow).copy(),
        }

    def _build_vocab(self, train: pd.DataFrame, warmup: pd.DataFrame | None) -> None:
        frames = [train] if warmup is None or len(warmup) == 0 else [warmup, train]
        srcs = sorted({int(x) for df in frames for x in df["src_id"].unique()})
        dsts = sorted({int(x) for df in frames for x in df["dst_id"].unique()})
        self.src_vocab = {val: i + 1 for i, val in enumerate(srcs)}
        self.dst_vocab = {val: i + 1 for i, val in enumerate(dsts)}

        # Role/dept vocabularies strictly from train non-negative codes
        roles = sorted({int(x) for x in train["role_id"].unique() if int(x) >= 0}) if "role_id" in train.columns else []
        depts = sorted({int(x) for x in train["dept_id"].unique() if int(x) >= 0}) if "dept_id" in train.columns else []
        self.role_vocab = {val: i + 1 for i, val in enumerate(roles)}
        self.dept_vocab = {val: i + 1 for i, val in enumerate(depts)}

    def reset_state(self) -> None:
        self.engine.reset()
        if self.model is not None:
            self.model.reset_memories()

    def _calibrate_scores(
        self,
        raw_scores: np.ndarray,
        experts: np.ndarray,
        rel_arr: np.ndarray,
        has_other: np.ndarray,
        cal_mode: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Apply per-(expert, relation) unlabeled fit-window calibration and active-expert LSE."""
        mode = cal_mode or self.config.cal_mode
        if mode == "none" or not self.calibration:
            if self.config.cross_weight > 0.0:
                log_w = np.array([0.0, 0.0, 0.0, math.log(float(self.config.cross_weight))], dtype=np.float64)
                tau = max(1e-3, float(self.config.tau_lse))
                z = experts.astype(np.float64)
                probs = np.zeros_like(z)
                for i in range(len(z)):
                    if has_other[i] > 0.5:
                        logits_i = z[i] / tau + log_w
                        logits_i -= logits_i.max()
                        p = np.exp(logits_i)
                        probs[i] = p / p.sum()
                    else:
                        logits_i = z[i, :3] / tau
                        logits_i -= logits_i.max()
                        p3 = np.exp(logits_i)
                        probs[i, :3] = p3 / p3.sum()
                return raw_scores.astype(np.float64), z, probs
            tau = max(1e-3, float(self.config.tau_lse))
            z3 = experts[:, :3].astype(np.float64) / tau
            z3 -= z3.max(axis=-1, keepdims=True)
            p3 = np.exp(z3)
            p3 /= p3.sum(axis=-1, keepdims=True)
            probs = np.concatenate([p3, np.zeros((len(p3), 1))], axis=-1)
            return raw_scores.astype(np.float64), experts.astype(np.float64), probs

        n = len(rel_arr)
        z_mat = np.zeros((n, 4), dtype=np.float64)
        med = np.asarray(self.calibration["median"], dtype=np.float64)
        scl = np.asarray(self.calibration["scale"], dtype=np.float64)
        quants = np.asarray(self.calibration["quantiles"], dtype=np.float64)

        for r in (0, 1):
            rmask = rel_arr == r
            if not np.any(rmask):
                continue
            for m in range(4):
                vals = experts[rmask, m].astype(np.float64)
                if mode == "emp_tail":
                    grid = quants[r, m]
                    # Upper-tail exceedance probability with tie preservation
                    above = len(grid) - np.searchsorted(grid, vals, side="left")
                    p_tail = (above + 1.0) / (len(grid) + 1.0)
                    z_mat[rmask, m] = np.clip(-np.log(np.clip(p_tail, 1e-6, 1.0)), 0.0, 12.0)
                else:
                    z_mat[rmask, m] = np.clip((vals - med[r, m]) / max(scl[r, m], 0.1), -4.0, 12.0)

        tau = max(1e-3, float(self.config.tau_lse))
        scores = np.zeros(n, dtype=np.float64)
        probs = np.zeros((n, 4), dtype=np.float64)
        cw = float(self.config.cross_weight)

        for i in range(n):
            if cw > 0.0 and has_other[i] > 0.5:
                w = np.array([1.0, 1.0, 1.0, cw], dtype=np.float64)
                logits_i = z_mat[i] / tau + np.log(w)
                mx = logits_i.max()
                ex = np.exp(logits_i - mx)
                probs[i] = ex / ex.sum()
                scores[i] = tau * (mx + math.log(ex.sum()) - math.log(w.sum()))
            else:
                logits_i = z_mat[i, :3] / tau
                mx = logits_i.max()
                ex = np.exp(logits_i - mx)
                probs[i, :3] = ex / ex.sum()
                scores[i] = tau * (mx + math.log(ex.sum()) - math.log(3.0))
        return scores, z_mat, probs

    def _score_timestamp_group(self, timestamp_group: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Detector must be fitted or restored before scoring")
        arrs = self._prepare_arrays(timestamp_group)
        n = len(timestamp_group)
        feats = self.engine.extract_wave_features(
            arrs["src"], arrs["dst"], arrs["rel"], arrs["act"],
            arrs["ts"], arrs["role_raw"], arrs["dept_raw"], arrs["hour"], arrs["dow"], 0, n,
        )
        self.model.eval()
        with torch.no_grad():
            raw_scores, experts = self.model.forward_experts(
                torch.from_numpy(arrs["src"]),
                torch.from_numpy(arrs["dst"]),
                torch.from_numpy(arrs["rel"]),
                torch.from_numpy(arrs["role_idx"]),
                torch.from_numpy(arrs["dept_idx"]),
                torch.from_numpy(feats["struct"]),
                torch.from_numpy(feats["temp"]),
                torch.from_numpy(feats["burst"]),
                torch.from_numpy(feats["cross"]),
                has_other=torch.from_numpy(feats["has_other"]),
            )
            cal_scores, _, _ = self._calibrate_scores(
                raw_scores.cpu().numpy(), experts.cpu().numpy(), arrs["rel"], feats["has_other"]
            )
            return cal_scores

    def _update_timestamp_group(self, timestamp_group: pd.DataFrame) -> None:
        if self.model is None:
            raise RuntimeError("Detector must be fitted or restored before updating state")
        arrs = self._prepare_arrays(timestamp_group)
        n = len(timestamp_group)
        edge_msgs = self.engine.extract_wave_edge_msg_only(
            arrs["src"], arrs["dst"], arrs["rel"], arrs["act"],
            arrs["ts"], arrs["hour"], arrs["dow"], 0, n,
        )
        self.model.eval()
        with torch.no_grad():
            self.model.commit_memories_wave(
                torch.from_numpy(arrs["src"]),
                torch.from_numpy(arrs["dst"]),
                torch.from_numpy(arrs["rel"]),
                torch.from_numpy(edge_msgs),
            )
        self.engine.update_wave(
            arrs["src"], arrs["dst"], arrs["rel"], arrs["act"],
            arrs["ts"], arrs["role_raw"], arrs["dept_raw"], arrs["hour"], arrs["dow"], 0, n,
        )

    def update_state(self, batch: pd.DataFrame) -> None:
        """Fast exact prefix replay via disjoint-node wave coalescing (atol=1e-6 vs wave-by-wave)."""
        if self.model is None:
            raise RuntimeError("Detector must be fitted or restored before updating state")
        arrs = self._prepare_arrays(batch)
        n = len(batch)
        if n == 0:
            return
        ts = arrs["ts"]
        src = arrs["src"]
        dst = arrs["dst"]
        rel = arrs["rel"]

        edge_msgs = np.zeros((n, self.config.edge_dim), dtype=np.float32)
        macro_bounds: list[tuple[int, int]] = []
        macro_start = 0
        touched_src: set[tuple[int, int]] = set()
        touched_dst: set[tuple[int, int]] = set()

        pos = 0
        while pos < n:
            t_val = ts[pos]
            end = pos + 1
            while end < n and ts[end] == t_val:
                end += 1

            edge_msgs[pos:end] = self.engine.extract_wave_edge_msg_only(
                src, dst, rel, arrs["act"], ts, arrs["hour"], arrs["dow"], pos, end
            )
            self.engine.update_wave(
                src, dst, rel, arrs["act"], ts, arrs["role_raw"], arrs["dept_raw"], arrs["hour"], arrs["dow"], pos, end
            )

            # Coalesce consecutive waves whose (src, rel) and (dst, rel) sets are disjoint
            w_src = {(int(src[k]), int(rel[k])) for k in range(pos, end)}
            w_dst = {(int(dst[k]), int(rel[k])) for k in range(pos, end)}
            if (
                (end - macro_start) > 256
                or not w_src.isdisjoint(touched_src)
                or not w_dst.isdisjoint(touched_dst)
            ) and pos > macro_start:
                macro_bounds.append((macro_start, pos))
                macro_start = pos
                touched_src = w_src
                touched_dst = w_dst
            else:
                touched_src.update(w_src)
                touched_dst.update(w_dst)
            pos = end

        if macro_start < n:
            macro_bounds.append((macro_start, n))

        self.model.eval()
        with torch.no_grad():
            for ms, me in macro_bounds:
                self.model.commit_memories_wave(
                    torch.from_numpy(src[ms:me].copy()),
                    torch.from_numpy(dst[ms:me].copy()),
                    torch.from_numpy(rel[ms:me].copy()),
                    torch.from_numpy(edge_msgs[ms:me].copy()),
                )

    def _run_score_stream(
        self, frame: pd.DataFrame, *, explain: bool = False
    ) -> tuple[np.ndarray, list[dict[str, Any]]]:
        if self.model is None:
            raise RuntimeError("Detector must be fitted or restored before scoring")
        arrs = self._prepare_arrays(frame)
        n = len(frame)
        scores = np.zeros(n, dtype=np.float64)
        explanations: list[dict[str, Any]] = []
        ts = arrs["ts"]

        self.model.eval()
        pos = 0
        with torch.no_grad():
            while pos < n:
                t_val = ts[pos]
                end = pos + 1
                while end < n and ts[end] == t_val:
                    end += 1

                feats = self.engine.extract_wave_features(
                    arrs["src"], arrs["dst"], arrs["rel"], arrs["act"],
                    ts, arrs["role_raw"], arrs["dept_raw"], arrs["hour"], arrs["dow"], pos, end,
                )
                s_t = torch.from_numpy(arrs["src"][pos:end].copy())
                d_t = torch.from_numpy(arrs["dst"][pos:end].copy())
                r_t = torch.from_numpy(arrs["rel"][pos:end].copy())

                raw_sc, experts = self.model.forward_experts(
                    s_t,
                    d_t,
                    r_t,
                    torch.from_numpy(arrs["role_idx"][pos:end].copy()),
                    torch.from_numpy(arrs["dept_idx"][pos:end].copy()),
                    torch.from_numpy(feats["struct"]),
                    torch.from_numpy(feats["temp"]),
                    torch.from_numpy(feats["burst"]),
                    torch.from_numpy(feats["cross"]),
                    has_other=torch.from_numpy(feats["has_other"]),
                )
                cal_sc, z_mat, probs = self._calibrate_scores(
                    raw_sc.cpu().numpy(), experts.cpu().numpy(), arrs["rel"][pos:end], feats["has_other"]
                )
                scores[pos:end] = cal_sc
                if explain:
                    exp_np = experts.cpu().numpy()
                    for k in range(end - pos):
                        explanations.append({
                            "score": float(cal_sc[k]),
                            "E_struct": float(exp_np[k, 0]),
                            "E_temp": float(exp_np[k, 1]),
                            "E_burst": float(exp_np[k, 2]),
                            "E_cross": float(exp_np[k, 3]),
                            "z_struct": float(z_mat[k, 0]),
                            "z_temp": float(z_mat[k, 1]),
                            "z_burst": float(z_mat[k, 2]),
                            "z_cross": float(z_mat[k, 3]),
                            "w_struct": float(probs[k, 0]),
                            "w_temp": float(probs[k, 1]),
                            "w_burst": float(probs[k, 2]),
                            "w_cross": float(probs[k, 3]),
                            "has_other": float(feats["has_other"][k]),
                        })

                self.model.commit_memories_wave(s_t, d_t, r_t, torch.from_numpy(feats["edge_msg"]))
                self.engine.update_wave(
                    arrs["src"], arrs["dst"], arrs["rel"], arrs["act"],
                    ts, arrs["role_raw"], arrs["dept_raw"], arrs["hour"], arrs["dow"], pos, end,
                )
                pos = end

        return scores, explanations

    def score_and_update(self, batch: pd.DataFrame) -> np.ndarray:
        scores, _ = self._run_score_stream(batch, explain=False)
        return scores

    def score_and_explain(self, batch: pd.DataFrame) -> tuple[np.ndarray, list[dict[str, Any]]]:
        return self._run_score_stream(batch, explain=True)

    def _collect_training_samples(
        self, train: pd.DataFrame, warmup: pd.DataFrame | None, rng: np.random.Generator
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Single causal pass over warmup + train caching real S/T/C contrasts and pure Gate-E2 L_cross."""
        self.engine.reset()
        warmup_cache: dict[str, np.ndarray] | None = None
        if warmup is not None and len(warmup) > 0:
            w_arrs = self._prepare_arrays(warmup)
            wn = len(warmup)
            w_ts = w_arrs["ts"]
            w_msgs = np.zeros((wn, self.config.edge_dim), dtype=np.float32)
            w_pos = 0
            while w_pos < wn:
                t_val = w_ts[w_pos]
                w_end = w_pos + 1
                while w_end < wn and w_ts[w_end] == t_val:
                    w_end += 1
                w_msgs[w_pos:w_end] = self.engine.extract_wave_edge_msg_only(
                    w_arrs["src"], w_arrs["dst"], w_arrs["rel"], w_arrs["act"],
                    w_ts, w_arrs["hour"], w_arrs["dow"], w_pos, w_end,
                )
                self.engine.update_wave(
                    w_arrs["src"], w_arrs["dst"], w_arrs["rel"], w_arrs["act"],
                    w_ts, w_arrs["role_raw"], w_arrs["dept_raw"], w_arrs["hour"], w_arrs["dow"], w_pos, w_end,
                )
                w_pos = w_end
            warmup_cache = {
                "src": w_arrs["src"],
                "dst": w_arrs["dst"],
                "rel": w_arrs["rel"],
                "edge_msg": w_msgs,
            }

        arrs = self._prepare_arrays(train)
        n = len(train)
        ts = arrs["ts"]

        pos_struct = np.zeros((n, 23), dtype=np.float32)
        pos_temp = np.zeros((n, 15), dtype=np.float32)
        pos_burst = np.zeros((n, 29), dtype=np.float32)
        pos_cross = np.zeros((n, 27), dtype=np.float32)
        pos_edge_msg = np.zeros((n, self.config.edge_dim), dtype=np.float32)
        pos_has_other = np.zeros(n, dtype=np.float32)

        # L_event: 3 real causal contrasts: [0]=S (dst swap), [1]=T (real cadence/clock transplant), [2]=C (action flip)
        neg_s = np.zeros((n, 3), dtype=np.int64)
        neg_d = np.zeros((n, 3), dtype=np.int64)
        neg_struct = np.zeros((n, 3, 23), dtype=np.float32)
        neg_temp = np.zeros((n, 3, 15), dtype=np.float32)
        neg_burst = np.zeros((n, 3, 29), dtype=np.float32)

        # Pure L_cross (H_same fixed; replace ONLY H_other via Gate-E2 3-scope signature bucket)
        cross_swap_valid = np.zeros(n, dtype=bool)
        cross_oth_s = np.zeros(n, dtype=np.int64)
        cross_oth_d = np.zeros(n, dtype=np.int64)
        cross_swap_f = np.zeros((n, 27), dtype=np.float32)

        audit_by_rel = {
            r: {"targets": 0, "empty_other_history": 0, "search_targets": 0, "bucket_hits": 0, "bucket_misses": 0, "accepted_swaps": 0}
            for r in (0, 1)
        }
        wave_bounds: list[tuple[int, int]] = []

        pos = 0
        while pos < n:
            t_val = ts[pos]
            end = pos + 1
            while end < n and ts[end] == t_val:
                end += 1
            wave_bounds.append((pos, end))

            feats = self.engine.extract_wave_features(
                arrs["src"], arrs["dst"], arrs["rel"], arrs["act"],
                ts, arrs["role_raw"], arrs["dept_raw"], arrs["hour"], arrs["dow"], pos, end,
            )
            pos_struct[pos:end] = feats["struct"]
            pos_temp[pos:end] = feats["temp"]
            pos_burst[pos:end] = feats["burst"]
            pos_cross[pos:end] = feats["cross"]
            pos_edge_msg[pos:end] = feats["edge_msg"]
            pos_has_other[pos:end] = feats["has_other"]

            for idx in range(end - pos):
                i = pos + idx
                s_i = int(arrs["src"][i])
                d_i = int(arrs["dst"][i])
                r_i = int(arrs["rel"][i])
                a_i = int(arrs["act"][i])
                t_i = float(ts[i])
                role_i = int(arrs["role_raw"][i])
                dept_i = int(arrs["dept_raw"][i])
                hour_i = float(arrs["hour"][i])
                dow_i = float(arrs["dow"][i])

                # 1. Contrast S: structural endpoint swap (u, v', r, a, t)
                d_swap = self.engine.sample_structural_dst(rng, s_i, d_i, r_i)
                sf_s, tf_s, bf_s, _, _, _ = self.engine._extract_single_event_features(
                    s_i, d_swap, r_i, a_i, t_i, role_i, dept_i, hour_i, dow_i
                )
                neg_s[i, 0], neg_d[i, 0] = s_i, d_swap
                neg_struct[i, 0], neg_temp[i, 0], neg_burst[i, 0] = sf_s, tf_s, bf_s

                # 2. Contrast T: real causal clock-phase + real causal donor cadence transplant
                clock_pool = self.engine.recent_clock_by_rel[r_i]
                if clock_pool:
                    ch, cdow = clock_pool[int(rng.integers(0, len(clock_pool)))]
                    # Prefer a real timestamp at least 4h shifted when available
                    if abs(ch - hour_i) < 4.0 and len(clock_pool) > 4:
                        for _ in range(4):
                            ch2, cdow2 = clock_pool[int(rng.integers(0, len(clock_pool)))]
                            if abs(ch2 - hour_i) >= 4.0:
                                ch, cdow = ch2, cdow2
                                break
                else:
                    ch, cdow = (hour_i + 12.0) % 24.0, dow_i

                cad_pool = self.engine.recent_cadence_by_rel[r_i]
                donor_short = cad_pool[int(rng.integers(0, len(cad_pool)))][0] if cad_pool else None
                sf_t, tf_t, bf_t, _, _, _ = self.engine._extract_single_event_features(
                    s_i, d_i, r_i, a_i, t_i, role_i, dept_i, ch, cdow, override_short_counts=donor_short
                )
                neg_s[i, 1], neg_d[i, 1] = s_i, d_i
                neg_struct[i, 1], neg_temp[i, 1], neg_burst[i, 1] = sf_t, tf_t, bf_t

                # 3. Contrast C: contextual action flip (Logon<->Logoff or Connect<->Disconnect)
                a_flip = {0: 1, 1: 0, 2: 3, 3: 2}[a_i]
                sf_c, tf_c, bf_c, _, _, _ = self.engine._extract_single_event_features(
                    s_i, d_i, r_i, a_flip, t_i, role_i, dept_i, hour_i, dow_i
                )
                neg_s[i, 2], neg_d[i, 2] = s_i, d_i
                neg_struct[i, 2], neg_temp[i, 2], neg_burst[i, 2] = sf_c, tf_c, bf_c

                # 4. Pure L_cross (Gate E2: ONLY when cross_weight > 0)
                rel_st = audit_by_rel[r_i]
                rel_st["targets"] += 1
                if self.config.cross_weight > 0.0:
                    outcome, cs, cd, cf = self.engine.sample_gate_e2_cross_donor(
                        rng, s_i, d_i, r_i, a_i, t_i, role_i, dept_i, hour_i, dow_i, feats["cross"][idx]
                    )
                    if outcome == "empty_other_history":
                        rel_st["empty_other_history"] += 1
                    elif outcome == "bucket_miss":
                        rel_st["search_targets"] += 1
                        rel_st["bucket_misses"] += 1
                    else:
                        rel_st["search_targets"] += 1
                        rel_st["bucket_hits"] += 1
                        rel_st["accepted_swaps"] += 1
                        cross_swap_valid[i] = True
                        cross_oth_s[i] = cs
                        cross_oth_d[i] = cd
                        cross_swap_f[i] = cf

            self.engine.update_wave(
                arrs["src"], arrs["dst"], arrs["rel"], arrs["act"],
                ts, arrs["role_raw"], arrs["dept_raw"], arrs["hour"], arrs["dow"], pos, end,
            )
            pos = end

        chunks: list[tuple[int, int]] = []
        c_start = 0
        batch_cap = max(16, int(self.training.batch_targets))
        for w_start, w_end in wave_bounds:
            if (w_end - c_start) > batch_cap and w_start > c_start:
                chunks.append((c_start, w_start))
                c_start = w_start
        if c_start < n:
            chunks.append((c_start, n))

        for r in (0, 1):
            st = audit_by_rel[r]
            st["acceptance_rate"] = st["accepted_swaps"] / st["search_targets"] if st["search_targets"] > 0 else 0.0

        data = {
            "warmup": warmup_cache,
            "chunks": chunks,
            "pos_s": arrs["src"],
            "pos_d": arrs["dst"],
            "pos_r": arrs["rel"],
            "pos_role": arrs["role_idx"],
            "pos_dept": arrs["dept_idx"],
            "pos_struct": pos_struct,
            "pos_temp": pos_temp,
            "pos_burst": pos_burst,
            "pos_cross": pos_cross,
            "pos_has_other": pos_has_other,
            "pos_edge_msg": pos_edge_msg,
            "neg_s": neg_s,
            "neg_d": neg_d,
            "neg_struct": neg_struct,
            "neg_temp": neg_temp,
            "neg_burst": neg_burst,
            "cross_swap_valid": cross_swap_valid,
            "cross_oth_s": cross_oth_s,
            "cross_oth_d": cross_oth_d,
            "cross_swap_f": cross_swap_f,
        }
        return data, audit_by_rel

    def _compute_unlabeled_calibration(self, data: dict[str, Any]) -> dict[str, Any]:
        """Collect frozen specialist energies over unlabeled fit chunks to compute per-(expert, relation) calibration."""
        assert self.model is not None
        self.model.eval()
        self.model.reset_memories()
        warmup_cache = data["warmup"]
        if warmup_cache is not None:
            wn = len(warmup_cache["src"])
            for ws in range(0, wn, 1024):
                we = min(wn, ws + 1024)
                self.model.commit_memories_wave(
                    torch.from_numpy(warmup_cache["src"][ws:we].copy()),
                    torch.from_numpy(warmup_cache["dst"][ws:we].copy()),
                    torch.from_numpy(warmup_cache["rel"][ws:we].copy()),
                    torch.from_numpy(warmup_cache["edge_msg"][ws:we].copy()),
                )

        n = len(data["pos_r"])
        all_exp = np.zeros((n, 4), dtype=np.float32)
        with torch.no_grad():
            for c_start, c_end in data["chunks"]:
                ps = torch.from_numpy(data["pos_s"][c_start:c_end].copy())
                pd_t = torch.from_numpy(data["pos_d"][c_start:c_end].copy())
                pr = torch.from_numpy(data["pos_r"][c_start:c_end].copy())
                _, exps = self.model.forward_experts(
                    ps, pd_t, pr,
                    torch.from_numpy(data["pos_role"][c_start:c_end].copy()),
                    torch.from_numpy(data["pos_dept"][c_start:c_end].copy()),
                    torch.from_numpy(data["pos_struct"][c_start:c_end].copy()),
                    torch.from_numpy(data["pos_temp"][c_start:c_end].copy()),
                    torch.from_numpy(data["pos_burst"][c_start:c_end].copy()),
                    torch.from_numpy(data["pos_cross"][c_start:c_end].copy()),
                    has_other=torch.from_numpy(data["pos_has_other"][c_start:c_end].copy()),
                )
                all_exp[c_start:c_end] = exps.cpu().numpy()
                self.model.commit_memories_wave(
                    ps, pd_t, pr, torch.from_numpy(data["pos_edge_msg"][c_start:c_end].copy())
                )

        med = np.zeros((2, 4), dtype=np.float64)
        scl = np.ones((2, 4), dtype=np.float64)
        quants = np.zeros((2, 4, 512), dtype=np.float64)
        grid_p = np.linspace(0.0, 1.0, 512)
        rel_arr = data["pos_r"]
        has_other = data["pos_has_other"]

        for r in (0, 1):
            rmask = rel_arr == r
            if not np.any(rmask):
                continue
            for m in range(4):
                mask_rm = rmask & (has_other > 0.5) if (m == 3 and np.any(rmask & (has_other > 0.5))) else rmask
                vals = all_exp[mask_rm, m].astype(np.float64)
                med[r, m] = float(np.median(vals))
                iqr = float(np.quantile(vals, 0.75) - np.quantile(vals, 0.25))
                scl[r, m] = max(iqr / 1.349, 0.1)
                quants[r, m] = np.quantile(vals, grid_p)

        return {"median": med.tolist(), "scale": scl.tolist(), "quantiles": quants.tolist()}

    def fit(
        self,
        train: pd.DataFrame,
        *,
        warmup: pd.DataFrame | None = None,
        selection_hook: Any | None = None,
    ) -> "RSMemCTDGDetector":
        self._configure_torch_threads()
        torch.manual_seed(int(self.training.seed))
        rng = np.random.default_rng(int(self.training.seed))

        self._build_vocab(train, warmup)
        self.model = RSMemCTDGNet(
            len(self.src_vocab) + 1,
            len(self.dst_vocab) + 1,
            len(self.role_vocab) + 1,
            len(self.dept_vocab) + 1,
            self.config,
        )

        data, audit_by_rel = self._collect_training_samples(train, warmup, rng)

        n_sess = max(1, int((data["pos_r"] == RELATION_SESSION_EVENT).sum()))
        n_dev = max(1, int((data["pos_r"] == RELATION_DEVICE_EVENT).sum()))
        rel_w_0 = 0.5 * (n_sess + n_dev) / n_sess if self.training.balance_relations else 1.0
        rel_w_1 = 0.5 * (n_sess + n_dev) / n_dev if self.training.balance_relations else 1.0

        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=float(self.training.lr),
            weight_decay=float(self.training.weight_decay),
        )

        warmup_cache = data["warmup"]
        chunks = data["chunks"]
        cross_margins: dict[int, list[float]] = {0: [], 1: []}

        for epoch in range(1, int(self.training.epochs) + 1):
            self.model.reset_memories()
            if warmup_cache is not None:
                wn = len(warmup_cache["src"])
                for ws in range(0, wn, 1024):
                    we = min(wn, ws + 1024)
                    self.model.commit_memories_wave(
                        torch.from_numpy(warmup_cache["src"][ws:we].copy()),
                        torch.from_numpy(warmup_cache["dst"][ws:we].copy()),
                        torch.from_numpy(warmup_cache["rel"][ws:we].copy()),
                        torch.from_numpy(warmup_cache["edge_msg"][ws:we].copy()),
                    )

            self.model.train()
            if epoch == int(self.training.epochs):
                cross_margins = {0: [], 1: []}

            for c_start, c_end in chunks:
                ps = torch.from_numpy(data["pos_s"][c_start:c_end].copy())
                pd_t = torch.from_numpy(data["pos_d"][c_start:c_end].copy())
                pr = torch.from_numpy(data["pos_r"][c_start:c_end].copy())
                prole = torch.from_numpy(data["pos_role"][c_start:c_end].copy())
                pdept = torch.from_numpy(data["pos_dept"][c_start:c_end].copy())
                p_str = torch.from_numpy(data["pos_struct"][c_start:c_end].copy())
                p_tmp = torch.from_numpy(data["pos_temp"][c_start:c_end].copy())
                p_bst = torch.from_numpy(data["pos_burst"][c_start:c_end].copy())
                p_crs = torch.from_numpy(data["pos_cross"][c_start:c_end].copy())
                p_ho = torch.from_numpy(data["pos_has_other"][c_start:c_end].copy())

                w_rel = torch.where(pr == 1, rel_w_1, rel_w_0)

                optimizer.zero_grad()
                pos_anom, pos_exp = self.model.forward_experts(
                    ps, pd_t, pr, prole, pdept, p_str, p_tmp, p_bst, p_crs, has_other=p_ho
                )
                pos_norm_logit = -pos_anom
                loss_pos = (F.binary_cross_entropy_with_logits(
                    pos_norm_logit, torch.ones_like(pos_norm_logit), reduction="none"
                ) * w_rel).mean()

                # L_event: 3 clean causal modes (S, T, C) with H_other held fixed
                neg_losses = []
                aux_losses = []
                for mode_idx in range(3):
                    ns = torch.from_numpy(data["neg_s"][c_start:c_end, mode_idx].copy())
                    nd = torch.from_numpy(data["neg_d"][c_start:c_end, mode_idx].copy())
                    n_str = torch.from_numpy(data["neg_struct"][c_start:c_end, mode_idx].copy())
                    n_tmp = torch.from_numpy(data["neg_temp"][c_start:c_end, mode_idx].copy())
                    n_bst = torch.from_numpy(data["neg_burst"][c_start:c_end, mode_idx].copy())

                    neg_anom, neg_exp = self.model.forward_experts(
                        ns, nd, pr, prole, pdept, n_str, n_tmp, n_bst, p_crs,
                        oth_src_idx=ps, oth_dst_idx=pd_t, has_other=p_ho,
                    )
                    l_neg = (F.binary_cross_entropy_with_logits(
                        -neg_anom, torch.zeros_like(neg_anom), reduction="none"
                    ) * w_rel).mean()
                    neg_losses.append(l_neg)

                    # Auxiliary specialist supervision (mode 0->struct, 1->temp, 1->burst, 2->burst)
                    exp_col = 0 if mode_idx == 0 else (1 if mode_idx == 1 else 2)
                    p_e = -pos_exp[:, exp_col]
                    n_e = -neg_exp[:, exp_col]
                    aux_losses.append(0.5 * (
                        F.binary_cross_entropy_with_logits(p_e, torch.ones_like(p_e))
                        + F.binary_cross_entropy_with_logits(n_e, torch.zeros_like(n_e))
                    ))
                    if mode_idx == 1:
                        p_b = -pos_exp[:, 2]
                        n_b = -neg_exp[:, 2]
                        aux_losses.append(0.5 * (
                            F.binary_cross_entropy_with_logits(p_b, torch.ones_like(p_b))
                            + F.binary_cross_entropy_with_logits(n_b, torch.zeros_like(n_b))
                        ))

                loss_event = 0.5 * (loss_pos + sum(neg_losses) / 3.0) + 0.25 * (sum(aux_losses) / len(aux_losses))

                # Pure L_cross: H_same 100% fixed; replace ONLY H_other via Gate-E2 accepted donors
                loss_cross = pos_anom.new_zeros(())
                if self.config.cross_weight > 0.0:
                    c_valid = data["cross_swap_valid"][c_start:c_end]
                    if np.any(c_valid):
                        vm = torch.from_numpy(c_valid.copy())
                        cos = torch.from_numpy(data["cross_oth_s"][c_start:c_end][c_valid].copy())
                        cod = torch.from_numpy(data["cross_oth_d"][c_start:c_end][c_valid].copy())
                        cof = torch.from_numpy(data["cross_swap_f"][c_start:c_end][c_valid].copy())

                        swap_anom, swap_exp = self.model.forward_experts(
                            ps[vm], pd_t[vm], pr[vm], prole[vm], pdept[vm],
                            p_str[vm], p_tmp[vm], p_bst[vm], cof,
                            oth_src_idx=cos, oth_dst_idx=cod, has_other=torch.ones(int(vm.sum()), dtype=torch.float32),
                        )
                        # Paired margin/BCE on normality logit (-anom) + E_cross auxiliary
                        g_logit = -pos_anom[vm]
                        s_logit = -swap_anom
                        loss_cross = F.softplus(-(g_logit - s_logit)).mean() + 0.25 * (
                            F.softplus(-((-pos_exp[vm, 3]) - (-swap_exp[:, 3]))).mean()
                        )
                        if epoch == int(self.training.epochs):
                            margins = (g_logit - s_logit).detach().cpu().numpy()
                            r_sub = pr[vm].cpu().numpy()
                            for rr in (0, 1):
                                r_m = r_sub == rr
                                if np.any(r_m):
                                    cross_margins[rr].extend(margins[r_m].tolist())

                loss = loss_event + float(self.config.cross_weight) * loss_cross
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(self.training.grad_clip))
                optimizer.step()

                self.model.commit_memories_wave(
                    ps, pd_t, pr, torch.from_numpy(data["pos_edge_msg"][c_start:c_end].copy())
                )

            # Compute unlabeled fit-window per-(expert, relation) calibration before saving checkpoint
            self.calibration = self._compute_unlabeled_calibration(data)
            if selection_hook is not None:
                self.reset_state()
                selection_hook(epoch, self)

        # Finalize Gate-E2 cross audit summary
        for r, name in ((0, "SESSION_EVENT"), (1, "DEVICE_EVENT")):
            m_list = cross_margins[r]
            audit_by_rel[r]["mean_genuine_minus_swap_logit"] = float(np.mean(m_list)) if m_list else 0.0
            audit_by_rel[r]["scored_pairs"] = len(m_list)
        self.last_cross_audit = {
            "by_relation": {"SESSION_EVENT": audit_by_rel[0], "DEVICE_EVENT": audit_by_rel[1]},
            "targets": audit_by_rel[0]["targets"] + audit_by_rel[1]["targets"],
            "accepted": audit_by_rel[0]["accepted_swaps"] + audit_by_rel[1]["accepted_swaps"],
            "device_targets": audit_by_rel[1]["targets"],
            "device_cross_accepted": audit_by_rel[1]["accepted_swaps"],
        }

        self.reset_state()
        self.fitted = True
        return self

    def checkpoint(self) -> dict[str, Any]:
        if self.model is None:
            raise RuntimeError("Cannot checkpoint an unfitted detector")
        return {
            "config": asdict(self.config),
            "sampling": asdict(self.sampling),
            "training": asdict(self.training),
            "preparation": self.preparation,
            "src_vocab": self.src_vocab,
            "dst_vocab": self.dst_vocab,
            "role_vocab": self.role_vocab,
            "dept_vocab": self.dept_vocab,
            "calibration": self.calibration,
            "state_dict": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
            "last_cross_audit": self.last_cross_audit,
        }

    @classmethod
    def restore(cls, payload: dict[str, Any]) -> "RSMemCTDGDetector":
        cfg = RSMemConfig(**payload["config"])
        samp_raw = dict(payload["sampling"])
        samp_raw["taus"] = tuple(samp_raw["taus"])
        samp = RSMemSampling(**samp_raw)
        trn = RSMemTraining(**payload["training"])
        det = cls(config=cfg, sampling=samp, training=trn, preparation=payload.get("preparation"))
        det.src_vocab = dict(payload["src_vocab"])
        det.dst_vocab = dict(payload["dst_vocab"])
        det.role_vocab = dict(payload.get("role_vocab", {}))
        det.dept_vocab = dict(payload.get("dept_vocab", {}))
        det.calibration = dict(payload.get("calibration", {}))
        det.model = RSMemCTDGNet(
            len(det.src_vocab) + 1,
            len(det.dst_vocab) + 1,
            len(det.role_vocab) + 1,
            len(det.dept_vocab) + 1,
            cfg,
        )
        det.model.load_state_dict(payload["state_dict"], strict=True)
        det.last_cross_audit = dict(payload.get("last_cross_audit", {}))
        det.reset_state()
        det.fitted = True
        return det

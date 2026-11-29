"""Unit and mathematical invariant tests for Multi-Expert Self-Normalized RS-Mem-CTDG (v3)."""

from datetime import datetime, timedelta, timezone
import json

import numpy as np
import pandas as pd
import pytest
import torch

from src.data.loaders import load_events
from src.data.pipeline import build_pipeline
from src.eval import study
from src.eval.study_adapters import ADAPTERS
from tests.test_data_pipeline import source_root
from src.models.base import (
    ACTION_CONNECT,
    ACTION_DISCONNECT,
    ACTION_LOGOFF,
    ACTION_LOGON,
    RELATION_DEVICE_EVENT,
    RELATION_SESSION_EVENT,
)
from src.models.rs_mem_ctdg import (
    TAUS_V3,
    CausalStreamEngine,
    RSMemCTDGDetector,
    RSMemConfig,
    RSMemSampling,
    RSMemTraining,
)


def _make_events(rows: list[tuple[int, int, int, int, int]], *, role: int = 1, dept: int = 1) -> pd.DataFrame:
    base = datetime(2010, 5, 10, 9, 0, 0, tzinfo=timezone.utc)
    records = []
    for idx, (sec, src, dst, rel, act) in enumerate(rows):
        records.append({
            "event_idx": idx,
            "raw_id": f"e_{idx}",
            "timestamp": base + timedelta(seconds=int(sec)),
            "src_id": int(src),
            "dst_id": int(dst),
            "relation_id": int(rel),
            "action_id": int(act),
            "split": "train",
            "role_id": int(role),
            "dept_id": int(dept),
        })
    return pd.DataFrame(records)


def test_six_horizon_decay_and_fast_replay_equivalence():
    """Theorem 1: 6-horizon O(1) decay matches brute-force < t scan and fast coalesced replay matches wave-by-wave."""
    rows = [
        (0, 1, 10, RELATION_SESSION_EVENT, ACTION_LOGON),
        (600, 1, 10, RELATION_DEVICE_EVENT, ACTION_CONNECT),
        (3600, 2, 20, RELATION_SESSION_EVENT, ACTION_LOGON),
        (86400, 1, 10, RELATION_DEVICE_EVENT, ACTION_DISCONNECT),
        (604800, 3, 30, RELATION_SESSION_EVENT, ACTION_LOGON),
        (604800, 1, 10, RELATION_DEVICE_EVENT, ACTION_CONNECT),
        (1209600, 1, 10, RELATION_DEVICE_EVENT, ACTION_CONNECT),
    ]
    df = _make_events(rows)
    engine = CausalStreamEngine()
    ts = (pd.to_datetime(df["timestamp"], utc=True) - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy(dtype=np.float64)
    src = df["src_id"].to_numpy()
    dst = df["dst_id"].to_numpy()
    rel = df["relation_id"].to_numpy()
    act = df["action_id"].to_numpy()
    role = df["role_id"].to_numpy()
    dept = df["dept_id"].to_numpy()
    hour = pd.to_datetime(df["timestamp"], utc=True).dt.hour.to_numpy(dtype=np.float64)
    dow = pd.to_datetime(df["timestamp"], utc=True).dt.dayofweek.to_numpy(dtype=np.float64)

    for i in range(len(df) - 1):
        engine.update_wave(src, dst, rel, act, ts, role, dept, hour, dow, i, i + 1)

    t_last = float(ts[-1])
    got = engine._get_decayed_counts(engine.pair_rel_counts, (1, 10, RELATION_DEVICE_EVENT), t_last)
    # Brute-force < t_last sum over prior (1, 10, DEVICE_EVENT) events
    taus = np.asarray(TAUS_V3, dtype=np.float64)
    expected = np.zeros(6, dtype=np.float64)
    for i in range(len(df) - 1):
        if src[i] == 1 and dst[i] == 10 and rel[i] == RELATION_DEVICE_EVENT:
            expected += np.exp(-(t_last - ts[i]) / taus)
    np.testing.assert_allclose(got, expected, atol=1e-5)

    # Fast disjoint-node coalesced update_state vs sequential wave-by-wave _update_timestamp_group
    det = RSMemCTDGDetector(training=RSMemTraining(epochs=2, batch_targets=8, seed=42, threads=1))
    det.fit(df)

    det.reset_state()
    det.update_state(df.iloc[:-1])
    sc_fast = det.score_and_update(df.iloc[-1:])

    det.reset_state()
    pos = 0
    ts_sub = ts[:-1]
    while pos < len(ts_sub):
        end = pos + 1
        while end < len(ts_sub) and ts_sub[end] == ts_sub[pos]:
            end += 1
        det._update_timestamp_group(df.iloc[pos:end])
        pos = end
    sc_seq = det.score_and_update(df.iloc[-1:])
    np.testing.assert_allclose(sc_fast, sc_seq, atol=1e-6)


def test_simultaneous_group_causality_and_future_invariance():
    """Theorem 1b: Future events and same-timestamp ordering never leak into scores."""
    rows_a = [
        (0, 1, 10, RELATION_SESSION_EVENT, ACTION_LOGON),
        (60, 1, 10, RELATION_DEVICE_EVENT, ACTION_CONNECT),
        (120, 1, 10, RELATION_SESSION_EVENT, ACTION_LOGON),
        (120, 2, 20, RELATION_SESSION_EVENT, ACTION_LOGON),
        (180, 2, 20, RELATION_DEVICE_EVENT, ACTION_CONNECT),
    ]
    rows_b = [
        (0, 1, 10, RELATION_SESSION_EVENT, ACTION_LOGON),
        (60, 1, 10, RELATION_DEVICE_EVENT, ACTION_CONNECT),
        (120, 2, 20, RELATION_SESSION_EVENT, ACTION_LOGON),
        (120, 1, 10, RELATION_SESSION_EVENT, ACTION_LOGON),
        (9999, 99, 99, RELATION_DEVICE_EVENT, ACTION_CONNECT),
    ]
    df_a = _make_events(rows_a)
    df_b = _make_events(rows_b)

    det = RSMemCTDGDetector(training=RSMemTraining(epochs=2, batch_targets=16, seed=42, threads=1))
    det.fit(df_a)
    det.reset_state()
    scores_a = det.score_and_update(df_a)
    det.reset_state()
    scores_b = det.score_and_update(df_b)

    np.testing.assert_allclose(scores_a[:2], scores_b[:2], atol=1e-6)
    np.testing.assert_allclose(scores_a[2], scores_b[3], atol=1e-6)
    np.testing.assert_allclose(scores_a[3], scores_b[2], atol=1e-6)


@pytest.mark.parametrize("seed", [42, 43, 44, 45])
def test_balanced_pairing_strict_separation_all_seeds(seed):
    """Theorem 2: M5.5 balanced (A,A)/(B,B) vs (A,B)/(B,A) pairing strictly separates across all 4 seeds."""
    rows_train = []
    for k in range(12):
        t = k * 600
        rows_train.append((t, 1, 10, RELATION_SESSION_EVENT, ACTION_LOGON))
        rows_train.append((t + 60, 1, 10, RELATION_DEVICE_EVENT, ACTION_CONNECT))
        rows_train.append((t + 120, 2, 20, RELATION_SESSION_EVENT, ACTION_LOGON))
        rows_train.append((t + 180, 2, 20, RELATION_DEVICE_EVENT, ACTION_CONNECT))
    train = _make_events(rows_train)

    t_eval = 12 * 600
    test = _make_events([
        (t_eval, 1, 10, RELATION_DEVICE_EVENT, ACTION_CONNECT),
        (t_eval, 2, 20, RELATION_DEVICE_EVENT, ACTION_CONNECT),
        (t_eval, 1, 20, RELATION_DEVICE_EVENT, ACTION_CONNECT),
        (t_eval, 2, 10, RELATION_DEVICE_EVENT, ACTION_CONNECT),
    ])

    det = RSMemCTDGDetector(
        config=RSMemConfig(cross_weight=0.5, dropout=0.0, cal_mode="none"),
        training=RSMemTraining(epochs=10, batch_targets=16, lr=5e-3, seed=seed, threads=1),
    )
    det.fit(train)
    det.reset_state()
    det.update_state(train)
    scores = det.score_and_update(test)
    assert float(np.max(scores[:2])) < float(np.min(scores[2:]))


def test_zero_missing_history_penalty_and_empty_other_omission():
    """Theorem 2b: Unseen entities get neutral priors; empty H_other omits E_cross with zero penalty."""
    engine = CausalStreamEngine()
    sf, tf, bf, cf, _, ho = engine._extract_single_event_features(
        999, 888, RELATION_SESSION_EVENT, ACTION_LOGON, 1000.0, 1, 1, 10.0, 1.0
    )
    assert sf[5] == 0.0 and sf[6] == 0.0 and sf[7] == 0.0
    assert bf[0] == 0.0 and bf[14] == 0.0
    assert tf[13] == 0.0
    assert ho == 0.0 and cf[26] == 0.0


def test_pure_l_cross_isolation_and_gate_e2_bucketing():
    """Theorem 3: Pure L_cross holds (u,v,r,a,t) and H_same bit-for-bit fixed, enforces 3-scope bins, and respects R-off."""
    rows = []
    for k in range(15):
        t = k * 3600
        # Pair (1,10) and (2,20) have matched SESSION & DEVICE volumes; (3,30) has unique high volume (bucket miss)
        rows.append((t, 1, 10, RELATION_SESSION_EVENT, ACTION_LOGON))
        rows.append((t + 60, 1, 10, RELATION_DEVICE_EVENT, ACTION_CONNECT))
        rows.append((t + 120, 2, 20, RELATION_SESSION_EVENT, ACTION_LOGON))
        rows.append((t + 180, 2, 20, RELATION_DEVICE_EVENT, ACTION_CONNECT))
    # Give (3,30) 30 extra SESSION events so its DEVICE->SESSION signature has no matching donor
    for m in range(30):
        rows.append((15 * 3600 + m * 60, 3, 30, RELATION_SESSION_EVENT, ACTION_LOGON))
    rows.append((16 * 3600, 3, 30, RELATION_DEVICE_EVENT, ACTION_CONNECT))
    df = _make_events(rows)

    det = RSMemCTDGDetector(
        config=RSMemConfig(cross_weight=0.5, dropout=0.0),
        training=RSMemTraining(epochs=3, batch_targets=32, seed=42, threads=1),
    )
    det.fit(df)
    audit = det.last_cross_audit["by_relation"]
    assert audit["DEVICE_EVENT"]["accepted_swaps"] > 0
    assert audit["DEVICE_EVENT"]["bucket_misses"] >= 1  # (3,30) has no donor in its volume bin

    # Verify H_same (E_struct, E_temp, E_burst) bit-for-bit invariance under H_other swap
    det.model.eval()
    ps = torch.tensor([1], dtype=torch.long)
    pd_t = torch.tensor([1], dtype=torch.long)
    pr = torch.tensor([RELATION_DEVICE_EVENT], dtype=torch.long)
    prole = torch.tensor([1], dtype=torch.long)
    pdept = torch.tensor([1], dtype=torch.long)
    p_str = torch.randn(1, 23)
    p_tmp = torch.randn(1, 15)
    p_bst = torch.randn(1, 29)
    c1 = torch.randn(1, 27)
    c2 = torch.randn(1, 27)
    with torch.no_grad():
        _, exp1 = det.model.forward_experts(
            ps, pd_t, pr, prole, pdept, p_str, p_tmp, p_bst, c1,
            oth_src_idx=torch.tensor([1]), oth_dst_idx=torch.tensor([1]), has_other=torch.tensor([1.0]),
        )
        _, exp2 = det.model.forward_experts(
            ps, pd_t, pr, prole, pdept, p_str, p_tmp, p_bst, c2,
            oth_src_idx=torch.tensor([2]), oth_dst_idx=torch.tensor([2]), has_other=torch.tensor([1.0]),
        )
    np.testing.assert_allclose(exp1[0, :3].numpy(), exp2[0, :3].numpy(), atol=1e-6)

    # Verify R-off switch (cross_weight=0.0) zeroes E_cross and skips L_cross
    det_off = RSMemCTDGDetector(
        config=RSMemConfig(cross_weight=0.0),
        training=RSMemTraining(epochs=2, batch_targets=32, seed=42, threads=1),
    )
    det_off.fit(df)
    assert det_off.last_cross_audit["accepted"] == 0
    det_off.reset_state()
    _, exps = det_off.score_and_explain(df)
    assert all(e["E_cross"] == 0.0 for e in exps)


def test_habitual_vs_sudden_burster_and_multiweek_mix_shift():
    """Behavioral probes: sudden USB burster > habitual burster, and 7d-vs-84d mix shift > stable pair."""
    rows = []
    # 21 days: User 1 habitual USB burster, User 2 calm daily Logon, User 3 stable 50/50 mix, User 4 21d session-only
    for day in range(21):
        t0 = day * 86400
        rows.append((t0, 1, 10, RELATION_SESSION_EVENT, ACTION_LOGON))
        rows.append((t0 + 10, 1, 10, RELATION_DEVICE_EVENT, ACTION_CONNECT))
        rows.append((t0 + 25, 1, 10, RELATION_DEVICE_EVENT, ACTION_DISCONNECT))
        rows.append((t0 + 5, 2, 20, RELATION_SESSION_EVENT, ACTION_LOGON))
        rows.append((t0 + 30, 3, 30, RELATION_SESSION_EVENT, ACTION_LOGON))
        rows.append((t0 + 40, 3, 30, RELATION_DEVICE_EVENT, ACTION_CONNECT))
        rows.append((t0 + 50, 4, 40, RELATION_SESSION_EVENT, ACTION_LOGON))
        if day >= 17:
            rows.append((t0 + 55, 4, 40, RELATION_DEVICE_EVENT, ACTION_CONNECT))
            rows.append((t0 + 60, 4, 40, RELATION_DEVICE_EVENT, ACTION_DISCONNECT))

    t_test = 21 * 86400
    # Sudden burst for User 2 vs habitual burst for User 1; sudden device shift for User 4 vs stable User 3
    rows.extend([
        (t_test, 1, 10, RELATION_DEVICE_EVENT, ACTION_CONNECT),
        (t_test + 10, 1, 10, RELATION_DEVICE_EVENT, ACTION_DISCONNECT),
        (t_test + 1, 2, 20, RELATION_DEVICE_EVENT, ACTION_CONNECT),
        (t_test + 11, 2, 20, RELATION_DEVICE_EVENT, ACTION_DISCONNECT),
        (t_test + 100, 3, 30, RELATION_DEVICE_EVENT, ACTION_CONNECT),
        (t_test + 110, 4, 40, RELATION_DEVICE_EVENT, ACTION_CONNECT),
    ])
    rows.sort(key=lambda r: r[0])
    df = _make_events(rows)

    engine = CausalStreamEngine()
    ts = (pd.to_datetime(df["timestamp"], utc=True) - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy(dtype=np.float64)
    src, dst, rel, act = df["src_id"].to_numpy(), df["dst_id"].to_numpy(), df["relation_id"].to_numpy(), df["action_id"].to_numpy()
    role, dept = df["role_id"].to_numpy(), df["dept_id"].to_numpy()
    hour = pd.to_datetime(df["timestamp"], utc=True).dt.hour.to_numpy(dtype=np.float64)
    dow = pd.to_datetime(df["timestamp"], utc=True).dt.dayofweek.to_numpy(dtype=np.float64)
    t0_base = ts[0]

    z_hab = z_sud = dmix_stable = dmix_shift = None
    for i in range(len(df)):
        f = engine.extract_wave_features(src, dst, rel, act, ts, role, dept, hour, dow, i, i + 1)
        dt_rel = round(ts[i] - t0_base)
        if dt_rel == t_test + 10 and src[i] == 1:
            z_hab = float(f["burst"][0, 0])
        elif dt_rel == t_test + 11 and src[i] == 2:
            z_sud = float(f["burst"][0, 0])
        elif dt_rel == t_test + 100 and src[i] == 3:
            dmix_stable = float(f["burst"][0, 18])  # pair 7d mix deviance
        elif dt_rel == t_test + 110 and src[i] == 4:
            dmix_shift = float(f["burst"][0, 18])
        engine.update_wave(src, dst, rel, act, ts, role, dept, hour, dow, i, i + 1)

    assert z_sud > z_hab + 0.5
    assert dmix_shift > dmix_stable


@pytest.mark.parametrize("cal_mode", ["robust_z", "emp_tail"])
def test_study_end_to_end_and_calibration_restore_parity(tmp_path, source_root, cal_mode):
    """Verify robust_z and emp_tail checkpoints restore identically through study.py."""
    prepared = tmp_path / "prepared"
    out = tmp_path / f"study_out_{cal_mode}"
    build_pipeline(source_root, prepared, verify_expected_counts=False)

    plan = {
        "dataset": "full",
        "mode": "validation",
        "threads": 1,
        "batch_targets": 16,
        "limits": {"seconds": 60, "memory_mib": 4000, "new_disk_mib": 64, "free_disk_mib": 512},
        "study_seconds": 360,
        "trial_seconds": 360,
        "max_attempts": 10,
        "attempts_per_job": 2,
        "candidates": [
            {
                "name": f"rs_{cal_mode}",
                "model": "rs_mem_ctdg",
                "variant": "r_on",
                "checkpoints": [2],
                "seeds": [42],
                "settings": {"cross_weight": 0.5, "cal_mode": cal_mode, "epochs": 2},
            }
        ],
        "pairs": [],
    }
    summary = study.run_study(prepared, out, plan)
    assert summary["complete"] is True, summary["jobs"]
    fit_job = [j for j in summary["jobs"].values() if j["stage"] == "fit"][0]
    score_job = [j for j in summary["jobs"].values() if j["stage"] == "score" and j["step"] == 2][0]

    ckpt_path = out / fit_job["attempt"] / fit_job["checkpoints"]["2"]
    scores_df = pd.read_parquet(out / score_job["attempt"] / "predictions.parquet")
    warmup = load_events(prepared, "warmup", dataset="full")
    train = load_events(prepared, "train", dataset="full")
    val = load_events(prepared, "val", dataset="full")
    provenance = json.loads((out / "study.json").read_text())["execution"]["provenance"]

    restored = ADAPTERS["rs_mem_ctdg"].restore({}, ckpt_path, {"warmup": warmup, "train": train, "val": val}, provenance, None)
    restored.reset_state()
    restored.update_state(warmup)
    restored.update_state(train)
    re_scores = restored.score_and_update(val)
    np.testing.assert_allclose(re_scores, scores_df["score"].to_numpy(), atol=1e-5)

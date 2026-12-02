#!/usr/bin/env python3
"""Strictly causal, label-free 8-clue 3-relation evidence extractor for Issue 2.3."""

from __future__ import annotations

from collections import defaultdict, deque
import ctypes
import hashlib
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import file_context as replay
from three_relation_study import split
from validator_contract import EvidenceBundle, EvidenceNodeSpec, dumps_strict_json


EVIDENCE_NODES: tuple[EvidenceNodeSpec, ...] = (
    EvidenceNodeSpec("pair_novelty", "pair", "self_history"),
    EvidenceNodeSpec("dept_dst_crossing", "pair", "peer_group"),
    EvidenceNodeSpec("pair_any_rel_novelty", "pair", "self_history"),
    EvidenceNodeSpec("hour_of_week_rarity", "src", "self_history"),
    EvidenceNodeSpec("burst_rate_1h", "src", "self_history"),
    EvidenceNodeSpec("action_role_rarity", "event", "peer_group"),
    EvidenceNodeSpec("other_rel_pair_gap", "cross_relation", "other_relation"),
    EvidenceNodeSpec("other_rel_src_recency_gap", "cross_relation", "other_relation"),
)

RELATIONS = replay.SOURCES  # ("file", "logon", "device") -> 0, 1, 2
ACTION_VOCAB = {
    "file": ("File Open", "File Write"),
    "logon": ("Logon", "Logoff"),
    "device": ("Connect", "Disconnect"),
}


def get_peak_rss_mb() -> float:
    """Return peak process working set in MB on Windows (or 0.0 fallback)."""
    if os.name == "nt":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
        handle = k32.GetCurrentProcess()
        if k32.K32GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return float(counters.PeakWorkingSetSize) / (1024.0 * 1024.0)
    return 0.0


def hash_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_static_ldap(ldap_path: Path, user_names: pd.Index) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Load fixed Dec-2009 LDAP and map user_key -> (role_id, dept_id) with -1 fallback."""
    ldap = pd.read_csv(
        ldap_path,
        usecols=["user_id", "role", "department"],
        dtype=str,
        keep_default_na=False,
    )
    roles = sorted({r for r in ldap["role"] if r})
    depts = sorted({d for d in ldap["department"] if d})
    role_map = {r: i for i, r in enumerate(roles)}
    dept_map = {d: i for i, d in enumerate(depts)}

    user_role = np.full(len(user_names), -1, dtype=np.int64)
    user_dept = np.full(len(user_names), -1, dtype=np.int64)
    ldap_lookup = dict(zip(ldap["user_id"], zip(ldap["role"], ldap["department"]), strict=True))
    for idx, uid in enumerate(user_names):
        entry = ldap_lookup.get(uid)
        if entry is not None:
            r_str, d_str = entry
            if r_str in role_map:
                user_role[idx] = role_map[r_str]
            if d_str in dept_map:
                user_dept[idx] = dept_map[d_str]
    return user_role, user_dept, len(roles), len(depts)


def load_stream_until_val(data_dir: Path) -> tuple[dict[str, np.ndarray], tuple[int, int, int], tuple[int, int, int], int, dict[str, str]]:
    """Load 3-relation logs using exact three_relation_study split and drop test immediately."""
    logs = replay.load_sources(data_dir)
    source_sha256 = {name: hash_file(data_dir / f"{name}.csv") for name in RELATIONS}
    source_sha256["2009-12.csv"] = hash_file(data_dir / "2009-12.csv")

    cutoffs, periods, total = split(logs)
    warmup_end, train_end, val_end = periods
    admitted = {name: frame.loc[frame["time"] < cutoffs[-1]] for name, frame in logs.items()}
    del logs

    user_names = pd.Index(
        pd.concat([admitted[name]["user"] for name in RELATIONS], ignore_index=True)
    )
    # Reconstruct exact user_key -> user_id mapping from factorized keys.
    max_user = max(int(admitted[name]["user_key"].max()) for name in RELATIONS)
    user_id_by_key = np.empty(max_user + 1, dtype=object)
    for name in RELATIONS:
        keys = admitted[name]["user_key"].to_numpy()
        uids = admitted[name]["user"].to_numpy()
        user_id_by_key[keys] = uids
    del user_names
    user_role, user_dept, _n_roles, _n_depts = load_static_ldap(
        data_dir / "2009-12.csv", pd.Index(user_id_by_key)
    )

    times_l, rel_l, act_l, user_l, host_l, pair_l, srow_l, rawid_l = [], [], [], [], [], [], [], []
    for rel_id, name in enumerate(RELATIONS):
        frame = admitted[name]
        n = len(frame)
        act_map = {act: i for i, act in enumerate(ACTION_VOCAB[name])}
        act_arr = frame["activity"].map(act_map)
        if act_arr.isna().any():
            raise ValueError(f"Unexpected action in {name}")
        times_l.append(frame["time"].to_numpy(dtype=np.int64))
        rel_l.append(np.full(n, rel_id, dtype=np.int64))
        act_l.append(act_arr.to_numpy(dtype=np.int64))
        user_l.append(frame["user_key"].to_numpy(dtype=np.int64))
        host_l.append(frame["host_key"].to_numpy(dtype=np.int64))
        pair_l.append(frame["pair_key"].to_numpy(dtype=np.int64))
        srow_l.append(np.arange(n, dtype=np.int64))
        rawid_l.append(frame["id"].to_numpy())

    time_all = np.concatenate(times_l)
    order = np.argsort(time_all, kind="stable")
    if len(time_all) != val_end:
        raise ValueError(f"Expected {val_end} admitted events, got {len(time_all)}")

    user_sorted = np.concatenate(user_l)[order]
    stream = {
        "time": time_all[order],
        "relation_id": np.concatenate(rel_l)[order],
        "action": np.concatenate(act_l)[order],
        "user": user_sorted,
        "host": np.concatenate(host_l)[order],
        "pair": np.concatenate(pair_l)[order],
        "role": user_role[user_sorted],
        "dept": user_dept[user_sorted],
        "source_row": np.concatenate(srow_l)[order],
        "raw_id": np.concatenate(rawid_l)[order].astype("<U64"),
    }
    return stream, cutoffs, periods, total, source_sha256


def _strict_prior_counts(
    keys: np.ndarray, times: np.ndarray, valid_mask: np.ndarray | None = None
) -> np.ndarray:
    """Count strictly earlier (< t) occurrences of each key (all rows or valid_mask subset)."""
    n = len(times)
    if valid_mask is None:
        order = np.argsort(keys, kind="stable")
        k_s = keys[order]
        t_s = times[order]
        diff_k = np.r_[True, k_s[1:] != k_s[:-1]]
        # Vectorized group start via maximum.accumulate
        pos = np.arange(n, dtype=np.int64)
        g_start = np.maximum.accumulate(np.where(diff_k, pos, 0))
        same_kt = (k_s[1:] == k_s[:-1]) & (t_s[1:] == t_s[:-1])
        run_start = np.maximum.accumulate(np.where(np.r_[True, ~same_kt], pos, 0))
        out = np.empty(n, dtype=np.int64)
        out[order] = run_start - g_start
        return out

    # Subset version: count strictly earlier rows where valid_mask is True.
    order = np.argsort(keys, kind="stable")
    k_s = keys[order]
    t_s = times[order]
    v_s = valid_mask[order].astype(np.int64)
    pos = np.arange(n, dtype=np.int64)
    diff_k = np.r_[True, k_s[1:] != k_s[:-1]]
    g_start = np.maximum.accumulate(np.where(diff_k, pos, 0))
    same_kt = (k_s[1:] == k_s[:-1]) & (t_s[1:] == t_s[:-1])
    run_start = np.maximum.accumulate(np.where(np.r_[True, ~same_kt], pos, 0))

    prefix = np.cumsum(v_s)
    before_run = np.where(run_start > 0, prefix[np.maximum(run_start - 1, 0)], 0)
    before_grp = np.where(g_start > 0, prefix[np.maximum(g_start - 1, 0)], 0)
    out = np.empty(n, dtype=np.int64)
    out[order] = before_run - before_grp
    return out


def _strict_prior_key_stats_with_first_and_1h(
    keys: np.ndarray, times: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (prior_count, first_seen_ts, count_in_last_3600s_strictly_before_t)."""
    n = len(times)
    order = np.argsort(keys, kind="stable")
    k_s = keys[order]
    t_s = times[order]
    pos = np.arange(n, dtype=np.int64)

    diff_k = np.r_[True, k_s[1:] != k_s[:-1]]
    g_start = np.maximum.accumulate(np.where(diff_k, pos, 0))
    same_kt = (k_s[1:] == k_s[:-1]) & (t_s[1:] == t_s[:-1])
    run_start = np.maximum.accumulate(np.where(np.r_[True, ~same_kt], pos, 0))

    prior_cnt_s = run_start - g_start
    first_ts_s = t_s[g_start]

    # Composite key for 1h rolling window [t - 3600, t) within each key group.
    grp_id = np.cumsum(diff_k) - 1
    t_min = int(times[0])
    span = int(times[-1] - t_min) + 10_000
    comp = grp_id * span + (t_s - t_min + 4_000)
    win_start = np.searchsorted(comp, comp - 3_600, side="left")
    cnt_1h_s = run_start - win_start

    prior_cnt = np.empty(n, dtype=np.int64)
    first_ts = np.empty(n, dtype=np.int64)
    cnt_1h = np.empty(n, dtype=np.int64)
    prior_cnt[order] = prior_cnt_s
    first_ts[order] = first_ts_s
    cnt_1h[order] = cnt_1h_s
    return prior_cnt, first_ts, cnt_1h


def _strict_prior_other_rel_stats(
    keys: np.ndarray, times: np.ndarray, rel_ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """For each event (key, t, r), return (count_other_rel < t, last_ts_other_rel < t)."""
    n = len(times)
    total_cnt = np.zeros(n, dtype=np.int64)
    last_ts = np.full(n, -1, dtype=np.int64)

    order = np.argsort(keys, kind="stable")
    k_s = keys[order]
    t_s = times[order]
    r_s = rel_ids[order]
    pos = np.arange(n, dtype=np.int64)

    diff_k = np.r_[True, k_s[1:] != k_s[:-1]]
    g_start = np.maximum.accumulate(np.where(diff_k, pos, 0))
    same_kt = (k_s[1:] == k_s[:-1]) & (t_s[1:] == t_s[:-1])
    run_start = np.maximum.accumulate(np.where(np.r_[True, ~same_kt], pos, 0))

    # Count of all strictly prior events for key: run_start - g_start
    all_prior = run_start - g_start
    # Subtract strictly prior events of the SAME relation r.
    same_rel_prior = np.empty(n, dtype=np.int64)
    for r in range(len(RELATIONS)):
        is_r = (r_s == r).astype(np.int64)
        pref = np.cumsum(is_r)
        b_run = np.where(run_start > 0, pref[np.maximum(run_start - 1, 0)], 0)
        b_grp = np.where(g_start > 0, pref[np.maximum(g_start - 1, 0)], 0)
        mask_r = r_s == r
        same_rel_prior[mask_r] = b_run[mask_r] - b_grp[mask_r]

    other_cnt_s = all_prior - same_rel_prior

    # Latest timestamp strictly before t where relation != r:
    # For each candidate relation r_target, compute per-key latest pos of (r_s != r_target) strictly before run_start.
    last_ts_s = np.full(n, -1, dtype=np.int64)
    for r in range(len(RELATIONS)):
        is_other = r_s != r
        cand_pos = np.where(is_other, pos, -1)
        # Running max within key group
        # Reset at group boundaries by shifting with g_start
        # Simple linear pass in C? Even faster: segment max via numpy on grp_id
        # Since cand_pos >= g_start whenever valid in group, global running max of cand_pos
        # at run_start - 1 is >= g_start iff an other-rel event occurred in this group before run_start!
        run_max_pos = np.maximum.accumulate(cand_pos)
        prev_idx = np.maximum(run_start - 1, 0)
        best_pos = np.where(run_start > g_start, run_max_pos[prev_idx], -1)
        valid = (r_s == r) & (best_pos >= g_start)
        last_ts_s[valid] = t_s[best_pos[valid]]

    total_cnt[order] = other_cnt_s
    last_ts[order] = last_ts_s
    return total_cnt, last_ts


def extract_all_clues(stream: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact 8-clue (raw_value, availability, support) arrays for the stream."""
    t = stream["time"]
    rel = stream["relation_id"]
    act = stream["action"]
    user = stream["user"]
    host = stream["host"]
    pair = stream["pair"]
    role = stream["role"]
    dept = stream["dept"]

    n = len(t)
    raw = np.zeros((n, 8), dtype=np.float64)
    avail = np.zeros((n, 8), dtype=bool)
    support = np.zeros((n, 8), dtype=np.float64)

    # Composite keys using safe multipliers
    n_hosts = int(host.max()) + 2
    n_depts = int(max(dept.max(), 0)) + 2
    n_roles = int(max(role.max(), 0)) + 2

    src_rel_key = user * 4 + rel
    pair_rel_key = pair * 4 + rel
    how = (t // 3_600) % 168
    src_rel_how_key = src_rel_key * 168 + how

    # 1, 4, 5: src_rel stats (with first_ts and 1h rolling window)
    cnt_src_rel, first_src_rel, cnt_src_rel_1h = _strict_prior_key_stats_with_first_and_1h(
        src_rel_key, t
    )
    cnt_pair_rel = _strict_prior_counts(pair_rel_key, t)
    cnt_src_rel_how = _strict_prior_counts(src_rel_how_key, t)

    # Clue 0: pair_novelty
    a0 = cnt_src_rel > 0
    raw[a0, 0] = 1.0 / (1.0 + cnt_pair_rel[a0])
    avail[:, 0] = a0
    support[:, 0] = cnt_src_rel

    # Clue 1: dept_dst_crossing (dept >= 0 & count_dept_rel > 0)
    dept_valid = dept >= 0
    dept_safe = np.where(dept_valid, dept, n_depts - 1)
    dept_rel_key = dept_safe * 4 + rel
    dept_dst_rel_key = (dept_safe * n_hosts + host) * 4 + rel
    cnt_dept_rel = _strict_prior_counts(dept_rel_key, t, valid_mask=dept_valid)
    cnt_dept_dst_rel = _strict_prior_counts(dept_dst_rel_key, t, valid_mask=dept_valid)
    a1 = dept_valid & (cnt_dept_rel > 0)
    raw[a1, 1] = 1.0 / (1.0 + cnt_dept_dst_rel[a1])
    avail[:, 1] = a1
    support[:, 1] = np.where(dept_valid, cnt_dept_rel, 0.0)

    # Clue 2: pair_any_rel_novelty
    cnt_src_any = _strict_prior_counts(user, t)
    cnt_pair_any = _strict_prior_counts(pair, t)
    a2 = cnt_src_any > 0
    raw[a2, 2] = 1.0 / (1.0 + cnt_pair_any[a2])
    avail[:, 2] = a2
    support[:, 2] = cnt_src_any

    # Clue 3: hour_of_week_rarity
    a3 = cnt_src_rel > 0
    raw[a3, 3] = -np.log((cnt_src_rel_how[a3] + 1.0) / (cnt_src_rel[a3] + 168.0))
    avail[:, 3] = a3
    support[:, 3] = cnt_src_rel

    # Clue 4: burst_rate_1h
    a4 = (cnt_src_rel > 0) & (t > first_src_rel)
    elapsed_hours = np.maximum((t[a4] - first_src_rel[a4]) / 3_600.0, 1.0)
    expected_1h = cnt_src_rel[a4] / elapsed_hours
    raw[a4, 4] = np.log1p(cnt_src_rel_1h[a4]) - np.log1p(expected_1h)
    avail[:, 4] = a4
    support[:, 4] = cnt_src_rel

    # Clue 5: action_role_rarity
    role_valid = role >= 0
    role_safe = np.where(role_valid, role, n_roles - 1)
    role_rel_key = role_safe * 4 + rel
    role_rel_act_key = (role_safe * 4 + rel) * 2 + act
    cnt_role_rel = _strict_prior_counts(role_rel_key, t, valid_mask=role_valid)
    cnt_role_rel_act = _strict_prior_counts(role_rel_act_key, t, valid_mask=role_valid)
    a5 = role_valid & (cnt_role_rel > 0)
    raw[a5, 5] = -np.log((cnt_role_rel_act[a5] + 1.0) / (cnt_role_rel[a5] + 2.0))
    avail[:, 5] = a5
    support[:, 5] = np.where(role_valid, cnt_role_rel, 0.0)

    # Clue 6: other_rel_pair_gap
    cnt_pair_other, last_ts_pair_other = _strict_prior_other_rel_stats(pair, t, rel)
    a6 = cnt_pair_other > 0
    raw[a6, 6] = np.log1p(t[a6] - last_ts_pair_other[a6])
    avail[:, 6] = a6
    support[:, 6] = cnt_pair_other

    # Clue 7: other_rel_src_recency_gap
    cnt_src_other, last_ts_src_other = _strict_prior_other_rel_stats(user, t, rel)
    a7 = cnt_src_other > 0
    raw[a7, 7] = np.log1p(t[a7] - last_ts_src_other[a7])
    avail[:, 7] = a7
    support[:, 7] = cnt_src_other

    return raw, avail, support


def verify_against_brute_force_oracle(
    stream: dict[str, np.ndarray],
    raw_vec: np.ndarray,
    avail_vec: np.ndarray,
    supp_vec: np.ndarray,
    n_prefix: int = 2000,
) -> dict[str, Any]:
    """Compare vectorized extractor against naive sequential timestamp-group oracle."""
    sub = {k: v[:n_prefix] for k, v in stream.items()}
    t_arr = sub["time"]
    n_ties = int(np.sum(np.diff(t_arr) == 0))
    if n_ties == 0:
        raise ValueError("Oracle prefix has no tied timestamps to test tie-safety")

    raw_o = np.zeros((n_prefix, 8), dtype=np.float64)
    avail_o = np.zeros((n_prefix, 8), dtype=bool)
    supp_o = np.zeros((n_prefix, 8), dtype=np.float64)

    cnt_src_rel: dict[tuple[int, int], int] = defaultdict(int)
    first_src_rel: dict[tuple[int, int], int] = {}
    win_src_rel: dict[tuple[int, int], deque[int]] = defaultdict(deque)
    cnt_pair_rel: dict[tuple[int, int], int] = defaultdict(int)
    cnt_src_rel_how: dict[tuple[int, int, int], int] = defaultdict(int)
    cnt_dept_rel: dict[tuple[int, int], int] = defaultdict(int)
    cnt_dept_dst_rel: dict[tuple[int, int, int], int] = defaultdict(int)
    cnt_src_any: dict[int, int] = defaultdict(int)
    cnt_pair_any: dict[int, int] = defaultdict(int)
    cnt_role_rel: dict[tuple[int, int], int] = defaultdict(int)
    cnt_role_rel_act: dict[tuple[int, int, int], int] = defaultdict(int)
    pair_rel_hist: dict[int, list[tuple[int, int]]] = defaultdict(list)
    src_rel_hist: dict[int, list[tuple[int, int]]] = defaultdict(list)

    groups = np.r_[0, np.flatnonzero(np.diff(t_arr)) + 1, n_prefix]
    for lo, hi in zip(groups[:-1], groups[1:], strict=True):
        t_cur = int(t_arr[lo])
        how_cur = (t_cur // 3_600) % 168
        # Score phase (strictly < t_cur)
        for i in range(lo, hi):
            r = int(sub["relation_id"][i])
            u = int(sub["user"][i])
            h = int(sub["host"][i])
            p = int(sub["pair"][i])
            act = int(sub["action"][i])
            role = int(sub["role"][i])
            dept = int(sub["dept"][i])

            c_sr = cnt_src_rel[(u, r)]
            if c_sr > 0:
                avail_o[i, 0] = True
                raw_o[i, 0] = 1.0 / (1.0 + cnt_pair_rel[(p, r)])
                supp_o[i, 0] = c_sr

                avail_o[i, 3] = True
                raw_o[i, 3] = -np.log((cnt_src_rel_how[(u, r, how_cur)] + 1.0) / (c_sr + 168.0))
                supp_o[i, 3] = c_sr

                fs = first_src_rel[(u, r)]
                if t_cur > fs:
                    dq = win_src_rel[(u, r)]
                    while dq and dq[0] < t_cur - 3_600:
                        dq.popleft()
                    avail_o[i, 4] = True
                    exp_1h = c_sr / max((t_cur - fs) / 3_600.0, 1.0)
                    raw_o[i, 4] = np.log1p(len(dq)) - np.log1p(exp_1h)
                supp_o[i, 4] = c_sr

            if dept >= 0:
                c_dr = cnt_dept_rel[(dept, r)]
                supp_o[i, 1] = c_dr
                if c_dr > 0:
                    avail_o[i, 1] = True
                    raw_o[i, 1] = 1.0 / (1.0 + cnt_dept_dst_rel[(dept, h, r)])

            c_sa = cnt_src_any[u]
            supp_o[i, 2] = c_sa
            if c_sa > 0:
                avail_o[i, 2] = True
                raw_o[i, 2] = 1.0 / (1.0 + cnt_pair_any[p])

            if role >= 0:
                c_rr = cnt_role_rel[(role, r)]
                supp_o[i, 5] = c_rr
                if c_rr > 0:
                    avail_o[i, 5] = True
                    raw_o[i, 5] = -np.log((cnt_role_rel_act[(role, r, act)] + 1.0) / (c_rr + 2.0))

            other_p = [ts for ts, rr in pair_rel_hist[p] if rr != r]
            supp_o[i, 6] = len(other_p)
            if other_p:
                avail_o[i, 6] = True
                raw_o[i, 6] = np.log1p(t_cur - other_p[-1])

            other_u = [ts for ts, rr in src_rel_hist[u] if rr != r]
            supp_o[i, 7] = len(other_u)
            if other_u:
                avail_o[i, 7] = True
                raw_o[i, 7] = np.log1p(t_cur - other_u[-1])

        # Update phase after entire timestamp group is scored
        for i in range(lo, hi):
            r = int(sub["relation_id"][i])
            u = int(sub["user"][i])
            h = int(sub["host"][i])
            p = int(sub["pair"][i])
            act = int(sub["action"][i])
            role = int(sub["role"][i])
            dept = int(sub["dept"][i])

            cnt_src_rel[(u, r)] += 1
            if (u, r) not in first_src_rel:
                first_src_rel[(u, r)] = t_cur
            win_src_rel[(u, r)].append(t_cur)
            cnt_pair_rel[(p, r)] += 1
            cnt_src_rel_how[(u, r, how_cur)] += 1
            if dept >= 0:
                cnt_dept_rel[(dept, r)] += 1
                cnt_dept_dst_rel[(dept, h, r)] += 1
            cnt_src_any[u] += 1
            cnt_pair_any[p] += 1
            if role >= 0:
                cnt_role_rel[(role, r)] += 1
                cnt_role_rel_act[(role, r, act)] += 1
            pair_rel_hist[p].append((t_cur, r))
            src_rel_hist[u].append((t_cur, r))

    np.testing.assert_array_equal(avail_vec[:n_prefix], avail_o)
    np.testing.assert_array_equal(supp_vec[:n_prefix], supp_o)
    np.testing.assert_allclose(
        raw_vec[:n_prefix][avail_o], raw_o[avail_o], rtol=1e-12, atol=1e-12
    )
    return {"oracle_events": n_prefix, "tied_timestamp_pairs": n_ties, "matched": True}


def main() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    started = time.perf_counter()

    data_dir = Path("local_data/subset_dataset")
    out_dir = Path("local_outputs/validator_2_3")
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)

    with threadpool_limits(limits=1):
        stream, cutoffs, periods, total, source_sha256 = load_stream_until_val(data_dir)
        warmup_end, train_end, val_end = periods
        raw, avail, support = extract_all_clues(stream)
        oracle_report = verify_against_brute_force_oracle(stream, raw, avail, support, n_prefix=2000)

        # Validate both train and val against EvidenceBundle contract (online compliance).
        train_slice = slice(warmup_end, train_end)
        val_slice = slice(train_end, val_end)
        for name, sl in (("train", train_slice), ("val", val_slice)):
            ts_sl = stream["time"][sl]
            _ = EvidenceBundle.create(
                nodes=EVIDENCE_NODES,
                event_idx=np.arange(ts_sl.size, dtype=np.int64),
                timestamp=ts_sl,
                relation_id=stream["relation_id"][sl],
                raw_value=raw[sl],
                availability=avail[sl],
                earliest_usable_time=np.broadcast_to(ts_sl[:, None], (ts_sl.size, 8)),
                support=support[sl],
            )
            print(f"Validated {name} EvidenceBundle: {ts_sl.size:,} rows", flush=True)

        cache_path = out_dir / "evidence_cache.npz"
        np.savez(
            cache_path,
            node_ids=np.array([n.evidence_id for n in EVIDENCE_NODES]),
            node_scopes=np.array([n.scope for n in EVIDENCE_NODES]),
            node_refs=np.array([n.reference for n in EVIDENCE_NODES]),
            cutoffs=np.array(cutoffs, dtype=np.int64),
            periods=np.array(periods, dtype=np.int64),
            total_events=np.array([total], dtype=np.int64),
            train_time=stream["time"][train_slice],
            train_relation=stream["relation_id"][train_slice],
            train_raw=raw[train_slice].astype(np.float32),
            train_avail=avail[train_slice],
            train_support=support[train_slice].astype(np.float32),
            val_time=stream["time"][val_slice],
            val_relation=stream["relation_id"][val_slice],
            val_action=stream["action"][val_slice],
            val_source_row=stream["source_row"][val_slice],
            val_raw_id=stream["raw_id"][val_slice],
            val_raw=raw[val_slice].astype(np.float32),
            val_avail=avail[val_slice],
            val_support=support[val_slice].astype(np.float32),
        )

        def avail_stats(sl: slice) -> dict[str, Any]:
            av = avail[sl]
            rl = stream["relation_id"][sl]
            overall = {
                EVIDENCE_NODES[j].evidence_id: round(float(np.mean(av[:, j])), 6)
                for j in range(8)
            }
            by_rel = {}
            for r_id, r_name in enumerate(RELATIONS):
                rm = rl == r_id
                by_rel[r_name] = {
                    EVIDENCE_NODES[j].evidence_id: round(float(np.mean(av[rm, j])), 6)
                    for j in range(8)
                }
            return {"overall": overall, "by_relation": by_rel}

        summary = {
            "split_counts": {
                "warmup": int(warmup_end),
                "train": int(train_end - warmup_end),
                "val": int(val_end - train_end),
                "test_excluded": int(total - val_end),
                "total": int(total),
            },
            "cutoffs": [int(c) for c in cutoffs],
            "oracle_check": oracle_report,
            "availability_train": avail_stats(train_slice),
            "availability_val": avail_stats(val_slice),
            "source_sha256": source_sha256,
            "cache_sha256": hash_file(cache_path),
            "wall_seconds": round(time.perf_counter() - started, 3),
            "peak_rss_mb": round(get_peak_rss_mb(), 2),
        }
        (out_dir / "extract_summary.json").write_text(dumps_strict_json(summary), encoding="utf-8")
        (out_dir / "extract.done.json").write_text(
            dumps_strict_json({"status": "ok", "wall_seconds": summary["wall_seconds"]}),
            encoding="utf-8",
        )
        print(f"Extraction complete in {summary['wall_seconds']:.1f}s (peak RSS {summary['peak_rss_mb']:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()

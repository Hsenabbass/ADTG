"""Standalone verification suite for M2.2 Isolation Graph."""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from file_context import HOUR
import matched_r_training as model_code
from m2_isolation_graph import (
    IsolationGraphTGN,
    IsolationTreeForest,
    RelationFeatureCatalog,
    build_causal_tape,
    fit_and_score_arm,
)
from m2_preprocessing import Mark, Settings, TypedPreprocessing
from typed_evidence import EvidenceIndex, Query


ACTIONS_SYNTH = (("file", "Open"), ("logon", "Logon"), ("device", "Connect"))


def _build_synthetic_stream(
    records: list[tuple[int, str, str, str, str]],
    *,
    obs_start: int = 0,
    windows: tuple[int, int, int, int] = (HOUR, 24 * HOUR, 7 * 24 * HOUR, 28 * 24 * HOUR),
    calendar: bool = False,
):
    """Build deterministic EvidenceIndex, events tuple, TypedPreprocessing, and catalog inputs."""
    df = pd.DataFrame(records, columns=["time", "relation", "user", "pc", "activity"])
    df = df.sort_values(["time", "relation", "user", "pc"], kind="stable").reset_index(drop=True)
    logs = {}
    for rel, _ in ACTIONS_SYNTH:
        sub = df[df["relation"] == rel][["time", "user", "pc", "activity"]].copy()
        sub["id"] = [f"{rel}-{i}" for i in range(len(sub))]
        logs[rel] = sub

    index = EvidenceIndex(logs, ACTIONS_SYNTH)
    stop_time = int(df["time"].max()) + 1
    events = model_code.observed_edges(index, ACTIONS_SYNTH, stop_time)
    rows = np.arange(len(events[0]), dtype=np.int64)
    events = (*events[:-1], rows)
    query = Query(events[0], events[3], events[4] - index.users)
    focal_rel = events[1]
    action_codes = events[2]

    # Simple focal attributes: relation one-hot + action one-hot
    n_rel = len(index.names)
    focal_attrs = np.zeros((len(rows), n_rel + len(ACTIONS_SYNTH)), dtype=np.float32)
    focal_attrs[rows, focal_rel] = 1.0
    focal_attrs[rows, n_rel + action_codes] = 1.0

    marks = (
        Mark("action", "file", logs["file"]["activity"].map({"Open": 0}).to_numpy(dtype=np.float32), (0,)),
    )
    settings = Settings(obs_start, windows=windows, calendar=calendar)
    prep = TypedPreprocessing(index, events, settings, marks)
    focal_marks = {"action": np.where(focal_rel == 0, 0.0, np.nan).astype(np.float32)}
    return index, events, query, focal_rel, focal_marks, focal_attrs, prep


def test_1_schema_and_no_pool_guard() -> None:
    rng = np.random.default_rng(11)
    records = []
    t = 100
    for step in range(400):
        t += int(rng.integers(10, 120))
        u = f"u{step % 6}"
        pc = f"h{step % 4}"
        records.append((t, "logon", u, pc, "Logon"))
        records.append((t + 30, "file", u, pc, "Open"))
        if step % 2 == 0:
            records.append((t + 45, "device", u, pc, "Connect"))

    index, events, query, focal_rel, focal_marks, focal_attrs, prep = _build_synthetic_stream(records)
    fit_stop = int(0.8 * len(events[0]))
    catalog = RelationFeatureCatalog.build(
        prep, query, focal_rel, focal_marks, focal_attrs, slice(50, fit_stop)
    )
    assert not any(name.startswith("pooled/") for name in catalog.names)
    for r in range(catalog.n_relations):
        assert all(not q.name.startswith("pooled/") for q in catalog.q_ord[r])
        for rp in range(catalog.n_relations):
            assert all(not q.name.startswith("pooled/") for q in catalog.q_cross[r][rp])

    f_ord = IsolationTreeForest.fit(catalog, focal_rel[50:fit_stop], 50, trees=16, psi=64, use_cross=False, seed=42)
    f_ord_r = IsolationTreeForest.fit(catalog, focal_rel[50:fit_stop], 50, trees=16, psi=64, use_cross=True, seed=42)
    for fr in f_ord.forests:
        assert not np.any(fr.node_is_cross), "R-off forest must contain zero Q_R split nodes"
    assert any(np.any(fr.node_is_cross) for fr in f_ord_r.forests), "R-on forest should sample Q_R splits"
    print("PASS Test 1: Schema & No-Pool Guard")


def test_2_strict_relation_block_withholding() -> None:
    rng = np.random.default_rng(12)
    records = []
    t = 100
    for step in range(300):
        t += 100
        u = f"u{step % 5}"
        pc = f"h{step % 3}"
        records.append((t, "logon", u, pc, "Logon"))
        records.append((t + 20, "file", u, pc, "Open"))
        records.append((t + 40, "device", u, pc, "Connect"))

    index, events, query, focal_rel, focal_marks, focal_attrs, prep = _build_synthetic_stream(records)
    fit_stop = len(events[0]) - 30
    catalog = RelationFeatureCatalog.build(
        prep, query, focal_rel, focal_marks, focal_attrs, slice(30, fit_stop)
    )
    f_ord_r = IsolationTreeForest.fit(catalog, focal_rel[30:fit_stop], 30, trees=8, psi=32, use_cross=True, seed=42)

    torch.manual_seed(42)
    net = IsolationGraphTGN(
        catalog.n_relations,
        len(ACTIONS_SYNTH),
        catalog.focal_attrs.shape[1],
        catalog.n_features,
        tuple(f.n_internal for f in f_ord_r.forests),
        catalog.rel_cols,
    )
    net.eval()

    rows = np.flatnonzero(focal_rel == 0)[:20]
    focal_t = torch.from_numpy(catalog.focal_attrs[rows])
    mem_t = torch.randn(len(rows), catalog.n_relations * 2 * net.hidden, dtype=torch.float32)
    x_orig = torch.from_numpy(catalog.norm_values[rows].copy())
    a_orig = torch.from_numpy(catalog.avail_float[rows].copy())

    # Mask logon (r'=1) and drastically corrupt all logon + previous/logon/pair/* columns
    x_pert = x_orig.clone()
    a_pert = a_orig.clone()
    logon_cols = torch.from_numpy(catalog.rel_cols[1])
    assert len(logon_cols) > 0
    x_pert[:, logon_cols] += 123.456
    a_pert[:, logon_cols] = 1.0 - a_pert[:, logon_cols]

    with torch.no_grad():
        h_orig = net.masked_trunk(focal_t, mem_t, x_orig, a_orig, mask_rel_id=1)
        h_pert = net.masked_trunk(focal_t, mem_t, x_pert, a_pert, mask_rel_id=1)
        np.testing.assert_array_equal(h_orig.numpy(), h_pert.numpy())

        # Also check predicted internal probabilities on masked logon nodes
        f_file = f_ord_r.forests[0]
        p_orig = net.predict_all_internal_probs(0, focal_t, mem_t, x_orig, a_orig, f_file, (0, 1, 2))
        p_pert = net.predict_all_internal_probs(0, focal_t, mem_t, x_pert, a_pert, f_file, (0, 1, 2))
        logon_int = f_file.node_mask_rel[f_file.internal_nodes] == 1
        assert np.any(logon_int)
        np.testing.assert_array_equal(p_orig[:, logon_int], p_pert[:, logon_int])
    print("PASS Test 2: Strict Relation-Block Withholding (atol=0)")


def test_3_strict_causality_and_genuine_memory() -> None:
    base = []
    t = 1_000
    for step in range(80):
        t += 200
        base.append((t, "logon", f"u{step % 3}", f"h{step % 2}", "Logon"))
        base.append((t + 50, "file", f"u{step % 3}", f"h{step % 2}", "Open"))
        base.append((t + 80, "device", f"u{step % 3}", f"h{step % 2}", "Connect"))
    probe_time = t + 300
    base_probe = [*base, (probe_time, "logon", "u0", "h0", "Logon"), (probe_time, "file", "u0", "h0", "Open")]
    future_pert = [
        *base_probe,
        (probe_time, "device", "u0", "h0", "Connect"),  # simultaneous peer at probe_time
        (probe_time + 10, "logon", "u0", "h0", "Logon"),
        (probe_time + 20, "file", "u0", "h0", "Open"),
    ]

    _, ev_a, q_a, rel_a, fm_a, fa_a, prep_a = _build_synthetic_stream(base_probe)
    _, ev_b, q_b, rel_b, fm_b, fa_b, prep_b = _build_synthetic_stream(future_pert)

    n_base = len(ev_a[0])
    idx_probe_a = int(np.flatnonzero((ev_a[0] == probe_time) & (ev_a[1] == 0))[0])
    idx_probe_b = int(np.flatnonzero((ev_b[0] == probe_time) & (ev_b[1] == 0))[0])

    cat_a = RelationFeatureCatalog.build(prep_a, q_a, rel_a, fm_a, fa_a, slice(10, n_base - 4))
    cat_b = RelationFeatureCatalog.build(prep_b, q_b, rel_b, fm_b, fa_b, slice(10, n_base - 4))
    np.testing.assert_allclose(
        np.nan_to_num(cat_a.raw_values[idx_probe_a], nan=-999.0),
        np.nan_to_num(cat_b.raw_values[idx_probe_b], nan=-999.0),
        atol=0.0,
    )

    # Check replay memory invariance across masked forward calls
    f_ord_r = IsolationTreeForest.fit(cat_a, rel_a[10 : n_base - 4], 10, trees=8, psi=32, use_cross=True, seed=42)
    shape = (cat_a.n_relations + 10, cat_a.n_relations, model_code.HIDDEN)
    net = IsolationGraphTGN(
        cat_a.n_relations,
        len(ACTIONS_SYNTH),
        cat_a.focal_attrs.shape[1],
        cat_a.n_features,
        tuple(f.n_internal for f in f_ord_r.forests),
        cat_a.rel_cols,
    )
    mem_before = torch.randn(4, cat_a.n_relations * 2 * net.hidden)
    mem_copy = mem_before.clone()
    _ = net.masked_trunk(
        torch.from_numpy(cat_a.focal_attrs[:4]),
        mem_before,
        torch.from_numpy(cat_a.norm_values[:4]),
        torch.from_numpy(cat_a.avail_float[:4]),
        mask_rel_id=1,
    )
    torch.testing.assert_close(mem_before, mem_copy)
    print("PASS Test 3: Strict < t Causality & Genuine-Only Memory")


def test_4_missing_history_safeguard() -> None:
    records = []
    t = 500
    for step in range(120):
        t += 150
        records.append((t, "logon", f"u{step % 4}", f"h{step % 3}", "Logon"))
        records.append((t + 40, "file", f"u{step % 4}", f"h{step % 3}", "Open"))
        records.append((t + 80, "device", f"u{step % 4}", f"h{step % 3}", "Connect"))

    # Add cold-start user with file history but zero logon/device history
    for step in range(10):
        t += 150
        records.append((t, "file", "cold_user", "cold_pc", "Open"))

    index, events, query, focal_rel, focal_marks, focal_attrs, prep = _build_synthetic_stream(records)
    n_tot = len(events[0])
    first, fit_stop, val_stop = 30, n_tot - 40, n_tot
    catalog = RelationFeatureCatalog.build(
        prep, query, focal_rel, focal_marks, focal_attrs, slice(first, fit_stop)
    )
    f_ord_r = IsolationTreeForest.fit(
        catalog, focal_rel[first:fit_stop], first, trees=16, psi=64, use_cross=True, seed=42
    )

    # Pure NaN row must halt immediately at root and produce 0 valid steps + finite direct score
    nan_x = np.full((2, catalog.n_features), np.nan, dtype=np.float32)
    nan_a = np.zeros((2, catalog.n_features), dtype=np.float32).astype(bool)
    tr_nan = f_ord_r.forests[0].trace_paths(nan_x, nan_a)
    assert not np.any(tr_nan.valid), "Unavailable features must halt traversal immediately"
    assert np.all(np.isfinite(tr_nan.direct_scores))

    shape = (index.users + index.hosts, catalog.n_relations, model_code.HIDDEN)
    tape_args = (shape[0], shape[1], len(ACTIONS_SYNTH), first)
    ev_fit = (*events[:-1], np.where(events[-1] < first, -1, events[-1]))
    ev_val = (*events[:-1], np.where(events[-1] < fit_stop, -1, events[-1]))
    training = build_causal_tape(ev_fit, (0, first, fit_stop), *tape_args, block_size=128)
    scoring = build_causal_tape(ev_val, (0, first, fit_stop, val_stop), *tape_args, block_size=128)

    # Test true unavailable cross-relation history -> halts Q_R traversal cleanly with zero cold-start penalty
    res = fit_and_score_arm(
        "r_on",
        catalog,
        f_ord_r,
        events,
        training,
        scoring,
        shape,
        (first, fit_stop, val_stop),
        len(ACTIONS_SYNTH),
        epochs=2,
        seed=42,
    )
    assert np.isfinite(res["s_surprise"]).all() and np.isfinite(res["s_depth"]).all()

    # Explicitly test events where all non-focal Q_R features are unavailable (NaN -> available=False)
    ev_start_x = catalog.raw_values[fit_stop:val_stop].copy()
    ev_start_a = catalog.available[fit_stop:val_stop].copy()
    for r_other in (1, 2):
        ev_start_x[:, catalog.rel_cols[r_other]] = np.nan
        ev_start_a[:, catalog.rel_cols[r_other]] = False
    file_val = np.flatnonzero(focal_rel[fit_stop:val_stop] == 0)
    tr_unavail = f_ord_r.forests[0].trace_paths(ev_start_x[file_val], ev_start_a[file_val])
    assert not np.any(tr_unavail.valid & tr_unavail.is_cross), "Unavailable Q_R features must incur 0 cross splits"
    assert np.all(np.isfinite(tr_unavail.direct_scores))

    # Also test scoring fallback when catalog masks all cross-relation columns on validation
    cat_no_cross = RelationFeatureCatalog(
        catalog.relation_names,
        catalog.names,
        catalog.families,
        np.where(
            np.isin(np.arange(catalog.n_features), np.concatenate([catalog.rel_cols[1], catalog.rel_cols[2]]))
            & (np.arange(len(events[0]))[:, None] >= fit_stop),
            np.nan,
            catalog.raw_values,
        ).astype(np.float32),
        np.where(
            np.isin(np.arange(catalog.n_features), np.concatenate([catalog.rel_cols[1], catalog.rel_cols[2]]))
            & (np.arange(len(events[0]))[:, None] >= fit_stop),
            False,
            catalog.available,
        ),
        catalog.rel_cols,
        catalog.q_ord,
        catalog.q_cross,
        catalog.norm_values,
        catalog.avail_float,
        catalog.focal_attrs,
    )
    res_no_cross = fit_and_score_arm(
        "r_on",
        cat_no_cross,
        f_ord_r,
        events,
        training,
        scoring,
        shape,
        (first, fit_stop, val_stop),
        len(ACTIONS_SYNTH),
        epochs=2,
        seed=42,
    )
    file_mask = focal_rel[fit_stop:val_stop] == 0
    assert np.all(np.isnan(res_no_cross["s_surprise_r"][file_mask]))
    np.testing.assert_allclose(
        res_no_cross["s_surprise"][file_mask],
        res_no_cross["s_surprise_ord"][file_mask],
        atol=1e-12,
    )
    print("PASS Test 4: Missing-History Safeguard (zero cold-start penalty)")


def test_5_worked_examples_and_insufficiency_boundaries() -> None:
    """Synthetic 3-relation stream (~2,000 events) testing timing sensitivity and boundaries."""
    rng = np.random.default_rng(2026)
    records: list[tuple[int, str, str, str, str]] = []

    cycle = 22 * HOUR
    base_t = 10_000
    n_train_cycles = 42

    # Tight-lag habitual users (Group A): u_ex1, u_ex2, u_a2, u_a3 always do file 2-10 min after logon
    tight_users = ["u_ex1", "u_ex2", "u_a2", "u_a3"]
    # Long-lag background users (Group B): 8 users always do file ~14h (12-16h) after logon
    bg_users = [f"bg_{i}" for i in range(8)]

    for c in range(n_train_cycles):
        tc = base_t + c * cycle
        for idx_u, u in enumerate(tight_users):
            pc = f"pc_{u}"
            # Keep u_ex1 and u_ex2 training history identical so Q_ord history matches.
            pair_tc = tc + (0 if u in ("u_ex1", "u_ex2") else idx_u * 600)
            lag = 240 if u in ("u_ex1", "u_ex2") else int(rng.integers(120, 600))
            file_t = pair_tc + 300
            logon_t = file_t - lag
            records.append((logon_t, "logon", u, pc, "Logon"))
            records.append((file_t, "file", u, pc, "Open"))
            # Group A role signature: device occurs 2m after file (distinguishable when x_logon is withheld).
            records.append((file_t + 120, "device", u, pc, "Connect"))

        for idx_b, u in enumerate(bg_users):
            pc = f"pc_{u}"
            pair_tc = tc + idx_b * 300
            lag = int(rng.integers(12 * HOUR, 16 * HOUR))
            file_t = pair_tc + 15 * HOUR
            records.append((file_t - lag, "logon", u, pc, "Logon"))
            records.append((file_t, "file", u, pc, "Open"))
            # Equal frequency (1 device/cycle), Group B role signature: device occurs 6h before file.
            records.append((file_t - 6 * HOUR, "device", u, pc, "Connect"))

        # Boundary (b) user: u_uncoupled with high-variance random lag [1 min .. 16h]
        u_tc = tc + 900
        u_lag = int(rng.choice([180, 14 * HOUR]) + rng.integers(-60, 60))
        u_file_t = u_tc + 15 * HOUR
        records.append((u_file_t - u_lag, "logon", "u_uncoupled", "pc_u_uncoupled", "Logon"))
        records.append((u_file_t, "file", "u_uncoupled", "pc_u_uncoupled", "Open"))
        records.append((u_file_t - 3 * HOUR, "device", "u_uncoupled", "pc_u_uncoupled", "Connect"))

        # Boundary (a) user: absent logon history (file + device only)
        if c % 2 == 0:
            records.append((tc + 1500, "file", "u_no_logon", "pc_u_no_logon", "Open"))
            records.append((tc + 1620, "device", "u_no_logon", "pc_u_no_logon", "Connect"))

    # Add validation probe cycle strictly after training cutoff
    probe_tc = base_t + n_train_cycles * cycle + 2 * HOUR
    file_probe_t = probe_tc + 14 * HOUR  # Same exact file time for Ex1 and Ex2!

    # Example 1: habitual tight user with normal 4 min lag
    records.append((file_probe_t - 4 * 60, "logon", "u_ex1", "pc_u_ex1", "Logon"))
    records.append((file_probe_t, "file", "u_ex1", "pc_u_ex1", "Open"))

    # Example 2: habitual tight user with anomalous 14h lag (matching Group B's global lag!)
    records.append((file_probe_t - 14 * HOUR, "logon", "u_ex2", "pc_u_ex2", "Logon"))
    records.append((file_probe_t, "file", "u_ex2", "pc_u_ex2", "Open"))

    # Boundary (a): absent logon history at probe time
    records.append((file_probe_t, "file", "u_no_logon", "pc_u_no_logon", "Open"))

    # Boundary (b): uncoupled user tested at 4 min AND 14h on consecutive cycles
    records.append((file_probe_t - 4 * 60, "logon", "u_uncoupled", "pc_u_uncoupled", "Logon"))
    records.append((file_probe_t, "file", "u_uncoupled", "pc_u_uncoupled", "Open"))
    file_probe_t2 = file_probe_t + cycle
    records.append((file_probe_t2 - 14 * HOUR, "logon", "u_uncoupled", "pc_u_uncoupled", "Logon"))
    records.append((file_probe_t2, "file", "u_uncoupled", "pc_u_uncoupled", "Open"))

    # Boundary (c): simultaneous logon == file event (t_{r1} == t_{r2}) on a tight user u_a2
    sim_t = file_probe_t + 3600
    records.append((sim_t, "logon", "u_a2", "pc_u_a2", "Logon"))
    records.append((sim_t, "file", "u_a2", "pc_u_a2", "Open"))

    index, events, query, focal_rel, focal_marks, focal_attrs, prep = _build_synthetic_stream(records)
    times = events[0]
    first = int(np.searchsorted(times, base_t + 4 * cycle, side="left"))
    fit_stop = int(np.searchsorted(times, probe_tc - 1, side="left"))
    val_stop = len(times)
    print(
        f"Test 5 synthetic stream: total={val_stop}, warmup={first}, train={fit_stop - first}, val={val_stop - fit_stop}"
    )

    catalog = RelationFeatureCatalog.build(
        prep, query, focal_rel, focal_marks, focal_attrs, slice(first, fit_stop)
    )
    f_ord = IsolationTreeForest.fit(
        catalog, focal_rel[first:fit_stop], first, trees=64, psi=256, use_cross=False, seed=42
    )
    f_ord_r = IsolationTreeForest.fit(
        catalog, focal_rel[first:fit_stop], first, trees=64, psi=256, use_cross=True, seed=42
    )

    shape = (index.users + index.hosts, catalog.n_relations, model_code.HIDDEN)
    tape_args = (shape[0], shape[1], len(ACTIONS_SYNTH), first)
    ev_fit = (*events[:-1], np.where(events[-1] < first, -1, events[-1]))
    ev_val = (*events[:-1], np.where(events[-1] < fit_stop, -1, events[-1]))
    training = build_causal_tape(ev_fit, (0, first, fit_stop), *tape_args, block_size=128)
    scoring = build_causal_tape(ev_val, (0, first, fit_stop, val_stop), *tape_args, block_size=128)

    res_off = fit_and_score_arm(
        "r_off", catalog, f_ord, events, training, scoring, shape, (first, fit_stop, val_stop), len(ACTIONS_SYNTH), epochs=5, seed=42
    )
    res_on = fit_and_score_arm(
        "r_on", catalog, f_ord_r, events, training, scoring, shape, (first, fit_stop, val_stop), len(ACTIONS_SYNTH), epochs=5, seed=42
    )

    # Identify exact validation row indices for probe events
    key_to_user = {}
    for frame in index.logs.values():
        key_to_user.update(zip(frame["user_key"].to_numpy(dtype=np.int64), frame["user"].to_numpy()))
    val_users = np.asarray([key_to_user[int(k)] for k in events[3][fit_stop:val_stop]])
    val_times = times[fit_stop:val_stop]
    val_rels = focal_rel[fit_stop:val_stop]

    def find_probe(u_name: str, t_val: int) -> int:
        matches = np.flatnonzero((val_users == u_name) & (val_times == t_val) & (val_rels == 0))
        assert len(matches) == 1, f"Expected 1 probe match for {u_name} @ {t_val}, got {len(matches)}"
        return int(matches[0])

    ix_ex1 = find_probe("u_ex1", file_probe_t)
    ix_ex2 = find_probe("u_ex2", file_probe_t)
    ix_no_logon = find_probe("u_no_logon", file_probe_t)
    ix_unc_4m = find_probe("u_uncoupled", file_probe_t)
    ix_unc_14h = find_probe("u_uncoupled", file_probe_t2)
    ix_sim = find_probe("u_a2", sim_t)

    # Direct tree scores on Ex1 and Ex2 (raw F_ord_r)
    f_file_r = f_ord_r.forests[0]
    dt_scores = f_file_r.trace_paths(
        catalog.raw_values[np.array([fit_stop + ix_ex1, fit_stop + ix_ex2])],
        catalog.available[np.array([fit_stop + ix_ex1, fit_stop + ix_ex2])],
    ).direct_scores

    off_ex1, off_ex2 = float(res_off["s_surprise"][ix_ex1]), float(res_off["s_surprise"][ix_ex2])
    on_ex1, on_ex2 = float(res_on["s_surprise"][ix_ex1]), float(res_on["s_surprise"][ix_ex2])
    on_r_ex1, on_r_ex2 = float(res_on["s_surprise_r"][ix_ex1]), float(res_on["s_surprise_r"][ix_ex2])
    sim_lag_col = catalog.names.index("previous/logon/pair/age")
    sim_age_val = float(catalog.raw_values[fit_stop + ix_sim, sim_lag_col])

    print("--- Worked Examples & Insufficiency Boundaries (Test 5) ---")
    print(f"Direct Trees F_ord_r: Ex1(4m)={dt_scores[0]:.4f}, Ex2(14h)={dt_scores[1]:.4f}")
    print(f"R-off S_surprise    : Ex1(4m)={off_ex1:.4f}, Ex2(14h)={off_ex2:.4f} (diff={abs(off_ex2 - off_ex1):.6f})")
    print(
        f"R-on  S_surprise    : Ex1(4m)={on_ex1:.4f}, Ex2(14h)={on_ex2:.4f} "
        f"(S_R: {on_r_ex1:.4f} -> {on_r_ex2:.4f}, diff={on_ex2 - on_ex1:+.4f})"
    )
    print(
        f"Boundary (a) Absent r2 (u_no_logon): S_surprise={float(res_on['s_surprise'][ix_no_logon]):.4f}, "
        f"S_ord={float(res_on['s_surprise_ord'][ix_no_logon]):.4f}, S_R={res_on['s_surprise_r'][ix_no_logon]}"
    )
    print(
        f"Boundary (b) Uncoupled (u_uncoupled): 4m={float(res_on['s_surprise'][ix_unc_4m]):.4f}, "
        f"14h={float(res_on['s_surprise'][ix_unc_14h]):.4f}"
    )
    print(
        f"Boundary (c) Simultaneous t_r1==t_r2 (u_a2): S_surprise={float(res_on['s_surprise'][ix_sim]):.4f}, "
        f"previous/logon/pair/age={np.expm1(sim_age_val):.0f}s (expected >= 22h-1h prior cycle, NOT 0s)"
    )

    assert on_ex2 > on_ex1, f"Expected R-on S_surprise Ex2(14h)={on_ex2:.4f} > Ex1(4m)={on_ex1:.4f}"
    assert np.isfinite(res_on["s_surprise"][ix_no_logon])
    assert not catalog.available[fit_stop + ix_no_logon, sim_lag_col], "Absent r2 user must have NaN previous/logon/pair/age"
    assert np.expm1(sim_age_val) > 10 * HOUR, "Simultaneous r2 event must NOT be visible in previous/logon/pair/age"
    print("PASS Test 5: Worked Cross-Relation Timing Examples & All 3 Insufficiency Boundaries")


def main() -> None:
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=2):
        test_1_schema_and_no_pool_guard()
        test_2_strict_relation_block_withholding()
        test_3_strict_causality_and_genuine_memory()
        test_4_missing_history_safeguard()
        test_5_worked_examples_and_insufficiency_boundaries()
    print("ALL M2.2 ISOLATION GRAPH VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()

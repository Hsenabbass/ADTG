#!/usr/bin/env python3
"""Controlled synthetic invariant probe suite for Issue 2.3 (Validator #46)."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from validator_calibration import EvidenceCalibrator
from validator_contract import (
    EvidenceBundle,
    EvidenceNodeSpec,
    dumps_strict_json,
)
from validator_models import ChowLiuGraphValidator, ChowLiuSymmetricValidator, VALIDATOR_REGISTRY


SEED = 42
N_TRAIN = 10_000
VALIDATOR_NAMES = (
    "calibrated_mean",
    "fisher",
    "fisher_brown",
    "cauchy_cct",
    "masked_autoencoder",
    "chow_liu_graph",
    "chow_liu_sym",
)


def _make_nodes(specs: list[tuple[str, str, str]]) -> tuple[EvidenceNodeSpec, ...]:
    return tuple(EvidenceNodeSpec(eid, scope, ref) for eid, scope, ref in specs)


def _make_bundle(
    nodes: tuple[EvidenceNodeSpec, ...],
    raw_value: np.ndarray,
    availability: np.ndarray | None = None,
    support: np.ndarray | None = None,
    relation_id: np.ndarray | None = None,
    timestamp: np.ndarray | None = None,
) -> EvidenceBundle:
    n_events, n_nodes = raw_value.shape
    if availability is None:
        availability = np.ones((n_events, n_nodes), dtype=bool)
    if relation_id is None:
        relation_id = np.zeros(n_events, dtype=np.int64)
    if timestamp is None:
        timestamp = np.arange(100, 100 + n_events, dtype=np.int64)
    earliest = np.broadcast_to(timestamp[:, None], (n_events, n_nodes)).copy()
    return EvidenceBundle.create(
        nodes=nodes,
        event_idx=np.arange(n_events, dtype=np.int64),
        timestamp=timestamp,
        relation_id=relation_id,
        raw_value=raw_value,
        availability=availability,
        earliest_usable_time=earliest,
        support=support,
    )


def _fit_all(
    train_bundle: EvidenceBundle, m0: float = 5.0
) -> tuple[EvidenceCalibrator, Any, dict[str, Any]]:
    calibrator = EvidenceCalibrator(m0=m0).fit(train_bundle)
    cal_train = calibrator.transform(train_bundle)
    models = {name: VALIDATOR_REGISTRY[name]().fit(cal_train, seed=SEED) for name in VALIDATOR_NAMES}
    return calibrator, cal_train, models


def _expect_value_error(fn, desc: str) -> None:
    try:
        fn()
    except ValueError:
        return
    raise AssertionError(f"Expected ValueError for {desc}, but none was raised")


def run_probe_1() -> dict[str, Any]:
    """Probe 1: Polarity, causality guard, forbidden columns, finiteness & zero-evidence."""
    nodes = _make_nodes(
        [
            ("pair_novelty", "pair", "self_history"),
            ("elapsed_surprise", "src", "self_history"),
            ("burst_zscore", "event", "relation_global"),
        ]
    )
    # 1A: Guard checks
    ts = np.array([100, 200], dtype=np.int64)
    raw = np.zeros((2, 3), dtype=np.float64)
    avail = np.ones((2, 3), dtype=bool)

    bad_earliest = np.array([[100, 100, 100], [200, 201, 200]], dtype=np.int64)
    _expect_value_error(
        lambda: EvidenceBundle.create(
            nodes=nodes,
            event_idx=np.arange(2),
            timestamp=ts,
            relation_id=np.zeros(2, dtype=np.int64),
            raw_value=raw,
            availability=avail,
            earliest_usable_time=bad_earliest,
        ),
        "earliest_usable_time > timestamp on active entry",
    )

    # Unavailable future earliest_usable_time must be allowed
    avail_masked = np.array([[True, True, True], [True, False, True]], dtype=bool)
    ok_bundle = EvidenceBundle.create(
        nodes=nodes,
        event_idx=np.arange(2),
        timestamp=ts,
        relation_id=np.zeros(2, dtype=np.int64),
        raw_value=raw,
        availability=avail_masked,
        earliest_usable_time=bad_earliest,
    )
    assert ok_bundle.n_events == 2

    for bad_col in ("label", "incident_id", "scenario_id"):
        _expect_value_error(
            lambda col=bad_col: EvidenceBundle.from_dict(
                {
                    "event_idx": np.arange(2),
                    "timestamp": ts,
                    "relation_id": np.zeros(2, dtype=np.int64),
                    "raw_value": raw,
                    "availability": avail,
                    "earliest_usable_time": np.broadcast_to(ts[:, None], (2, 3)),
                    col: np.zeros(2),
                },
                nodes=nodes,
            ),
            f"forbidden column {bad_col}",
        )

    bad_raw = raw.copy()
    bad_raw[0, 1] = np.nan
    _expect_value_error(
        lambda: _make_bundle(nodes, bad_raw),
        "NaN in active raw_value",
    )

    # 1B: Polarity ordering across all 6 validators
    rng = np.random.default_rng(SEED)
    train_raw = rng.normal(0.0, 1.0, size=(N_TRAIN, 3))
    train_bundle = _make_bundle(nodes, train_raw)
    calibrator, _, models = _fit_all(train_bundle, m0=5.0)

    # super-normal (z ~ -2.33 -> p ~ 0.99), median (0 -> p ~ 0.5), anomalous (+3.1 -> p ~ 0.001), all-missing
    eval_raw = np.array(
        [
            [-2.4, -2.4, -2.4],
            [0.0, 0.0, 0.0],
            [3.2, 3.2, 3.2],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    eval_avail = np.array(
        [
            [True, True, True],
            [True, True, True],
            [True, True, True],
            [False, False, False],
        ],
        dtype=bool,
    )
    cal_eval = calibrator.transform(_make_bundle(nodes, eval_raw, availability=eval_avail))

    results: dict[str, dict[str, float]] = {}
    for name, model in models.items():
        scores = model.score(cal_eval)
        assert scores.dtype == np.float64 and np.all(np.isfinite(scores))
        s_super, s_med, s_anom, s_zero = map(float, scores)
        assert s_super < s_med < s_anom, (
            f"Polarity failed for {name}: super={s_super}, med={s_med}, anom={s_anom}"
        )
        assert s_zero == 0.0, f"Zero-evidence event did not return 0.0 for {name}: {s_zero}"
        results[name] = {
            "super_normal": s_super,
            "median": s_med,
            "anomalous": s_anom,
            "zero_evidence": s_zero,
        }

    # Verify masked_autoencoder smooth tail extension eliminates flat-ceiling saturation.
    from validator_contract import CalibratedEvidence
    z_tail = np.array([[4.2, 4.2, 4.2], [5.8, 5.8, 5.8]], dtype=np.float64)
    p_tail = np.full_like(z_tail, 1e-5)
    ae_tail_cal = CalibratedEvidence(
        nodes=nodes,
        event_idx=np.arange(2, dtype=np.int64),
        timestamp=np.array([100, 101], dtype=np.int64),
        relation_id=np.zeros(2, dtype=np.int64),
        availability=np.ones((2, 3), dtype=bool),
        p_raw=p_tail,
        p_shrunk=p_tail,
        u=-np.log(p_tail),
        z=z_tail,
        m0=5.0,
    )
    ae_tail_scores = models["masked_autoencoder"].score(ae_tail_cal)
    assert ae_tail_scores[1] > ae_tail_scores[0] > results["masked_autoencoder"]["anomalous"], (
        f"Expected smooth AE tail extension without saturation, got {ae_tail_scores}"
    )
    return {"results": results}


def run_probe_2() -> dict[str, Any]:
    """Probe 2: Exact duplicate-evidence damping (rho = 0.995)."""
    nodes = _make_nodes(
        [
            ("clue_a", "pair", "self_history"),
            ("clue_a_dup", "pair", "self_history"),
        ]
    )
    rng = np.random.default_rng(SEED)
    cov = np.array([[1.0, 0.995], [0.995, 1.0]], dtype=np.float64)
    train_raw = rng.multivariate_normal([0.0, 0.0], cov, size=N_TRAIN)
    calibrator, _, models = _fit_all(_make_bundle(nodes, train_raw), m0=5.0)

    eval_raw = np.array([[3.5, 0.0], [3.5, 3.5]], dtype=np.float64)
    eval_avail = np.array([[True, False], [True, True]], dtype=bool)
    cal_eval = calibrator.transform(_make_bundle(nodes, eval_raw, availability=eval_avail))

    results: dict[str, dict[str, float]] = {}
    for name, model in models.items():
        s_single, s_dup = map(float, model.score(cal_eval))
        ratio = s_dup / max(s_single, 1e-12)
        results[name] = {"single": s_single, "duplicate": s_dup, "ratio": ratio}

    assert results["fisher"]["ratio"] > 1.4, f"Expected fisher inflation, got {results['fisher']}"
    for damped in ("chow_liu_graph", "chow_liu_sym", "fisher_brown", "cauchy_cct"):
        assert results[damped]["ratio"] <= 1.05, f"{damped} inflated on duplicate: {results[damped]}"

    # Also verify rho_max=0.85 passes duplicate damping
    cl_sym_85 = ChowLiuSymmetricValidator(rho_max=0.85).fit(calibrator.transform(_make_bundle(nodes, train_raw)), seed=SEED)
    s85_single, s85_dup = map(float, cl_sym_85.score(cal_eval))
    assert (s85_dup / max(s85_single, 1e-12)) <= 1.05, f"chow_liu_sym(rho_max=0.85) inflated: {s85_single} -> {s85_dup}"

    cl_graph = models["chow_liu_graph"].inspect_graph()
    return {"results": results, "chow_liu_graph": cl_graph}


def run_probe_3() -> dict[str, Any]:
    """Probe 3: Partial redundancy discounting (rho_AB = 0.85, C independent)."""
    nodes = _make_nodes(
        [
            ("pair_novelty", "pair", "self_history"),
            ("component_crossing", "pair", "peer_group"),
            ("elapsed_surprise", "src", "self_history"),
        ]
    )
    rng = np.random.default_rng(SEED)
    cov = np.array(
        [
            [1.0, 0.85, 0.0],
            [0.85, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    train_raw = rng.multivariate_normal([0.0, 0.0, 0.0], cov, size=N_TRAIN)
    calibrator, _, models = _fit_all(_make_bundle(nodes, train_raw), m0=5.0)

    # Event X: redundant pair firing (A=3, B=3, C=0); Event Y: complementary (A=3, B=0, C=3)
    eval_raw = np.array([[3.0, 3.0, 0.0], [3.0, 0.0, 3.0]], dtype=np.float64)
    cal_eval = calibrator.transform(_make_bundle(nodes, eval_raw))

    results: dict[str, dict[str, float]] = {}
    for name, model in models.items():
        s_x, s_y = map(float, model.score(cal_eval))
        results[name] = {"event_x_redundant": s_x, "event_y_complementary": s_y, "margin_y_minus_x": s_y - s_x}

    cl: ChowLiuGraphValidator = models["chow_liu_graph"]
    cl_graph = cl.inspect_graph()
    assert len(cl_graph["edges"]) == 1, f"Expected 1 Chow-Liu edge, got {cl_graph['edges']}"
    edge_pair = {cl_graph["edges"][0]["u"], cl_graph["edges"][0]["v"]}
    assert edge_pair == {"pair_novelty", "component_crossing"}, f"Unexpected edge: {edge_pair}"

    assert abs(results["fisher"]["margin_y_minus_x"]) < 0.25
    assert abs(results["calibrated_mean"]["margin_y_minus_x"]) < 0.25
    assert results["chow_liu_graph"]["margin_y_minus_x"] > 0.5
    assert results["chow_liu_sym"]["margin_y_minus_x"] > 0.5
    assert results["fisher_brown"]["event_x_redundant"] < results["fisher"]["event_x_redundant"]

    # Also verify rho_max=0.85 passes partial-redundancy separation
    cl_sym_85 = ChowLiuSymmetricValidator(rho_max=0.85).fit(calibrator.transform(_make_bundle(nodes, train_raw)), seed=SEED)
    s85_x, s85_y = map(float, cl_sym_85.score(cal_eval))
    assert (s85_y - s85_x) > 0.5, f"chow_liu_sym(rho_max=0.85) failed separation: {s85_y - s85_x}"
    return {"results": results, "chow_liu_graph": cl_graph}


def run_probe_4() -> dict[str, Any]:
    """Probe 4: Variable subset fairness (3 vs 6) and exact 3-node chain marginalization."""
    # 4A: 6 independent clues, 50% 6-clue rows and 50% 3-clue rows in train
    nodes6 = _make_nodes([(f"clue_{i}", "event", "self_history") for i in range(6)])
    rng = np.random.default_rng(SEED)
    train6 = rng.normal(0.0, 1.0, size=(N_TRAIN, 6))
    avail6 = np.ones((N_TRAIN, 6), dtype=bool)
    avail6[N_TRAIN // 2 :, 3:] = False
    cal6, _, models6 = _fit_all(_make_bundle(nodes6, train6, availability=avail6), m0=5.0)

    eval_p_q = np.array(
        [
            [3.5, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    avail_p_q = np.array(
        [
            [True, True, True, False, False, False],
            [True, True, True, True, True, True],
        ],
        dtype=bool,
    )
    cal_eval6 = cal6.transform(_make_bundle(nodes6, eval_p_q, availability=avail_p_q))
    subset_results: dict[str, dict[str, float]] = {}
    for name, model in models6.items():
        s_p, s_q = map(float, model.score(cal_eval6))
        subset_results[name] = {"event_p_3clues": s_p, "event_q_6clues": s_q, "margin_p_minus_q": s_p - s_q}
    for name in ("calibrated_mean", "fisher", "fisher_brown", "cauchy_cct", "chow_liu_graph", "chow_liu_sym"):
        assert subset_results[name]["margin_p_minus_q"] > 0.0, f"Subset fairness failed for {name}"

    # 4B: 3-node chain A - B - C (rho_AB = 0.8, rho_BC = 0.8, rho_AC = 0.64) + independent D
    nodes4 = _make_nodes(
        [
            ("node_A", "pair", "self_history"),
            ("node_B", "src", "self_history"),
            ("node_C", "dst", "self_history"),
            ("node_D", "event", "relation_global"),
        ]
    )
    cov4 = np.array(
        [
            [1.0, 0.8, 0.64, 0.0],
            [0.8, 1.0, 0.8, 0.0],
            [0.64, 0.8, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    train4 = rng.multivariate_normal(np.zeros(4), cov4, size=N_TRAIN)
    cal4, _, models4 = _fit_all(_make_bundle(nodes4, train4), m0=5.0)
    cl4: ChowLiuGraphValidator = models4["chow_liu_graph"]
    cl4_graph = cl4.inspect_graph()
    edge_sets = [{e["u"], e["v"]} for e in cl4_graph["edges"]]
    assert {"node_A", "node_B"} in edge_sets and {"node_B", "node_C"} in edge_sets
    assert {"node_A", "node_C"} not in edge_sets

    # Marginalize out B: check induced correlation between A and C
    mask_ac = np.array([True, False, True, False], dtype=bool)
    induced_ac = cl4.induced_tree_for_mask(mask_ac)
    path_rhos = [abs(rho) for (_node, anc, rho) in induced_ac if anc != -1]
    assert len(path_rhos) == 1 and abs(path_rhos[0] - 0.64) < 0.03, f"Induced rho_AC={path_rhos}"

    # Score (A=3, C=3, B missing, D missing) vs independent (A=3, D=3, B missing, C missing)
    eval4 = np.array([[3.0, 0.0, 3.0, 0.0], [3.0, 0.0, 0.0, 3.0]], dtype=np.float64)
    avail4 = np.array(
        [
            [True, False, True, False],
            [True, False, False, True],
        ],
        dtype=bool,
    )
    cal_eval4 = cal4.transform(_make_bundle(nodes4, eval4, availability=avail4))
    chain_scores = {}
    for name, model in models4.items():
        s_ac, s_ad = map(float, model.score(cal_eval4))
        chain_scores[name] = {"chain_AC_B_missing": s_ac, "indep_AD": s_ad, "margin_AD_minus_AC": s_ad - s_ac}
    assert chain_scores["chow_liu_graph"]["margin_AD_minus_AC"] > 0.3
    assert chain_scores["chow_liu_sym"]["margin_AD_minus_AC"] > 0.3

    return {
        "subset_3_vs_6": subset_results,
        "chain_marginalization": chain_scores,
        "induced_rho_AC": float(path_rhos[0]),
        "chow_liu_graph": cl4_graph,
    }


def run_probe_5() -> dict[str, Any]:
    """Probe 5: Support shrinkage sensitivity across m0 in {0, 5, 20}."""
    nodes = _make_nodes(
        [
            ("pair_novelty", "pair", "self_history"),
            ("elapsed_surprise", "src", "self_history"),
        ]
    )
    rng = np.random.default_rng(SEED)
    train_raw = rng.normal(0.0, 1.0, size=(N_TRAIN, 2))
    train_supp = np.full((N_TRAIN, 2), 200.0, dtype=np.float64)
    train_bundle = _make_bundle(nodes, train_raw, support=train_supp)

    # Raw ~ 2.576 corresponds to upper-tail p ~ 0.005 in N(0, 1).
    eval_raw = np.array([[2.576, 2.576], [2.576, 2.576]], dtype=np.float64)
    eval_supp = np.array([[500.0, 500.0], [1.0, 1.0]], dtype=np.float64)
    eval_bundle = _make_bundle(nodes, eval_raw, support=eval_supp)

    by_m0: dict[str, dict[str, dict[str, float]]] = {}
    for m0 in (0.0, 5.0, 20.0):
        calibrator, _, models = _fit_all(train_bundle, m0=m0)
        cal_eval = calibrator.transform(eval_bundle)
        row: dict[str, dict[str, float]] = {}
        for name, model in models.items():
            s_est, s_cold = map(float, model.score(cal_eval))
            row[name] = {"established_s500": s_est, "cold_start_s1": s_cold, "diff": s_est - s_cold}
            if m0 == 0.0:
                assert abs(s_est - s_cold) < 1e-12, f"Expected equality at m0=0 for {name}"
            else:
                assert s_est > s_cold, f"Expected established > cold-start at m0={m0} for {name}"
        by_m0[f"m0={int(m0)}"] = row

    for name in ("calibrated_mean", "fisher", "fisher_brown", "cauchy_cct", "chow_liu_graph", "chow_liu_sym"):
        c0 = by_m0["m0=0"][name]["cold_start_s1"]
        c5 = by_m0["m0=5"][name]["cold_start_s1"]
        c20 = by_m0["m0=20"][name]["cold_start_s1"]
        assert c0 > c5 > c20, f"Expected monotonic shrinkage for {name}: {c0}, {c5}, {c20}"

    c0_ae = by_m0["m0=0"]["masked_autoencoder"]["cold_start_s1"]
    c5_ae = by_m0["m0=5"]["masked_autoencoder"]["cold_start_s1"]
    c20_ae = by_m0["m0=20"]["masked_autoencoder"]["cold_start_s1"]
    assert c0_ae >= c5_ae >= c20_ae, f"Expected non-increasing shrinkage for AE: {c0_ae}, {c5_ae}, {c20_ae}"
    return {"by_m0": by_m0}


def run_probe_6() -> dict[str, Any]:
    """Probe 6: Multi-relation calibration fairness & Chow-Liu root-order sensitivity."""
    # 6A: 2-relation scale mismatch (Rel 0 ~ N(0, 1), Rel 1 ~ N(100, 50^2))
    nodes2 = _make_nodes(
        [
            ("clue_1", "pair", "self_history"),
            ("clue_2", "src", "self_history"),
        ]
    )
    rng = np.random.default_rng(SEED)
    n_half = N_TRAIN // 2
    tr_rel = np.concatenate([np.zeros(n_half, dtype=np.int64), np.ones(n_half, dtype=np.int64)])
    tr_raw = np.vstack(
        [
            rng.normal(0.0, 1.0, size=(n_half, 2)),
            rng.normal(100.0, 50.0, size=(n_half, 2)),
        ]
    )
    cal2, _, models2 = _fit_all(_make_bundle(nodes2, tr_raw, relation_id=tr_rel), m0=5.0)

    n_ev_half = 10_000
    ev_rel = np.concatenate([np.zeros(n_ev_half, dtype=np.int64), np.ones(n_ev_half, dtype=np.int64)])
    ev_raw = np.vstack(
        [
            rng.normal(0.0, 1.0, size=(n_ev_half, 2)),
            rng.normal(100.0, 50.0, size=(n_ev_half, 2)),
        ]
    )
    cal_ev2 = cal2.transform(_make_bundle(nodes2, ev_raw, relation_id=ev_rel))

    top_k = 200  # top 1% of 20,000
    rel_fairness: dict[str, dict[str, float]] = {}
    for name, model in models2.items():
        scores = model.score(cal_ev2)
        top_idx = np.argpartition(scores, -top_k)[-top_k:]
        rel1_share = float(np.mean(ev_rel[top_idx] == 1))
        assert 0.38 <= rel1_share <= 0.62, f"Relation starvation for {name}: rel1_share={rel1_share}"
        rel_fairness[name] = {"rel1_top1pct_share": rel1_share, "rel0_top1pct_share": 1.0 - rel1_share}

    # 6B: Chow-Liu root-order sensitivity (chow_liu_graph) & genuine column-permutation invariance (chow_liu_sym)
    cov_ab = np.array([[1.0, 0.8], [0.8, 1.0]], dtype=np.float64)
    tr_ab = rng.multivariate_normal([0.0, 0.0], cov_ab, size=N_TRAIN)
    cal_ab, _, models_ab = _fit_all(_make_bundle(nodes2, tr_ab), m0=5.0)
    cl_ab: ChowLiuGraphValidator = models_ab["chow_liu_graph"]
    cl_sym_ab = models_ab["chow_liu_sym"]
    ev_asym = cal_ab.transform(_make_bundle(nodes2, np.array([[3.5, 0.0]], dtype=np.float64)))
    s_root_a = float(cl_ab.score_with_roots(ev_asym, ["clue_1"])[0])
    s_root_b = float(cl_ab.score_with_roots(ev_asym, ["clue_2"])[0])

    # Genuine 2-node column permutation: swap (clue_1, clue_2) <-> (clue_2, clue_1) and refit from scratch
    s_orig_2 = float(cl_sym_ab.score(ev_asym)[0])
    perm2_nodes = (nodes2[1], nodes2[0])
    cal_perm2 = EvidenceCalibrator(m0=5.0).fit(_make_bundle(perm2_nodes, tr_ab[:, [1, 0]]))
    cl_sym_perm2 = ChowLiuSymmetricValidator().fit(
        cal_perm2.transform(_make_bundle(perm2_nodes, tr_ab[:, [1, 0]])), seed=SEED
    )
    s_perm_2 = float(cl_sym_perm2.score(cal_perm2.transform(_make_bundle(perm2_nodes, np.array([[0.0, 3.5]], dtype=np.float64))))[0])
    perm2_diff = abs(s_orig_2 - s_perm_2)
    assert perm2_diff < 1e-12, f"chow_liu_sym 2-node permutation invariance failed: {s_orig_2} vs {s_perm_2}"

    # Genuine 3-node chain permutation: node_A -- node_B -- node_C with asymmetric firing (3.5, 0.0, 1.5)
    nodes3 = _make_nodes(
        [
            ("node_A", "pair", "self_history"),
            ("node_B", "src", "self_history"),
            ("node_C", "dst", "self_history"),
        ]
    )
    cov3 = np.array([[1.0, 0.8, 0.64], [0.8, 1.0, 0.8], [0.64, 0.8, 1.0]], dtype=np.float64)
    tr_3 = rng.multivariate_normal([0.0, 0.0, 0.0], cov3, size=N_TRAIN)
    cal_3 = EvidenceCalibrator(m0=5.0).fit(_make_bundle(nodes3, tr_3))
    cl_sym_3 = ChowLiuSymmetricValidator().fit(cal_3.transform(_make_bundle(nodes3, tr_3)), seed=SEED)
    s_orig_3 = float(cl_sym_3.score(cal_3.transform(_make_bundle(nodes3, np.array([[3.5, 0.0, 1.5]], dtype=np.float64))))[0])

    perm_idx = [2, 0, 1]
    perm3_nodes = tuple(nodes3[i] for i in perm_idx)
    cal_perm3 = EvidenceCalibrator(m0=5.0).fit(_make_bundle(perm3_nodes, tr_3[:, perm_idx]))
    cl_sym_perm3 = ChowLiuSymmetricValidator().fit(
        cal_perm3.transform(_make_bundle(perm3_nodes, tr_3[:, perm_idx])), seed=SEED
    )
    s_perm_3 = float(cl_sym_perm3.score(cal_perm3.transform(_make_bundle(perm3_nodes, np.array([[1.5, 3.5, 0.0]], dtype=np.float64))))[0])
    perm3_diff = abs(s_orig_3 - s_perm_3)
    assert perm3_diff < 1e-12, f"chow_liu_sym 3-node permutation invariance failed: {s_orig_3} vs {s_perm_3}"

    return {
        "multi_relation_fairness": rel_fairness,
        "root_sensitivity": {
            "score_root_clue_1": s_root_a,
            "score_root_clue_2": s_root_b,
            "abs_diff": abs(s_root_a - s_root_b),
            "sym_2node_orig": s_orig_2,
            "sym_2node_perm": s_perm_2,
            "sym_2node_perm_diff": perm2_diff,
            "sym_3node_orig": s_orig_3,
            "sym_3node_perm": s_perm_3,
            "sym_3node_perm_diff": perm3_diff,
            "chow_liu_graph": cl_ab.inspect_graph(),
        },
    }


def print_markdown_summary(report: dict[str, Any]) -> None:
    print("\n## Synthetic Probe Comparison Table (All 7 Validators)\n")
    headers = [
        "Validator",
        "P1 Super/Med/Anom",
        "P2 Single->Dup (Ratio)",
        "P3 Redund X / Comp Y (Y-X)",
        "P4A 3-Clue P / 6-Clue Q",
        "P4B Chain AC / Indep AD",
        "P5 Cold s=1 (m0=0/5/20)",
        "P6A Rel1 Top-1% Share",
    ]
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join(["---"] * len(headers)) + " |")

    p1 = report["probe_1"]["results"]
    p2 = report["probe_2"]["results"]
    p3 = report["probe_3"]["results"]
    p4a = report["probe_4"]["subset_3_vs_6"]
    p4b = report["probe_4"]["chain_marginalization"]
    p5 = report["probe_5"]["by_m0"]
    p6a = report["probe_6"]["multi_relation_fairness"]

    for name in VALIDATOR_NAMES:
        c1 = f"{p1[name]['super_normal']:.3f} / {p1[name]['median']:.3f} / {p1[name]['anomalous']:.3f}"
        c2 = f"{p2[name]['single']:.3f} -> {p2[name]['duplicate']:.3f} ({p2[name]['ratio']:.3f}x)"
        c3 = f"{p3[name]['event_x_redundant']:.3f} / {p3[name]['event_y_complementary']:.3f} ({p3[name]['margin_y_minus_x']:+.3f})"
        c4a = f"{p4a[name]['event_p_3clues']:.3f} / {p4a[name]['event_q_6clues']:.3f}"
        c4b = f"{p4b[name]['chain_AC_B_missing']:.3f} / {p4b[name]['indep_AD']:.3f}"
        c5 = f"{p5['m0=0'][name]['cold_start_s1']:.3f} / {p5['m0=5'][name]['cold_start_s1']:.3f} / {p5['m0=20'][name]['cold_start_s1']:.3f}"
        c6a = f"{p6a[name]['rel1_top1pct_share']:.3f}"
        print(f"| `{name}` | {c1} | {c2} | {c3} | {c4a} | {c4b} | {c5} | {c6a} |")

    print("\n### Chow-Liu Learned Graph & Root-Sensitivity Details\n")
    print(f"- Probe 2 graph: `{report['probe_2']['chow_liu_graph']}`")
    print(f"- Probe 3 graph: `{report['probe_3']['chow_liu_graph']}`")
    print(
        f"- Probe 4B graph (induced rho_AC={report['probe_4']['induced_rho_AC']:.4f}): "
        f"`{report['probe_4']['chow_liu_graph']}`"
    )
    rs = report["probe_6"]["root_sensitivity"]
    print(
        f"- Probe 6B root sensitivity (z_A=3.5, z_B=0.0, rho=0.8): "
        f"chow_liu_graph root=clue_1 -> {rs['score_root_clue_1']:.4f}, "
        f"root=clue_2 -> {rs['score_root_clue_2']:.4f}, "
        f"|diff| = {rs['abs_diff']:.4f}; "
        f"chow_liu_sym col-perm 2-node |diff| = {rs['sym_2node_perm_diff']:.1e}, "
        f"3-node chain |diff| = {rs['sym_3node_perm_diff']:.1e}"
    )


def main() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    torch.set_num_threads(1)

    with threadpool_limits(limits=1):
        report = {
            "probe_1": run_probe_1(),
            "probe_2": run_probe_2(),
            "probe_3": run_probe_3(),
            "probe_4": run_probe_4(),
            "probe_5": run_probe_5(),
            "probe_6": run_probe_6(),
        }

    # Verify strict JSON serializability (allow_nan=False).
    _ = dumps_strict_json(report)
    print_markdown_summary(report)
    print("\nALL 6 SYNTHETIC PROBES PASSED")


if __name__ == "__main__":
    main()

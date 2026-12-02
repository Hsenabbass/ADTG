#!/usr/bin/env python3
"""Label-free validator study runner on cached 3-relation CERT evidence (train -> val)."""

from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from validator_calibration import EvidenceCalibrator
from validator_contract import (
    CalibratedEvidence,
    EvidenceBundle,
    EvidenceNodeSpec,
    dumps_strict_json,
    validate_scores,
)
from validator_models import (
    ChowLiuSymmetricValidator,
    MaskedAutoencoderValidator,
    VALIDATOR_REGISTRY,
)


SEED = 42
AE_SEEDS = (42, 43, 44)
RELATIONS = ("file", "logon", "device")


def get_peak_rss_mb() -> float:
    """Return peak process working set in MB on Windows."""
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


def load_cached_bundles(cache_path: Path) -> tuple[EvidenceBundle, EvidenceBundle]:
    with np.load(cache_path, allow_pickle=False) as z:
        nodes = tuple(
            EvidenceNodeSpec(str(eid), str(sc), str(rf))
            for eid, sc, rf in zip(z["node_ids"], z["node_scopes"], z["node_refs"], strict=True)
        )
        tr_t = z["train_time"]
        train_bundle = EvidenceBundle.create(
            nodes=nodes,
            event_idx=np.arange(tr_t.size, dtype=np.int64),
            timestamp=tr_t,
            relation_id=z["train_relation"],
            raw_value=z["train_raw"].astype(np.float64),
            availability=z["train_avail"],
            earliest_usable_time=np.broadcast_to(tr_t[:, None], (tr_t.size, len(nodes))),
            support=z["train_support"].astype(np.float64),
        )
        va_t = z["val_time"]
        val_bundle = EvidenceBundle.create(
            nodes=nodes,
            event_idx=np.arange(va_t.size, dtype=np.int64),
            timestamp=va_t,
            relation_id=z["val_relation"],
            raw_value=z["val_raw"].astype(np.float64),
            availability=z["val_avail"],
            earliest_usable_time=np.broadcast_to(va_t[:, None], (va_t.size, len(nodes))),
            support=z["val_support"].astype(np.float64),
        )
    return train_bundle, val_bundle


def save_arm_scores(
    scores_dir: Path,
    arm: str,
    scores: np.ndarray,
    n_val: int,
    fit_sec: float,
    score_sec: float,
    zero_ev: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    validated = validate_scores(scores, n_val)
    out_path = scores_dir / f"{arm}.npz"
    np.savez(out_path, scores=validated)
    rec: dict[str, Any] = {
        "arm": arm,
        "fit_seconds": round(float(fit_sec), 4),
        "score_seconds": round(float(score_sec), 4),
        "latency_ms_per_1k": round(float(score_sec) * 1000.0 / (n_val / 1000.0), 4),
        "zero_evidence_count": int(zero_ev),
        "peak_rss_mb": round(get_peak_rss_mb(), 2),
        "score_sha256": hash_file(out_path),
    }
    if extra:
        rec.update(extra)
    print(
        f"[{arm}] fit={fit_sec:.2f}s score={score_sec:.2f}s ({rec['latency_ms_per_1k']:.3f} ms/1k) rss={rec['peak_rss_mb']:.1f}MB",
        flush=True,
    )
    return rec


def empirical_probit_corr(cal: CalibratedEvidence) -> dict[str, Any]:
    """Compute 8x8 pairwise Pearson correlation on train probit z over jointly available pairs."""
    ids = list(cal.evidence_ids)
    m = len(ids)

    def _corr_for_mask(row_mask: np.ndarray) -> list[list[float]]:
        av = cal.availability[row_mask]
        z = np.where(av, cal.z[row_mask], 0.0)
        mat = np.eye(m, dtype=np.float64)
        for i in range(m):
            for j in range(i + 1, m):
                joint = av[:, i] & av[:, j]
                if int(np.sum(joint)) < 30:
                    r = 0.0
                else:
                    zi = z[joint, i]
                    zj = z[joint, j]
                    zi_c = zi - float(np.mean(zi))
                    zj_c = zj - float(np.mean(zj))
                    denom = float(np.sqrt(np.dot(zi_c, zi_c) * np.dot(zj_c, zj_c)))
                    r = float(np.dot(zi_c, zj_c) / denom) if denom > 1e-12 else 0.0
                mat[i, j] = mat[j, i] = round(r, 6)
        return mat.tolist()

    out: dict[str, Any] = {
        "evidence_ids": ids,
        "global": _corr_for_mask(np.ones(cal.n_events, dtype=bool)),
        "by_relation": {},
    }
    for r_id, r_name in enumerate(RELATIONS):
        out["by_relation"][r_name] = _corr_for_mask(cal.relation_id == r_id)
    return out


def run_no_validator_floors(
    train_b: EvidenceBundle,
    val_b: EvidenceBundle,
    scores_dir: Path,
    prefix: str = "",
) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    n_val = val_b.n_events
    tr_av = train_b.availability
    va_av = val_b.availability
    va_zero = int(np.sum(~np.any(va_av, axis=1)))

    # 8 single_clue_* standalone runs (only for main 8-clue run, not duplicate prefix)
    if not prefix:
        for j, node in enumerate(train_b.nodes):
            t0 = time.perf_counter()
            tr_vals = train_b.raw_value[tr_av[:, j], j]
            sentinel = float(np.min(tr_vals) - 1.0) if tr_vals.size > 0 else -1.0
            fit_sec = time.perf_counter() - t0

            t1 = time.perf_counter()
            sc = np.where(va_av[:, j], val_b.raw_value[:, j], sentinel)
            score_sec = time.perf_counter() - t1
            arm = f"single_clue_{node.evidence_id}"
            meta[arm] = save_arm_scores(
                scores_dir, arm, sc, n_val, fit_sec, score_sec, int(np.sum(~va_av[:, j]))
            )

    # no_val_raw_sum
    t1 = time.perf_counter()
    raw_sum = np.sum(np.where(va_av, val_b.raw_value, 0.0), axis=1)
    score_sec = time.perf_counter() - t1
    arm_sum = f"{prefix}no_val_raw_sum"
    meta[arm_sum] = save_arm_scores(scores_dir, arm_sum, raw_sum, n_val, 0.0, score_sec, va_zero)

    # no_val_global_z_mean
    t0 = time.perf_counter()
    means = np.zeros(train_b.n_nodes, dtype=np.float64)
    stds = np.ones(train_b.n_nodes, dtype=np.float64)
    for j in range(train_b.n_nodes):
        vals = train_b.raw_value[tr_av[:, j], j]
        if vals.size > 0:
            means[j] = float(np.mean(vals))
            sd = float(np.std(vals))
            stds[j] = sd if sd > 1e-12 else 1.0
    fit_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    z_glob = np.where(va_av, (val_b.raw_value - means) / stds, 0.0)
    cnts = np.sum(va_av, axis=1)
    z_mean = np.where(cnts > 0, np.sum(z_glob, axis=1) / np.maximum(cnts, 1), 0.0)
    score_sec = time.perf_counter() - t1
    arm_zm = f"{prefix}no_val_global_z_mean"
    meta[arm_zm] = save_arm_scores(scores_dir, arm_zm, z_mean, n_val, fit_sec, score_sec, va_zero)
    return meta


def run_analytic_validator(
    arm: str,
    model: Any,
    cal_train: CalibratedEvidence,
    cal_val: CalibratedEvidence,
    scores_dir: Path,
    seed: int = SEED,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    model.fit(cal_train, seed=seed)
    fit_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    sc = model.score(cal_val)
    score_sec = time.perf_counter() - t1

    extra: dict[str, Any] = {}
    if hasattr(model, "inspect_graph"):
        extra["graph"] = model.inspect_graph()
    return save_arm_scores(
        scores_dir,
        arm,
        sc,
        cal_val.n_events,
        fit_sec,
        score_sec,
        model.last_zero_evidence_count,
        extra=extra,
    )


def _build_dup_bundles(
    train_b: EvidenceBundle, val_b: EvidenceBundle
) -> tuple[EvidenceBundle, EvidenceBundle]:
    dup_node = EvidenceNodeSpec("pair_novelty_dup", "pair", "self_history")
    dup_nodes = (*train_b.nodes, dup_node)
    train_dup = EvidenceBundle.create(
        nodes=dup_nodes,
        event_idx=train_b.event_idx,
        timestamp=train_b.timestamp,
        relation_id=train_b.relation_id,
        raw_value=np.column_stack((train_b.raw_value, train_b.raw_value[:, 0])),
        availability=np.column_stack((train_b.availability, train_b.availability[:, 0])),
        earliest_usable_time=np.column_stack(
            (train_b.earliest_usable_time, train_b.earliest_usable_time[:, 0])
        ),
        support=np.column_stack((train_b.support, train_b.support[:, 0])),
    )
    val_dup = EvidenceBundle.create(
        nodes=dup_nodes,
        event_idx=val_b.event_idx,
        timestamp=val_b.timestamp,
        relation_id=val_b.relation_id,
        raw_value=np.column_stack((val_b.raw_value, val_b.raw_value[:, 0])),
        availability=np.column_stack((val_b.availability, val_b.availability[:, 0])),
        earliest_usable_time=np.column_stack(
            (val_b.earliest_usable_time, val_b.earliest_usable_time[:, 0])
        ),
        support=np.column_stack((val_b.support, val_b.support[:, 0])),
    )
    return train_dup, val_dup


def run_only_rho_max(
    train_b: EvidenceBundle,
    val_b: EvidenceBundle,
    out_dir: Path,
    scores_dir: Path,
    started: float,
) -> None:
    meta_path = out_dir / "run_metadata.json"
    existing_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    new_arms: dict[str, Any] = {}

    t_cal0 = time.perf_counter()
    cal_5 = EvidenceCalibrator(m0=5.0).fit(train_b)
    cal_fit_sec = time.perf_counter() - t_cal0
    cal_tr5 = cal_5.transform(train_b)
    t_tr_va0 = time.perf_counter()
    cal_va5 = cal_5.transform(val_b)
    cal_transform_val_sec = time.perf_counter() - t_tr_va0
    cal_transform_val_ms_per_1k = cal_transform_val_sec * 1000.0 / (val_b.n_events / 1000.0)
    print(
        f"[Stage A cal_5.transform(val)] {cal_transform_val_sec:.2f}s ({cal_transform_val_ms_per_1k:.3f} ms/1k)",
        flush=True,
    )

    for rho, tag in ((0.80, "80"), (0.85, "85"), (0.90, "90")):
        arm_g = f"chow_liu_sym_rho{tag}"
        new_arms[arm_g] = run_analytic_validator(
            arm_g,
            ChowLiuSymmetricValidator(rho_max=rho, mi_threshold=0.005, per_relation=False),
            cal_tr5,
            cal_va5,
            scores_dir,
        )
        arm_p = f"chow_liu_sym_per_rel_prune02_rho{tag}"
        new_arms[arm_p] = run_analytic_validator(
            arm_p,
            ChowLiuSymmetricValidator(rho_max=rho, mi_threshold=0.02, per_relation=True),
            cal_tr5,
            cal_va5,
            scores_dir,
        )

    del cal_tr5, cal_va5
    gc.collect()

    # m0 = 0.0 cold-start stability at rho_max = 0.85
    cal_0 = EvidenceCalibrator(m0=0.0).fit(train_b)
    cal_tr0 = cal_0.transform(train_b)
    cal_va0 = cal_0.transform(val_b)
    new_arms["chow_liu_sym_rho85_m0_0"] = run_analytic_validator(
        "chow_liu_sym_rho85_m0_0",
        ChowLiuSymmetricValidator(rho_max=0.85, mi_threshold=0.005, per_relation=False),
        cal_tr0,
        cal_va0,
        scores_dir,
    )
    new_arms["chow_liu_sym_per_rel_prune02_rho85_m0_0"] = run_analytic_validator(
        "chow_liu_sym_per_rel_prune02_rho85_m0_0",
        ChowLiuSymmetricValidator(rho_max=0.85, mi_threshold=0.02, per_relation=True),
        cal_tr0,
        cal_va0,
        scores_dir,
    )
    del cal_tr0, cal_va0
    gc.collect()

    # Real-CERT duplicate-evidence stress test at rho_max = 0.85 (m0 = 5.0)
    train_dup, val_dup = _build_dup_bundles(train_b, val_b)
    cal_d = EvidenceCalibrator(m0=5.0).fit(train_dup)
    cal_tr_d = cal_d.transform(train_dup)
    cal_va_d = cal_d.transform(val_dup)
    new_arms["dup_chow_liu_sym_rho85"] = run_analytic_validator(
        "dup_chow_liu_sym_rho85",
        ChowLiuSymmetricValidator(rho_max=0.85, mi_threshold=0.005, per_relation=False),
        cal_tr_d,
        cal_va_d,
        scores_dir,
    )
    new_arms["dup_chow_liu_sym_per_rel_prune02_rho85"] = run_analytic_validator(
        "dup_chow_liu_sym_per_rel_prune02_rho85",
        ChowLiuSymmetricValidator(rho_max=0.85, mi_threshold=0.02, per_relation=True),
        cal_tr_d,
        cal_va_d,
        scores_dir,
    )

    existing_meta["calibrator_m0_default_fit_seconds"] = round(cal_fit_sec, 4)
    existing_meta["cal_transform_val_seconds"] = round(cal_transform_val_sec, 4)
    existing_meta["cal_transform_val_ms_per_1k"] = round(cal_transform_val_ms_per_1k, 4)
    existing_meta["arms"].update(new_arms)
    existing_meta["rho_max_diagnostic_wall_seconds"] = round(time.perf_counter() - started, 3)
    meta_path.write_text(dumps_strict_json(existing_meta), encoding="utf-8")
    (out_dir / "run_rho_max.done.json").write_text(
        dumps_strict_json({"status": "ok", "n_new_arms": len(new_arms)}), encoding="utf-8"
    )
    print(f"rho_max diagnostic complete: {len(new_arms)} arms", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only-rho-max", action="store_true", help="Run only the 10-arm rho_max diagnostic")
    args = parser.parse_args()

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    torch.set_num_threads(1)

    started = time.perf_counter()
    out_dir = Path("local_outputs/validator_2_3")
    scores_dir = out_dir / "scores"
    scores_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "evidence_cache.npz"

    with threadpool_limits(limits=1):
        train_b, val_b = load_cached_bundles(cache_path)
        if args.only_rho_max:
            run_only_rho_max(train_b, val_b, out_dir, scores_dir, started)
            return

        all_meta: dict[str, Any] = {}

        # Block A: No-validator floor controls
        all_meta.update(run_no_validator_floors(train_b, val_b, scores_dir, prefix=""))

        # Block B: Main 8-arm validator ladder + pruning ablations (m0 = 5.0)
        t_cal0 = time.perf_counter()
        cal_5 = EvidenceCalibrator(m0=5.0).fit(train_b)
        cal_fit_sec = time.perf_counter() - t_cal0
        cal_tr5 = cal_5.transform(train_b)
        t_tr_va0 = time.perf_counter()
        cal_va5 = cal_5.transform(val_b)
        cal_transform_val_sec = time.perf_counter() - t_tr_va0
        cal_transform_val_ms_per_1k = cal_transform_val_sec * 1000.0 / (val_b.n_events / 1000.0)

        train_corr = empirical_probit_corr(cal_tr5)

        for arm in (
            "calibrated_mean",
            "fisher",
            "fisher_brown",
            "cauchy_cct",
            "chow_liu_graph",
            "chow_liu_sym",
            "chow_liu_sym_per_rel",
        ):
            all_meta[arm] = run_analytic_validator(
                arm, VALIDATOR_REGISTRY[arm](), cal_tr5, cal_va5, scores_dir
            )

        # Pruning ablations (mi_threshold = 0.02)
        all_meta["chow_liu_sym_prune02"] = run_analytic_validator(
            "chow_liu_sym_prune02",
            ChowLiuSymmetricValidator(mi_threshold=0.02, per_relation=False),
            cal_tr5,
            cal_va5,
            scores_dir,
        )
        all_meta["chow_liu_sym_per_rel_prune02"] = run_analytic_validator(
            "chow_liu_sym_per_rel_prune02",
            ChowLiuSymmetricValidator(mi_threshold=0.02, per_relation=True),
            cal_tr5,
            cal_va5,
            scores_dir,
        )

        # Masked Autoencoder: 3-config check on seed=42 (unlabeled 15% train-tail loss selection)
        ae_configs = [
            {"id": "cfg1_h4_m20", "hidden_dim": 4, "mask_prob": 0.20},
            {"id": "cfg2_h6_m25", "hidden_dim": 6, "mask_prob": 0.25},
            {"id": "cfg3_h4_m35", "hidden_dim": 4, "mask_prob": 0.35},
        ]
        ae_search: list[dict[str, Any]] = []
        best_cfg: dict[str, Any] | None = None
        best_model: MaskedAutoencoderValidator | None = None
        best_fit_sec = 0.0

        for cfg in ae_configs:
            t0 = time.perf_counter()
            m_ae = MaskedAutoencoderValidator(
                max_epochs=20,
                batch_size=2048,
                hidden_dim=cfg["hidden_dim"],
                mask_prob=cfg["mask_prob"],
            )
            m_ae.fit(cal_tr5, seed=SEED)
            f_sec = time.perf_counter() - t0
            rec = {
                "id": cfg["id"],
                "hidden_dim": cfg["hidden_dim"],
                "mask_prob": cfg["mask_prob"],
                "unlabeled_val_loss": round(m_ae.best_val_loss, 6),
                "fit_seconds": round(f_sec, 3),
            }
            ae_search.append(rec)
            print(f"[AE search {cfg['id']}] unlabeled_val_loss={m_ae.best_val_loss:.6f} ({f_sec:.1f}s)", flush=True)
            if best_model is None or m_ae.best_val_loss < best_model.best_val_loss:
                best_model = m_ae
                best_cfg = cfg
                best_fit_sec = f_sec

        assert best_model is not None and best_cfg is not None
        t1 = time.perf_counter()
        sc42 = best_model.score(cal_va5)
        s42_sec = time.perf_counter() - t1
        all_meta["masked_autoencoder_seed42"] = save_arm_scores(
            scores_dir,
            "masked_autoencoder_seed42",
            sc42,
            cal_va5.n_events,
            best_fit_sec,
            s42_sec,
            best_model.last_zero_evidence_count,
            extra={"config": best_cfg, "unlabeled_val_loss": round(best_model.best_val_loss, 6)},
        )

        for s_val in AE_SEEDS[1:]:
            t0 = time.perf_counter()
            m_s = MaskedAutoencoderValidator(
                max_epochs=20,
                batch_size=2048,
                hidden_dim=best_cfg["hidden_dim"],
                mask_prob=best_cfg["mask_prob"],
            )
            m_s.fit(cal_tr5, seed=s_val)
            f_sec = time.perf_counter() - t0
            t1 = time.perf_counter()
            sc_s = m_s.score(cal_va5)
            s_sec = time.perf_counter() - t1
            arm_s = f"masked_autoencoder_seed{s_val}"
            all_meta[arm_s] = save_arm_scores(
                scores_dir,
                arm_s,
                sc_s,
                cal_va5.n_events,
                f_sec,
                s_sec,
                m_s.last_zero_evidence_count,
                extra={"config": best_cfg, "unlabeled_val_loss": round(m_s.best_val_loss, 6)},
            )

        del cal_tr5, cal_va5
        gc.collect()

        # Block C: Support shrinkage sensitivity (m0 = 0.0 and m0 = 20.0)
        for m0_val in (0.0, 20.0):
            tag = f"m0_{int(m0_val)}"
            c_m = EvidenceCalibrator(m0=m0_val).fit(train_b)
            c_tr = c_m.transform(train_b)
            c_va = c_m.transform(val_b)
            for base_arm in (
                "calibrated_mean",
                "fisher",
                "fisher_brown",
                "cauchy_cct",
                "chow_liu_sym",
                "chow_liu_sym_per_rel",
            ):
                arm_name = f"{base_arm}_{tag}"
                all_meta[arm_name] = run_analytic_validator(
                    arm_name, VALIDATOR_REGISTRY[base_arm](), c_tr, c_va, scores_dir
                )
            del c_tr, c_va
            gc.collect()

        # Block D: Real-CERT duplicate-evidence stress test (duplicate pair_novelty -> 9 nodes)
        dup_node = EvidenceNodeSpec("pair_novelty_dup", "pair", "self_history")
        dup_nodes = (*train_b.nodes, dup_node)
        train_dup = EvidenceBundle.create(
            nodes=dup_nodes,
            event_idx=train_b.event_idx,
            timestamp=train_b.timestamp,
            relation_id=train_b.relation_id,
            raw_value=np.column_stack((train_b.raw_value, train_b.raw_value[:, 0])),
            availability=np.column_stack((train_b.availability, train_b.availability[:, 0])),
            earliest_usable_time=np.column_stack(
                (train_b.earliest_usable_time, train_b.earliest_usable_time[:, 0])
            ),
            support=np.column_stack((train_b.support, train_b.support[:, 0])),
        )
        val_dup = EvidenceBundle.create(
            nodes=dup_nodes,
            event_idx=val_b.event_idx,
            timestamp=val_b.timestamp,
            relation_id=val_b.relation_id,
            raw_value=np.column_stack((val_b.raw_value, val_b.raw_value[:, 0])),
            availability=np.column_stack((val_b.availability, val_b.availability[:, 0])),
            earliest_usable_time=np.column_stack(
                (val_b.earliest_usable_time, val_b.earliest_usable_time[:, 0])
            ),
            support=np.column_stack((val_b.support, val_b.support[:, 0])),
        )
        all_meta.update(run_no_validator_floors(train_dup, val_dup, scores_dir, prefix="dup_"))

        cal_d = EvidenceCalibrator(m0=5.0).fit(train_dup)
        cal_tr_d = cal_d.transform(train_dup)
        cal_va_d = cal_d.transform(val_dup)
        for base_arm in (
            "calibrated_mean",
            "fisher",
            "fisher_brown",
            "cauchy_cct",
            "chow_liu_sym",
            "chow_liu_sym_per_rel",
        ):
            arm_name = f"dup_{base_arm}"
            all_meta[arm_name] = run_analytic_validator(
                arm_name, VALIDATOR_REGISTRY[base_arm](), cal_tr_d, cal_va_d, scores_dir
            )

        metadata = {
            "calibrator_m0_default_fit_seconds": round(cal_fit_sec, 4),
            "cal_transform_val_seconds": round(cal_transform_val_sec, 4),
            "cal_transform_val_ms_per_1k": round(cal_transform_val_ms_per_1k, 4),
            "train_probit_correlation": train_corr,
            "ae_config_search": ae_search,
            "ae_selected_config": best_cfg,
            "arms": all_meta,
            "total_wall_seconds": round(time.perf_counter() - started, 3),
            "peak_rss_mb": round(get_peak_rss_mb(), 2),
        }
        (out_dir / "run_metadata.json").write_text(dumps_strict_json(metadata), encoding="utf-8")
        (out_dir / "run.done.json").write_text(
            dumps_strict_json({"status": "ok", "n_arms": len(all_meta), "wall_seconds": metadata["total_wall_seconds"]}),
            encoding="utf-8",
        )
        print(f"Study run complete: {len(all_meta)} arms in {metadata['total_wall_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

"""Benchmark and tune RS-Mem-CTDG v3 (R-on) apples-to-apples on teammate 200K development splits."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score

from src.eval.study import run_study
from src.eval.study_adapters import ADAPTERS
from src.eval.study_splits import load_study_annotations, load_study_frames
from src.models.base import RELATION_DEVICE_EVENT, RELATION_SESSION_EVENT
from src.models.relation_forecast import Postings, RelationMix, joint_forecast_score

PREPARED_ROOT = Path("local_data/prepared_m4_41_v2")
OUT_ROOT = Path("local_outputs/rs_mem_ctdg_bench")
VERIF_DIR = Path("verification/issue38_rs_mem_ctdg")

ACTION_NAMES = {0: "Logon", 1: "Logoff", 2: "Connect", 3: "Disconnect"}
BUDGETS = (50, 100, 200, 250)

SPLIT_TO_ORIGIN = {
    "overnight_1_200k": 1,
    "overnight_2_200k": 2,
    "overnight_3_200k": 3,
    "overnight_4_200k": 4,
}


def _extract_incidents(ann_series: pd.Series) -> set[str]:
    incs: set[str] = set()
    for val in ann_series:
        if isinstance(val, (list, tuple, np.ndarray)):
            incs.update(str(x) for x in val if str(x))
        elif pd.notna(val) and str(val):
            incs.update(x for x in str(val).split(",") if x)
    return incs


def _daily_budget_metrics(
    val_df: pd.DataFrame, ann_df: pd.DataFrame, scores: np.ndarray, budgets: tuple[int, ...] = BUDGETS
) -> tuple[dict[int, dict[str, Any]], dict[int, set[int]]]:
    table = pd.DataFrame({
        "event_idx": val_df["event_idx"].to_numpy(),
        "day": pd.to_datetime(val_df["timestamp"], utc=True).dt.strftime("%Y-%m-%d").to_numpy(),
        "action_id": val_df["action_id"].to_numpy(),
        "label": ann_df["label"].to_numpy(),
        "incident_ids": ann_df["incident_ids"].to_numpy(),
        "value": scores,
    })
    pos_mask = table["label"] == 1
    total_pos = int(pos_mask.sum())
    avail_incs = _extract_incidents(table.loc[pos_mask, "incident_ids"])

    day_groups = [
        grp.sort_values(["value", "event_idx"], ascending=[False, True])
        for _, grp in table.groupby("day", sort=True)
    ]

    results: dict[int, dict[str, Any]] = {}
    hit_sets: dict[int, set[int]] = {}
    for budget in budgets:
        selected = pd.concat([grp.head(budget) for grp in day_groups], ignore_index=True)
        sel_pos = selected[selected["label"] == 1]
        hit_sets[budget] = set(int(x) for x in sel_pos["event_idx"].to_numpy())
        action_counts = {
            name: int((sel_pos["action_id"] == act_id).sum())
            for act_id, name in ACTION_NAMES.items()
        }
        incs_reached = len(_extract_incidents(sel_pos["incident_ids"]))
        results[budget] = {
            "budget": budget,
            "alerts": len(selected),
            "hits": len(sel_pos),
            "positives": total_pos,
            "recall": len(sel_pos) / total_pos if total_pos > 0 else 0.0,
            "incidents_reached": incs_reached,
            "available_incidents": len(avail_incs),
            **action_counts,
        }
    return results, hit_sets


def _per_rel_ap(y_true: np.ndarray, scores: np.ndarray, rel_arr: np.ndarray) -> tuple[float | None, float | None]:
    sess_m = rel_arr == RELATION_SESSION_EVENT
    dev_m = rel_arr == RELATION_DEVICE_EVENT
    s_ap = float(average_precision_score(y_true[sess_m], scores[sess_m])) if y_true[sess_m].sum() > 0 else None
    d_ap = float(average_precision_score(y_true[dev_m], scores[dev_m])) if y_true[dev_m].sum() > 0 else None
    return s_ap, d_ap


def _run_candidate(
    split: str,
    name: str,
    model: str,
    variant: str,
    checkpoints: list[int],
    settings: dict[str, Any],
    seed: int = 42,
) -> dict[str, Any]:
    out_dir = OUT_ROOT / split / f"{name}_ep{checkpoints[-1]}_s{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    plan = {
        "dataset": "full",
        "split": split,
        "mode": "validation",
        "threads": 4,
        "batch_targets": 256,
        "limits": {"seconds": 2400, "memory_mib": 6000, "new_disk_mib": 1024, "free_disk_mib": 2048},
        "study_seconds": 14400,
        "trial_seconds": 7200,
        "max_attempts": 10,
        "attempts_per_job": 1,
        "candidates": [
            {
                "name": name,
                "model": model,
                "variant": variant,
                "checkpoints": checkpoints,
                "seeds": [seed],
                "settings": settings,
            }
        ],
        "pairs": [],
    }
    summary = run_study(PREPARED_ROOT, out_dir, plan)
    if not summary["complete"]:
        raise RuntimeError(f"Study failed for {name} on {split}: {summary['jobs']}")
    return {"out_dir": out_dir, "summary": summary}


def _evaluate_v3_run(
    split: str,
    name: str,
    out_dir: Path,
    summary: dict[str, Any],
    frames: dict[str, pd.DataFrame],
    ann_df: pd.DataFrame,
    *,
    also_emp_tail: bool = True,
    with_joint_rm: bool = False,
    explain_final: bool = True,
) -> list[dict[str, Any]]:
    val_df = frames["val"]
    y_true = ann_df["label"].to_numpy()
    rel_arr = val_df["relation_id"].to_numpy()

    fit_job = [j for j in summary["jobs"].values() if j["stage"] == "fit"][0]
    score_jobs = sorted([j for j in summary["jobs"].values() if j["stage"] == "score"], key=lambda x: int(x["step"]))
    fit_attempt_dir = out_dir / fit_job["attempt"]
    worker_fit = json.loads((fit_attempt_dir / "worker_result.json").read_text())
    fit_seconds = float(worker_fit.get("seconds", {}).get("fit_save", 0.0))
    fit_rss = float(worker_fit.get("resources", {}).get("sampled_peak_process_ram_mb", 0.0))
    cross_audit = worker_fit.get("cross_audit", {})
    provenance = json.loads((out_dir / "study.json").read_text())["execution"]["provenance"]

    # Fit RelationMix once per split if requested
    rm_train_tail = rm_val_tail = None
    if with_joint_rm:
        print(f"  Fitting RelationMix on {split}...", flush=True)
        rm = RelationMix.fit(frames["warmup"], frames["train"], scope="pair")
        posts = Postings(pd.concat([frames["warmup"], frames["train"], val_df], ignore_index=True), rm.vocabulary)
        rm_train_tail = rm.statistics(posts, frames["train"])["tail"].to_numpy(dtype=np.float64)
        rm_val_tail = rm.statistics(posts, val_df)["tail"].to_numpy(dtype=np.float64)
        print(f"  RelationMix ready on {split}.", flush=True)

    records: list[dict[str, Any]] = []
    max_step = max(int(sj["step"]) for sj in score_jobs)

    for sj in score_jobs:
        step = int(sj["step"])
        attempt_dir = out_dir / sj["attempt"]
        pred_df = pd.read_parquet(attempt_dir / "predictions.parquet")
        scores_rz = pred_df["score"].to_numpy(dtype=np.float64)
        worker_score = json.loads((attempt_dir / "worker_result.json").read_text())
        score_seconds = float(worker_score.get("seconds", {}).get("score", 0.0))
        score_rss = float(worker_score.get("resources", {}).get("sampled_peak_process_ram_mb", 0.0))

        def _make_rec(rec_name: str, sc: np.ndarray, exp_aud: dict[str, Any] | None) -> dict[str, Any]:
            ap = float(average_precision_score(y_true, sc))
            auroc = float(roc_auc_score(y_true, sc))
            s_ap, d_ap = _per_rel_ap(y_true, sc, rel_arr)
            b_met, h_sets = _daily_budget_metrics(val_df, ann_df, sc)
            return {
                "split": split,
                "name": rec_name,
                "model": "rs_mem_ctdg",
                "step": step,
                "ap": ap,
                "session_ap": s_ap,
                "device_ap": d_ap,
                "auroc": auroc,
                "fit_seconds": fit_seconds,
                "score_seconds": score_seconds,
                "peak_rss_mib": max(fit_rss, score_rss),
                "cross_audit": cross_audit,
                "expert_audit": exp_aud,
                "budgets": b_met,
                "hit_sets": {str(b): sorted(s) for b, s in h_sets.items()},
            }

        # Replay checkpoint if we need emp_tail, joint_rm (fit-window calibration), or expert_audit
        need_replay = also_emp_tail or with_joint_rm or (explain_final and step == max_step)
        exp_audit_rz = None
        if need_replay:
            print(f"  Replaying step={step} for emp_tail/explain/RelationMix...", flush=True)
            ckpt_path = fit_attempt_dir / fit_job["checkpoints"][str(step)]
            det = ADAPTERS["rs_mem_ctdg"].restore({}, ckpt_path, frames, provenance, None)
            det.reset_state()
            det.update_state(frames["warmup"])
            train_sc_rz = tr_exp_df = None
            if with_joint_rm:
                train_sc_rz, tr_exp = det.score_and_explain(frames["train"])
                tr_exp_df = pd.DataFrame(tr_exp)
            else:
                det.update_state(frames["train"])
            val_sc_check, explanations = det.score_and_explain(val_df)
            np.testing.assert_allclose(val_sc_check, scores_rz, atol=1e-4)

            exp_df = pd.DataFrame(explanations)
            if explain_final and step == max_step:
                dom = exp_df[["w_struct", "w_temp", "w_burst", "w_cross"]].idxmax(axis=1).value_counts(normalize=True).to_dict()
                pos_mask = y_true == 1
                pos_dom = exp_df.loc[pos_mask, ["w_struct", "w_temp", "w_burst", "w_cross"]].idxmax(axis=1).value_counts(normalize=True).to_dict()
                exp_audit_rz = {
                    "mean_raw_experts": {c: float(exp_df[c].mean()) for c in ("E_struct", "E_temp", "E_burst", "E_cross")},
                    "mean_cal_experts": {c: float(exp_df[c].mean()) for c in ("z_struct", "z_temp", "z_burst", "z_cross")},
                    "all_dominance": {k: float(v) for k, v in dom.items()},
                    "positive_dominance": {k: float(v) for k, v in pos_dom.items()},
                }
            records.append(_make_rec(name, scores_rz, exp_audit_rz))

            if with_joint_rm:
                j_sc = joint_forecast_score(expit(scores_rz), rm_val_tail, expit(train_sc_rz), rm_train_tail)
                records.append(_make_rec(f"{name}+RelationMix", j_sc, None))

            if also_emp_tail:
                # Re-score using stored 512-quantile empirical upper-tail calibration (zero retraining)
                raw_exp_val = exp_df[["E_struct", "E_temp", "E_burst", "E_cross"]].to_numpy(dtype=np.float64)
                ho_val = exp_df["has_other"].to_numpy(dtype=np.float64)
                scores_et, z_et, probs_et = det._calibrate_scores(
                    scores_rz, raw_exp_val, rel_arr, ho_val, cal_mode="emp_tail"
                )
                et_name = name.replace("robust_z", "emp_tail") if "robust_z" in name else f"{name}_emp_tail"
                exp_audit_et = None
                if explain_final and step == max_step:
                    p_df = pd.DataFrame(probs_et, columns=["w_struct", "w_temp", "w_burst", "w_cross"])
                    dom_et = p_df.idxmax(axis=1).value_counts(normalize=True).to_dict()
                    pos_dom_et = p_df.loc[y_true == 1].idxmax(axis=1).value_counts(normalize=True).to_dict()
                    exp_audit_et = {
                        "mean_cal_experts": {c: float(z_et[:, idx].mean()) for idx, c in enumerate(("z_struct", "z_temp", "z_burst", "z_cross"))},
                        "all_dominance": {k: float(v) for k, v in dom_et.items()},
                        "positive_dominance": {k: float(v) for k, v in pos_dom_et.items()},
                    }
                records.append(_make_rec(et_name, scores_et, exp_audit_et))

                if with_joint_rm and tr_exp_df is not None:
                    train_sc_et, _, _ = det._calibrate_scores(
                        train_sc_rz,
                        tr_exp_df[["E_struct", "E_temp", "E_burst", "E_cross"]].to_numpy(dtype=np.float64),
                        frames["train"]["relation_id"].to_numpy(),
                        tr_exp_df["has_other"].to_numpy(dtype=np.float64),
                        cal_mode="emp_tail",
                    )
                    j_et = joint_forecast_score(expit(scores_et), rm_val_tail, expit(train_sc_et), rm_train_tail)
                    records.append(_make_rec(f"{et_name}+RelationMix", j_et, None))

            del det, exp_df
            gc.collect()
        else:
            records.append(_make_rec(name, scores_rz, None))

    return records


def _load_teammate_anchors(split: str) -> list[dict[str, Any]]:
    origin = SPLIT_TO_ORIGIN.get(split)
    csv_path = Path("verification/issue38_overnight/all_models.csv")
    if origin is None or not csv_path.exists():
        return []
    df = pd.read_csv(csv_path)
    sub = df[
        (df["origin"] == origin)
        & (df["size"] == 200)
        & (df["seed"] == 42)
        & (df["step"].isin([5, 10]))
        & (df["model"].isin(["base", "peer_exercise", "base+joint/joint", "peer_exercise+joint/joint"]))
    ]
    return sub.to_dict(orient="records")


def _aggregate_all_artifacts() -> None:
    """Aggregate all JSON/CSV verification artifacts into verification/issue38_rs_mem_ctdg/."""
    records: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, int]] = set()
    for p in sorted(VERIF_DIR.glob("*_results.json")):
        for rec in json.loads(p.read_text()):
            key = (rec["split"], rec["name"], int(rec["step"]))
            if key in seen_keys:
                if rec.get("expert_audit") is not None:
                    records = [r for r in records if (r["split"], r["name"], int(r["step"])) != key]
                    records.append(rec)
            else:
                seen_keys.add(key)
                records.append(rec)

    anchors = {s: _load_teammate_anchors(s) for s in SPLIT_TO_ORIGIN}

    daily_rows = []
    action_rows = []
    for rec in records:
        for b_str, b_data in sorted(rec["budgets"].items(), key=lambda kv: int(kv[0])):
            daily_rows.append({
                "split": rec["split"],
                "model": rec["name"],
                "step": rec["step"],
                "budget": int(b_str),
                "alerts": b_data["alerts"],
                "hits": b_data["hits"],
                "positives": b_data["positives"],
                "recall": round(b_data["recall"], 6),
                "incidents_reached": b_data["incidents_reached"],
                "available_incidents": b_data["available_incidents"],
                "ap": round(rec["ap"], 6),
                "session_ap": round(rec["session_ap"], 6) if rec.get("session_ap") is not None else None,
                "device_ap": round(rec["device_ap"], 6) if rec.get("device_ap") is not None else None,
                "auroc": round(rec["auroc"], 6),
                "fit_seconds": round(rec["fit_seconds"], 2),
                "score_seconds": round(rec["score_seconds"], 2),
                "peak_rss_mib": round(rec["peak_rss_mib"], 2),
            })
            if int(b_str) in (50, 100, 250):
                action_rows.append({
                    "split": rec["split"],
                    "model": rec["name"],
                    "step": rec["step"],
                    "budget": int(b_str),
                    "Logon": b_data["Logon"],
                    "Logoff": b_data["Logoff"],
                    "Connect": b_data["Connect"],
                    "Disconnect": b_data["Disconnect"],
                    "total_hits": b_data["hits"],
                    "positives": b_data["positives"],
                    "incidents_reached": b_data["incidents_reached"],
                    "available_incidents": b_data["available_incidents"],
                })
    pd.DataFrame(daily_rows).to_csv(VERIF_DIR / "daily_budget_table.csv", index=False)
    pd.DataFrame(action_rows).to_csv(VERIF_DIR / "action_breakdown_table.csv", index=False)

    # Forgetting audit on overnight_2_200k vs rs_v2_cal
    o2_recs = {(r["name"], int(r["step"])): r for r in records if r["split"] == "overnight_2_200k"}
    forgetting = {}
    if ("rs_v2_cal", 5) in o2_recs:
        base_r = o2_recs[("rs_v2_cal", 5)]
        frames = load_study_frames(PREPARED_ROOT, "full", "overnight_2_200k", include_validation=True)
        val_df = frames["val"]
        act_map = dict(zip(val_df["event_idx"].to_numpy(), val_df["action_id"].to_numpy()))
        for (cname, cstep), cand_r in o2_recs.items():
            if cname == "rs_v2_cal" or "RelationMix" in cname:
                continue
            per_b = {}
            for b_str in ("50", "100", "200", "250"):
                s_base = set(base_r["hit_sets"][b_str])
                s_cand = set(cand_r["hit_sets"][b_str])
                def _act_hist(id_set: set[int]) -> dict[str, int]:
                    out = {n: 0 for n in ACTION_NAMES.values()}
                    for eid in id_set:
                        out[ACTION_NAMES[int(act_map[eid])]] += 1
                    return out
                per_b[b_str] = {
                    "retained_count": len(s_base & s_cand),
                    "lost_count": len(s_base - s_cand),
                    "newly_discovered_count": len(s_cand - s_base),
                    "retained_actions": _act_hist(s_base & s_cand),
                    "lost_actions": _act_hist(s_base - s_cand),
                    "newly_discovered_actions": _act_hist(s_cand - s_base),
                }
            forgetting[f"rs_v2_cal_ep5_vs_{cname}_ep{cstep}"] = per_b
    (VERIF_DIR / "forgetting_audit.json").write_text(json.dumps(forgetting, indent=2))

    donor_expert = [
        {"split": r["split"], "name": r["name"], "step": r["step"], "cross_audit": r["cross_audit"], "expert_audit": r["expert_audit"]}
        for r in records
        if r.get("expert_audit") is not None or "RelationMix" not in r["name"]
    ]
    (VERIF_DIR / "donor_expert_audit.json").write_text(json.dumps(donor_expert, indent=2))
    (VERIF_DIR / "benchmark_summary.json").write_text(
        json.dumps({"local_runs": records, "teammate_anchors": anchors}, indent=2)
    )
    print(f"Aggregated {len(records)} local records into {VERIF_DIR}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="overnight_2_200k")
    parser.add_argument("--stage", choices=["stage_a", "stage_b", "aggregate"], default="stage_a")
    parser.add_argument("--name", default="rs_v3_robust_z")
    parser.add_argument("--tau-lse", type=float, default=1.0)
    parser.add_argument("--cross-weight", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--with-joint-rm", action="store_true")
    args = parser.parse_args()

    VERIF_DIR.mkdir(parents=True, exist_ok=True)
    if args.stage == "aggregate":
        _aggregate_all_artifacts()
        return

    frames = load_study_frames(PREPARED_ROOT, "full", args.split, include_validation=True)
    ann_df = load_study_annotations(PREPARED_ROOT, "full", args.split, frames["val"])

    cfg = {
        "cal_mode": "robust_z",
        "tau_lse": float(args.tau_lse),
        "cross_weight": float(args.cross_weight),
        "self_norm_strength": 1.0,
        "lr": float(args.lr),
        "epochs": 10,
    }
    print(f"=== Running {args.name} on {args.split} (tau={args.tau_lse}, cw={args.cross_weight}, lr={args.lr}) ===", flush=True)
    run = _run_candidate(args.split, args.name, "rs_mem_ctdg", "r_on", [5, 10], cfg)
    recs = _evaluate_v3_run(
        args.split, args.name, run["out_dir"], run["summary"], frames, ann_df,
        also_emp_tail=True, with_joint_rm=args.with_joint_rm, explain_final=True,
    )
    for r in recs:
        b50 = r["budgets"][50]
        b100 = r["budgets"][100]
        b250 = r["budgets"][250]
        s_str = f"{r['session_ap']:.5f}" if r["session_ap"] is not None else "N/A"
        d_str = f"{r['device_ap']:.5f}" if r["device_ap"] is not None else "N/A"
        print(
            f"  [{r['name']:28s} ep={r['step']:2d}] AP={r['ap']:.5f} (S={s_str}, D={d_str}) "
            f"AUROC={r['auroc']:.4f} @50={b50['hits']}/{b50['positives']} @100={b100['hits']}/{b100['positives']} "
            f"@250={b250['hits']}/{b250['positives']} [L={b250['Logon']}, Lo={b250['Logoff']}, C={b250['Connect']}, D={b250['Disconnect']}] "
            f"fit={r['fit_seconds']:.1f}s rss={r['peak_rss_mib']:.1f}MiB",
            flush=True,
        )
    out_json = VERIF_DIR / f"{args.split}_{args.name}_results.json"
    out_json.write_text(json.dumps(recs, indent=2))
    print(f"Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()

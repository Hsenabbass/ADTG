#!/usr/bin/env python3
"""Separate label-joining evaluator for Issue 2.3 frozen validator scores on val."""

from __future__ import annotations

from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

import file_context as replay
from validator_contract import dumps_strict_json


RELATIONS = replay.SOURCES  # ("file", "logon", "device")
BUDGETS = (25, 50, 100)


def hash_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_val_ground_truth(
    data_dir: Path,
    cache_path: Path,
    extract_summary_path: Path,
) -> dict[str, Any]:
    """Load val targets, verify source SHA256 & row alignment, and join answers/r5.2-*/*.csv."""
    extract_summary = json.loads(extract_summary_path.read_text(encoding="utf-8"))
    expected_sha = extract_summary["source_sha256"]

    with np.load(cache_path, allow_pickle=False) as z:
        val_time = z["val_time"].astype(np.int64)
        val_rel = z["val_relation"].astype(np.int64)
        val_raw_id = z["val_raw_id"]
        val_srow = z["val_source_row"].astype(np.int64)
        cutoffs = z["cutoffs"].astype(np.int64)

    n_val = int(val_time.size)
    raw_keys: dict[str, dict[str, tuple[int, str, str, str]]] = {}

    for r_id, name in enumerate(RELATIONS):
        src_path = data_dir / f"{name}.csv"
        if hash_file(src_path) != expected_sha[name]:
            raise ValueError(f"Source CSV changed after extraction: {name}")
        frame = pd.read_csv(
            src_path,
            usecols=["id", "date", "user", "pc"],
            dtype=str,
            keep_default_na=False,
        )
        stamps = pd.to_datetime(frame["date"], format=replay.DATE_FORMAT).dt.as_unit("s").astype("int64")
        order = np.argsort(stamps.to_numpy(), kind="stable")
        pos = np.flatnonzero(val_rel == r_id)
        observed = frame.iloc[order[val_srow[pos]]]
        np.testing.assert_array_equal(observed["id"].to_numpy(), val_raw_id[pos])
        np.testing.assert_array_equal(stamps.iloc[observed.index].to_numpy(), val_time[pos])
        raw_keys[name] = {
            rid: (int(p), d_str, u_str, pc_str)
            for p, (rid, d_str, u_str, pc_str) in zip(
                pos,
                observed[["id", "date", "user", "pc"]].itertuples(index=False, name=None),
                strict=True,
            )
        }

    answers_dir = data_dir / "answers"
    files = sorted(answers_dir.glob("r5.2-*/*.csv"))
    if not files:
        raise ValueError(f"No r5.2 answer CSVs found under {answers_dir}")

    start_ts, stop_ts = int(cutoffs[1]), int(cutoffs[2])
    labels = np.zeros(n_val, dtype=bool)
    membership: dict[int, set[str]] = defaultdict(set)
    skipped: list[tuple[str, str]] = []

    for case in files:
        with case.open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.reader(stream):
                if not row or row[0] not in raw_keys:
                    continue
                source, raw_id, stamp_str, user, pc, *_ = row
                sec = int(
                    datetime.strptime(stamp_str, replay.DATE_FORMAT)
                    .replace(tzinfo=timezone.utc)
                    .timestamp()
                )
                if not start_ts <= sec < stop_ts:
                    continue
                key = raw_keys[source].get(raw_id)
                if key is None:
                    skipped.append((source, raw_id))
                    continue
                pos, *meta = key
                if [stamp_str, user, pc] != meta:
                    raise ValueError(f"Answer metadata mismatch in {source} for {raw_id}")
                labels[pos] = True
                membership[pos].add(case.stem)

    all_cases = {c for pos in np.flatnonzero(labels) for c in membership[int(pos)]}
    return {
        "n_val": n_val,
        "val_time": val_time,
        "val_rel": val_rel,
        "val_days": val_time // replay.DAY,
        "labels": labels,
        "membership": membership,
        "total_positives": int(np.sum(labels)),
        "total_cases": len(all_cases),
        "skipped_keys": len(skipped),
        "n_days": int(len(np.unique(val_time // replay.DAY))),
    }


def evaluate_daily_queue(
    scores: np.ndarray,
    gt: dict[str, Any],
    budget: int,
) -> tuple[dict[str, Any], np.ndarray]:
    """Evaluate daily Top-K shared queue with deterministic (-score, +event_idx) tie-break
    and exact hypergeometric expected random-tie hits."""
    days = gt["val_days"]
    labels = gt["labels"]
    val_rel = gt["val_rel"]
    membership = gt["membership"]
    n_val = gt["n_val"]

    # Group by day once via lexsort on (day, +event_idx, -score)
    idx = np.arange(n_val, dtype=np.int64)
    order = np.lexsort((idx, -scores, days))
    day_sorted = days[order]
    boundaries = np.r_[0, np.flatnonzero(np.diff(day_sorted)) + 1, n_val]

    chosen_parts: list[np.ndarray] = []
    exp_hits = 0.0
    boundary_tied_days = 0
    max_tie_group = 1

    for lo, hi in zip(boundaries[:-1], boundaries[1:], strict=True):
        day_order = order[lo:hi]
        take = min(budget, day_order.size)
        chosen_parts.append(day_order[:take])

        day_scores = scores[day_order]
        if day_order.size > take:
            thresh = day_scores[take - 1]
            above = day_scores > thresh
            tied = day_scores == thresh
            n_above = int(np.sum(above))
            n_tie = int(np.sum(tied))
            if n_tie > 1 and (n_above + n_tie) > take:
                boundary_tied_days += 1
                max_tie_group = max(max_tie_group, n_tie)
            rem = take - n_above
            hits_above = int(np.sum(labels[day_order[above]]))
            pos_tie = int(np.sum(labels[day_order[tied]]))
            exp_hits += hits_above + (rem * (pos_tie / n_tie))
        else:
            exp_hits += float(np.sum(labels[day_order[:take]]))

    chosen = np.concatenate(chosen_parts)
    hits_mask = labels[chosen]
    det_hits = int(np.sum(hits_mask))
    hit_rows = chosen[hits_mask]
    det_cases = {c for r in hit_rows for c in membership[int(r)]}

    out: dict[str, Any] = {
        "budget_per_day": budget,
        "queue_rows": int(chosen.size),
        "event_hits": det_hits,
        "expected_tie_hits": round(float(exp_hits), 4),
        "boundary_tied_days": int(boundary_tied_days),
        "max_tie_group_size": int(max_tie_group),
        "event_recall": round(det_hits / gt["total_positives"], 6),
        "queue_precision": round(det_hits / chosen.size, 6),
        "case_hits": len(det_cases),
        "case_recall": round(len(det_cases) / gt["total_cases"], 6),
    }

    if budget == 50:
        per_rel_q = {}
        for r_id, r_name in enumerate(RELATIONS):
            in_r = val_rel[chosen] == r_id
            r_cnt = int(np.sum(in_r))
            r_hits = int(np.sum(labels[chosen[in_r]]))
            per_rel_q[r_name] = {
                "queue_count": r_cnt,
                "queue_share": round(r_cnt / chosen.size, 6),
                "event_hits": r_hits,
            }
        out["per_relation_queue"] = per_rel_q
    return out, chosen


def evaluate_arm(scores: np.ndarray, gt: dict[str, Any]) -> tuple[dict[str, Any], np.ndarray]:
    labels = gt["labels"]
    val_rel = gt["val_rel"]
    membership = gt["membership"]

    pooled_auroc = float(roc_auc_score(labels, scores))
    pooled_ap = float(average_precision_score(labels, scores))

    per_rel: dict[str, Any] = {}
    for r_id, r_name in enumerate(RELATIONS):
        rm = val_rel == r_id
        r_pos = int(np.sum(labels[rm]))
        r_cases = {c for pos in np.flatnonzero(rm & labels) for c in membership[int(pos)]}
        per_rel[r_name] = {
            "events": int(np.sum(rm)),
            "positives": r_pos,
            "cases": len(r_cases),
            "auroc": round(float(roc_auc_score(labels[rm], scores[rm])), 6) if r_pos > 0 else None,
            "ap": round(float(average_precision_score(labels[rm], scores[rm])), 6) if r_pos > 0 else None,
        }

    budgets: dict[str, Any] = {}
    chosen_50 = np.empty((0,), dtype=np.int64)
    for b in BUDGETS:
        b_res, ch = evaluate_daily_queue(scores, gt, b)
        budgets[str(b)] = b_res
        if b == 50:
            chosen_50 = ch

    return {
        "pooled_auroc": round(pooled_auroc, 6),
        "pooled_ap": round(pooled_ap, 6),
        "per_relation": per_rel,
        "budgets": budgets,
    }, chosen_50


def summarize_ae_3seed(arm_results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    seeds = ["masked_autoencoder_seed42", "masked_autoencoder_seed43", "masked_autoencoder_seed44"]
    aurocs = [arm_results[s]["pooled_auroc"] for s in seeds]
    aps = [arm_results[s]["pooled_ap"] for s in seeds]
    cases50 = [arm_results[s]["budgets"]["50"]["case_hits"] for s in seeds]
    hits50 = [arm_results[s]["budgets"]["50"]["event_hits"] for s in seeds]

    def _ms(vals: list[float]) -> dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return {"mean": round(float(np.mean(arr)), 6), "sd": round(float(np.std(arr, ddof=1)), 6)}

    per_rel = {}
    queue_share_at_50 = {}
    for r_name in RELATIONS:
        r_aurocs = [arm_results[s]["per_relation"][r_name]["auroc"] for s in seeds]
        r_aps = [arm_results[s]["per_relation"][r_name]["ap"] for s in seeds]
        r_shares = [arm_results[s]["budgets"]["50"]["per_relation_queue"][r_name]["queue_share"] for s in seeds]
        per_rel[r_name] = {"auroc": _ms(r_aurocs), "ap": _ms(r_aps)}
        queue_share_at_50[r_name] = _ms(r_shares)

    return {
        "seeds": [42, 43, 44],
        "pooled_auroc": _ms(aurocs),
        "pooled_ap": _ms(aps),
        "cases_at_50": _ms(cases50),
        "hits_at_50": _ms(hits50),
        "per_relation": per_rel,
        "queue_share_at_50": queue_share_at_50,
    }


def main() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    started = time.perf_counter()

    data_dir = Path("local_data/subset_dataset")
    out_dir = Path("local_outputs/validator_2_3")
    scores_dir = out_dir / "scores"
    cache_path = out_dir / "evidence_cache.npz"
    extract_summary_path = out_dir / "extract_summary.json"
    run_meta = json.loads((out_dir / "run_metadata.json").read_text(encoding="utf-8"))

    with threadpool_limits(limits=1):
        gt = load_val_ground_truth(data_dir, cache_path, extract_summary_path)
        print(
            f"Loaded val ground truth: {gt['n_val']:,} events, {gt['total_positives']:,} positives, "
            f"{gt['total_cases']} cases, {gt['n_days']} days (skipped={gt['skipped_keys']})",
            flush=True,
        )

        arm_results: dict[str, dict[str, Any]] = {}
        top50_sets: dict[str, set[int]] = {}

        for npz_path in sorted(scores_dir.glob("*.npz")):
            arm = npz_path.stem
            with np.load(npz_path, allow_pickle=False) as z:
                scores = z["scores"].astype(np.float64)
            if scores.shape != (gt["n_val"],) or not np.all(np.isfinite(scores)):
                raise ValueError(f"Invalid score array for {arm}")
            res, ch50 = evaluate_arm(scores, gt)
            if arm in run_meta["arms"]:
                res["latency_ms_per_1k"] = run_meta["arms"][arm]["latency_ms_per_1k"]
                res["fit_seconds"] = run_meta["arms"][arm]["fit_seconds"]
            arm_results[arm] = res
            top50_sets[arm] = set(map(int, ch50.tolist()))
            b50 = res["budgets"]["50"]
            print(
                f"[{arm}] AUROC={res['pooled_auroc']:.4f} AP={res['pooled_ap']:.5f} "
                f"Cases@50={b50['case_hits']}/{gt['total_cases']} Hits@50={b50['event_hits']} "
                f"(exp={b50['expected_tie_hits']:.1f})",
                flush=True,
            )

        ae_summary = summarize_ae_3seed(arm_results)

        # Duplicate stress-test deltas (8-clue vs 9-clue dup_*)
        dup_comparisons: dict[str, Any] = {}
        for base_arm in (
            "no_val_raw_sum",
            "no_val_global_z_mean",
            "calibrated_mean",
            "fisher",
            "fisher_brown",
            "cauchy_cct",
            "chow_liu_sym",
            "chow_liu_sym_per_rel",
            "chow_liu_sym_rho85",
            "chow_liu_sym_per_rel_prune02_rho85",
        ):
            dup_arm = f"dup_{base_arm}"
            if base_arm not in arm_results or dup_arm not in arm_results:
                continue
            b_res = arm_results[base_arm]
            d_res = arm_results[dup_arm]
            overlap = len(top50_sets[base_arm] & top50_sets[dup_arm]) / max(len(top50_sets[base_arm]), 1)
            dup_comparisons[base_arm] = {
                "base_auroc": b_res["pooled_auroc"],
                "dup_auroc": d_res["pooled_auroc"],
                "delta_auroc": round(d_res["pooled_auroc"] - b_res["pooled_auroc"], 6),
                "base_ap": b_res["pooled_ap"],
                "dup_ap": d_res["pooled_ap"],
                "delta_ap": round(d_res["pooled_ap"] - b_res["pooled_ap"], 6),
                "base_cases50": b_res["budgets"]["50"]["case_hits"],
                "dup_cases50": d_res["budgets"]["50"]["case_hits"],
                "delta_cases50": int(d_res["budgets"]["50"]["case_hits"] - b_res["budgets"]["50"]["case_hits"]),
                "top50_overlap": round(overlap, 6),
            }

        eval_payload = {
            "val_population": {
                "events": gt["n_val"],
                "positives": gt["total_positives"],
                "cases": gt["total_cases"],
                "days": gt["n_days"],
                "skipped_answer_keys": gt["skipped_keys"],
                "test_evaluated": False,
            },
            "ae_3seed_summary": ae_summary,
            "duplicate_stress_test": dup_comparisons,
            "arms": arm_results,
            "wall_seconds": round(time.perf_counter() - started, 3),
        }
        (out_dir / "eval_results.json").write_text(dumps_strict_json(eval_payload), encoding="utf-8")
        (out_dir / "eval.done.json").write_text(
            dumps_strict_json({"status": "ok", "n_arms": len(arm_results), "wall_seconds": eval_payload["wall_seconds"]}),
            encoding="utf-8",
        )
        print(f"Evaluation complete in {eval_payload['wall_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

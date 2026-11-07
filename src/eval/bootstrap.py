"""Paired moving-block temporal bootstrap and multi-seed summary aggregation.

Implements the uncertainty and stability validation rules from
``docs/protocol/03-2-Evaluation-and-Comparisons.md`` §6–7 and
``docs/protocol/03-3-Interface-Spec.md`` §4:
- Multi-seed metric aggregation (individual seed records, sample mean, sample standard
  deviation with ``ddof=1``) without averaging raw event scores into an unplanned ensemble.
- 2,000-replicate paired moving-block bootstrap over source-calendar days (7-day primary
  block length, plus 1-day and 14-day predeclared sensitivity checks).
- Identical resampled day-block sequences across compared models and aligned seeds.
- Repeated calendar day occurrences treated as separate sampled days for daily triage
  metrics, while pooled AP and AUROC are recomputed over the concatenated event stream.
- Strict no-redraw policy for undefined replicates (e.g., 0 positive events in a replicate),
  logging ``undefined_replicates`` and flagging ``interval_reliable = False`` whenever
  fewer than 95% of replicates are valid.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from src.eval.validation import require_exact_ids, require_valid_scores

from src.eval.metrics import (
    PRIMARY_TRIAGE_BUDGET,
    _evaluate_single_day_at_k,
    compute_daily_triage_metrics_for_k,
    compute_ranking_metrics,
    derive_calendar_days,
    resolve_score_series,
)


# ---------------------------------------------------------------------------
# 1. Exact Shared-Threshold AP & AUROC Kernel for Bootstrap Resampling
# ---------------------------------------------------------------------------


def _shared_threshold_ap_and_auroc(
    y_true: np.ndarray,
    y_score: np.ndarray,
) -> tuple[float | None, float | None]:
    """Compute exact shared-threshold (AP, AUROC) matching scikit-learn to machine precision.

    Equal scores are grouped into a single threshold step via ``np.diff(s_sorted) != 0``,
    making the result strictly invariant to row ordering of tied events.
    """
    n_total = int(y_true.size)
    if n_total == 0:
        return None, None

    n_pos = int(np.sum(y_true == 1))
    if n_pos == 0:
        return None, None
    n_neg = n_total - n_pos

    desc_idx = np.argsort(-y_score, kind="mergesort")
    s_sorted = y_score[desc_idx]
    y_sorted = (y_true[desc_idx] == 1).astype(np.float64)

    distinct_indices = np.flatnonzero(np.diff(s_sorted))
    threshold_idxs = np.empty(distinct_indices.size + 1, dtype=np.int64)
    threshold_idxs[:-1] = distinct_indices
    threshold_idxs[-1] = n_total - 1

    tps = np.cumsum(y_sorted, dtype=np.float64)[threshold_idxs]
    totals = (1 + threshold_idxs).astype(np.float64)
    fps = totals - tps

    precision = tps / totals
    recall = tps / float(n_pos)

    recall_diffs = np.empty_like(recall)
    recall_diffs[0] = recall[0]
    recall_diffs[1:] = np.diff(recall)
    ap = float(np.sum(recall_diffs * precision))

    if n_neg == 0:
        return ap, None

    tpr = np.empty(tps.size + 1, dtype=np.float64)
    fpr = np.empty(fps.size + 1, dtype=np.float64)
    tpr[0] = 0.0
    fpr[0] = 0.0
    tpr[1:] = tps / float(n_pos)
    fpr[1:] = fps / float(n_neg)

    # Trapezoidal integration across shared thresholds
    auroc = float(0.5 * np.sum(np.diff(fpr) * (tpr[:-1] + tpr[1:])))
    return ap, auroc


# ---------------------------------------------------------------------------
# 2. Multi-Seed Summary Aggregator (03-2 §7 & 03-3 §4)
# ---------------------------------------------------------------------------

DEFAULT_SUMMARY_METRICS: tuple[str, ...] = (
    "ap_overall",
    "ap_session",
    "ap_device",
    "auroc_overall",
    "auroc_session",
    "auroc_device",
    "macro_precision_at_k_all_days",
    "macro_precision_at_k_positive_days",
    "micro_precision_at_k",
    "macro_recall_at_k_positive_days",
    "micro_recall_at_k",
    "scenario_recall_at_k",
    "incident_recall_at_k",
    "mean_false_alarms_per_day",
    "mean_false_alarms_peaceful_days",
)


def _extract_scalar_metric(eval_dict: Mapping[str, Any], metric_name: str) -> float | None:
    """Extract a scalar metric value from either a top-level evaluation dict or nested ``metrics`` dict."""
    if metric_name in eval_dict:
        val = eval_dict[metric_name]
        if isinstance(val, (int, float, np.integer, np.floating)) and not isinstance(val, bool):
            return float(val) if np.isfinite(val) else None
        if val is None:
            return None

    metrics_sub = eval_dict.get("metrics")
    if isinstance(metrics_sub, Mapping):
        if metric_name in metrics_sub:
            val = metrics_sub[metric_name]
            if isinstance(val, (int, float, np.integer, np.floating)) and not isinstance(
                val, bool
            ):
                return float(val) if np.isfinite(val) else None
            if isinstance(val, Mapping) and "value" in val:
                inner = val["value"]
                return float(inner) if inner is not None and np.isfinite(inner) else None
            if val is None:
                return None

        ranking_sub = metrics_sub.get("ranking")
        if isinstance(ranking_sub, Mapping) and metric_name in ranking_sub:
            val = ranking_sub[metric_name]
            return float(val) if val is not None and np.isfinite(val) else None

        triage_sub = metrics_sub.get("daily_triage")
        if isinstance(triage_sub, Mapping) and metric_name in triage_sub:
            val = triage_sub[metric_name]
            return float(val) if val is not None and np.isfinite(val) else None

    return None


def summarize_multi_seed_runs(
    seed_evaluations: Mapping[int | str, Mapping[str, Any]] | Sequence[Mapping[str, Any]],
    *,
    metric_names: Sequence[str] | None = None,
    is_deterministic_model: bool = False,
) -> dict[str, Any]:
    """Aggregate individual seed evaluation dictionaries into mean and sample std (``ddof=1``).

    Follows ``03-2`` §5 & §7:
    - Computes metrics separately for each seed and summarizes with mean and sample std.
    - Never averages raw event scores into an unplanned ensemble.

    Parameters
    ----------
    seed_evaluations : Mapping[int | str, Mapping[str, Any]] | Sequence[Mapping[str, Any]]
        Collection of single-seed evaluation results or metric dictionaries.
    metric_names : Sequence[str] | None, default=None
        Explicit metric names to summarize. Defaults to ``DEFAULT_SUMMARY_METRICS`` plus any
        additional numeric scalar keys present in the seed dicts.
    is_deterministic_model : bool, default=False
        Flag indicating whether the evaluated method is strictly deterministic (e.g., EdgeBank).
    """
    if isinstance(seed_evaluations, Mapping):
        seed_map: dict[str, Mapping[str, Any]] = {
            str(k): v for k, v in seed_evaluations.items()
        }
    else:
        seed_map = {}
        for idx, item in enumerate(seed_evaluations):
            seed_id = item.get("seed", idx) if isinstance(item, Mapping) else idx
            key = str(seed_id)
            if key in seed_map:
                key = f"{seed_id}_{idx}"
            seed_map[key] = item

    if not seed_map:
        raise ValueError("seed_evaluations must contain at least one seed evaluation.")

    # Discover candidate metric names
    discovered: list[str] = list(metric_names) if metric_names is not None else list(DEFAULT_SUMMARY_METRICS)
    if metric_names is None:
        for s_dict in seed_map.values():
            target_d = s_dict.get("metrics", s_dict) if isinstance(s_dict, Mapping) else {}
            if isinstance(target_d, Mapping):
                for k, v in target_d.items():
                    if (
                        isinstance(v, (int, float, np.integer, np.floating))
                        and not isinstance(v, bool)
                        and k not in discovered
                    ):
                        discovered.append(k)

    seed_keys = list(seed_map.keys())
    n_seeds = len(seed_keys)

    metrics_summary: dict[str, dict[str, Any]] = {}
    means: dict[str, float | None] = {}
    stds: dict[str, float | None] = {}

    for m_name in discovered:
        per_seed_vals: dict[str, float | None] = {}
        valid_vals: list[float] = []
        for s_key in seed_keys:
            val = _extract_scalar_metric(seed_map[s_key], m_name)
            per_seed_vals[s_key] = val
            if val is not None and np.isfinite(val):
                valid_vals.append(float(val))

        n_valid = len(valid_vals)
        if n_valid == 0:
            mean_val = None
            std_val = None
            min_val = None
            max_val = None
            status = "undefined"
            reason = "undefined_in_all_seeds"
        else:
            arr = np.asarray(valid_vals, dtype=np.float64)
            mean_val = float(np.mean(arr))
            std_val = float(np.std(arr, ddof=1)) if n_valid >= 2 else 0.0
            min_val = float(np.min(arr))
            max_val = float(np.max(arr))
            status = "ok" if n_valid == n_seeds else "partial"
            reason = None if n_valid == n_seeds else "undefined_in_some_seeds"

        metrics_summary[m_name] = {
            "per_seed": per_seed_vals,
            "mean": mean_val,
            "std": std_val,
            "min": min_val,
            "max": max_val,
            "n_seeds": n_seeds,
            "valid_seeds": n_valid,
            "status": status,
            "reason": reason,
        }
        means[m_name] = mean_val
        stds[m_name] = std_val

    return {
        "seeds": seed_keys,
        "n_seeds": n_seeds,
        "is_deterministic_model": bool(is_deterministic_model),
        "aggregation_method": "separate_per_seed_metrics_no_score_ensembling",
        "ddof": 1 if n_seeds >= 2 else 0,
        "metrics": metrics_summary,
        "means": means,
        "stds": stds,
    }


# ---------------------------------------------------------------------------
# 3. Paired Moving-Block Temporal Bootstrap (03-2 §7 & 03-3 §4)
# ---------------------------------------------------------------------------


@dataclass
class _PrecomputedSeedDayStats:
    """Precomputed per-day arrays and event slices for a single (model, seed) run."""

    seed_key: str
    day_scores: list[np.ndarray]
    day_labels: list[np.ndarray]
    day_n: np.ndarray  # shape (D,), int64
    day_k: np.ndarray  # shape (D,), int64
    day_pos: np.ndarray  # shape (D,), int64
    day_tp: np.ndarray  # shape (D,), float64
    day_fp: np.ndarray  # shape (D,), float64
    day_prec: np.ndarray  # shape (D,), float64 (NaN on empty days)
    day_rec: np.ndarray  # shape (D,), float64 (NaN on non-positive days)
    observed_metrics: dict[str, float | None]


def _normalize_seed_predictions(
    preds: pd.DataFrame | Mapping[int | str, pd.DataFrame] | Sequence[pd.DataFrame],
    *,
    arg_name: str,
) -> dict[str, pd.DataFrame]:
    """Normalize single or multi-seed predictions into an ordered dict ``seed_key -> DataFrame``."""
    if isinstance(preds, pd.DataFrame):
        return {"0": preds}
    if isinstance(preds, Mapping):
        if not preds:
            raise ValueError(f"{arg_name} mapping cannot be empty.")
        return {str(k): v for k, v in preds.items()}
    if isinstance(preds, Sequence):
        if not preds:
            raise ValueError(f"{arg_name} sequence cannot be empty.")
        return {str(i): df for i, df in enumerate(preds)}
    raise TypeError(
        f"Expected DataFrame, Mapping, or Sequence of DataFrames for {arg_name}, got {type(preds).__name__}."
    )


def _prepare_canonical_annotation_frame(
    annotations_df: pd.DataFrame,
    events_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build canonical table with ``event_idx``, ``label``, ``calendar_day``, and optional ``relation_id``."""
    if "event_idx" not in annotations_df.columns:
        raise ValueError("annotations_df must contain 'event_idx'.")
    if "label" not in annotations_df.columns:
        raise ValueError("annotations_df must contain 'label'.")

    require_exact_ids(annotations_df, annotations_df.event_idx, context="Annotations")
    base = annotations_df.copy()
    if events_df is not None:
        if "event_idx" not in events_df.columns:
            raise ValueError("events_df must contain 'event_idx'.")
        require_exact_ids(events_df, annotations_df.event_idx, context="Events/annotations")
        cols_to_join = [
            c
            for c in ("timestamp", "calendar_day", "relation_id")
            if c in events_df.columns and c not in base.columns
        ]
        if cols_to_join:
            base = base.merge(
                events_df[["event_idx", *cols_to_join]],
                on="event_idx",
                how="inner",
                validate="one_to_one",
            )

    if "calendar_day" in base.columns:
        base["calendar_day"] = base["calendar_day"].astype(str)
    elif "timestamp" in base.columns:
        base["calendar_day"] = derive_calendar_days(base["timestamp"])
    else:
        raise ValueError(
            "annotations_df (or events_df) must provide 'timestamp' or 'calendar_day' for block bootstrap."
        )

    base = base.sort_values("event_idx", kind="mergesort").reset_index(drop=True)
    return base


def _precompute_seed_day_stats(
    pred_df: pd.DataFrame,
    canonical_annot: pd.DataFrame,
    ordered_days: Sequence[str],
    day_row_indices: Mapping[str, np.ndarray],
    budget_k: int,
    seed_key: str,
) -> _PrecomputedSeedDayStats:
    """Align a single seed's prediction DataFrame and precompute per-day triage & score slices."""
    if "event_idx" not in pred_df.columns:
        raise ValueError(f"Predictions for seed '{seed_key}' are missing 'event_idx'.")

    score_col = "score" if "score" in pred_df.columns else "score_total"
    if score_col not in pred_df.columns:
        raise ValueError(
            f"Predictions for seed '{seed_key}' must contain 'score' or 'score_total'."
        )

    require_valid_scores(pred_df, canonical_annot.event_idx)
    merged = canonical_annot.merge(
        pred_df[["event_idx", score_col]].rename(columns={score_col: "score"}),
        on="event_idx",
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(canonical_annot):
        raise ValueError(
            f"Predictions for seed '{seed_key}' do not match annotations_df event_idx 1-to-1 "
            f"(matched {len(merged)} of {len(canonical_annot)} events)."
        )

    scores_all = merged["score"].to_numpy(dtype=np.float64, na_value=np.nan)
    if not np.all(np.isfinite(scores_all)):
        raise ValueError(f"Predictions for seed '{seed_key}' contain non-finite (NaN/Inf) scores.")

    labels_all = merged["label"].to_numpy(dtype=np.int64)
    event_idx_all = merged["event_idx"].to_numpy(dtype=np.int64)

    # Compute exact full-split observed metrics
    rank_obs = compute_ranking_metrics(merged)
    triage_obs = compute_daily_triage_metrics_for_k(
        merged,
        budget_k=budget_k,
        expected_days=ordered_days,
        span_contiguous_days=False,
        include_per_day_breakdown=False,
    )
    observed_metrics: dict[str, float | None] = {
        "ap_overall": rank_obs["ap_overall"],
        "auroc_overall": rank_obs["auroc_overall"],
        "macro_precision_at_k_all_days": triage_obs["macro_precision_at_k_all_days"],
        "macro_precision_at_k_positive_days": triage_obs[
            "macro_precision_at_k_positive_days"
        ],
        "micro_precision_at_k": triage_obs["micro_precision_at_k"],
        "macro_recall_at_k_positive_days": triage_obs["macro_recall_at_k_positive_days"],
        "recall_at_k": triage_obs["macro_recall_at_k_positive_days"],
        "micro_recall_at_k": triage_obs["micro_recall_at_k"],
        "mean_false_alarms_per_day": triage_obs["mean_false_alarms_per_day"],
    }

    num_days = len(ordered_days)
    day_scores: list[np.ndarray] = []
    day_labels: list[np.ndarray] = []
    day_n = np.zeros(num_days, dtype=np.int64)
    day_k = np.zeros(num_days, dtype=np.int64)
    day_pos = np.zeros(num_days, dtype=np.int64)
    day_tp = np.zeros(num_days, dtype=np.float64)
    day_fp = np.zeros(num_days, dtype=np.float64)
    day_prec = np.full(num_days, np.nan, dtype=np.float64)
    day_rec = np.full(num_days, np.nan, dtype=np.float64)

    for d_i, d_str in enumerate(ordered_days):
        rows_d = day_row_indices[d_str]
        s_d = scores_all[rows_d]
        y_d = labels_all[rows_d]
        idx_d = event_idx_all[rows_d]

        day_scores.append(s_d)
        day_labels.append(y_d)

        res_d = _evaluate_single_day_at_k(
            scores_d=s_d,
            labels_d=y_d,
            event_idx_d=idx_d,
            relation_d=None,
            budget_k=budget_k,
        )
        day_n[d_i] = res_d["n_events"]
        day_k[d_i] = res_d["k_d"]
        day_pos[d_i] = res_d["n_positives"]
        day_tp[d_i] = res_d["deterministic_tp"]
        day_fp[d_i] = res_d["deterministic_fp"]
        if res_d["deterministic_precision"] is not None:
            day_prec[d_i] = res_d["deterministic_precision"]
        if res_d["deterministic_recall"] is not None:
            day_rec[d_i] = res_d["deterministic_recall"]

    return _PrecomputedSeedDayStats(
        seed_key=seed_key,
        day_scores=day_scores,
        day_labels=day_labels,
        day_n=day_n,
        day_k=day_k,
        day_pos=day_pos,
        day_tp=day_tp,
        day_fp=day_fp,
        day_prec=day_prec,
        day_rec=day_rec,
        observed_metrics=observed_metrics,
    )


def run_paired_block_bootstrap(
    predictions_model_a: pd.DataFrame | Mapping[int | str, pd.DataFrame] | Sequence[pd.DataFrame],
    predictions_model_b: pd.DataFrame | Mapping[int | str, pd.DataFrame] | Sequence[pd.DataFrame],
    annotations_df: pd.DataFrame,
    *,
    events_df: pd.DataFrame | None = None,
    n_replicates: int = 2000,
    block_length_days: int = 7,
    seed: int = 42,
    budget_k: int = PRIMARY_TRIAGE_BUDGET,
    expected_days: Sequence[str] | None = None,
    span_contiguous_days: bool = True,
    reliability_threshold: float = 0.95,
    model_a_name: str = "model_a",
    model_b_name: str = "model_b",
) -> dict[str, Any]:
    """Run paired moving-block temporal bootstrap comparing Model A minus Model B.

    Implements ``03-2`` §7 and ``03-3`` §4:
    1. Partitions the evaluation timeline into $D$ ordered source-calendar days.
    2. Constructs moving blocks of ``block_length_days`` consecutive calendar days.
    3. For each replicate $b \\in \\{1, \\dots, \\text{n\\_replicates}\\}$, samples moving
       blocks uniformly with replacement using ``np.random.Generator(np.random.PCG64(seed))``
       until at least $D$ day-occurrences are collected, truncating the final block to
       exactly $D$ sampled day-occurrences $(d^*_1, \\dots, d^*_D)$.
    4. Uses the exact same sampled day sequence for Model A, Model B, and all aligned seeds.
    5. Treats repeated occurrences of a calendar day as separate sampled days for daily triage
       metrics, and recomputes pooled AP and AUROC on the concatenated event stream.
    6. Within each replicate, averages $\\Delta M^{(b, s)} = M_A^{(b, s)} - M_B^{(b, s)}$
       across aligned seeds $s$.
    7. Never redraws undefined replicates (e.g., replicates with 0 positive events). Logs
       ``undefined_replicates`` and sets ``interval_reliable = (valid_fraction >= 0.95)``.
    """
    if int(n_replicates) < 1:
        raise ValueError(f"n_replicates must be >= 1, got {n_replicates}.")
    if int(block_length_days) < 1:
        raise ValueError(f"block_length_days must be >= 1, got {block_length_days}.")
    if int(budget_k) < 1:
        raise ValueError(f"budget_k must be >= 1, got {budget_k}.")

    seeds_a = _normalize_seed_predictions(
        predictions_model_a, arg_name="predictions_model_a"
    )
    seeds_b = _normalize_seed_predictions(
        predictions_model_b, arg_name="predictions_model_b"
    )

    if set(seeds_a) != set(seeds_b):
        raise ValueError(
            f"Aligned seed keys mismatch between Model A ({list(seeds_a.keys())}) "
            f"and Model B ({list(seeds_b.keys())})."
        )
    seed_keys = sorted(seeds_a)
    n_seeds = len(seed_keys)

    canonical_annot = _prepare_canonical_annotation_frame(annotations_df, events_df=events_df)
    cal_days = canonical_annot["calendar_day"].to_numpy(dtype="<U10")

    day_row_indices: dict[str, np.ndarray] = {}
    if len(cal_days) > 0:
        unique_days, inv_idx = np.unique(cal_days, return_inverse=True)
        for d_i, d_str in enumerate(unique_days):
            day_row_indices[str(d_str)] = np.flatnonzero(inv_idx == d_i)

    if expected_days is not None:
        ordered_days = sorted({str(d) for d in expected_days} | set(day_row_indices.keys()))
    elif len(day_row_indices) > 0 and span_contiguous_days:
        min_d = min(day_row_indices.keys())
        max_d = max(day_row_indices.keys())
        full_range = pd.date_range(min_d, max_d, freq="D").strftime("%Y-%m-%d").tolist()
        ordered_days = sorted(set(full_range) | set(day_row_indices.keys()))
    else:
        ordered_days = sorted(day_row_indices.keys())

    for d_str in ordered_days:
        if d_str not in day_row_indices:
            day_row_indices[d_str] = np.empty(0, dtype=np.int64)

    num_days = len(ordered_days)
    if num_days == 0:
        raise ValueError("Cannot run block bootstrap on an empty timeline (0 calendar days).")

    # Precompute per-day stats for all aligned seeds of Model A and Model B
    stats_a: list[_PrecomputedSeedDayStats] = [
        _precompute_seed_day_stats(
            seeds_a[sk], canonical_annot, ordered_days, day_row_indices, int(budget_k), sk
        )
        for sk in seed_keys
    ]
    stats_b: list[_PrecomputedSeedDayStats] = [
        _precompute_seed_day_stats(
            seeds_b[sk], canonical_annot, ordered_days, day_row_indices, int(budget_k), sk
        )
        for sk in seed_keys
    ]

    # Construct moving blocks of length L
    L = int(block_length_days)
    eff_L = min(L, num_days)
    num_blocks = max(1, num_days - eff_L + 1)
    blocks: list[np.ndarray] = [
        np.arange(start, start + eff_L, dtype=np.int64) for start in range(num_blocks)
    ]
    blocks_per_rep = int(np.ceil(float(num_days) / float(eff_L)))

    # Shared day-level counts (identical across seeds and models)
    ref_day_n = stats_a[0].day_n
    ref_day_k = stats_a[0].day_k
    ref_day_pos = stats_a[0].day_pos
    ref_day_labels = stats_a[0].day_labels

    metric_keys = (
        "delta_ap_overall",
        "delta_auroc_overall",
        "delta_macro_precision_at_k_all_days",
        "delta_macro_precision_at_k_positive_days",
        "delta_micro_precision_at_k",
        "delta_macro_recall_at_k_positive_days",
        "delta_recall_at_k",
        "delta_micro_recall_at_k",
        "delta_mean_false_alarms_per_day",
    )
    base_metric_map = {
        "delta_ap_overall": "ap_overall",
        "delta_auroc_overall": "auroc_overall",
        "delta_macro_precision_at_k_all_days": "macro_precision_at_k_all_days",
        "delta_macro_precision_at_k_positive_days": "macro_precision_at_k_positive_days",
        "delta_micro_precision_at_k": "micro_precision_at_k",
        "delta_macro_recall_at_k_positive_days": "macro_recall_at_k_positive_days",
        "delta_recall_at_k": "recall_at_k",
        "delta_micro_recall_at_k": "micro_recall_at_k",
        "delta_mean_false_alarms_per_day": "mean_false_alarms_per_day",
    }

    replicate_deltas: dict[str, np.ndarray] = {
        mk: np.full(int(n_replicates), np.nan, dtype=np.float64) for mk in metric_keys
    }
    undefined_reasons_counter: dict[str, dict[str, int]] = {mk: {} for mk in metric_keys}

    rng = np.random.Generator(np.random.PCG64(int(seed)))
    n_reps = int(n_replicates)
    zero_positive_replicates = 0

    for b_idx in range(n_reps):
        chosen_block_ids = rng.integers(0, num_blocks, size=blocks_per_rep)
        if blocks_per_rep == 1:
            sampled_days = blocks[int(chosen_block_ids[0])][:num_days]
        else:
            sampled_days = np.concatenate([blocks[int(bid)] for bid in chosen_block_ids])[
                :num_days
            ]

        n_sampled = ref_day_n[sampled_days]
        k_sampled = ref_day_k[sampled_days]
        pos_sampled = ref_day_pos[sampled_days]

        eval_mask = n_sampled >= 1
        pos_day_mask = pos_sampled >= 1

        n_eval_days = int(np.sum(eval_mask))
        n_pos_days = int(np.sum(pos_day_mask))
        total_k_rep = int(np.sum(k_sampled[eval_mask]))
        total_pos_rep = int(np.sum(pos_sampled))
        total_events_rep = int(np.sum(n_sampled))
        total_neg_rep = total_events_rep - total_pos_rep

        if total_pos_rep == 0:
            zero_positive_replicates += 1

        # 1. Daily metrics across seeds (O(D) vectorized lookup per replicate)
        if n_eval_days > 0:
            d_mac_prec_all = 0.0
            d_mic_prec = 0.0
            d_fa_all = 0.0
            for s_i in range(n_seeds):
                sa = stats_a[s_i]
                sb = stats_b[s_i]
                prec_a = float(np.mean(sa.day_prec[sampled_days][eval_mask]))
                prec_b = float(np.mean(sb.day_prec[sampled_days][eval_mask]))
                d_mac_prec_all += prec_a - prec_b

                tp_sum_a = float(np.sum(sa.day_tp[sampled_days][eval_mask]))
                tp_sum_b = float(np.sum(sb.day_tp[sampled_days][eval_mask]))
                d_mic_prec += (tp_sum_a - tp_sum_b) / float(total_k_rep)

                fa_a = float(np.mean(sa.day_fp[sampled_days][eval_mask]))
                fa_b = float(np.mean(sb.day_fp[sampled_days][eval_mask]))
                d_fa_all += fa_a - fa_b

            replicate_deltas["delta_macro_precision_at_k_all_days"][b_idx] = (
                d_mac_prec_all / float(n_seeds)
            )
            replicate_deltas["delta_micro_precision_at_k"][b_idx] = d_mic_prec / float(
                n_seeds
            )
            replicate_deltas["delta_mean_false_alarms_per_day"][b_idx] = d_fa_all / float(
                n_seeds
            )
        else:
            for mk in (
                "delta_macro_precision_at_k_all_days",
                "delta_micro_precision_at_k",
                "delta_mean_false_alarms_per_day",
            ):
                undefined_reasons_counter[mk]["no_evaluated_days"] = (
                    undefined_reasons_counter[mk].get("no_evaluated_days", 0) + 1
                )

        if n_pos_days > 0 and total_pos_rep > 0:
            d_mac_prec_pos = 0.0
            d_mac_rec_pos = 0.0
            d_mic_rec = 0.0
            for s_i in range(n_seeds):
                sa = stats_a[s_i]
                sb = stats_b[s_i]
                prec_pos_a = float(np.mean(sa.day_prec[sampled_days][pos_day_mask]))
                prec_pos_b = float(np.mean(sb.day_prec[sampled_days][pos_day_mask]))
                d_mac_prec_pos += prec_pos_a - prec_pos_b

                rec_pos_a = float(np.mean(sa.day_rec[sampled_days][pos_day_mask]))
                rec_pos_b = float(np.mean(sb.day_rec[sampled_days][pos_day_mask]))
                d_mac_rec_pos += rec_pos_a - rec_pos_b

                tp_sum_a = float(np.sum(sa.day_tp[sampled_days][eval_mask]))
                tp_sum_b = float(np.sum(sb.day_tp[sampled_days][eval_mask]))
                d_mic_rec += (tp_sum_a - tp_sum_b) / float(total_pos_rep)

            replicate_deltas["delta_macro_precision_at_k_positive_days"][b_idx] = (
                d_mac_prec_pos / float(n_seeds)
            )
            mean_rec_delta = d_mac_rec_pos / float(n_seeds)
            replicate_deltas["delta_macro_recall_at_k_positive_days"][b_idx] = (
                mean_rec_delta
            )
            replicate_deltas["delta_recall_at_k"][b_idx] = mean_rec_delta
            replicate_deltas["delta_micro_recall_at_k"][b_idx] = d_mic_rec / float(
                n_seeds
            )
        else:
            for mk in (
                "delta_macro_precision_at_k_positive_days",
                "delta_macro_recall_at_k_positive_days",
                "delta_recall_at_k",
                "delta_micro_recall_at_k",
            ):
                undefined_reasons_counter[mk]["no_positive_labels"] = (
                    undefined_reasons_counter[mk].get("no_positive_labels", 0) + 1
                )

        # 2. Pooled AP & AUROC over concatenated events of sampled_days
        if total_events_rep == 0:
            for mk in ("delta_ap_overall", "delta_auroc_overall"):
                undefined_reasons_counter[mk]["empty_slice"] = (
                    undefined_reasons_counter[mk].get("empty_slice", 0) + 1
                )
        elif total_pos_rep == 0:
            for mk in ("delta_ap_overall", "delta_auroc_overall"):
                undefined_reasons_counter[mk]["no_positive_labels"] = (
                    undefined_reasons_counter[mk].get("no_positive_labels", 0) + 1
                )
        else:
            non_empty_sampled = [int(d) for d in sampled_days if ref_day_n[int(d)] > 0]
            y_concat = np.concatenate([ref_day_labels[d] for d in non_empty_sampled])

            ap_delta_sum = 0.0
            auroc_delta_sum = 0.0
            auroc_defined = total_neg_rep > 0

            for s_i in range(n_seeds):
                s_a_concat = np.concatenate(
                    [stats_a[s_i].day_scores[d] for d in non_empty_sampled]
                )
                s_b_concat = np.concatenate(
                    [stats_b[s_i].day_scores[d] for d in non_empty_sampled]
                )
                ap_a, auroc_a = _shared_threshold_ap_and_auroc(y_concat, s_a_concat)
                ap_b, auroc_b = _shared_threshold_ap_and_auroc(y_concat, s_b_concat)

                assert ap_a is not None and ap_b is not None
                ap_delta_sum += ap_a - ap_b
                if auroc_defined and auroc_a is not None and auroc_b is not None:
                    auroc_delta_sum += auroc_a - auroc_b

            replicate_deltas["delta_ap_overall"][b_idx] = ap_delta_sum / float(n_seeds)
            if auroc_defined:
                replicate_deltas["delta_auroc_overall"][b_idx] = auroc_delta_sum / float(
                    n_seeds
                )
            else:
                undefined_reasons_counter["delta_auroc_overall"]["no_negative_labels"] = (
                    undefined_reasons_counter["delta_auroc_overall"].get(
                        "no_negative_labels", 0
                    )
                    + 1
                )

    # Package confidence intervals and reliability diagnostics per metric
    results_by_metric: dict[str, dict[str, Any]] = {}
    for mk in metric_keys:
        base_m = base_metric_map[mk]
        # Compute observed point-estimate difference across aligned seeds
        obs_seed_deltas: list[float] = []
        per_seed_obs: dict[str, dict[str, float | None]] = {}
        for s_i, sk in enumerate(seed_keys):
            va = stats_a[s_i].observed_metrics.get(base_m)
            vb = stats_b[s_i].observed_metrics.get(base_m)
            delta_s = (float(va) - float(vb)) if (va is not None and vb is not None) else None
            per_seed_obs[sk] = {"model_a": va, "model_b": vb, "delta": delta_s}
            if delta_s is not None:
                obs_seed_deltas.append(delta_s)

        observed_delta = (
            float(np.mean(obs_seed_deltas)) if len(obs_seed_deltas) == n_seeds else None
        )

        deltas_arr = replicate_deltas[mk]
        valid_mask = np.isfinite(deltas_arr)
        valid_vals = deltas_arr[valid_mask]
        n_valid = int(valid_vals.size)
        n_undef = int(n_reps - n_valid)
        valid_frac = float(n_valid / float(n_reps))
        is_reliable = bool(valid_frac >= float(reliability_threshold))

        if n_valid > 0:
            ci_low = float(np.percentile(valid_vals, 2.5))
            ci_high = float(np.percentile(valid_vals, 97.5))
            boot_mean = float(np.mean(valid_vals))
            boot_se = float(np.std(valid_vals, ddof=1)) if n_valid >= 2 else 0.0
        else:
            ci_low = None
            ci_high = None
            boot_mean = None
            boot_se = None

        results_by_metric[mk] = {
            "metric": base_m,
            "direction": f"{model_a_name} - {model_b_name}",
            "observed_delta": observed_delta,
            "per_seed_observed": per_seed_obs,
            "ci_95": [ci_low, ci_high],
            "ci_95_lower": ci_low,
            "ci_95_upper": ci_high,
            "bootstrap_mean": boot_mean,
            "bootstrap_se": boot_se,
            "n_replicates": n_reps,
            "valid_replicates": n_valid,
            "undefined_replicates": n_undef,
            "valid_fraction": valid_frac,
            "interval_reliable": is_reliable,
            "undefined_reasons": undefined_reasons_counter[mk],
        }

    # Overall reliability flag (driven by primary metric delta_ap_overall)
    primary_ap_record = results_by_metric["delta_ap_overall"]

    return {
        "model_a": model_a_name,
        "model_b": model_b_name,
        "direction": f"{model_a_name} - {model_b_name}",
        "aligned_seeds": seed_keys,
        "n_seeds": n_seeds,
        "n_replicates": n_reps,
        "block_length_days": L,
        "effective_block_length_days": eff_L,
        "evaluation_duration_days": num_days,
        "available_moving_blocks": num_blocks,
        "blocks_sampled_per_replicate": blocks_per_rep,
        "calendar_days": ordered_days,
        "budget_k": int(budget_k),
        "triage_tie_handling": "deterministic_descending_score_ascending_event_idx",
        "bootstrap_seed": int(seed),
        "rng_algorithm": "PCG64",
        "reliability_threshold": float(reliability_threshold),
        "zero_positive_replicates": zero_positive_replicates,
        "valid_replicates": primary_ap_record["valid_replicates"],
        "undefined_replicates": primary_ap_record["undefined_replicates"],
        "valid_fraction": primary_ap_record["valid_fraction"],
        "interval_reliable": primary_ap_record["interval_reliable"],
        "metrics": results_by_metric,
        # Top-level convenience keys for primary comparison metrics
        "delta_ap_overall": results_by_metric["delta_ap_overall"],
        "delta_auroc_overall": results_by_metric["delta_auroc_overall"],
        "delta_macro_precision_at_k_all_days": results_by_metric[
            "delta_macro_precision_at_k_all_days"
        ],
        "delta_macro_precision_at_k_positive_days": results_by_metric[
            "delta_macro_precision_at_k_positive_days"
        ],
        "delta_micro_precision_at_k": results_by_metric["delta_micro_precision_at_k"],
        "delta_macro_recall_at_k_positive_days": results_by_metric[
            "delta_macro_recall_at_k_positive_days"
        ],
        "delta_recall_at_k": results_by_metric["delta_recall_at_k"],
        "delta_micro_recall_at_k": results_by_metric["delta_micro_recall_at_k"],
        "delta_mean_false_alarms_per_day": results_by_metric[
            "delta_mean_false_alarms_per_day"
        ],
    }


def run_bootstrap_with_sensitivity(
    predictions_model_a: pd.DataFrame | Mapping[int | str, pd.DataFrame] | Sequence[pd.DataFrame],
    predictions_model_b: pd.DataFrame | Mapping[int | str, pd.DataFrame] | Sequence[pd.DataFrame],
    annotations_df: pd.DataFrame,
    *,
    events_df: pd.DataFrame | None = None,
    n_replicates: int = 2000,
    primary_block_days: int = 7,
    sensitivity_block_days: Sequence[int] = (1, 14),
    seed: int = 42,
    budget_k: int = PRIMARY_TRIAGE_BUDGET,
    expected_days: Sequence[str] | None = None,
    span_contiguous_days: bool = True,
    reliability_threshold: float = 0.95,
    model_a_name: str = "model_a",
    model_b_name: str = "model_b",
) -> dict[str, Any]:
    """Run primary 7-day moving-block bootstrap alongside 1-day and 14-day sensitivity checks."""
    primary_res = run_paired_block_bootstrap(
        predictions_model_a,
        predictions_model_b,
        annotations_df,
        events_df=events_df,
        n_replicates=n_replicates,
        block_length_days=primary_block_days,
        seed=seed,
        budget_k=budget_k,
        expected_days=expected_days,
        span_contiguous_days=span_contiguous_days,
        reliability_threshold=reliability_threshold,
        model_a_name=model_a_name,
        model_b_name=model_b_name,
    )

    sensitivity_res: dict[str, dict[str, Any]] = {}
    for b_days in sensitivity_block_days:
        sensitivity_res[f"{int(b_days)}d"] = run_paired_block_bootstrap(
            predictions_model_a,
            predictions_model_b,
            annotations_df,
            events_df=events_df,
            n_replicates=n_replicates,
            block_length_days=int(b_days),
            seed=seed,
            budget_k=budget_k,
            expected_days=expected_days,
            span_contiguous_days=span_contiguous_days,
            reliability_threshold=reliability_threshold,
            model_a_name=model_a_name,
            model_b_name=model_b_name,
        )

    return {
        "primary_block_length_days": int(primary_block_days),
        "sensitivity_block_lengths_days": [int(d) for d in sensitivity_block_days],
        "primary": primary_res,
        f"primary_{int(primary_block_days)}d": primary_res,
        "sensitivity": sensitivity_res,
    }


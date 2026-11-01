"""Threshold-free ranking metrics and tie-aware daily SOC triage evaluation.

Implements the mathematical evaluation protocol from ``docs/protocol/03-2-Evaluation-and-Comparisons.md``
and ``docs/protocol/03-3-Interface-Spec.md``:
- Pooled and per-relation Average Precision (AP) and AUROC with shared-threshold tie handling
- Undefined-slice guards returning ``None`` (JSON ``null``) with explicit machine-readable reasons
- Source-calendar UTC day grouping supporting both ``datetime64[ns]`` and UNIX epoch timestamps
- Analytical hypergeometric expectation for tied scores at the daily review budget cutoff $k_d = \\min(K, N_d)$
- Deterministic ``(-score, +event_idx)`` top-$k_d$ triage metrics for side-by-side comparison
- Macro precision (all days vs. positive days), micro precision, macro/micro event recall, and
  peaceful-day false-alarm volume tracking across $K \\in \\{20, 50, 100\\}$
- Analytical hypergeometric and deterministic Scenario / Incident-level Recall@$K$
- Shared-budget and independent per-relation daily triage breakdowns
- Decomposed interpretability score summaries when optional sub-score columns are present
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.models.base import RELATION_DEVICE_EVENT, RELATION_SESSION_EVENT

DEFAULT_TRIAGE_BUDGETS: tuple[int, ...] = (20, 50, 100)
PRIMARY_TRIAGE_BUDGET: int = 50

DECOMPOSED_SCORE_COLUMNS: tuple[str, ...] = (
    "score_struct",
    "score_temp",
    "score_context",
    "score_cross",
    "score_event",
)


# ---------------------------------------------------------------------------
# 1. Schema Harmonization & Input Extraction Helpers
# ---------------------------------------------------------------------------


def resolve_score_series(df: pd.DataFrame) -> pd.Series:
    """Return the primary anomaly score Series from ``df`` (accepting ``score`` or ``score_total``)."""
    if "score" in df.columns:
        return df["score"]
    if "score_total" in df.columns:
        return df["score_total"]
    raise ValueError(
        "Evaluation DataFrame must contain a 'score' (or 'score_total') column."
    )


def derive_calendar_days(timestamps: pd.Series | Sequence[Any] | np.ndarray) -> np.ndarray:
    """Convert timestamps (``datetime64[ns]``, timezone-aware, or UNIX epoch seconds) to UTC ``YYYY-MM-DD`` strings.

    Parameters
    ----------
    timestamps : pd.Series | Sequence | np.ndarray
        Input event timestamps. Numeric integer/float arrays are interpreted as
        UNIX epoch seconds in UTC; ``datetime64`` values use their source calendar date
        (converted to UTC if timezone-aware).

    Returns
    -------
    np.ndarray
        1D array of ``str`` calendar dates formatted as ``"YYYY-MM-DD"``.
    """
    s = timestamps if isinstance(timestamps, pd.Series) else pd.Series(timestamps)
    if len(s) == 0:
        return np.empty(0, dtype="<U10")

    if s.isna().any():
        raise ValueError("Cannot derive calendar days from timestamps containing null/NaT values.")

    dtype = s.dtype
    if isinstance(dtype, pd.DatetimeTZDtype):
        dt_series = s.dt.tz_convert("UTC")
    elif pd.api.types.is_datetime64_any_dtype(dtype):
        dt_series = s
    elif pd.api.types.is_integer_dtype(dtype) or pd.api.types.is_float_dtype(dtype):
        dt_series = pd.to_datetime(s, unit="s", utc=True)
    else:
        # String or object timestamps
        dt_series = pd.to_datetime(s, utc=True)

    return dt_series.dt.strftime("%Y-%m-%d").to_numpy(dtype="<U10")


def _parse_membership_cell(val: Any) -> list[str]:
    """Normalize a single cell from ``scenario_id``, ``scenario_ids``, or ``incident_ids`` into active ID strings."""
    if val is None:
        return []
    if isinstance(val, (list, tuple, set, np.ndarray, pd.Series)):
        out: list[str] = []
        for item in val:
            out.extend(_parse_membership_cell(item))
        return out
    if pd.isna(val):
        return []
    if isinstance(val, (int, np.integer)):
        return [str(int(val))] if int(val) >= 1 else []
    if isinstance(val, (float, np.floating)):
        if not np.isfinite(val) or int(val) < 1:
            return []
        return [str(int(val))]

    text = str(val).strip()
    if not text or text.lower() in {"-1", "0", "none", "null", "nan", "[]"}:
        return []
    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1].strip()
        if not inner:
            return []
        parts = [p.strip().strip("'\"") for p in inner.split(",")]
        return [p for p in parts if p and p.lower() not in {"-1", "0", "none", "null", "nan"}]
    if "," in text or ";" in text or "|" in text:
        sep = "," if "," in text else (";" if ";" in text else "|")
        parts = [p.strip() for p in text.split(sep)]
        return [p for p in parts if p and p.lower() not in {"-1", "0", "none", "null", "nan"}]
    return [text]


def extract_entity_memberships(
    df: pd.DataFrame,
    *,
    preferred_columns: Sequence[str] = ("scenario_id", "scenario_ids", "incident_ids", "incident_id"),
) -> tuple[list[list[str]], str | None]:
    """Extract per-row active scenario/incident ID lists from ``df``.

    Supports:
    - Scalar integer/string columns (``scenario_id``, ``incident_id`` where ``-1``, ``0``, or ``None`` = background)
    - Sequence/list columns (``scenario_ids``, ``incident_ids`` as ``list[str]``, ``list[int]``, or delimited strings)

    Returns
    -------
    tuple[list[list[str]], str | None]
        A list of length ``len(df)`` mapping each positional row to its deduplicated list
        of active scenario/incident IDs, and the name of the resolved column (or ``None``).
    """
    n = len(df)
    if n == 0:
        for col in preferred_columns:
            if col in df.columns:
                return [], col
        return [], None

    resolved_col: str | None = None
    for col in preferred_columns:
        if col in df.columns:
            resolved_col = col
            break

    if resolved_col is None:
        return [[] for _ in range(n)], None

    raw_values = df[resolved_col].tolist()
    memberships: list[list[str]] = []
    for val in raw_values:
        parsed = _parse_membership_cell(val)
        # Preserve order while deduplicating within a single event
        seen: set[str] = set()
        deduped: list[str] = []
        for item in parsed:
            if item not in seen:
                seen.add(item)
                deduped.append(item)
        memberships.append(deduped)
    return memberships, resolved_col


# ---------------------------------------------------------------------------
# 2. Threshold-Free Ranking Metrics (03-2 §5 & 03-3 §4)
# ---------------------------------------------------------------------------


def _compute_binary_slice_ranking_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
) -> dict[str, Any]:
    """Compute AP and AUROC on a single 1D slice with undefined-slice guards.

    Rules (``03-2`` §5, ``03-3`` §4):
    - Shared-threshold tie handling via ``sklearn.metrics.average_precision_score``
      and ``sklearn.metrics.roc_auc_score`` without breaking ties by ``event_idx``.
    - If $N_{\\text{slice}} == 0$: AP is ``None`` (``"empty_slice"``), AUROC is ``None`` (``"empty_slice"``).
    - If $P == 0$: AP is ``None`` (``"no_positive_labels"``), AUROC is ``None`` (``"no_positive_labels"``).
    - If $N == 0$ ($P == N_{\\text{slice}} > 0$): AP is ``1.0``, AUROC is ``None`` (``"no_negative_labels"``).
    """
    n_total = int(len(labels))
    if n_total == 0:
        return {
            "n_events": 0,
            "n_positives": 0,
            "n_negatives": 0,
            "prevalence": None,
            "ap": None,
            "ap_status": "undefined",
            "ap_reason": "empty_slice",
            "auroc": None,
            "auroc_status": "undefined",
            "auroc_reason": "no_positive_labels" if False else "empty_slice",
        }

    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)

    n_pos = int(np.sum(y == 1))
    n_neg = int(n_total - n_pos)
    prevalence = float(n_pos / n_total)

    if n_pos == 0:
        return {
            "n_events": n_total,
            "n_positives": 0,
            "n_negatives": n_neg,
            "prevalence": 0.0,
            "ap": None,
            "ap_status": "undefined",
            "ap_reason": "no_positive_labels",
            "auroc": None,
            "auroc_status": "undefined",
            "auroc_reason": "no_positive_labels",
        }

    # P > 0: AP is well-defined (equals 1.0 when n_neg == 0)
    ap_val = float(average_precision_score(y, s))

    if n_neg == 0:
        return {
            "n_events": n_total,
            "n_positives": n_pos,
            "n_negatives": 0,
            "prevalence": 1.0,
            "ap": ap_val,
            "ap_status": "ok",
            "ap_reason": None,
            "auroc": None,
            "auroc_status": "undefined",
            "auroc_reason": "no_negative_labels",
        }

    auroc_val = float(roc_auc_score(y, s))
    return {
        "n_events": n_total,
        "n_positives": n_pos,
        "n_negatives": n_neg,
        "prevalence": prevalence,
        "ap": ap_val,
        "ap_status": "ok",
        "ap_reason": None,
        "auroc": auroc_val,
        "auroc_status": "ok",
        "auroc_reason": None,
    }


def compute_ranking_metrics(df: pd.DataFrame) -> dict[str, Any]:
    """Compute overall and per-relation AP and AUROC with shared-threshold tie handling.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing ``label`` (``0`` or ``1``), ``score`` (or ``score_total``),
        and optionally ``relation_id`` (``0 = SESSION_EVENT``, ``1 = DEVICE_EVENT``).

    Returns
    -------
    dict[str, Any]
        Dictionary containing:
        - ``ap_overall``, ``ap_session``, ``ap_device`` (``float | None``)
        - ``auroc_overall``, ``auroc_session``, ``auroc_device`` (``float | None``)
        - ``reasons``: mapping of each metric name to its undefined reason string or ``None``
        - ``metric_status``: detailed record per metric with ``value``, ``status``, ``reason``, and counts
        - ``slices``: per-slice count and prevalence breakdowns for ``overall``, ``session``, and ``device``
    """
    if "label" not in df.columns:
        raise ValueError("DataFrame passed to compute_ranking_metrics must contain 'label'.")

    score_series = resolve_score_series(df)
    scores_all = score_series.to_numpy(dtype=np.float64, na_value=np.nan)
    labels_all = df["label"].to_numpy(dtype=np.int64)

    if len(scores_all) > 0 and not np.all(np.isfinite(scores_all)):
        raise ValueError(
            "compute_ranking_metrics requires finite scores; found NaN or Inf values."
        )
    if len(labels_all) > 0 and not np.all(np.isin(labels_all, [0, 1])):
        raise ValueError("Column 'label' must contain only binary values 0 or 1.")

    overall_res = _compute_binary_slice_ranking_metrics(labels_all, scores_all)

    if "relation_id" in df.columns:
        rel_all = df["relation_id"].to_numpy(dtype=np.int64)
        sess_mask = rel_all == RELATION_SESSION_EVENT
        dev_mask = rel_all == RELATION_DEVICE_EVENT
        session_res = _compute_binary_slice_ranking_metrics(
            labels_all[sess_mask], scores_all[sess_mask]
        )
        device_res = _compute_binary_slice_ranking_metrics(
            labels_all[dev_mask], scores_all[dev_mask]
        )
    else:
        session_res = _compute_binary_slice_ranking_metrics(
            np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
        )
        device_res = _compute_binary_slice_ranking_metrics(
            np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
        )

    reasons: dict[str, str | None] = {
        "ap_overall": overall_res["ap_reason"],
        "ap_session": session_res["ap_reason"],
        "ap_device": device_res["ap_reason"],
        "auroc_overall": overall_res["auroc_reason"],
        "auroc_session": session_res["auroc_reason"],
        "auroc_device": device_res["auroc_reason"],
    }

    metric_status: dict[str, dict[str, Any]] = {
        "ap_overall": {
            "value": overall_res["ap"],
            "status": overall_res["ap_status"],
            "reason": overall_res["ap_reason"],
            "n_events": overall_res["n_events"],
            "n_positives": overall_res["n_positives"],
            "n_negatives": overall_res["n_negatives"],
        },
        "ap_session": {
            "value": session_res["ap"],
            "status": session_res["ap_status"],
            "reason": session_res["ap_reason"],
            "n_events": session_res["n_events"],
            "n_positives": session_res["n_positives"],
            "n_negatives": session_res["n_negatives"],
        },
        "ap_device": {
            "value": device_res["ap"],
            "status": device_res["ap_status"],
            "reason": device_res["ap_reason"],
            "n_events": device_res["n_events"],
            "n_positives": device_res["n_positives"],
            "n_negatives": device_res["n_negatives"],
        },
        "auroc_overall": {
            "value": overall_res["auroc"],
            "status": overall_res["auroc_status"],
            "reason": overall_res["auroc_reason"],
            "n_events": overall_res["n_events"],
            "n_positives": overall_res["n_positives"],
            "n_negatives": overall_res["n_negatives"],
        },
        "auroc_session": {
            "value": session_res["auroc"],
            "status": session_res["auroc_status"],
            "reason": session_res["auroc_reason"],
            "n_events": session_res["n_events"],
            "n_positives": session_res["n_positives"],
            "n_negatives": session_res["n_negatives"],
        },
        "auroc_device": {
            "value": device_res["auroc"],
            "status": device_res["auroc_status"],
            "reason": device_res["auroc_reason"],
            "n_events": device_res["n_events"],
            "n_positives": device_res["n_positives"],
            "n_negatives": device_res["n_negatives"],
        },
    }

    return {
        "ap_overall": overall_res["ap"],
        "ap_session": session_res["ap"],
        "ap_device": device_res["ap"],
        "auroc_overall": overall_res["auroc"],
        "auroc_session": session_res["auroc"],
        "auroc_device": device_res["auroc"],
        "reasons": reasons,
        "metric_status": metric_status,
        "slices": {
            "overall": overall_res,
            "session": session_res,
            "device": device_res,
        },
    }


# ---------------------------------------------------------------------------
# 3. Tie-Aware Daily SOC Triage Metrics (03-2 §6 & 03-3 §4)
# ---------------------------------------------------------------------------


def _hypergeometric_miss_probability(n_equal: int, m_scenario_equal: int, r_slots: int) -> float:
    """Compute exact probability that 0 of ``m_scenario_equal`` tied items are chosen in ``r_slots`` draws from ``n_equal``.

    Formula:
        $$P(\\text{miss}) = \\frac{\\binom{n_{=} - m}{r}}{\\binom{n_{=}}{r}}
        = \\prod_{j=0}^{r - 1} \\frac{n_{=} - m - j}{n_{=} - j}$$
    """
    if m_scenario_equal <= 0 or r_slots <= 0:
        return 1.0
    if r_slots > n_equal - m_scenario_equal:
        return 0.0
    prob = 1.0
    for j in range(r_slots):
        prob *= float(n_equal - m_scenario_equal - j) / float(n_equal - j)
    return float(np.clip(prob, 0.0, 1.0))


def _evaluate_single_day_at_k(
    scores_d: np.ndarray,
    labels_d: np.ndarray,
    event_idx_d: np.ndarray,
    relation_d: np.ndarray | None,
    budget_k: int,
) -> dict[str, Any]:
    """Compute analytical hypergeometric and deterministic top-K triage statistics for a single day $d$."""
    n_d = int(len(scores_d))
    if n_d == 0:
        return {
            "n_events": 0,
            "k_d": 0,
            "n_positives": 0,
            "is_empty": True,
            "is_peaceful": False,
            "is_positive": False,
            "cutoff_score": None,
            "num_strictly_above": 0,
            "num_tied_at_cutoff": 0,
            "remaining_slots_at_cutoff": 0,
            "has_boundary_tie": False,
            "expected_tp": 0.0,
            "expected_fp": 0.0,
            "precision": None,
            "recall": None,
            "deterministic_tp": 0,
            "deterministic_fp": 0,
            "deterministic_precision": None,
            "deterministic_recall": None,
            "strictly_above_mask": np.zeros(0, dtype=bool),
            "tied_at_cutoff_mask": np.zeros(0, dtype=bool),
            "deterministic_top_k_mask": np.zeros(0, dtype=bool),
            "by_relation": {},
        }

    k_d = int(min(int(budget_k), n_d))
    p_d = int(np.sum(labels_d == 1))

    # Deterministic order: (-score, +event_idx)
    det_order = np.lexsort((event_idx_d, -scores_d))
    cutoff_tau = float(scores_d[det_order[k_d - 1]])

    strictly_above_mask = scores_d > cutoff_tau
    tied_at_cutoff_mask = scores_d == cutoff_tau

    n_above = int(np.sum(strictly_above_mask))
    p_above = int(np.sum(labels_d[strictly_above_mask] == 1))

    n_equal = int(np.sum(tied_at_cutoff_mask))
    p_equal = int(np.sum(labels_d[tied_at_cutoff_mask] == 1))

    r_d = int(k_d - n_above)  # 1 <= r_d <= n_equal
    has_boundary_tie = bool(n_equal > r_d)

    expected_tp = float(p_above) + float(r_d) * (float(p_equal) / float(n_equal))
    expected_fp = float(k_d) - expected_tp

    prec_d = float(expected_tp / float(k_d))
    rec_d = float(expected_tp / float(p_d)) if p_d > 0 else None

    # Deterministic top-k_d slice
    det_top_indices = det_order[:k_d]
    det_top_mask = np.zeros(n_d, dtype=bool)
    det_top_mask[det_top_indices] = True

    det_tp = int(np.sum(labels_d[det_top_indices] == 1))
    det_fp = int(k_d - det_tp)
    det_prec = float(det_tp / float(k_d))
    det_rec = float(det_tp / float(p_d)) if p_d > 0 else None

    # Shared-budget relation breakdown (03-2 §6, 03-3 §4)
    by_rel_day: dict[str, dict[str, float | int]] = {}
    if relation_d is not None:
        for rel_id, rel_name in (
            (RELATION_SESSION_EVENT, "session"),
            (RELATION_DEVICE_EVENT, "device"),
        ):
            rel_mask = relation_d == rel_id
            n_rel = int(np.sum(rel_mask))
            p_rel = int(np.sum(labels_d[rel_mask] == 1))
            n_above_rel = int(np.sum(strictly_above_mask & rel_mask))
            p_above_rel = int(np.sum(labels_d[strictly_above_mask & rel_mask] == 1))
            n_equal_rel = int(np.sum(tied_at_cutoff_mask & rel_mask))
            p_equal_rel = int(np.sum(labels_d[tied_at_cutoff_mask & rel_mask] == 1))

            exp_selected_rel = float(n_above_rel) + float(r_d) * (
                float(n_equal_rel) / float(n_equal)
            )
            exp_tp_rel = float(p_above_rel) + float(r_d) * (
                float(p_equal_rel) / float(n_equal)
            )
            det_selected_rel = int(np.sum(det_top_mask & rel_mask))
            det_tp_rel = int(np.sum((labels_d == 1) & det_top_mask & rel_mask))

            by_rel_day[rel_name] = {
                "n_events": n_rel,
                "n_positives": p_rel,
                "expected_selected_alerts": exp_selected_rel,
                "expected_tp": exp_tp_rel,
                "expected_fp": exp_selected_rel - exp_tp_rel,
                "deterministic_selected_alerts": det_selected_rel,
                "deterministic_tp": det_tp_rel,
                "deterministic_fp": det_selected_rel - det_tp_rel,
            }

    return {
        "n_events": n_d,
        "k_d": k_d,
        "n_positives": p_d,
        "is_empty": False,
        "is_peaceful": bool(p_d == 0),
        "is_positive": bool(p_d > 0),
        "cutoff_score": cutoff_tau,
        "num_strictly_above": n_above,
        "num_tied_at_cutoff": n_equal,
        "remaining_slots_at_cutoff": r_d,
        "has_boundary_tie": has_boundary_tie,
        "expected_tp": expected_tp,
        "expected_fp": expected_fp,
        "precision": prec_d,
        "recall": rec_d,
        "deterministic_tp": det_tp,
        "deterministic_fp": det_fp,
        "deterministic_precision": det_prec,
        "deterministic_recall": det_rec,
        "strictly_above_mask": strictly_above_mask,
        "tied_at_cutoff_mask": tied_at_cutoff_mask,
        "deterministic_top_k_mask": det_top_mask,
        "by_relation": by_rel_day,
    }


def _compute_entity_recall_from_day_results(
    day_Order: Sequence[str],
    day_row_indices: Mapping[str, np.ndarray],
    day_eval_results: Mapping[str, dict[str, Any]],
    labels_all: np.ndarray,
    memberships: Sequence[Sequence[str]],
) -> dict[str, Any]:
    """Compute analytical hypergeometric and deterministic entity (scenario/incident) Recall@K."""
    # Identify all active entities with at least one positive event in the split
    entity_positive_rows: dict[str, list[int]] = {}
    for row_idx, (lbl, ents) in enumerate(zip(labels_all, memberships, strict=True)):
        if int(lbl) == 1 and ents:
            for ent_id in ents:
                entity_positive_rows.setdefault(ent_id, []).append(row_idx)

    active_entities = sorted(entity_positive_rows.keys())
    if not active_entities:
        return {
            "active_count": 0,
            "recall_at_k": None,
            "deterministic_recall_at_k": None,
            "reason": "no_active_scenarios",
            "per_entity_detection_prob": {},
            "per_entity_deterministic_detected": {},
        }

    # Map each row index to its local positional index within its calendar day
    row_to_day_and_local: dict[int, tuple[str, int]] = {}
    for d_str in day_Order:
        rows_d = day_row_indices[d_str]
        for local_i, global_r in enumerate(rows_d):
            row_to_day_and_local[int(global_r)] = (d_str, local_i)

    per_entity_prob: dict[str, float] = {}
    per_entity_det: dict[str, bool] = {}

    for ent_id in active_entities:
        pos_rows = entity_positive_rows[ent_id]
        # Group positive rows of entity `ent_id` by calendar day
        rows_by_day: dict[str, list[int]] = {}
        for r_idx in pos_rows:
            if r_idx in row_to_day_and_local:
                d_str, local_i = row_to_day_and_local[r_idx]
                rows_by_day.setdefault(d_str, []).append(local_i)

        miss_prob_all_days = 1.0
        det_caught = False

        for d_str, local_indices in rows_by_day.items():
            d_res = day_eval_results[d_str]
            if d_res["is_empty"]:
                continue

            local_arr = np.asarray(local_indices, dtype=np.int64)
            above_mask_d = d_res["strictly_above_mask"]
            tied_mask_d = d_res["tied_at_cutoff_mask"]
            det_mask_d = d_res["deterministic_top_k_mask"]

            if np.any(det_mask_d[local_arr]):
                det_caught = True

            if np.any(above_mask_d[local_arr]):
                miss_prob_d = 0.0
            else:
                m_c_d = int(np.sum(tied_mask_d[local_arr]))
                n_equal_d = int(d_res["num_tied_at_cutoff"])
                r_d = int(d_res["remaining_slots_at_cutoff"])
                miss_prob_d = _hypergeometric_miss_probability(n_equal_d, m_c_d, r_d)

            miss_prob_all_days *= miss_prob_d

        detect_prob = float(1.0 - miss_prob_all_days)
        per_entity_prob[ent_id] = detect_prob
        per_entity_det[ent_id] = det_caught

    mean_prob = float(np.mean(list(per_entity_prob.values())))
    mean_det = float(np.mean([1.0 if v else 0.0 for v in per_entity_det.values()]))

    return {
        "active_count": len(active_entities),
        "recall_at_k": mean_prob,
        "deterministic_recall_at_k": mean_det,
        "reason": None,
        "per_entity_detection_prob": per_entity_prob,
        "per_entity_deterministic_detected": per_entity_det,
    }


def compute_daily_triage_metrics_for_k(
    df: pd.DataFrame,
    budget_k: int = PRIMARY_TRIAGE_BUDGET,
    *,
    expected_days: Sequence[str] | None = None,
    span_contiguous_days: bool = True,
    include_per_day_breakdown: bool = True,
) -> dict[str, Any]:
    """Compute tie-aware and deterministic daily SOC triage metrics for a single budget $K$.

    Parameters
    ----------
    df : pd.DataFrame
        Scored event DataFrame containing ``label``, ``score`` (or ``score_total``),
        and ``timestamp`` (or ``calendar_day``).
    budget_k : int, default=50
        Daily review budget $K$ (shared across both relation families).
    expected_days : Sequence[str] | None, default=None
        Optional explicit list of ``YYYY-MM-DD`` calendar days in the split (used to
        account for empty days $N_d == 0$ at the boundaries or explicitly passed).
    span_contiguous_days : bool, default=True
        If ``True`` and ``expected_days`` is ``None``, automatically spans all contiguous
        calendar dates from ``min(calendar_day)`` to ``max(calendar_day)`` inclusive so any
        intervening day with 0 events is recorded in ``empty_days_count``.
    include_per_day_breakdown : bool, default=True
        Whether to include the per-day list of triage records in ``per_day``.
    """
    if int(budget_k) < 1:
        raise ValueError(f"budget_k must be >= 1, got {budget_k}.")
    if "label" not in df.columns:
        raise ValueError("DataFrame passed to compute_daily_triage_metrics_for_k must contain 'label'.")

    score_series = resolve_score_series(df)
    scores_all = score_series.to_numpy(dtype=np.float64, na_value=np.nan)
    labels_all = df["label"].to_numpy(dtype=np.int64)

    if len(scores_all) > 0 and not np.all(np.isfinite(scores_all)):
        raise ValueError("Daily triage evaluation requires finite scores; found NaN or Inf.")

    if "event_idx" in df.columns:
        event_idx_all = df["event_idx"].to_numpy(dtype=np.int64)
    else:
        event_idx_all = np.arange(len(df), dtype=np.int64)

    relation_all = (
        df["relation_id"].to_numpy(dtype=np.int64)
        if "relation_id" in df.columns
        else None
    )

    if "calendar_day" in df.columns:
        cal_days = df["calendar_day"].astype(str).to_numpy(dtype="<U10")
    elif "timestamp" in df.columns:
        cal_days = derive_calendar_days(df["timestamp"])
    else:
        raise ValueError("DataFrame must contain 'timestamp' or 'calendar_day'.")

    # Group row indices by calendar day
    day_row_indices: dict[str, np.ndarray] = {}
    if len(cal_days) > 0:
        unique_days, inverse_idx = np.unique(cal_days, return_inverse=True)
        for d_i, d_str in enumerate(unique_days):
            day_row_indices[str(d_str)] = np.flatnonzero(inverse_idx == d_i)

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

    day_eval_results: dict[str, dict[str, Any]] = {}
    for d_str in ordered_days:
        rows_d = day_row_indices[d_str]
        rel_d = relation_all[rows_d] if relation_all is not None else None
        day_eval_results[d_str] = _evaluate_single_day_at_k(
            scores_d=scores_all[rows_d],
            labels_d=labels_all[rows_d],
            event_idx_d=event_idx_all[rows_d],
            relation_d=rel_d,
            budget_k=int(budget_k),
        )

    empty_days = [d for d in ordered_days if day_eval_results[d]["is_empty"]]
    eval_days = [d for d in ordered_days if not day_eval_results[d]["is_empty"]]
    pos_days = [d for d in eval_days if day_eval_results[d]["is_positive"]]
    peaceful_days = [d for d in eval_days if day_eval_results[d]["is_peaceful"]]

    empty_days_count = len(empty_days)
    evaluated_days_count = len(eval_days)
    positive_days_count = len(pos_days)
    peaceful_days_count = len(peaceful_days)

    total_k_d = int(sum(day_eval_results[d]["k_d"] for d in eval_days))
    total_positives = int(sum(day_eval_results[d]["n_positives"] for d in eval_days))

    # Analytical hypergeometric expectations
    total_exp_tp = float(sum(day_eval_results[d]["expected_tp"] for d in eval_days))
    total_exp_fp = float(sum(day_eval_results[d]["expected_fp"] for d in eval_days))

    macro_prec_all = (
        float(np.mean([day_eval_results[d]["precision"] for d in eval_days]))
        if evaluated_days_count > 0
        else None
    )
    macro_prec_pos = (
        float(np.mean([day_eval_results[d]["precision"] for d in pos_days]))
        if positive_days_count > 0
        else None
    )
    micro_prec = float(total_exp_tp / float(total_k_d)) if total_k_d > 0 else None

    macro_rec_pos = (
        float(np.mean([day_eval_results[d]["recall"] for d in pos_days]))
        if positive_days_count > 0
        else None
    )
    micro_rec = float(total_exp_tp / float(total_positives)) if total_positives > 0 else None

    mean_fa_all = (
        float(np.mean([day_eval_results[d]["expected_fp"] for d in eval_days]))
        if evaluated_days_count > 0
        else None
    )
    mean_fa_peaceful = (
        float(np.mean([day_eval_results[d]["expected_fp"] for d in peaceful_days]))
        if peaceful_days_count > 0
        else None
    )

    max_tied_at_cutoff = (
        int(max(day_eval_results[d]["num_tied_at_cutoff"] for d in eval_days))
        if evaluated_days_count > 0
        else 0
    )
    days_with_boundary_ties = int(
        sum(1 for d in eval_days if day_eval_results[d]["has_boundary_tie"])
    )

    # Deterministic (-score, +event_idx) aggregations
    total_det_tp = int(sum(day_eval_results[d]["deterministic_tp"] for d in eval_days))
    total_det_fp = int(sum(day_eval_results[d]["deterministic_fp"] for d in eval_days))

    det_macro_prec_all = (
        float(np.mean([day_eval_results[d]["deterministic_precision"] for d in eval_days]))
        if evaluated_days_count > 0
        else None
    )
    det_macro_prec_pos = (
        float(np.mean([day_eval_results[d]["deterministic_precision"] for d in pos_days]))
        if positive_days_count > 0
        else None
    )
    det_micro_prec = float(total_det_tp / float(total_k_d)) if total_k_d > 0 else None
    det_macro_rec_pos = (
        float(np.mean([day_eval_results[d]["deterministic_recall"] for d in pos_days]))
        if positive_days_count > 0
        else None
    )
    det_micro_rec = float(total_det_tp / float(total_positives)) if total_positives > 0 else None
    det_mean_fa_all = (
        float(np.mean([day_eval_results[d]["deterministic_fp"] for d in eval_days]))
        if evaluated_days_count > 0
        else None
    )
    det_mean_fa_peaceful = (
        float(np.mean([day_eval_results[d]["deterministic_fp"] for d in peaceful_days]))
        if peaceful_days_count > 0
        else None
    )

    # Scenario & Incident Recall@K
    scen_memberships, scen_col = extract_entity_memberships(
        df,
        preferred_columns=("scenario_id", "scenario_ids", "incident_ids", "incident_id"),
    )
    scen_res = _compute_entity_recall_from_day_results(
        day_Order=ordered_days,
        day_row_indices=day_row_indices,
        day_eval_results=day_eval_results,
        labels_all=labels_all,
        memberships=scen_memberships,
    )

    inc_memberships, inc_col = extract_entity_memberships(
        df,
        preferred_columns=("incident_ids", "incident_id", "scenario_id", "scenario_ids"),
    )
    inc_res = _compute_entity_recall_from_day_results(
        day_Order=ordered_days,
        day_row_indices=day_row_indices,
        day_eval_results=day_eval_results,
        labels_all=labels_all,
        memberships=inc_memberships,
    )

    # Shared-budget per-relation triage summary (03-2 §6, 03-3 §4)
    by_relation_shared: dict[str, dict[str, Any]] = {}
    if relation_all is not None:
        for rel_name in ("session", "device"):
            rel_n_events = int(
                sum(day_eval_results[d]["by_relation"][rel_name]["n_events"] for d in eval_days)
            )
            rel_n_pos = int(
                sum(day_eval_results[d]["by_relation"][rel_name]["n_positives"] for d in eval_days)
            )
            rel_exp_sel = float(
                sum(
                    day_eval_results[d]["by_relation"][rel_name]["expected_selected_alerts"]
                    for d in eval_days
                )
            )
            rel_exp_tp = float(
                sum(
                    day_eval_results[d]["by_relation"][rel_name]["expected_tp"]
                    for d in eval_days
                )
            )
            rel_det_sel = int(
                sum(
                    day_eval_results[d]["by_relation"][rel_name]["deterministic_selected_alerts"]
                    for d in eval_days
                )
            )
            rel_det_tp = int(
                sum(
                    day_eval_results[d]["by_relation"][rel_name]["deterministic_tp"]
                    for d in eval_days
                )
            )
            by_relation_shared[rel_name] = {
                "n_events": rel_n_events,
                "n_positives": rel_n_pos,
                "expected_selected_alerts": rel_exp_sel,
                "expected_tp": rel_exp_tp,
                "expected_fp": rel_exp_sel - rel_exp_tp,
                "micro_precision_from_shared_budget": (
                    float(rel_exp_tp / rel_exp_sel) if rel_exp_sel > 0.0 else None
                ),
                "micro_recall_from_shared_budget": (
                    float(rel_exp_tp / float(rel_n_pos)) if rel_n_pos > 0 else None
                ),
                "deterministic_selected_alerts": rel_det_sel,
                "deterministic_tp": rel_det_tp,
                "deterministic_micro_precision_from_shared_budget": (
                    float(rel_det_tp / float(rel_det_sel)) if rel_det_sel > 0 else None
                ),
                "deterministic_micro_recall_from_shared_budget": (
                    float(rel_det_tp / float(rel_n_pos)) if rel_n_pos > 0 else None
                ),
            }

    reasons: dict[str, str | None] = {
        "macro_precision_at_k_all_days": (
            None if evaluated_days_count > 0 else "no_evaluated_days"
        ),
        "macro_precision_at_k_positive_days": (
            None if positive_days_count > 0 else "no_positive_labels"
        ),
        "micro_precision_at_k": None if total_k_d > 0 else "no_evaluated_days",
        "macro_recall_at_k_positive_days": (
            None if positive_days_count > 0 else "no_positive_labels"
        ),
        "micro_recall_at_k": None if total_positives > 0 else "no_positive_labels",
        "mean_false_alarms_per_day": (
            None if evaluated_days_count > 0 else "no_evaluated_days"
        ),
        "mean_false_alarms_peaceful_days": (
            None if peaceful_days_count > 0 else "no_peaceful_days"
        ),
        "scenario_recall_at_k": scen_res["reason"],
        "incident_recall_at_k": inc_res["reason"],
    }

    per_day_records: list[dict[str, Any]] = []
    if include_per_day_breakdown:
        for d_str in ordered_days:
            r = day_eval_results[d_str]
            per_day_records.append(
                {
                    "calendar_day": d_str,
                    "n_events": r["n_events"],
                    "k_d": r["k_d"],
                    "n_positives": r["n_positives"],
                    "is_empty": r["is_empty"],
                    "is_peaceful": r["is_peaceful"],
                    "is_positive": r["is_positive"],
                    "cutoff_score": r["cutoff_score"],
                    "num_strictly_above": r["num_strictly_above"],
                    "num_tied_at_cutoff": r["num_tied_at_cutoff"],
                    "remaining_slots_at_cutoff": r["remaining_slots_at_cutoff"],
                    "has_boundary_tie": r["has_boundary_tie"],
                    "expected_tp": r["expected_tp"],
                    "expected_fp": r["expected_fp"],
                    "precision": r["precision"],
                    "recall": r["recall"],
                    "deterministic_tp": r["deterministic_tp"],
                    "deterministic_fp": r["deterministic_fp"],
                    "deterministic_precision": r["deterministic_precision"],
                    "deterministic_recall": r["deterministic_recall"],
                }
            )

    return {
        "budget_k": int(budget_k),
        "total_calendar_days": len(ordered_days),
        "evaluated_days_count": evaluated_days_count,
        "empty_days_count": empty_days_count,
        "positive_days_count": positive_days_count,
        "peaceful_days_count": peaceful_days_count,
        "total_selected_alerts": total_k_d,
        "total_positives": total_positives,
        "expected_true_positives": total_exp_tp,
        "expected_false_alarms": total_exp_fp,
        "macro_precision_at_k_all_days": macro_prec_all,
        "macro_precision_at_k": macro_prec_all,
        "macro_precision_at_k_positive_days": macro_prec_pos,
        "micro_precision_at_k": micro_prec,
        "macro_recall_at_k_positive_days": macro_rec_pos,
        "macro_recall_at_k": macro_rec_pos,
        "recall_at_k": macro_rec_pos,
        "micro_recall_at_k": micro_rec,
        "mean_false_alarms_per_day": mean_fa_all,
        "mean_false_alarms_peaceful_days": mean_fa_peaceful,
        "max_tied_at_cutoff": max_tied_at_cutoff,
        "days_with_boundary_ties_count": days_with_boundary_ties,
        "scenario_column_used": scen_col,
        "active_scenarios_count": scen_res["active_count"],
        "scenario_recall_at_k": scen_res["recall_at_k"],
        "per_scenario_detection_prob": scen_res["per_entity_detection_prob"],
        "incident_column_used": inc_col,
        "active_incidents_count": inc_res["active_count"],
        "incident_recall_at_k": inc_res["recall_at_k"],
        "per_incident_detection_prob": inc_res["per_entity_detection_prob"],
        "deterministic": {
            "total_true_positives": total_det_tp,
            "total_false_alarms": total_det_fp,
            "macro_precision_at_k_all_days": det_macro_prec_all,
            "macro_precision_at_k_positive_days": det_macro_prec_pos,
            "micro_precision_at_k": det_micro_prec,
            "macro_recall_at_k_positive_days": det_macro_rec_pos,
            "micro_recall_at_k": det_micro_rec,
            "mean_false_alarms_per_day": det_mean_fa_all,
            "mean_false_alarms_peaceful_days": det_mean_fa_peaceful,
            "scenario_recall_at_k": scen_res["deterministic_recall_at_k"],
            "incident_recall_at_k": inc_res["deterministic_recall_at_k"],
        },
        "deterministic_macro_precision_at_k_all_days": det_macro_prec_all,
        "deterministic_macro_precision_at_k_positive_days": det_macro_prec_pos,
        "deterministic_micro_precision_at_k": det_micro_prec,
        "deterministic_macro_recall_at_k_positive_days": det_macro_rec_pos,
        "deterministic_micro_recall_at_k": det_micro_rec,
        "deterministic_mean_false_alarms_per_day": det_mean_fa_all,
        "deterministic_mean_false_alarms_peaceful_days": det_mean_fa_peaceful,
        "deterministic_scenario_recall_at_k": scen_res["deterministic_recall_at_k"],
        "deterministic_incident_recall_at_k": inc_res["deterministic_recall_at_k"],
        "by_relation_from_shared_budget": by_relation_shared,
        "reasons": reasons,
        "per_day": per_day_records,
    }


def compute_daily_triage_metrics(
    df: pd.DataFrame,
    *,
    budgets: Sequence[int] = DEFAULT_TRIAGE_BUDGETS,
    primary_k: int = PRIMARY_TRIAGE_BUDGET,
    expected_days: Sequence[str] | None = None,
    span_contiguous_days: bool = True,
    include_per_day_breakdown: bool = True,
) -> dict[str, Any]:
    """Compute tie-aware daily SOC triage metrics across budgets $K \\in \\{20, 50, 100\\}$.

    Returns a dictionary containing:
    - ``primary_k``: ``int`` (default ``50``)
    - ``by_k``: mapping ``{"20": ..., "50": ..., "100": ...}`` (and integer keys ``20, 50, 100``
      under ``by_k_int``)
    - Top-level aliases for all ``primary_k`` metrics (e.g. ``macro_precision_at_k_all_days``,
      ``macro_precision_at_k_positive_days``, ``micro_precision_at_k``,
      ``macro_recall_at_k_positive_days``, ``micro_recall_at_k``, ``scenario_recall_at_k``,
      ``mean_false_alarms_per_day``, ``mean_false_alarms_peaceful_days``, ``empty_days_count``)
      plus suffixed keys ``*_at_20``, ``*_at_50``, ``*_at_100``.
    """
    unique_budgets = sorted({int(k) for k in budgets} | {int(primary_k)})
    by_k_str: dict[str, dict[str, Any]] = {}

    for k in unique_budgets:
        by_k_str[str(k)] = compute_daily_triage_metrics_for_k(
            df,
            budget_k=k,
            expected_days=expected_days,
            span_contiguous_days=span_contiguous_days,
            include_per_day_breakdown=include_per_day_breakdown,
        )

    primary_res = by_k_str[str(int(primary_k))]
    out: dict[str, Any] = dict(primary_res)
    out["primary_k"] = int(primary_k)
    out["budgets_evaluated"] = unique_budgets
    out["by_k"] = by_k_str

    for k in unique_budgets:
        k_res = by_k_str[str(k)]
        out[f"macro_precision_at_{k}_all_days"] = k_res["macro_precision_at_k_all_days"]
        out[f"macro_precision_at_{k}_positive_days"] = k_res[
            "macro_precision_at_k_positive_days"
        ]
        out[f"micro_precision_at_{k}"] = k_res["micro_precision_at_k"]
        out[f"macro_recall_at_{k}_positive_days"] = k_res["macro_recall_at_k_positive_days"]
        out[f"micro_recall_at_{k}"] = k_res["micro_recall_at_k"]
        out[f"scenario_recall_at_{k}"] = k_res["scenario_recall_at_k"]
        out[f"incident_recall_at_{k}"] = k_res["incident_recall_at_k"]
        out[f"mean_false_alarms_per_day_at_{k}"] = k_res["mean_false_alarms_per_day"]
        out[f"mean_false_alarms_peaceful_days_at_{k}"] = k_res[
            "mean_false_alarms_peaceful_days"
        ]

    return out


# ---------------------------------------------------------------------------
# 4. Decomposed Interpretability Score Diagnostics (03-3 §4 Optional Columns)
# ---------------------------------------------------------------------------


def summarize_decomposed_scores(
    df: pd.DataFrame,
    *,
    top_k: int = PRIMARY_TRIAGE_BUDGET,
) -> dict[str, Any] | None:
    """Summarize optional decomposed sub-score columns when present in ``df``.

    Inspects ``score_struct``, ``score_temp``, ``score_context``, ``score_cross``, and ``score_event``.
    Returns ``None`` if none of these columns are present.
    """
    present_cols = [c for c in DECOMPOSED_SCORE_COLUMNS if c in df.columns]
    if not present_cols:
        return None

    n = len(df)
    summary: dict[str, Any] = {
        "present_columns": present_cols,
        "all_finite": True,
        "components": {},
    }

    if n == 0:
        return summary

    # Determine top-K overall rows for top-alert contribution diagnostics
    top_mask = np.zeros(n, dtype=bool)
    if "score" in df.columns or "score_total" in df.columns:
        s_main = resolve_score_series(df).to_numpy(dtype=np.float64, na_value=np.nan)
        if np.all(np.isfinite(s_main)):
            k_eff = min(int(top_k), n)
            top_idx = np.argsort(-s_main, kind="mergesort")[:k_eff]
            top_mask[top_idx] = True

    comp_arrays: dict[str, np.ndarray] = {}
    for col in present_cols:
        arr = df[col].to_numpy(dtype=np.float64, na_value=np.nan)
        is_fin = bool(np.all(np.isfinite(arr)))
        if not is_fin:
            summary["all_finite"] = False
        fin_vals = arr[np.isfinite(arr)]
        comp_arrays[col] = arr

        if len(fin_vals) == 0:
            summary["components"][col] = {
                "all_finite": is_fin,
                "finite_count": 0,
                "mean": None,
                "std": None,
                "median": None,
                "p90": None,
                "p99": None,
                "top_k_mean": None,
            }
        else:
            top_vals = arr[top_mask & np.isfinite(arr)]
            summary["components"][col] = {
                "all_finite": is_fin,
                "finite_count": int(len(fin_vals)),
                "mean": float(np.mean(fin_vals)),
                "std": float(np.std(fin_vals)),
                "median": float(np.median(fin_vals)),
                "p90": float(np.percentile(fin_vals, 90.0)),
                "p99": float(np.percentile(fin_vals, 99.0)),
                "top_k_mean": (
                    float(np.mean(top_vals)) if len(top_vals) > 0 else None
                ),
            }

    return summary


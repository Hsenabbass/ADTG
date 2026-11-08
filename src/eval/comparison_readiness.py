"""Task 6.1A: Independent Comparison Preparation — Configuration, Ledger, Alignment & Freeze Schemas.

Implements the comparison-readiness utilities specified in ``docs/evaluation/06-1-Comparison-Readiness.md``
and ``Plan/Milestones/06-Controlled-Evaluation.md`` without modifying Milestone 04's fixed
``src/eval/experiments.py`` runner or opening held-out test data:
1. Canonical hyperparameter normalization, SHA-256 ``config_id`` and ``trial_id`` hashing, and
   bounded candidate search space definitions for ``EdgeBankDetector``, ``MidasRDetector``, and
   ``IsolationForestDetector``.
2. Cumulative validation trial budget ledger tracking configuration trials separately from
   stochastic seed repetitions (``42, 43, 44``) and frozen-checkpoint evaluations across M4, M5, and M6,
   including M4 Trial-0 provenance retention and reuse-eligibility verification.
3. Deterministic validation selection rule (maximizing pooled validation AP across required seeds,
   excluding failed/incomplete/pilot runs, with deterministic tie-breaking).
4. Deterministic-to-stochastic seed alignment (broadcasting a 1-run deterministic prediction table
   across aligned stochastic seeds ``42, 43, 44`` for paired moving-block bootstrap comparisons).
5. Pre-test freeze manifest and held-out reproduction traceability validators.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from src.eval.bootstrap import (
    run_bootstrap_with_sensitivity,
    run_paired_block_bootstrap,
    summarize_multi_seed_runs,
)
from src.eval.metrics import PRIMARY_TRIAGE_BUDGET
from src.eval.runner import sanitize_for_json
from src.eval.validation import require_exact_ids, require_valid_scores


# ---------------------------------------------------------------------------
# 1. Canonical Constants & M4 Provenance Baseline Inventory
# ---------------------------------------------------------------------------

STOCHASTIC_SEEDS: tuple[int, ...] = (42, 43, 44)
DETERMINISTIC_SEEDS: tuple[int, ...] = (42,)

M4_RECORDED_GIT_COMMIT: str = "732740692d6310f911450e26c2eabe3142c7fc43"
M4_RECORDED_MANIFEST_SHA256: str = (
    "373220e61f7ca69fa6e4568638686e8278826d4890e3b02f48eea1c48ee5e592"
)
M4_PROTOCOL_VERSION: str = "03-Main-2026-11-04"
M4_TIME_CAP_SECONDS_PER_RUN: int = 7200

# Execution-only keys excluded when computing the mathematical hyperparameter config_id
EXECUTION_ONLY_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "seed",
        "n_jobs",
        "use_precomputed_elapsed",
        "num_engineered_features",
        "manifest_verified",
        "dataset",
        "validation_trials",
        "parameter_search",
    }
)

BASELINE_MODEL_FAMILIES: tuple[str, ...] = ("edgebank", "midas_r", "iforest")

MODEL_DETERMINISM_MAP: dict[str, bool] = {
    "edgebank": True,
    "midas_r": False,
    "iforest": False,
    "ctdg_reference_lambda0": False,
    "ctdg_proposed_lambda_pos": False,
    "ctdg_same_relation_control": False,
    "ctdg_shuffled_training_control": False,
}

BASELINE_M4_FIXED_SETTINGS: dict[str, dict[str, Any]] = {
    "edgebank": {
        "model": "EdgeBankDetector",
        "mode": "infinite",
        "window_seconds": None,
        "window_span_fraction": None,
        "scoring": "binary",
        "key_mode": "directed_pair",
    },
    "midas_r": {
        "model": "MidasRDetector",
        "num_rows": 2,
        "num_buckets": 2719,
        "tick_width_seconds": 60.0,
        "decay_factor": 0.5,
        "use_log1p": False,
        "causal_adaptation": "score_before_update_hypothetical_plus_one",
    },
    "iforest": {
        "model": "IsolationForestDetector",
        "n_estimators": 150,
        "max_samples": "auto",
        "contamination": "auto",
        "rolling_windows_seconds": [3600.0, 86400.0],
        "categorical_encoding": "one_hot",
        "missing_elapsed_strategy": "zero",
    },
}

# Bounded candidate hyperparameter spaces declared in 6.1A for M6.2 validation tuning.
# Note: Isolation Forest rolling_windows_seconds remains provisional beyond (3600.0, 86400.0)
# until M5 fixes the learned CTDG history lookback horizon H_max.
BASELINE_BOUNDED_SEARCH_AXES: dict[str, dict[str, Any]] = {
    "edgebank": {
        "key_mode": ["directed_pair"],
        "candidates": [
            {
                "mode": "infinite",
                "window_seconds": None,
                "window_span_fraction": None,
                "scoring": "binary",
                "key_mode": "directed_pair",
            },
            {
                "mode": "infinite",
                "window_seconds": None,
                "window_span_fraction": None,
                "scoring": "inverse_count",
                "key_mode": "directed_pair",
            },
            {
                "mode": "windowed",
                "window_seconds": 86400.0,
                "window_span_fraction": None,
                "scoring": "binary",
                "key_mode": "directed_pair",
            },
            {
                "mode": "windowed",
                "window_seconds": 604800.0,
                "window_span_fraction": None,
                "scoring": "binary",
                "key_mode": "directed_pair",
            },
            {
                "mode": "windowed",
                "window_seconds": 2592000.0,
                "window_span_fraction": None,
                "scoring": "binary",
                "key_mode": "directed_pair",
            },
            {
                "mode": "windowed",
                "window_seconds": None,
                "window_span_fraction": 0.10,
                "scoring": "binary",
                "key_mode": "directed_pair",
            },
            {
                "mode": "windowed",
                "window_seconds": 604800.0,
                "window_span_fraction": None,
                "scoring": "inverse_count",
                "key_mode": "directed_pair",
            },
            {
                "mode": "windowed",
                "window_seconds": 2592000.0,
                "window_span_fraction": None,
                "scoring": "inverse_count",
                "key_mode": "directed_pair",
            },
        ],
        "disclosed_restrictions": (
            "Endpoint-only baseline per 03-2 §4; key_mode='typed_pair' is an optional diagnostic "
            "and is excluded from primary EdgeBank validation tuning so the method is not "
            "silently redefined."
        ),
    },
    "midas_r": {
        "tick_width_seconds": [60.0, 300.0, 900.0, 3600.0],
        "decay_factor": [0.3, 0.5, 0.8],
        "sketch_dimensions": [
            {"num_rows": 2, "num_buckets": 2719},
            {"num_rows": 3, "num_buckets": 2719},
            {"num_rows": 2, "num_buckets": 4099},
        ],
        "use_log1p": [False],
        "causal_adaptation": ["score_before_update_hypothetical_plus_one"],
        "disclosed_restrictions": (
            "Preserves M3/M4 timestamp-group score-before-update adaptation and native chi-squared "
            "score direction. Monotonic use_log1p is fixed to False so trial budget is not wasted "
            "on rank-invariant transformations."
        ),
    },
    "iforest": {
        "n_estimators": [100, 150, 300],
        "max_samples": ["auto", 512, 2048],
        "categorical_encoding": ["one_hot", "frequency"],
        "missing_elapsed_strategy": ["zero", "train_median"],
        "contamination": ["auto"],
        "rolling_windows_seconds_Confirmed": [[3600.0, 86400.0]],
        "rolling_windows_seconds_Provisional_M5": [
            [3600.0, 86400.0],
            [3600.0, 86400.0, 604800.0],
        ],
        "disclosed_restrictions": (
            "All encoders, imputers, scalers, and trees fit strictly on train. "
            "Additional rolling count windows beyond (3600s, 86400s) remain provisional until M5 "
            "fixes the learned CTDG history horizon so tabular summaries match history limits."
        ),
    },
}


# ---------------------------------------------------------------------------
# 2. Canonical Serialization & Deterministic Identity Hashing
# ---------------------------------------------------------------------------


def canonical_json_dumps(payload: Any) -> str:
    """Serialize ``payload`` to canonical RFC 8259 JSON with sorted keys and compact separators."""
    clean = sanitize_for_json(payload)
    return json.dumps(clean, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256_hex(text_or_bytes: str | bytes) -> str:
    """Compute SHA-256 hex digest of a UTF-8 string or raw bytes."""
    raw = (
        text_or_bytes.encode("utf-8")
        if isinstance(text_or_bytes, str)
        else bytes(text_or_bytes)
    )
    return hashlib.sha256(raw).hexdigest()


def canonicalize_model_config(
    model_family: str,
    config: Mapping[str, Any],
    *,
    strict_primary_baseline_rules: bool = True,
) -> dict[str, Any]:
    """Return a canonicalized hyperparameter dictionary stripped of seed/execution metadata.

    Enforces M3/M6 fairness guards when ``strict_primary_baseline_rules=True``:
    - EdgeBank must use ``key_mode == 'directed_pair'`` in primary baseline comparisons.
    - MIDAS-R must retain ``causal_adaptation == 'score_before_update_hypothetical_plus_one'``.
    - Isolation Forest must retain ``contamination == 'auto'`` (rank-invariant in ``score_samples``).
    """
    fam = model_family.strip().lower()
    filtered: dict[str, Any] = {
        str(k): v
        for k, v in config.items()
        if str(k) not in EXECUTION_ONLY_CONFIG_KEYS
    }

    if fam == "edgebank":
        mode = str(filtered.get("mode", "infinite"))
        if mode not in ("infinite", "windowed"):
            raise ValueError(f"Invalid EdgeBank mode '{mode}'.")
        scoring = str(filtered.get("scoring", "binary"))
        if scoring not in ("binary", "inverse_count"):
            raise ValueError(f"Invalid EdgeBank scoring '{scoring}'.")
        key_mode = str(filtered.get("key_mode", "directed_pair"))
        if strict_primary_baseline_rules and key_mode != "directed_pair":
            raise ValueError(
                f"Primary EdgeBank baseline requires key_mode='directed_pair', got '{key_mode}'."
            )
        win_sec = filtered.get("window_seconds", None)
        if mode == "infinite" or win_sec is not None:
            norm_win_sec = float(win_sec) if (mode == "windowed" and win_sec is not None) else None
            norm_win_frac = None
        else:
            norm_win_sec = None
            raw_frac = filtered.get(
                "window_span_fraction",
                0.10 if "window_span_fraction" not in filtered else None,
            )
            if raw_frac is None:
                raise ValueError(
                    "Windowed EdgeBank requires either window_seconds or window_span_fraction."
                )
            norm_win_frac = float(raw_frac)
        return {
            "model": "EdgeBankDetector",
            "mode": mode,
            "window_seconds": norm_win_sec,
            "window_span_fraction": norm_win_frac,
            "scoring": scoring,
            "key_mode": key_mode,
        }

    if fam == "midas_r":
        num_rows = int(filtered.get("num_rows", 2))
        num_buckets = int(filtered.get("num_buckets", 2719))
        tick_w = float(filtered.get("tick_width_seconds", 60.0))
        decay = float(filtered.get("decay_factor", 0.5))
        use_log1p = bool(filtered.get("use_log1p", False))
        adaptation = str(
            filtered.get(
                "causal_adaptation", "score_before_update_hypothetical_plus_one"
            )
        )
        if num_rows < 1 or num_buckets < 2 or tick_w <= 0.0 or not (0.0 <= decay <= 1.0):
            raise ValueError("Invalid MIDAS-R hyperparameter domain.")
        if strict_primary_baseline_rules and adaptation != "score_before_update_hypothetical_plus_one":
            raise ValueError(
                f"MIDAS-R must preserve causal_adaptation='score_before_update_hypothetical_plus_one', got '{adaptation}'."
            )
        return {
            "model": "MidasRDetector",
            "num_rows": num_rows,
            "num_buckets": num_buckets,
            "tick_width_seconds": tick_w,
            "decay_factor": decay,
            "use_log1p": use_log1p,
            "causal_adaptation": adaptation,
        }

    if fam == "iforest":
        n_est = int(filtered.get("n_estimators", 150))
        max_samp_raw = filtered.get("max_samples", "auto")
        max_samp: int | float | str = (
            str(max_samp_raw)
            if isinstance(max_samp_raw, str)
            else (
                int(max_samp_raw)
                if isinstance(max_samp_raw, (int, np.integer))
                else float(max_samp_raw)
            )
        )
        contam = filtered.get("contamination", "auto")
        if strict_primary_baseline_rules and contam != "auto":
            raise ValueError(
                "IsolationForest contamination does not change score_samples ranking; keep 'auto'."
            )
        windows_raw = filtered.get("rolling_windows_seconds", (3600.0, 86400.0))
        windows = [float(w) for w in windows_raw]
        cat_enc = str(filtered.get("categorical_encoding", "one_hot"))
        miss_strat = str(filtered.get("missing_elapsed_strategy", "zero"))
        if n_est < 1 or cat_enc not in ("one_hot", "frequency") or miss_strat not in ("zero", "train_median"):
            raise ValueError("Invalid IsolationForest hyperparameter domain.")
        return {
            "model": "IsolationForestDetector",
            "n_estimators": n_est,
            "max_samples": max_samp,
            "contamination": contam,
            "rolling_windows_seconds": windows,
            "categorical_encoding": cat_enc,
            "missing_elapsed_strategy": miss_strat,
        }

    # Generic / learned CTDG model family canonicalization
    out = dict(filtered)
    out.setdefault("model_family", fam)
    return sanitize_for_json(out)


def compute_config_id(
    model_family: str,
    config: Mapping[str, Any],
    *,
    strict_primary_baseline_rules: bool = True,
) -> str:
    """Compute a deterministic SHA-256 ``config_id`` for a model hyperparameter configuration."""
    canon = canonicalize_model_config(
        model_family,
        config,
        strict_primary_baseline_rules=strict_primary_baseline_rules,
    )
    payload = {"model_family": model_family.strip().lower(), "config": canon}
    return sha256_hex(canonical_json_dumps(payload))


def compute_trial_id(
    *,
    stage: str,
    model_family: str,
    config_id: str,
    dataset: str,
    manifest_sha256: str,
) -> str:
    """Compute a deterministic SHA-256 ``trial_id`` for a configuration trial."""
    payload = {
        "stage": str(stage).strip(),
        "model_family": str(model_family).strip().lower(),
        "config_id": str(config_id).strip(),
        "dataset": str(dataset).strip().lower(),
        "manifest_sha256": str(manifest_sha256).strip(),
    }
    return sha256_hex(canonical_json_dumps(payload))


def expand_classical_candidate_grid(
    model_family: str,
    *,
    max_candidates: int = 8,
    allowed_rolling_windows: Sequence[Sequence[float]] = ((3600.0, 86400.0),),
) -> list[dict[str, Any]]:
    """Return a deterministic bounded list of candidate configurations starting with M4 Trial 0."""
    if max_candidates < 1:
        raise ValueError(f"max_candidates must be >= 1, got {max_candidates}.")
    fam = model_family.strip().lower()
    if fam not in BASELINE_MODEL_FAMILIES:
        raise ValueError(f"Unknown classical baseline family '{model_family}'.")

    m4_default = canonicalize_model_config(fam, BASELINE_M4_FIXED_SETTINGS[fam])
    candidates: list[dict[str, Any]] = [m4_default]
    seen_ids: set[str] = {compute_config_id(fam, m4_default)}

    if fam == "edgebank":
        raw_list = BASELINE_BOUNDED_SEARCH_AXES["edgebank"]["candidates"]
        for cand in raw_list:
            norm = canonicalize_model_config(fam, cand)
            cid = compute_config_id(fam, norm)
            if cid not in seen_ids:
                candidates.append(norm)
                seen_ids.add(cid)
            if len(candidates) >= max_candidates:
                break
        return candidates[:max_candidates]

    if fam == "midas_r":
        # Priority-ordered bounded exploration around M4 default (60s, 0.5, 2x2719)
        ordered_specs = [
            {"tick_width_seconds": 60.0, "decay_factor": 0.5, "num_rows": 2, "num_buckets": 2719},
            {"tick_width_seconds": 300.0, "decay_factor": 0.5, "num_rows": 2, "num_buckets": 2719},
            {"tick_width_seconds": 900.0, "decay_factor": 0.5, "num_rows": 2, "num_buckets": 2719},
            {"tick_width_seconds": 3600.0, "decay_factor": 0.5, "num_rows": 2, "num_buckets": 2719},
            {"tick_width_seconds": 60.0, "decay_factor": 0.3, "num_rows": 2, "num_buckets": 2719},
            {"tick_width_seconds": 60.0, "decay_factor": 0.8, "num_rows": 2, "num_buckets": 2719},
            {"tick_width_seconds": 300.0, "decay_factor": 0.5, "num_rows": 3, "num_buckets": 2719},
            {"tick_width_seconds": 300.0, "decay_factor": 0.8, "num_rows": 2, "num_buckets": 4099},
        ]
        for spec in ordered_specs:
            norm = canonicalize_model_config(fam, spec)
            cid = compute_config_id(fam, norm)
            if cid not in seen_ids:
                candidates.append(norm)
                seen_ids.add(cid)
            if len(candidates) >= max_candidates:
                break
        return candidates[:max_candidates]

    # Isolation Forest priority-ordered bounded exploration around M4 default
    win_tuples = [tuple(float(x) for x in w) for w in allowed_rolling_windows]
    primary_win = list(win_tuples[0]) if win_tuples else [3600.0, 86400.0]
    ordered_iforest_specs: list[dict[str, Any]] = [
        {
            "n_estimators": 150,
            "max_samples": "auto",
            "categorical_encoding": "one_hot",
            "missing_elapsed_strategy": "zero",
            "rolling_windows_seconds": primary_win,
        },
        {
            "n_estimators": 300,
            "max_samples": "auto",
            "categorical_encoding": "one_hot",
            "missing_elapsed_strategy": "zero",
            "rolling_windows_seconds": primary_win,
        },
        {
            "n_estimators": 150,
            "max_samples": 512,
            "categorical_encoding": "one_hot",
            "missing_elapsed_strategy": "zero",
            "rolling_windows_seconds": primary_win,
        },
        {
            "n_estimators": 150,
            "max_samples": 2048,
            "categorical_encoding": "one_hot",
            "missing_elapsed_strategy": "zero",
            "rolling_windows_seconds": primary_win,
        },
        {
            "n_estimators": 150,
            "max_samples": "auto",
            "categorical_encoding": "frequency",
            "missing_elapsed_strategy": "zero",
            "rolling_windows_seconds": primary_win,
        },
        {
            "n_estimators": 150,
            "max_samples": "auto",
            "categorical_encoding": "one_hot",
            "missing_elapsed_strategy": "train_median",
            "rolling_windows_seconds": primary_win,
        },
        {
            "n_estimators": 300,
            "max_samples": 2048,
            "categorical_encoding": "one_hot",
            "missing_elapsed_strategy": "train_median",
            "rolling_windows_seconds": primary_win,
        },
        {
            "n_estimators": 300,
            "max_samples": 512,
            "categorical_encoding": "frequency",
            "missing_elapsed_strategy": "zero",
            "rolling_windows_seconds": primary_win,
        },
    ]
    for extra_w in win_tuples[1:]:
        ordered_iforest_specs.append(
            {
                "n_estimators": 150,
                "max_samples": "auto",
                "categorical_encoding": "one_hot",
                "missing_elapsed_strategy": "zero",
                "rolling_windows_seconds": list(extra_w),
            }
        )

    for spec in ordered_iforest_specs:
        norm = canonicalize_model_config(fam, spec)
        cid = compute_config_id(fam, norm)
        if cid not in seen_ids:
            candidates.append(norm)
            seen_ids.add(cid)
        if len(candidates) >= max_candidates:
            break
    return candidates[:max_candidates]


# ---------------------------------------------------------------------------
# 3. Cumulative Trial Budget Ledger & Validation Selection Rules
# ---------------------------------------------------------------------------


@dataclass
class TrialLedgerEntry:
    """Single configuration trial record in the cumulative M4-M6 development ledger."""

    trial_id: str
    stage: str
    model_family: str
    dataset: str
    split: str
    manifest_sha256: str
    code_commit: str
    config_id: str
    canonical_config: dict[str, Any]
    is_deterministic: bool
    required_seeds: tuple[int, ...]
    completed_seeds: tuple[int, ...]
    checkpoint_ids_by_seed: dict[str, str]
    checkpoint_eval_count: int
    status: str  # "ok", "failed", "timeout", "pilot_mechanics_only"
    valid_for_selection: bool
    consumes_selection_budget: bool
    mean_ap_overall: float | None
    std_ap_overall: float | None
    mean_auroc_overall: float | None
    mean_micro_precision_at_50: float | None
    mean_micro_recall_at_50: float | None
    mean_incident_recall_at_50: float | None
    mean_wall_time_sec: float | None
    peak_ram_mb: float | None
    per_seed_ap_overall: dict[str, float | None] = field(default_factory=dict)
    failure_reasons: list[str] = field(default_factory=list)
    reused_from_stage: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return sanitize_for_json(
            {
                "trial_id": self.trial_id,
                "stage": self.stage,
                "model_family": self.model_family,
                "dataset": self.dataset,
                "split": self.split,
                "manifest_sha256": self.manifest_sha256,
                "code_commit": self.code_commit,
                "config_id": self.config_id,
                "canonical_config": self.canonical_config,
                "is_deterministic": self.is_deterministic,
                "required_seeds": list(self.required_seeds),
                "completed_seeds": list(self.completed_seeds),
                "checkpoint_ids_by_seed": dict(self.checkpoint_ids_by_seed),
                "checkpoint_eval_count": int(self.checkpoint_eval_count),
                "status": self.status,
                "valid_for_selection": bool(self.valid_for_selection),
                "consumes_selection_budget": bool(self.consumes_selection_budget),
                "mean_ap_overall": self.mean_ap_overall,
                "std_ap_overall": self.std_ap_overall,
                "mean_auroc_overall": self.mean_auroc_overall,
                "mean_micro_precision_at_50": self.mean_micro_precision_at_50,
                "mean_micro_recall_at_50": self.mean_micro_recall_at_50,
                "mean_incident_recall_at_50": self.mean_incident_recall_at_50,
                "mean_wall_time_sec": self.mean_wall_time_sec,
                "peak_ram_mb": self.peak_ram_mb,
                "per_seed_ap_overall": dict(self.per_seed_ap_overall),
                "failure_reasons": list(self.failure_reasons),
                "reused_from_stage": self.reused_from_stage,
            }
        )


class CumulativeTrialLedger:
    """Tracks configuration trials, seed repetitions, and checkpoint evaluations across M4-M6."""

    def __init__(
        self,
        *,
        max_validation_trials_per_family: int = 8,
        time_cap_seconds_per_run: int = M4_TIME_CAP_SECONDS_PER_RUN,
    ) -> None:
        if max_validation_trials_per_family < 1:
            raise ValueError("max_validation_trials_per_family must be >= 1.")
        if time_cap_seconds_per_run < 1:
            raise ValueError("time_cap_seconds_per_run must be >= 1.")
        self.max_validation_trials_per_family = int(max_validation_trials_per_family)
        self.time_cap_seconds_per_run = int(time_cap_seconds_per_run)
        self._entries: list[TrialLedgerEntry] = []

    @property
    def entries(self) -> tuple[TrialLedgerEntry, ...]:
        return tuple(self._entries)

    def count_consumed_trials(self, model_family: str) -> int:
        fam = model_family.strip().lower()
        return sum(
            1
            for e in self._entries
            if e.model_family == fam and e.consumes_selection_budget
        )

    def remaining_trial_budget(self, model_family: str) -> int:
        return max(
            0,
            self.max_validation_trials_per_family - self.count_consumed_trials(model_family),
        )

    def register_trial_from_seed_evaluations(
        self,
        *,
        stage: str,
        model_family: str,
        config: Mapping[str, Any],
        dataset: str,
        split: str = "val",
        manifest_sha256: str,
        code_commit: str,
        seed_evaluations: Mapping[int | str, Mapping[str, Any]],
        checkpoint_eval_count: int | None = None,
        is_deterministic: bool | None = None,
        reused_from_stage: str | None = None,
        enforce_budget_cap: bool = True,
        allow_duplicate_config_retry: bool = False,
    ) -> TrialLedgerEntry:
        """Validate and register a configuration trial from its per-seed evaluation JSON payloads."""
        fam = model_family.strip().lower()
        ds = dataset.strip().lower()
        sp = split.strip().lower()
        if sp != "val":
            raise ValueError(
                f"CumulativeTrialLedger only registers validation ('val') trials, got split='{split}'."
            )

        det = (
            bool(is_deterministic)
            if is_deterministic is not None
            else bool(MODEL_DETERMINISM_MAP.get(fam, False))
        )
        req_seeds = DETERMINISTIC_SEEDS if det else STOCHASTIC_SEEDS

        canon_cfg = canonicalize_model_config(
            fam, config, strict_primary_baseline_rules=(fam in BASELINE_MODEL_FAMILIES)
        )
        cid = compute_config_id(
            fam, canon_cfg, strict_primary_baseline_rules=(fam in BASELINE_MODEL_FAMILIES)
        )
        tid = compute_trial_id(
            stage=stage,
            model_family=fam,
            config_id=cid,
            dataset=ds,
            manifest_sha256=manifest_sha256,
        )

        if ds == "full" and not allow_duplicate_config_retry:
            if any(
                e.model_family == fam and e.config_id == cid and e.dataset == "full"
                for e in self._entries
            ):
                raise ValueError(
                    f"Duplicate configuration config_id='{cid}' already registered on full "
                    f"validation for model family '{fam}'."
                )

        # Any full-validation evaluation attempt (whether successful, failed, or timed out)
        # consumes 1 configuration trial from the method's validation budget.
        # Pilot zero-positive runs are for mechanics/resource checks only and do not consume selection budget.
        consumes_budget = ds == "full"
        if enforce_budget_cap and consumes_budget:
            if self.count_consumed_trials(fam) >= self.max_validation_trials_per_family:
                raise RuntimeError(
                    f"Validation trial budget exhausted for model family '{fam}' "
                    f"(max={self.max_validation_trials_per_family})."
                )

        norm_evals = {int(k): v for k, v in seed_evaluations.items()}
        completed_seeds: list[int] = []
        ckpt_by_seed: dict[str, str] = {}
        failure_reasons: list[str] = []
        wall_times: list[float] = []
        ram_peaks: list[float] = []
        per_seed_ap: dict[str, float | None] = {}

        any_timeout = False
        all_required_present = True
        all_required_valid = True

        for req_s in req_seeds:
            if req_s not in norm_evals:
                all_required_present = False
                all_required_valid = False
                failure_reasons.append(f"missing_required_seed:{req_s}")
                per_seed_ap[str(req_s)] = None
                continue

            ev = norm_evals[req_s]
            run_status = ev.get("run_status", {})
            is_valid = bool(run_status.get("valid_for_primary_comparison", False))
            reasons = run_status.get("reasons", [])
            if any("timeout" in str(r).lower() or "cap" in str(r).lower() for r in reasons):
                any_timeout = True

            res = ev.get("resources", {})
            if isinstance(res, Mapping) and "reason" in res and "timed out" in str(res["reason"]).lower():
                any_timeout = True

            t_train = float(res.get("train_time_sec") or 0.0) if isinstance(res, Mapping) else 0.0
            t_replay = float(res.get("prefix_replay_sec") or 0.0) if isinstance(res, Mapping) else 0.0
            t_infer = float(res.get("target_inference_sec") or 0.0) if isinstance(res, Mapping) else 0.0
            total_t = t_train + t_replay + t_infer
            if total_t > 0.0:
                wall_times.append(total_t)
            if total_t > float(self.time_cap_seconds_per_run):
                any_timeout = True
                is_valid = False
                failure_reasons.append(
                    f"seed_{req_s}_exceeded_time_cap:{total_t:.2f}s>{self.time_cap_seconds_per_run}s"
                )

            if isinstance(res, Mapping) and res.get("peak_ram_mb") is not None:
                ram_peaks.append(float(res["peak_ram_mb"]))

            ckpt_id = ev.get("checkpoint_id") or ev.get("fitted_model_sha256") or f"{fam}_seed{req_s}"
            ckpt_by_seed[str(req_s)] = str(ckpt_id)

            metrics = ev.get("metrics", {})
            ap_val = metrics.get("ap_overall") if isinstance(metrics, Mapping) else None
            per_seed_ap[str(req_s)] = float(ap_val) if ap_val is not None and np.isfinite(ap_val) else None

            if is_valid:
                completed_seeds.append(req_s)
            else:
                all_required_valid = False
                failure_reasons.extend(str(r) for r in reasons)

        # Extra seeds on a deterministic model are rejected so budget is not wasted on artificial repeats
        extra_seeds = sorted(set(norm_evals.keys()) - set(req_seeds))
        if det and extra_seeds:
            raise ValueError(
                f"Deterministic model family '{fam}' must use single seed {req_seeds}, "
                f"got extra seeds {extra_seeds}."
            )

        if ds == "pilot":
            status = "pilot_mechanics_only" if (all_required_present and all_required_valid) else "failed"
            valid_for_sel = False
            mean_ap = None
            std_ap = None
            mean_auroc = None
            mean_p50 = 0.0 if status == "pilot_mechanics_only" else None
            mean_r50 = None
            mean_inc50 = None
        elif any_timeout:
            status = "timeout"
            valid_for_sel = False
            mean_ap = None
            std_ap = None
            mean_auroc = None
            mean_p50 = None
            mean_r50 = None
            mean_inc50 = None
        elif not (all_required_present and all_required_valid):
            status = "failed"
            valid_for_sel = False
            mean_ap = None
            std_ap = None
            mean_auroc = None
            mean_p50 = None
            mean_r50 = None
            mean_inc50 = None
        else:
            summary = summarize_multi_seed_runs(
                {str(s): norm_evals[s] for s in req_seeds},
                is_deterministic_model=det,
            )
            mean_ap = summary["means"].get("ap_overall")
            std_ap = summary["stds"].get("ap_overall")
            mean_auroc = summary["means"].get("auroc_overall")
            mean_p50 = summary["means"].get("micro_precision_at_k")
            mean_r50 = summary["means"].get("micro_recall_at_k")
            mean_inc50 = summary["means"].get("incident_recall_at_k")
            if mean_ap is not None and np.isfinite(mean_ap):
                status = "ok"
                valid_for_sel = True
            else:
                status = "failed"
                valid_for_sel = False
                failure_reasons.append("undefined_ap_overall_on_full_validation")

        eff_ckpt_evals = (
            int(checkpoint_eval_count)
            if checkpoint_eval_count is not None
            else len(req_seeds)
        )

        entry = TrialLedgerEntry(
            trial_id=tid,
            stage=stage,
            model_family=fam,
            dataset=ds,
            split=sp,
            manifest_sha256=manifest_sha256,
            code_commit=code_commit,
            config_id=cid,
            canonical_config=canon_cfg,
            is_deterministic=det,
            required_seeds=req_seeds,
            completed_seeds=tuple(sorted(completed_seeds)),
            checkpoint_ids_by_seed=ckpt_by_seed,
            checkpoint_eval_count=eff_ckpt_evals,
            status=status,
            valid_for_selection=valid_for_sel,
            consumes_selection_budget=consumes_budget,
            mean_ap_overall=mean_ap,
            std_ap_overall=std_ap,
            mean_auroc_overall=mean_auroc,
            mean_micro_precision_at_50=mean_p50,
            mean_micro_recall_at_50=mean_r50,
            mean_incident_recall_at_50=mean_inc50,
            mean_wall_time_sec=float(np.mean(wall_times)) if wall_times else None,
            peak_ram_mb=float(np.max(ram_peaks)) if ram_peaks else None,
            per_seed_ap_overall=per_seed_ap,
            failure_reasons=failure_reasons,
            reused_from_stage=reused_from_stage,
        )
        self._entries.append(entry)
        return entry

    def select_best_trial(self, model_family: str) -> dict[str, Any]:
        """Select the winning full-validation trial for ``model_family`` under M3/M6 rules.

        Selection rule:
        1. Filter to ``model_family``, ``dataset == 'full'``, ``status == 'ok'``, and
           ``valid_for_selection == True`` (strictly excluding failed, timed-out, or pilot runs).
        2. Maximize ``mean_ap_overall`` (pooled validation AP across required seeds).
        3. Break exact ties deterministically by:
           a. Lower ``mean_wall_time_sec`` (computational efficiency),
           b. Lower ``std_ap_overall`` (cross-seed stability),
           c. Lexicographically smallest ``config_id``.
        """
        fam = model_family.strip().lower()
        family_entries = [e for e in self._entries if e.model_family == fam]
        eligible = [
            e
            for e in family_entries
            if e.dataset == "full"
            and e.status == "ok"
            and e.valid_for_selection
            and e.mean_ap_overall is not None
            and np.isfinite(e.mean_ap_overall)
        ]
        if not eligible:
            raise ValueError(
                f"No valid full-validation trials available for selection in model family '{fam}'."
            )

        def _sort_key(e: TrialLedgerEntry) -> tuple[float, float, float, str]:
            neg_ap = -float(e.mean_ap_overall)
            wall = float(e.mean_wall_time_sec) if e.mean_wall_time_sec is not None else float("inf")
            std = float(e.std_ap_overall) if e.std_ap_overall is not None else float("inf")
            return (neg_ap, wall, std, e.config_id)

        ranked = sorted(eligible, key=_sort_key)
        winner = ranked[0]
        consumed = self.count_consumed_trials(fam)
        unused = max(0, self.max_validation_trials_per_family - consumed)

        return sanitize_for_json(
            {
                "model_family": fam,
                "selection_metric": "ap_overall",
                "tie_break_order": [
                    "highest_mean_ap_overall",
                    "lowest_mean_wall_time_sec",
                    "lowest_std_ap_overall",
                    "lexicographic_config_id",
                ],
                "max_validation_trials_budget": self.max_validation_trials_per_family,
                "consumed_validation_trials": consumed,
                "unused_validation_trials": unused,
                "eligible_trials_count": len(eligible),
                "excluded_failed_or_timeout_trials_count": sum(
                    1
                    for e in family_entries
                    if e.dataset == "full" and not e.valid_for_selection
                ),
                "pilot_mechanics_trials_count": sum(
                    1 for e in family_entries if e.dataset == "pilot"
                ),
                "selected_trial": winner.to_dict(),
                "all_family_trials": [e.to_dict() for e in family_entries],
            }
        )

    def to_dict(self) -> dict[str, Any]:
        families = sorted({e.model_family for e in self._entries})
        by_family_budget = {
            fam: {
                "max_validation_trials": self.max_validation_trials_per_family,
                "consumed_validation_trials": self.count_consumed_trials(fam),
                "remaining_validation_trials": self.remaining_trial_budget(fam),
                "total_checkpoint_evaluations": sum(
                    e.checkpoint_eval_count
                    for e in self._entries
                    if e.model_family == fam and e.consumes_selection_budget
                ),
            }
            for fam in families
        }
        return sanitize_for_json(
            {
                "ledger_version": "06.1A-v1",
                "max_validation_trials_per_family": self.max_validation_trials_per_family,
                "time_cap_seconds_per_run": self.time_cap_seconds_per_run,
                "budget_summary_by_family": by_family_budget,
                "entries": [e.to_dict() for e in self._entries],
            }
        )


def check_m4_trial_reuse_eligibility(
    *,
    model_family: str,
    candidate_config: Mapping[str, Any],
    current_manifest_sha256: str,
    current_protocol_version: str = M4_PROTOCOL_VERSION,
    saved_m4_manifest_sha256: str = M4_RECORDED_MANIFEST_SHA256,
    saved_m4_protocol_version: str = M4_PROTOCOL_VERSION,
    saved_predictions_and_checksums_valid: bool = True,
) -> dict[str, Any]:
    """Check whether a saved M4 Trial-0 validation result can be reused without re-running.

    Per ``Plan/Milestones/06-Controlled-Evaluation.md``:
    'Reuse a valid saved result only when its code, data, settings and evaluation match,
    and count it rather than silently treating it as a free trial.'
    """
    fam = model_family.strip().lower()
    if fam not in BASELINE_M4_FIXED_SETTINGS:
        return {
            "reusable": False,
            "counts_toward_validation_budget": False,
            "reasons": [f"not_an_m4_classical_baseline:{fam}"],
        }

    reasons: list[str] = []
    m4_config_id = compute_config_id(fam, BASELINE_M4_FIXED_SETTINGS[fam])
    cand_config_id = compute_config_id(fam, candidate_config)
    if cand_config_id != m4_config_id:
        reasons.append("hyperparameter_config_id_mismatch")
    if str(current_manifest_sha256) != str(saved_m4_manifest_sha256):
        reasons.append("split_manifest_sha256_mismatch")
    if str(current_protocol_version) != str(saved_m4_protocol_version):
        reasons.append("protocol_version_mismatch")
    if not saved_predictions_and_checksums_valid:
        reasons.append("saved_predictions_or_checksums_invalid")

    reusable = len(reasons) == 0
    return {
        "reusable": reusable,
        "counts_toward_validation_budget": True,
        "m4_config_id": m4_config_id,
        "candidate_config_id": cand_config_id,
        "reasons": reasons,
    }


def build_m4_initial_trial_ledger(
    verification_payload: Mapping[str, Any] | str | Any,
    *,
    max_validation_trials_per_family: int = 8,
) -> CumulativeTrialLedger:
    """Populate a ``CumulativeTrialLedger`` from ``verification/issue44_verification.json``."""
    if not isinstance(verification_payload, Mapping):
        from pathlib import Path

        verification_payload = json.loads(Path(verification_payload).read_text(encoding="utf-8"))
    ledger = CumulativeTrialLedger(
        max_validation_trials_per_family=max_validation_trials_per_family,
        time_cap_seconds_per_run=int(
            verification_payload.get("time_cap_seconds_per_run", M4_TIME_CAP_SECONDS_PER_RUN)
        ),
    )
    commit = str(verification_payload.get("source_code_commit", M4_RECORDED_GIT_COMMIT))
    manifest_sha = str(
        verification_payload.get("manifest_sha256", M4_RECORDED_MANIFEST_SHA256)
    )
    runs = verification_payload.get("runs", [])

    for ds in ("pilot", "full"):
        for fam in BASELINE_MODEL_FAMILIES:
            matching_runs = [
                r
                for r in runs
                if r.get("dataset") == ds
                and r.get("model") == fam
                and not bool(r.get("repeat", False))
            ]
            if not matching_runs:
                continue
            seed_evals: dict[int, dict[str, Any]] = {}
            for r in matching_runs:
                s = int(r["seed"])
                is_valid = bool(r.get("all_predictions_and_checksums_valid", False)) and bool(
                    r.get("metrics_recalculated_identically", False)
                )
                seed_evals[s] = {
                    "model": fam,
                    "split": "val",
                    "seed": s,
                    "checkpoint_id": f"m4_{fam}_{ds}_seed{s}",
                    "run_status": {
                        "status": "ok" if is_valid else "failed",
                        "valid_for_primary_comparison": is_valid,
                        "reasons": [] if is_valid else ["m4_verification_invalid"],
                    },
                    "metrics": dict(r.get("metrics", {})),
                    "resources": dict(r.get("resources", {})),
                }
            ledger.register_trial_from_seed_evaluations(
                stage="M4_baseline_verify",
                model_family=fam,
                config=BASELINE_M4_FIXED_SETTINGS[fam],
                dataset=ds,
                split="val",
                manifest_sha256=manifest_sha,
                code_commit=commit,
                seed_evaluations=seed_evals,
                checkpoint_eval_count=len(seed_evals),
                is_deterministic=(fam == "edgebank"),
                reused_from_stage="M4_issue44",
            )
    return ledger


# ---------------------------------------------------------------------------
# 4. Deterministic-to-Stochastic Alignment for Paired Block Bootstrap
# ---------------------------------------------------------------------------


def align_predictions_for_paired_comparison(
    predictions_model_a: pd.DataFrame | Mapping[int | str, pd.DataFrame],
    predictions_model_b: pd.DataFrame | Mapping[int | str, pd.DataFrame],
    *,
    is_model_a_deterministic: bool = False,
    is_model_b_deterministic: bool = False,
    stochastic_seeds: Sequence[int] = STOCHASTIC_SEEDS,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame], str]:
    """Align seed prediction maps for two models, broadcasting a deterministic model across seeds.

    Implements Requirement 3 (Deterministic-to-Stochastic Alignment / Broadcast Rule):
    - Both stochastic: requires exact matching seed keys (e.g. ``{"42", "43", "44"}``).
    - Both deterministic: aligns on single deterministic key ``{"42": df}``.
    - One stochastic ($S=3$ seeds) and one deterministic ($S=1$ run): broadcasts the single
      deterministic prediction DataFrame across all stochastic seed keys so that for each
      bootstrap replicate $b$:
      $$\\Delta_b = \\frac{1}{S}\\sum_{s=1}^{S}\\left(M_{\\text{stoch}, s}^{(b)} - M_{\\text{det}}^{(b)}\\right)$$
      without creating artificial variance on the deterministic side or averaging raw scores.
    """
    def _to_seed_dict(
        preds: pd.DataFrame | Mapping[int | str, pd.DataFrame],
        is_det: bool,
        label: str,
    ) -> dict[str, pd.DataFrame]:
        if isinstance(preds, pd.DataFrame):
            return {str(stochastic_seeds[0] if stochastic_seeds else 42): preds}
        if isinstance(preds, Mapping):
            if not preds:
                raise ValueError(f"{label} prediction mapping cannot be empty.")
            out = {str(k): v for k, v in preds.items()}
            if is_det and len(out) != 1:
                raise ValueError(
                    f"Deterministic {label} must supply exactly 1 prediction table, got {len(out)}."
                )
            return out
        raise TypeError(f"Unsupported predictions container for {label}: {type(preds).__name__}.")

    map_a = _to_seed_dict(predictions_model_a, is_model_a_deterministic, "model_a")
    map_b = _to_seed_dict(predictions_model_b, is_model_b_deterministic, "model_b")

    if is_model_a_deterministic and is_model_b_deterministic:
        df_a = next(iter(map_a.values()))
        df_b = next(iter(map_b.values()))
        seed_key = str(stochastic_seeds[0] if stochastic_seeds else 42)
        return {seed_key: df_a}, {seed_key: df_b}, "single_deterministic_pair"

    if not is_model_a_deterministic and is_model_b_deterministic:
        df_b = next(iter(map_b.values()))
        target_keys = sorted(map_a.keys())
        broadcast_b = {k: df_b for k in target_keys}
        return (
            {k: map_a[k] for k in target_keys},
            broadcast_b,
            "broadcast_deterministic_model_b_to_stochastic_model_a_seeds",
        )

    if is_model_a_deterministic and not is_model_b_deterministic:
        df_a = next(iter(map_a.values()))
        target_keys = sorted(map_b.keys())
        broadcast_a = {k: df_a for k in target_keys}
        return (
            broadcast_a,
            {k: map_b[k] for k in target_keys},
            "broadcast_deterministic_model_a_to_stochastic_model_b_seeds",
        )

    # Both stochastic
    if set(map_a.keys()) != set(map_b.keys()):
        raise ValueError(
            f"Stochastic seed keys mismatch between model_a ({sorted(map_a.keys())}) "
            f"and model_b ({sorted(map_b.keys())})."
        )
    target_keys = sorted(map_a.keys())
    return (
        {k: map_a[k] for k in target_keys},
        {k: map_b[k] for k in target_keys},
        "aligned_stochastic_seeds",
    )


def run_aligned_paired_comparison(
    predictions_model_a: pd.DataFrame | Mapping[int | str, pd.DataFrame],
    predictions_model_b: pd.DataFrame | Mapping[int | str, pd.DataFrame],
    annotations_df: pd.DataFrame,
    *,
    events_df: pd.DataFrame | None = None,
    model_a_name: str = "proposed",
    model_b_name: str = "reference",
    is_model_a_deterministic: bool = False,
    is_model_b_deterministic: bool = False,
    n_replicates: int = 2000,
    primary_block_days: int = 7,
    sensitivity_block_days: Sequence[int] = (1, 14),
    seed: int = 42,
    budget_k: int = PRIMARY_TRIAGE_BUDGET,
    include_sensitivity: bool = True,
) -> dict[str, Any]:
    """Align deterministic/stochastic predictions and run the paired moving-block bootstrap."""
    aligned_a, aligned_b, alignment_policy = align_predictions_for_paired_comparison(
        predictions_model_a,
        predictions_model_b,
        is_model_a_deterministic=is_model_a_deterministic,
        is_model_b_deterministic=is_model_b_deterministic,
    )
    if events_df is None and aligned_a:
        first_pred = next(iter(aligned_a.values()))
        if isinstance(first_pred, pd.DataFrame) and (
            "timestamp" in first_pred.columns or "calendar_day" in first_pred.columns
        ):
            events_df = first_pred

    if include_sensitivity:
        res = run_bootstrap_with_sensitivity(
            aligned_a,
            aligned_b,
            annotations_df,
            events_df=events_df,
            n_replicates=n_replicates,
            primary_block_days=primary_block_days,
            sensitivity_block_days=sensitivity_block_days,
            seed=seed,
            budget_k=budget_k,
            model_a_name=model_a_name,
            model_b_name=model_b_name,
        )
    else:
        res = run_paired_block_bootstrap(
            aligned_a,
            aligned_b,
            annotations_df,
            events_df=events_df,
            n_replicates=n_replicates,
            block_length_days=primary_block_days,
            seed=seed,
            budget_k=budget_k,
            model_a_name=model_a_name,
            model_b_name=model_b_name,
        )

    res["seed_alignment_policy"] = alignment_policy
    res["is_model_a_deterministic"] = bool(is_model_a_deterministic)
    res["is_model_b_deterministic"] = bool(is_model_b_deterministic)
    return sanitize_for_json(res)


# ---------------------------------------------------------------------------
# 5. Pre-Test Freeze Manifest & Held-Out Traceability Verification
# ---------------------------------------------------------------------------

REQUIRED_FREEZE_TOP_LEVEL_KEYS: tuple[str, ...] = (
    "freeze_version",
    "status",
    "created_at_utc",
    "protocol_version",
    "code_commit",
    "split_manifest_sha256",
    "preprocessing_sha256",
    "selected_models",
    "planned_comparisons",
    "evaluator_settings",
    "bootstrap_settings",
    "trial_ledger_summary",
    "governance_and_signoff",
)


def build_pre_test_freeze_manifest(
    *,
    created_at_utc: str,
    code_commit: str,
    split_manifest_sha256: str,
    preprocessing_sha256: str,
    selected_models: Mapping[str, Mapping[str, Any]],
    planned_comparisons: Sequence[Mapping[str, Any]],
    trial_ledger: CumulativeTrialLedger | Mapping[str, Any],
    reviewer_id: str | None = None,
    review_accepted: bool = False,
    instructor_constraint_approved: bool = False,
    provisional_m5_items: Sequence[str] = (),
) -> dict[str, Any]:
    """Construct a Pre-Test Freeze Manifest locking all choices prior to M6.4 test access."""
    if not selected_models:
        raise ValueError("selected_models cannot be empty in a freeze manifest.")
    if not planned_comparisons:
        raise ValueError("planned_comparisons cannot be empty in a freeze manifest.")

    ledger_dict = (
        trial_ledger.to_dict()
        if isinstance(trial_ledger, CumulativeTrialLedger)
        else dict(trial_ledger)
    )

    ready_for_test = (
        bool(review_accepted)
        and len(provisional_m5_items) == 0
        and all(
            bool(m.get("valid_for_selection", False))
            for m in selected_models.values()
        )
    )

    manifest = {
        "freeze_version": "06.3-freeze-v1",
        "status": "FROZEN_ACCEPTED" if ready_for_test else "DRAFT_PROVISIONAL",
        "held_out_test_access_permitted": ready_for_test,
        "created_at_utc": str(created_at_utc),
        "protocol_version": M4_PROTOCOL_VERSION,
        "code_commit": str(code_commit),
        "split_manifest_sha256": str(split_manifest_sha256),
        "preprocessing_sha256": str(preprocessing_sha256),
        "selected_models": dict(selected_models),
        "planned_comparisons": list(planned_comparisons),
        "evaluator_settings": {
            "primary_metric": "ap_overall",
            "primary_k": PRIMARY_TRIAGE_BUDGET,
            "budgets_k": [20, 50, 100],
            "ranking_tie_handling": "shared_threshold_exact",
            "triage_primary_tie_handling": "deterministic_descending_score_ascending_event_idx",
            "triage_supporting_tie_handling": "expected_random_ties_hypergeometric",
            "held_out_replay_rule": "reset_state_then_replay_warmup_train_val_with_fit_detector_false",
        },
        "bootstrap_settings": {
            "n_replicates": 2000,
            "primary_block_length_days": 7,
            "sensitivity_block_lengths_days": [1, 14],
            "ci_percentiles": [2.5, 97.5],
            "rng_algorithm": "PCG64",
            "bootstrap_seed": 42,
            "no_redraw_on_zero_positives": True,
            "reliability_threshold": 0.95,
        },
        "trial_ledger_summary": ledger_dict,
        "governance_and_signoff": {
            "independent_reviewer_id": reviewer_id,
            "independent_review_accepted": bool(review_accepted),
            "instructor_constraint_approved": bool(instructor_constraint_approved),
            "provisional_m5_dependencies_remaining": list(provisional_m5_items),
        },
    }
    manifest["freeze_manifest_sha256"] = sha256_hex(canonical_json_dumps(manifest))
    return sanitize_for_json(manifest)


def validate_pre_test_freeze_manifest(
    freeze_manifest: Mapping[str, Any],
    *,
    require_accepted_for_test: bool = True,
) -> None:
    """Validate a Pre-Test Freeze Manifest and optionally enforce readiness for held-out test scoring."""
    missing = [k for k in REQUIRED_FREEZE_TOP_LEVEL_KEYS if k not in freeze_manifest]
    if missing:
        raise ValueError(f"Freeze manifest is missing required top-level keys: {missing}.")

    # Verify self-checksum if present
    if "freeze_manifest_sha256" in freeze_manifest:
        copy_without_hash = {
            k: v for k, v in freeze_manifest.items() if k != "freeze_manifest_sha256"
        }
        expected_hash = sha256_hex(canonical_json_dumps(copy_without_hash))
        if str(freeze_manifest["freeze_manifest_sha256"]) != expected_hash:
            raise ValueError("Freeze manifest SHA-256 integrity check failed.")

    selected = freeze_manifest["selected_models"]
    if not isinstance(selected, Mapping) or not selected:
        raise ValueError("Freeze manifest 'selected_models' must be a non-empty mapping.")

    for fam, record in selected.items():
        for req_field in (
            "config_id",
            "canonical_config",
            "required_seeds",
            "checkpoint_ids_by_seed",
            "valid_for_selection",
        ):
            if req_field not in record:
                raise ValueError(
                    f"Selected model '{fam}' in freeze manifest is missing '{req_field}'."
                )
        req_seeds = [str(s) for s in record["required_seeds"]]
        ckpts = record["checkpoint_ids_by_seed"]
        if not isinstance(ckpts, Mapping) or set(ckpts.keys()) != set(req_seeds):
            raise ValueError(
                f"Selected model '{fam}' checkpoint_ids_by_seed keys ({list(ckpts.keys())}) "
                f"do not match required_seeds ({req_seeds})."
            )

    if require_accepted_for_test:
        gov = freeze_manifest["governance_and_signoff"]
        if not bool(gov.get("independent_review_accepted", False)):
            raise PermissionError(
                "Held-out test evaluation blocked: independent reviewer sign-off is not accepted."
            )
        if gov.get("provisional_m5_dependencies_remaining"):
            raise PermissionError(
                "Held-out test evaluation blocked: provisional Milestone 05 items remain unresolved: "
                f"{gov['provisional_m5_dependencies_remaining']}"
            )
        if not bool(freeze_manifest.get("held_out_test_access_permitted", False)):
            raise PermissionError(
                "Held-out test evaluation blocked: held_out_test_access_permitted is False."
            )


def verify_held_out_run_against_freeze(
    freeze_manifest: Mapping[str, Any],
    held_out_evaluation: Mapping[str, Any],
    *,
    model_family: str,
) -> None:
    """Verify that a held-out ``evaluation_<model>_test_seed<S>.json`` strictly obeys the freeze manifest."""
    validate_pre_test_freeze_manifest(freeze_manifest, require_accepted_for_test=True)

    fam = model_family.strip().lower()
    if fam not in freeze_manifest["selected_models"]:
        raise ValueError(f"Model family '{fam}' is not registered in the freeze manifest.")

    frozen_model = freeze_manifest["selected_models"][fam]

    if str(held_out_evaluation.get("split")) != "test":
        raise ValueError(
            f"Expected held-out evaluation split='test', got '{held_out_evaluation.get('split')}'."
        )
    if str(held_out_evaluation.get("code_commit")) != str(freeze_manifest["code_commit"]):
        raise ValueError(
            f"Held-out code_commit ({held_out_evaluation.get('code_commit')}) does not match "
            f"frozen code_commit ({freeze_manifest['code_commit']})."
        )

    eval_manifest = held_out_evaluation.get("split_manifest")
    eval_manifest_sha = (
        eval_manifest.get("sha256")
        if isinstance(eval_manifest, Mapping)
        else str(eval_manifest)
    )
    if str(eval_manifest_sha) != str(freeze_manifest["split_manifest_sha256"]):
        raise ValueError(
            f"Held-out split_manifest SHA-256 ({eval_manifest_sha}) does not match "
            f"frozen split_manifest_sha256 ({freeze_manifest['split_manifest_sha256']})."
        )

    seed_str = str(held_out_evaluation.get("seed"))
    expected_ckpts = frozen_model["checkpoint_ids_by_seed"]
    if seed_str not in expected_ckpts:
        raise ValueError(
            f"Seed {seed_str} is not in frozen required_seeds for '{fam}' ({list(expected_ckpts.keys())})."
        )
    if str(held_out_evaluation.get("checkpoint_id")) != str(expected_ckpts[seed_str]):
        raise ValueError(
            f"Held-out checkpoint_id ({held_out_evaluation.get('checkpoint_id')}) does not match "
            f"frozen checkpoint ({expected_ckpts[seed_str]}) for seed {seed_str}."
        )

    eval_cfg = held_out_evaluation.get("config", {})
    got_config_id = compute_config_id(
        fam,
        eval_cfg,
        strict_primary_baseline_rules=(fam in BASELINE_MODEL_FAMILIES),
    )
    if got_config_id != str(frozen_model["config_id"]):
        raise ValueError(
            f"Held-out config_id ({got_config_id}) drifted from frozen config_id ({frozen_model['config_id']})."
        )

    run_status = held_out_evaluation.get("run_status", {})
    if not bool(run_status.get("valid_for_primary_comparison", False)):
        raise ValueError(
            f"Held-out run for '{fam}' seed {seed_str} is invalid for primary comparison: "
            f"{run_status.get('reasons')}"
        )

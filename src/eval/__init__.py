"""Triage evaluation engine, moving-block bootstrap, and provenance runner for ADTG."""

from src.eval.bootstrap import (
    DEFAULT_SUMMARY_METRICS,
    run_bootstrap_with_sensitivity,
    run_paired_block_bootstrap,
    summarize_multi_seed_runs,
)
from src.eval.metrics import (
    DEFAULT_TRIAGE_BUDGETS,
    PRIMARY_TRIAGE_BUDGET,
    compute_daily_triage_metrics,
    compute_daily_triage_metrics_for_k,
    compute_ranking_metrics,
    derive_calendar_days,
    extract_entity_memberships,
    resolve_score_series,
)
from src.eval.runner import (
    ResourceTracker,
    build_evaluation_filename,
    collect_environment_metadata,
    compute_dataframe_checksum,
    compute_file_sha256,
    compute_history_coverage,
    evaluate_predictions,
    get_git_commit_hash,
    run_detector_evaluation,
    sanitize_for_json,
    save_evaluation_json,
)

__all__ = [
    "DEFAULT_SUMMARY_METRICS",
    "DEFAULT_TRIAGE_BUDGETS",
    "PRIMARY_TRIAGE_BUDGET",
    "ResourceTracker",
    "build_evaluation_filename",
    "collect_environment_metadata",
    "compute_daily_triage_metrics",
    "compute_daily_triage_metrics_for_k",
    "compute_dataframe_checksum",
    "compute_file_sha256",
    "compute_history_coverage",
    "compute_ranking_metrics",
    "derive_calendar_days",
    "evaluate_predictions",
    "extract_entity_memberships",
    "get_git_commit_hash",
    "resolve_score_series",
    "run_bootstrap_with_sensitivity",
    "run_detector_evaluation",
    "run_paired_block_bootstrap",
    "sanitize_for_json",
    "save_evaluation_json",
    "summarize_multi_seed_runs",
]


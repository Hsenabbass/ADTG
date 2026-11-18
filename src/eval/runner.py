"""Provenance, computational resource tracking, and evaluation artifact runner.

Implements ``docs/protocol/03-2-Evaluation-and-Comparisons.md`` §6 and
``docs/protocol/03-3-Interface-Spec.md`` §4:
- ``ResourceTracker`` measuring wall-clock training, prefix replay, validation, and
  target inference ``infer_ms_per_1k`` (strictly excluding disk I/O and metric computation),
  plus peak process resident RAM (decimal MB) and GPU VRAM (decimal MB).
- Provenance utilities (``get_git_commit_hash``, ``compute_file_sha256``,
  ``compute_dataframe_checksum``, ``collect_environment_metadata``).
- Strict completeness, 1-to-1 ``event_idx`` join, and finite-score validation in
  ``evaluate_predictions`` (never silently dropping failed events).
- History-coverage calculator across the 6 ``has_prior_*`` availability masks and
  cross-relation history strata.
- RFC 8259 compliant JSON writer (``save_evaluation_json``) enforcing ``allow_nan=False``
  so ``NaN`` and ``Infinity`` tokens can never appear in ``evaluation_<model>_<split>_seed<S>.json``.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import threading
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import pandas as pd
import sklearn

from src.eval.validation import require_exact_ids, require_valid_scores

from src.eval.metrics import (
    DEFAULT_TRIAGE_BUDGETS,
    PRIMARY_TRIAGE_BUDGET,
    compute_daily_triage_metrics,
    compute_ranking_metrics,
    extract_entity_memberships,
    resolve_score_series,
)
from src.models.base import (
    AVAILABILITY_MASK_COLUMNS,
    RELATION_DEVICE_EVENT,
    RELATION_SESSION_EVENT,
    VALID_SPLITS,
    StreamAnomalyDetector,
    build_predictions_filename,
    format_predictions_table,
    iter_timestamp_group_batches,
    save_predictions_parquet,
    validate_observed_event_dataframe,
)


def validate_replay(train, warmup, target, extra, split, manifest=None):
    """Check the whole sequence before fitting, rather than trusting sorted parts."""
    if split not in ('val', 'test'):
        raise ValueError('Evaluation target must be val or test')
    if warmup is None or len(extra) != (1 if split == 'test' else 0):
        raise ValueError('Replay requires warmup/train and, for test, validation')
    names = ['warmup', 'train'] + (['val'] if split == 'test' else []) + [split]
    frames = [warmup, train, *extra, target]
    identity = frames[0].attrs.get('preparation')
    for name, frame in zip(names, frames):
        validate_observed_event_dataframe(frame, require_full_schema=True)
        if not len(frame) or not frame.split.eq(name).all():
            raise ValueError(f'Incorrect or empty {name} partition')
        ids = frame.event_idx.to_numpy(dtype=np.int64)
        if not np.all(np.diff(ids) == 1):
            raise ValueError('Incomplete partition membership')
        tag = frame.attrs.get('preparation')
        if tag != identity:
            raise ValueError('Mixed preparation or full/pilot namespaces')
        if manifest is not None:
            from src.data.pipeline import membership_sha256
            if tag != {k: manifest[k] for k in ('sha256', 'dataset')}:
                raise ValueError('Missing/mismatched preparation identity')
            part = manifest['partitions'][name]
            if len(frame) != part['events'] or membership_sha256(ids) != part['membership_sha256']:
                raise ValueError('Membership does not match actual manifest')
            if str(frame.timestamp.min()) != part['start_inclusive'] or str(frame.timestamp.max()) != part['last_timestamp_inclusive']:
                raise ValueError('Timestamp bounds do not match manifest')
    if frames[0].event_idx.iloc[0] != 0:
        raise ValueError('Missing initial history')
    for previous, current in zip(frames, frames[1:]):
        if previous.timestamp.iloc[-1] >= current.timestamp.iloc[0]:
            raise ValueError('Overlapping/future replay or split timestamp group')
        if current.event_idx.iloc[0] != previous.event_idx.iloc[-1] + 1:
            raise ValueError('Missing/overlapping replay events')

try:
    import psutil as _psutil
except ImportError:  # pragma: no cover
    _psutil = None  # type: ignore[assignment]

try:
    import torch as _torch
except ImportError:  # pragma: no cover
    _torch = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# 1. Provenance & Checksum Utilities
# ---------------------------------------------------------------------------


def get_git_commit_hash(repo_dir: str | Path | None = None) -> str:
    """Return the current Git ``HEAD`` commit SHA-1 hash, or ``"unknown"`` if unavailable."""
    cwd = str(repo_dir) if repo_dir is not None else None
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
            timeout=3.0,
        )
        if completed.returncode == 0:
            commit = completed.stdout.strip()
            if commit:
                return commit
    except Exception:
        pass
    return "unknown"


def compute_file_sha256(path: str | Path) -> str:
    """Compute the SHA-256 hex digest of a file on disk."""
    file_path = Path(path)
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_dataframe_checksum(df: pd.DataFrame) -> str:
    """Compute a deterministic SHA-256 checksum for a DataFrame's schema and contents."""
    hasher = hashlib.sha256()
    schema_sig = "|".join(f"{col}:{df[col].dtype}" for col in df.columns)
    hasher.update(schema_sig.encode("utf-8"))
    if len(df) > 0:
        hashable_cols: dict[str, Any] = {}
        for col in df.columns:
            s = df[col]
            if s.dtype == object:
                hashable_cols[col] = s.map(
                    lambda x: repr(x) if isinstance(x, (list, dict, tuple, set)) else str(x)
                )
            else:
                hashable_cols[col] = s
        row_hashes = pd.util.hash_pandas_object(
            pd.DataFrame(hashable_cols), index=False
        ).to_numpy(dtype=np.uint64)
        hasher.update(row_hashes.tobytes())
    return hasher.hexdigest()


def collect_environment_metadata(
    *,
    batch_size: int | None = 500,
    precision_mode: str = "float64",
    timestamp_group_policy: str = "strict_score_before_update_intact_groups",
) -> dict[str, Any]:
    """Collect hardware, OS, and library version metadata for ``resources.environment``."""
    cuda_available = bool(
        _torch is not None
        and hasattr(_torch, "cuda")
        and _torch.cuda.is_available()
    )
    gpu_name: str | None = None
    if cuda_available and _torch is not None:
        try:
            gpu_name = str(_torch.cuda.get_device_name(0))
        except Exception:
            gpu_name = "cuda_device"

    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "system": platform.system(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "cpu_count_logical": os.cpu_count(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "scikit_learn_version": sklearn.__version__,
        "torch_version": getattr(_torch, "__version__", None) if _torch is not None else None,
        "cuda_available": cuda_available,
        "gpu_device_name": gpu_name,
        "precision_mode": precision_mode,
        "batch_size": batch_size,
        "timestamp_group_handling": timestamp_group_policy,
    }


# ---------------------------------------------------------------------------
# 2. Resource & Timing Tracker (03-2 §6 & 03-3 §4)
# ---------------------------------------------------------------------------


def _sync_accelerator_if_needed() -> None:
    """Synchronize CUDA execution at timing boundaries when PyTorch CUDA is active."""
    if _torch is not None and hasattr(_torch, "cuda"):
        try:
            if _torch.cuda.is_initialized() and _torch.cuda.is_available():
                _torch.cuda.synchronize()
        except Exception:
            pass


def _current_process_rss_mb() -> float | None:
    """Return current process resident set size (RSS) in decimal MB ($10^6$ bytes)."""
    if _psutil is not None:
        try:
            rss_bytes = int(_psutil.Process().memory_info().rss)
            if rss_bytes > 0:
                return float(rss_bytes) / 1e6
        except Exception:
            pass

    return None


def _current_vram_mb(*, peak=False) -> tuple[float, float]:
    """Return ``(allocated_mb, reserved_mb)`` GPU memory in decimal MB ($10^6$ bytes)."""
    if _torch is not None and hasattr(_torch, "cuda"):
        try:
            if _torch.cuda.is_initialized() and _torch.cuda.is_available():
                alloc = float((_torch.cuda.max_memory_allocated if peak else _torch.cuda.memory_allocated)()) / 1e6
                resv = float((_torch.cuda.max_memory_reserved if peak else _torch.cuda.memory_reserved)()) / 1e6
                return alloc, resv
        except Exception:
            pass
    return 0.0, 0.0


class ResourceTracker:
    """Wall-clock timing and peak memory tracker for detector training, replay, and inference.

    Measures and separates (per ``03-2`` §6 and ``03-3`` §4):
    - ``train_time_sec`` and ``train_sec_per_epoch`` (marked ``None`` when ``train_applicable=False``)
    - ``prefix_replay_sec`` (warmup + training prefix state reconstruction)
    - ``val_time_sec`` (validation pass wall-clock seconds)
    - ``target_inference_sec`` and ``target_event_count`` $\\to$ ``infer_ms_per_1k``
      strictly excluding disk I/O, model loading, prefix replay, and metric computation
    - ``peak_ram_mb`` (process resident memory in decimal MB $= 10^6$ bytes)
    - ``peak_vram_mb`` (peak GPU memory in decimal MB $= 10^6$ bytes, or ``0.0`` on CPU)
    """

    def __init__(
        self,
        *,
        train_applicable: bool = True,
        batch_size: int | None = 500,
        precision_mode: str = "float64",
    ) -> None:
        self.train_applicable: bool = bool(train_applicable)
        self.train_time_sec: float | None = 0.0 if train_applicable else None
        self.train_sec_per_epoch: float | None = None
        self.num_epochs: int | None = None
        self.prefix_replay_sec: float = 0.0
        self.val_time_sec: float = 0.0
        self.target_inference_sec: float = 0.0
        self.target_event_count: int = 0
        self.excluded_io_and_eval_sec: float = 0.0

        self.batch_size: int | None = batch_size
        self.precision_mode: str = precision_mode

        initial_rss = _current_process_rss_mb()
        self.peak_ram_mb: float = initial_rss
        self.train_peak_ram_mb: float = initial_rss
        self.inference_peak_ram_mb: float = initial_rss

        alloc_vram, resv_vram = _current_vram_mb()
        self.peak_vram_allocated_mb: float = alloc_vram
        self.peak_vram_reserved_mb: float = resv_vram
        self.peak_vram_mb: float = max(alloc_vram, resv_vram)

    def sample_memory(self, *, stage: str = "general") -> None:
        """Sample current RSS and GPU VRAM and update peak high-water marks."""
        rss_mb = _current_process_rss_mb()
        if rss_mb is not None and (self.peak_ram_mb is None or rss_mb > self.peak_ram_mb):
            self.peak_ram_mb = rss_mb
        if stage == "train" and rss_mb is not None and (self.train_peak_ram_mb is None or rss_mb > self.train_peak_ram_mb):
            self.train_peak_ram_mb = rss_mb
        if stage in {"inference", "val"} and rss_mb is not None and (self.inference_peak_ram_mb is None or rss_mb > self.inference_peak_ram_mb):
            self.inference_peak_ram_mb = rss_mb

        alloc_vram, resv_vram = _current_vram_mb(peak=stage != "general")
        if alloc_vram > self.peak_vram_allocated_mb:
            self.peak_vram_allocated_mb = alloc_vram
        if resv_vram > self.peak_vram_reserved_mb:
            self.peak_vram_reserved_mb = resv_vram
        self.peak_vram_mb = max(
            self.peak_vram_mb, self.peak_vram_allocated_mb, self.peak_vram_reserved_mb
        )

    @contextmanager
    def _memory_sampling(self, stage):
        _sync_accelerator_if_needed()
        if _torch is not None and hasattr(_torch, 'cuda') and _torch.cuda.is_initialized():
            _torch.cuda.reset_peak_memory_stats()
        stop = threading.Event()
        def sample():
            while not stop.wait(0.01):
                self.sample_memory(stage=stage)
        worker = threading.Thread(target=sample, daemon=True)
        self.sample_memory(stage=stage)
        worker.start()
        try:
            yield
        finally:
            stop.set()
            worker.join()
            self.sample_memory(stage=stage)

    @property
    def infer_ms_per_1k(self) -> float | None:
        """Amortized inference time in milliseconds per 1,000 target events."""
        if self.target_event_count <= 0:
            return None
        return float((self.target_inference_sec * 1000.0) / (self.target_event_count / 1000.0))

    @contextmanager
    def measure_training(
        self,
        *,
        num_epochs: int = 1,
        applicable: bool = True,
    ) -> Iterator[None]:
        """Context manager timing parameter optimization / fitting."""
        self.train_applicable = bool(applicable)
        with self._memory_sampling("train"):
            self.sample_memory(stage="train")
            _sync_accelerator_if_needed()
            t0 = time.perf_counter()
            try:
                yield
            finally:
                _sync_accelerator_if_needed()
                elapsed = max(time.perf_counter() - t0, 0.0)
                self.sample_memory(stage="train")
                if applicable:
                    prev = self.train_time_sec if self.train_time_sec is not None else 0.0
                    self.train_time_sec = float(prev + elapsed)
                    self.num_epochs = int((self.num_epochs or 0) + max(num_epochs, 1))
                    self.train_sec_per_epoch = float(self.train_time_sec / float(self.num_epochs))
                else:
                    self.train_time_sec = None
                    self.train_sec_per_epoch = None
                    self.num_epochs = None

    @contextmanager
    def measure_prefix_replay(self) -> Iterator[None]:
        """Context manager timing warmup and prefix history replay."""
        with self._memory_sampling("replay"):
            self.sample_memory(stage="replay")
            _sync_accelerator_if_needed()
            t0 = time.perf_counter()
            try:
                yield
            finally:
                _sync_accelerator_if_needed()
                elapsed = max(time.perf_counter() - t0, 0.0)
                self.prefix_replay_sec = float(self.prefix_replay_sec + elapsed)
                self.sample_memory(stage="replay")

    @contextmanager
    def measure_validation(self) -> Iterator[None]:
        """Context manager timing validation scoring."""
        with self._memory_sampling("val"):
            self.sample_memory(stage="val")
            _sync_accelerator_if_needed()
            t0 = time.perf_counter()
            try:
                yield
            finally:
                _sync_accelerator_if_needed()
                elapsed = max(time.perf_counter() - t0, 0.0)
                self.val_time_sec = float(self.val_time_sec + elapsed)
                self.sample_memory(stage="val")

    @contextmanager
    def measure_target_inference(
        self,
        num_events: int,
        *,
        also_record_as_validation: bool = False,
    ) -> Iterator[None]:
        """Context manager timing causal target-split inference (excluding I/O and metric calculation)."""
        if int(num_events) < 0:
            raise ValueError(f"num_events must be >= 0, got {num_events}.")
        with self._memory_sampling("inference"):
            self.sample_memory(stage="inference")
            _sync_accelerator_if_needed()
            t0 = time.perf_counter()
            try:
                yield
            finally:
                _sync_accelerator_if_needed()
                elapsed = max(time.perf_counter() - t0, 0.0)
                self.target_inference_sec = float(self.target_inference_sec + elapsed)
                self.target_event_count += int(num_events)
                if also_record_as_validation:
                    self.val_time_sec = float(self.val_time_sec + elapsed)
                self.sample_memory(stage="inference")

    @contextmanager
    def measure_io_or_eval(self) -> Iterator[None]:
        """Context manager timing excluded disk I/O and metric calculation."""
        with self._memory_sampling("general"):
            self.sample_memory(stage="general")
            t0 = time.perf_counter()
            try:
                yield
            finally:
                elapsed = max(time.perf_counter() - t0, 0.0)
                self.excluded_io_and_eval_sec = float(self.excluded_io_and_eval_sec + elapsed)
                self.sample_memory(stage="general")

    def to_dict(self) -> dict[str, Any]:
        """Return the ``resources`` dictionary matching ``03-3`` §4."""
        self.sample_memory(stage="general")
        return {
            "train_applicable": self.train_applicable,
            "training_measurement": "adapter_fit_wall_time_includes_preprocessing_and_internal_replay",
            "summary_refresh_write_excluded": True,
            "train_time_sec": self.train_time_sec,
            "train_sec_per_epoch": self.train_sec_per_epoch,
            "num_epochs": self.num_epochs,
            "prefix_replay_sec": float(self.prefix_replay_sec),
            "val_time_sec": float(self.val_time_sec),
            "target_inference_sec": float(self.target_inference_sec),
            "target_event_count": int(self.target_event_count),
            "infer_ms_per_1k": self.infer_ms_per_1k,
            "excluded_io_and_eval_sec": float(self.excluded_io_and_eval_sec),
            "peak_ram_mb": self.peak_ram_mb,
            "train_peak_ram_mb": self.train_peak_ram_mb,
            "inference_peak_ram_mb": self.inference_peak_ram_mb,
            "peak_vram_mb": float(self.peak_vram_mb),
            "peak_vram_allocated_mb": float(self.peak_vram_allocated_mb),
            "peak_vram_reserved_mb": float(self.peak_vram_reserved_mb),
            "ram_measurement": "sampled_process_rss_10ms; transient peaks may be missed",
            "ram_unavailable_reason": "RSS unavailable" if self.peak_ram_mb is None else None,
            "vram_measurement": "CUDA allocator peaks; zero when CUDA is inactive",
            "memory_unit": "decimal_mb_1e6_bytes",
            "environment": collect_environment_metadata(
                batch_size=self.batch_size,
                precision_mode=self.precision_mode,
            ),
        }


# ---------------------------------------------------------------------------
# 3. History Coverage & Context Availability Calculator (03-3 §4)
# ---------------------------------------------------------------------------


def compute_history_coverage(df: pd.DataFrame) -> dict[str, Any]:
    """Compute context-availability counts, rates, and cross-relation eligibility on ``df``.

    Inspects the 6 canonical ``has_prior_*`` boolean masks defined in ``03-3`` §2 when present.
    """
    n_total = int(len(df))
    present_masks = [c for c in AVAILABILITY_MASK_COLUMNS if c in df.columns]

    mask_summary: dict[str, dict[str, int | float | None]] = {}
    for col in AVAILABILITY_MASK_COLUMNS:
        if col in df.columns and n_total > 0:
            arr = df[col].to_numpy(dtype=bool)
            cnt = int(np.sum(arr))
            mask_summary[col] = {
                "available_count": cnt,
                "missing_count": int(n_total - cnt),
                "available_fraction": float(cnt / float(n_total)),
            }
        else:
            mask_summary[col] = {
                "available_count": 0 if n_total == 0 else None,
                "missing_count": 0 if n_total == 0 else None,
                "available_fraction": None,
            }

    # Cross-relation history availability (other-relation history present at user, computer, or pair scope)
    cross_rel_summary: dict[str, Any] = {
        "context_scope_evaluated": "user_or_computer_or_pair",
        "session_events_with_prior_user_device_count": None,
        "session_events_with_prior_user_device_fraction": None,
        "device_events_with_prior_user_session_count": None,
        "device_events_with_prior_user_session_fraction": None,
        "cross_relation_user_eligible_count": None,
        "cross_relation_user_eligible_fraction": None,
        "cross_relation_pair_eligible_count": None,
        "cross_relation_pair_eligible_fraction": None,
    }

    if (
        "relation_id" in df.columns
        and "has_prior_user_session" in df.columns
        and "has_prior_user_device" in df.columns
        and n_total > 0
    ):
        rel = df["relation_id"].to_numpy(dtype=np.int64)
        u_sess = df["has_prior_user_session"].to_numpy(dtype=bool)
        u_dev = df["has_prior_user_device"].to_numpy(dtype=bool)

        sess_mask = rel == RELATION_SESSION_EVENT
        dev_mask = rel == RELATION_DEVICE_EVENT
        n_sess = int(np.sum(sess_mask))
        n_dev = int(np.sum(dev_mask))

        sess_with_dev = int(np.sum(sess_mask & u_dev))
        dev_with_sess = int(np.sum(dev_mask & u_sess))
        total_user_cross = sess_with_dev + dev_with_sess

        cross_rel_summary["session_events_with_prior_user_device_count"] = sess_with_dev
        cross_rel_summary["session_events_with_prior_user_device_fraction"] = (
            float(sess_with_dev / float(n_sess)) if n_sess > 0 else None
        )
        cross_rel_summary["device_events_with_prior_user_session_count"] = dev_with_sess
        cross_rel_summary["device_events_with_prior_user_session_fraction"] = (
            float(dev_with_sess / float(n_dev)) if n_dev > 0 else None
        )
        cross_rel_summary["cross_relation_user_eligible_count"] = total_user_cross
        cross_rel_summary["cross_relation_user_eligible_fraction"] = float(
            total_user_cross / float(n_total)
        )

        if "has_prior_pair_session" in df.columns and "has_prior_pair_device" in df.columns:
            p_sess = df["has_prior_pair_session"].to_numpy(dtype=bool)
            p_dev = df["has_prior_pair_device"].to_numpy(dtype=bool)
            total_pair_cross = int(
                np.sum((sess_mask & p_dev) | (dev_mask & p_sess))
            )
            cross_rel_summary["cross_relation_pair_eligible_count"] = total_pair_cross
            cross_rel_summary["cross_relation_pair_eligible_fraction"] = float(
                total_pair_cross / float(n_total)
            )

    return {
        "total_events": n_total,
        "present_mask_columns": present_masks,
        "availability_masks": mask_summary,
        "cross_relation_eligibility": cross_rel_summary,
    }


# ---------------------------------------------------------------------------
# 4. Evaluation Runner & JSON Serializer (03-3 §4)
# ---------------------------------------------------------------------------


def sanitize_for_json(obj: Any) -> Any:
    """Recursively convert NumPy/Pandas types to native Python types and replace NaN/Inf with ``None``."""
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if np.isfinite(val) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, np.ndarray, pd.Series, pd.Index)):
        return [sanitize_for_json(v) for v in obj]
    if pd.isna(obj):
        return None
    return str(obj)


def build_evaluation_filename(model_name: str, split: str, seed: int) -> str:
    """Return canonical filename ``evaluation_<model>_<split>_seed<S>.json``."""
    clean_model = model_name.strip().lower().replace(" ", "_")
    clean_split = split.strip().lower()
    if clean_split not in VALID_SPLITS:
        raise ValueError(f"Invalid split '{split}'; expected one of {sorted(VALID_SPLITS)}.")
    return f"evaluation_{clean_model}_{clean_split}_seed{int(seed)}.json"


def save_evaluation_json(
    evaluation_dict: Mapping[str, Any],
    output_path: str | Path,
) -> Path:
    """Sanitize and write an evaluation summary dictionary to a strict RFC 8259 JSON file.

    Uses ``allow_nan=False`` so ``NaN``, ``Infinity``, or ``-Infinity`` can never be written.
    """
    clean_payload = sanitize_for_json(evaluation_dict)
    serialized = json.dumps(clean_payload, indent=2, allow_nan=False)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(serialized + "\n", encoding="utf-8")
    return path


def _build_undefined_metrics_skeleton(
    reason: str,
    budgets: Sequence[int],
    primary_k: int,
) -> dict[str, Any]:
    """Return a structured ``metrics`` dictionary with ``None`` values when a run is invalid."""
    unique_budgets = sorted({int(k) for k in budgets} | {int(primary_k)})
    by_k: dict[str, Any] = {}
    for k in unique_budgets:
        by_k[str(k)] = {
            "budget_k": k,
            "macro_precision_at_k_all_days": None,
            "macro_precision_at_k_positive_days": None,
            "micro_precision_at_k": None,
            "macro_recall_at_k_positive_days": None,
            "micro_recall_at_k": None,
            "scenario_recall_at_k": None,
            "incident_recall_at_k": None,
            "mean_false_alarms_per_day": None,
            "mean_false_alarms_peaceful_days": None,
            "reason": reason,
        }
    return {
        "ap_overall": None,
        "ap_session": None,
        "ap_device": None,
        "auroc_overall": None,
        "auroc_session": None,
        "auroc_device": None,
        "macro_precision_at_k_all_days": None,
        "macro_precision_at_k_positive_days": None,
        "micro_precision_at_k": None,
        "macro_recall_at_k_positive_days": None,
        "micro_recall_at_k": None,
        "scenario_recall_at_k": None,
        "incident_recall_at_k": None,
        "mean_false_alarms_per_day": None,
        "mean_false_alarms_peaceful_days": None,
        "primary_k": int(primary_k),
        "by_k": by_k,
        "reasons": {
            "ap_overall": reason,
            "ap_session": reason,
            "ap_device": reason,
            "auroc_overall": reason,
            "auroc_session": reason,
            "auroc_device": reason,
            "daily_triage": reason,
        },
    }


def evaluate_predictions(
    predictions_df: pd.DataFrame,
    annotations_df: pd.DataFrame,
    events_df: pd.DataFrame | None = None,
    *,
    model_name: str = "unknown_model",
    split: str = "val",
    seed: int = 42,
    protocol_version: str = "03.3",
    data_version: str = "cert_r5.2",
    split_manifest: str | Mapping[str, Any] | None = None,
    checkpoint_id: str | None = None,
    config: Mapping[str, Any] | None = None,
    resources: ResourceTracker | Mapping[str, Any] | None = None,
    budgets: Sequence[int] = DEFAULT_TRIAGE_BUDGETS,
    primary_k: int = PRIMARY_TRIAGE_BUDGET,
    expected_days: Sequence[str] | None = None,
    span_contiguous_days: bool = True,
    strict: bool = False,
    output_json_path: str | Path | None = None,
) -> dict[str, Any]:
    """Validate predictions, join annotations and event context, and compute the 03-3 evaluation artifact.

    Enforces ``03-3`` §4 completeness and failure guards:
    - Verifies 1-to-1 ``event_idx`` alignment between expected target events and ``predictions_df``.
    - Checks for duplicate or null ``event_idx``, ``status != "ok"``, and ``NaN``/``Inf`` scores.
    - If any check fails:
      - When ``strict=True``, raises ``ValueError`` with the failure reasons.
      - When ``strict=False``, sets ``run_status = {"status": "failed", "valid_for_primary_comparison": False, "reasons": [...]}``
        and sets primary metrics to ``None`` rather than silently evaluating on a subset.
    """
    if not isinstance(predictions_df, pd.DataFrame):
        raise TypeError("predictions_df must be a pandas DataFrame.")
    if not isinstance(annotations_df, pd.DataFrame):
        raise TypeError("annotations_df must be a pandas DataFrame.")

    if "event_idx" not in annotations_df.columns or "label" not in annotations_df.columns:
        raise ValueError("annotations_df must contain 'event_idx' and 'label' columns.")

    require_exact_ids(annotations_df, annotations_df.event_idx, context="Annotations")
    if not annotations_df.label.isin([0, 1]).all():
        raise ValueError("Annotations must have binary labels")
    if events_df is not None:
        require_exact_ids(events_df, annotations_df.event_idx, context="Events/annotations")

    # Build target reference frame (events_df + annotations_df aligned on target split)
    if events_df is not None:
        if "event_idx" not in events_df.columns:
            raise ValueError("events_df must contain 'event_idx'.")
        if events_df["event_idx"].isna().any() or events_df["event_idx"].duplicated().any():
            raise ValueError("events_df contains null or duplicate event_idx values.")
        if (
            annotations_df["event_idx"].isna().any()
            or annotations_df["event_idx"].duplicated().any()
        ):
            raise ValueError("annotations_df contains null or duplicate event_idx values.")

        target_ref = events_df.merge(
            annotations_df,
            on="event_idx",
            how="inner",
            validate="one_to_one",
            suffixes=("", "_annot"),
        )
        if len(target_ref) != len(events_df):
            raise ValueError(
                f"annotations_df is missing event_idx rows present in events_df "
                f"(matched {len(target_ref)} of {len(events_df)})."
            )
    else:
        if (
            annotations_df["event_idx"].isna().any()
            or annotations_df["event_idx"].duplicated().any()
        ):
            raise ValueError("annotations_df contains null or duplicate event_idx values.")
        target_ref = annotations_df.copy()

    target_ref = target_ref.sort_values("event_idx", kind="mergesort").reset_index(drop=True)
    expected_ids = target_ref["event_idx"].to_numpy(dtype=np.int64)
    expected_count = int(len(expected_ids))

    # Inspect predictions_df for completeness and validity
    failure_reasons: list[str] = []

    if "event_idx" not in predictions_df.columns:
        failure_reasons.append("missing_event_idx_column")
    if "score" not in predictions_df.columns and "score_total" not in predictions_df.columns:
        failure_reasons.append("missing_score_column")

    if failure_reasons:
        if strict:
            raise ValueError(f"Invalid predictions table: {failure_reasons}")
        # Cannot even match by event_idx
        empty_resources = (
            resources.to_dict()
            if isinstance(resources, ResourceTracker)
            else (dict(resources) if isinstance(resources, Mapping) else {})
        )
        payload = {
            "model": model_name,
            "split": split,
            "seed": int(seed),
            "protocol_version": protocol_version,
            "code_commit": get_git_commit_hash(),
            "data_version": data_version,
            "split_manifest": split_manifest or compute_dataframe_checksum(target_ref),
            "checkpoint_id": checkpoint_id,
            "config": dict(config) if config is not None else {},
            "run_status": {
                "status": "failed",
                "valid_for_primary_comparison": False,
                "reasons": failure_reasons,
            },
            "counts": {
                "expected_events": expected_count,
                "scored_events": 0,
                "failed_events": expected_count,
                "matched_events": 0,
                "unmatched_events": expected_count,
            },
            "metrics": _build_undefined_metrics_skeleton(
                "invalid_run_failed_or_missing_predictions", budgets, primary_k
            ),
            "evaluation_settings": {"primary_k": int(primary_k), "budgets": list(budgets)},
            "history_coverage": compute_history_coverage(target_ref),
            "resources": empty_resources,
        }
        if output_json_path is not None:
            save_evaluation_json(payload, output_json_path)
        return sanitize_for_json(payload)

    pred_work = predictions_df.copy()
    if "score" not in pred_work.columns and "score_total" in pred_work.columns:
        pred_work["score"] = pred_work["score_total"]

    has_null_idx = bool(pred_work["event_idx"].isna().any())
    if has_null_idx:
        failure_reasons.append("null_event_idx")

    non_null_pred = pred_work.dropna(subset=["event_idx"]).copy()
    non_null_pred["event_idx"] = non_null_pred["event_idx"].astype("int64")

    has_dup_idx = bool(non_null_pred["event_idx"].duplicated().any())
    if has_dup_idx:
        failure_reasons.append("duplicate_event_idx")

    dedup_pred = non_null_pred.drop_duplicates(subset=["event_idx"], keep="first")
    pred_id_set = set(dedup_pred["event_idx"].to_numpy(dtype=np.int64).tolist())
    exp_id_set = set(expected_ids.tolist())

    missing_ids = exp_id_set - pred_id_set
    extra_ids = pred_id_set - exp_id_set
    matched_ids = exp_id_set & pred_id_set

    matched_count = int(len(matched_ids))
    missing_count = int(len(missing_ids))
    extra_count = int(len(extra_ids))
    unmatched_count = int(missing_count + extra_count)

    if missing_count > 0:
        failure_reasons.append(f"missing_target_predictions:{missing_count}")
    if extra_count > 0:
        failure_reasons.append(f"unexpected_extra_predictions:{extra_count}")

    # Check status and score finiteness on dedup_pred aligned to expected_ids
    aligned_pred = target_ref[["event_idx"]].merge(
        dedup_pred, on="event_idx", how="left"
    )
    scores_aligned = aligned_pred["score"].to_numpy(dtype=np.float64, na_value=np.nan)
    finite_mask = np.isfinite(scores_aligned)

    if "status" in aligned_pred.columns:
        status_series = aligned_pred["status"].fillna("error").astype(str)
        invalid_status_vals = ~status_series.isin(["ok", "error"])
        if bool(invalid_status_vals.any()):
            failure_reasons.append("invalid_status_value")
        status_ok_mask = (status_series == "ok").to_numpy(dtype=bool)
    else:
        status_ok_mask = np.ones(len(aligned_pred), dtype=bool)

    error_status_count = int(np.sum(~status_ok_mask))
    if error_status_count > 0:
        failure_reasons.append(f"error_status_rows:{error_status_count}")

    nonfinite_on_matched = int(
        np.sum(aligned_pred["event_idx"].isin(matched_ids).to_numpy(dtype=bool) & ~finite_mask)
    )
    if nonfinite_on_matched > 0:
        failure_reasons.append(f"nonfinite_scores:{nonfinite_on_matched}")

    valid_row_mask = status_ok_mask & finite_mask
    scored_events_count = int(np.sum(valid_row_mask))
    failed_events_count = int(expected_count - scored_events_count)

    try:
        require_valid_scores(predictions_df, expected_ids)
    except (ValueError, TypeError) as exc:
        failure_reasons.append(f'invalid_prediction_contract:{exc}')

    if failure_reasons and strict:
        raise ValueError(
            f"Prediction validation failed for {model_name} ({split}, seed={seed}): "
            f"{', '.join(failure_reasons)}"
        )

    is_valid_run = len(failure_reasons) == 0

    # Counts & Prevalence Breakdown
    labels_ref = target_ref["label"].to_numpy(dtype=np.int64)
    pos_count = int(np.sum(labels_ref == 1))
    neg_count = int(expected_count - pos_count)
    prevalence = float(pos_count / float(expected_count)) if expected_count > 0 else None

    scen_memberships, _ = extract_entity_memberships(
        target_ref, preferred_columns=("scenario_id", "scenario_ids")
    )
    inc_memberships, _ = extract_entity_memberships(
        target_ref, preferred_columns=("incident_ids", "incident_id")
    )
    active_scenarios = sorted(
        {s for lbl, ms in zip(labels_ref, scen_memberships, strict=True) if lbl == 1 for s in ms}
    )
    active_incidents = sorted(
        {inc for lbl, ms in zip(labels_ref, inc_memberships, strict=True) if lbl == 1 for inc in ms}
    )

    by_relation_counts: dict[str, dict[str, Any]] = {}
    if "relation_id" in target_ref.columns:
        rel_ref = target_ref["relation_id"].to_numpy(dtype=np.int64)
        for rel_id, rel_name in (
            (RELATION_SESSION_EVENT, "SESSION_EVENT"),
            (RELATION_DEVICE_EVENT, "DEVICE_EVENT"),
        ):
            r_mask = rel_ref == rel_id
            n_r = int(np.sum(r_mask))
            p_r = int(np.sum(labels_ref[r_mask] == 1))
            by_relation_counts[rel_name] = {
                "relation_id": rel_id,
                "n_events": n_r,
                "n_positives": p_r,
                "n_negatives": int(n_r - p_r),
                "prevalence": float(p_r / float(n_r)) if n_r > 0 else None,
            }

    counts_dict: dict[str, Any] = {
        "expected_events": expected_count,
        "scored_events": scored_events_count,
        "failed_events": failed_events_count,
        "matched_events": matched_count,
        "unmatched_events": unmatched_count,
        "missing_predictions": missing_count,
        "extra_predictions": extra_count,
        "positive_events": pos_count,
        "negative_events": neg_count,
        "prevalence": prevalence,
        "active_scenarios_count": len(active_scenarios),
        "active_incidents_count": len(active_incidents),
        "by_relation": by_relation_counts,
    }

    # Join full evaluation DataFrame for metric calculation when valid
    if is_valid_run:
        eval_df = target_ref.copy()
        eval_df["score"] = scores_aligned
        for col in predictions_df.columns:
            if col not in eval_df.columns and col != "event_idx":
                eval_df[col] = aligned_pred[col]

        ranking_res = compute_ranking_metrics(eval_df)
        if "timestamp" in eval_df.columns or "calendar_day" in eval_df.columns:
            triage_res = compute_daily_triage_metrics(
                eval_df,
                budgets=budgets,
                primary_k=primary_k,
                expected_days=expected_days,
                span_contiguous_days=span_contiguous_days,
                include_per_day_breakdown=True,
            )
        else:
            triage_res = {}


        metrics_dict: dict[str, Any] = {
            "ap_overall": ranking_res["ap_overall"],
            "ap_session": ranking_res["ap_session"],
            "ap_device": ranking_res["ap_device"],
            "auroc_overall": ranking_res["auroc_overall"],
            "auroc_session": ranking_res["auroc_session"],
            "auroc_device": ranking_res["auroc_device"],
            "macro_precision_at_k_all_days": triage_res.get("macro_precision_at_k_all_days"),
            "macro_precision_at_k_positive_days": triage_res.get(
                "macro_precision_at_k_positive_days"
            ),
            "micro_precision_at_k": triage_res.get("micro_precision_at_k"),
            "macro_recall_at_k_positive_days": triage_res.get(
                "macro_recall_at_k_positive_days"
            ),
            "micro_recall_at_k": triage_res.get("micro_recall_at_k"),
            "scenario_recall_at_k": triage_res.get("scenario_recall_at_k"),
            "incident_recall_at_k": triage_res.get("incident_recall_at_k"),
            "mean_false_alarms_per_day": triage_res.get("mean_false_alarms_per_day"),
            "mean_false_alarms_peaceful_days": triage_res.get(
                "mean_false_alarms_peaceful_days"
            ),
            "ranking": ranking_res,
            "daily_triage": triage_res,
        }
    else:
        metrics_dict = _build_undefined_metrics_skeleton(
            "invalid_run_failed_or_missing_predictions", budgets, primary_k
        )

    history_cov = compute_history_coverage(target_ref)

    if isinstance(resources, ResourceTracker):
        resources_dict = resources.to_dict()
    elif isinstance(resources, Mapping):
        resources_dict = dict(resources)
    else:
        tracker_default = ResourceTracker(train_applicable=False)
        resources_dict = tracker_default.to_dict()

    manifest_val = (
        split_manifest
        if split_manifest is not None
        else {
            "target_events_sha256": compute_dataframe_checksum(
                target_ref[["event_idx", "label"]]
            ),
            "expected_events": expected_count,
        }
    )

    evaluation_settings = {
        "primary_k": int(primary_k),
        "budgets_k": sorted({int(k) for k in budgets} | {int(primary_k)}),
        "score_direction": "higher_is_more_anomalous",
        "ranking_tie_handling": "shared_threshold_exact",
        "triage_primary_tie_handling": "deterministic_descending_score_ascending_event_idx",
        "triage_secondary_tie_handling": "analytical_hypergeometric_expectation_at_cutoff",
        "daily_budget_allocation": "shared_across_both_relations",
        "peaceful_day_precision_rule": "zero_when_k_d_gt_0_excluded_from_positive_day_average",
        "empty_day_rule": "excluded_from_daily_denominators_logged_in_empty_days_count",
        "undefined_metric_policy": "json_null_with_explicit_reason",
    }

    payload = {
        "model": str(model_name),
        "split": str(split),
        "seed": int(seed),
        "protocol_version": str(protocol_version),
        "code_commit": get_git_commit_hash(),
        "data_version": str(data_version),
        "split_manifest": manifest_val,
        "checkpoint_id": checkpoint_id,
        "config": dict(config) if config is not None else {},
        "run_status": {
            "status": "ok" if is_valid_run else "failed",
            "valid_for_primary_comparison": bool(is_valid_run),
            "reasons": failure_reasons,
        },
        "counts": counts_dict,
        "metrics": metrics_dict,
        "evaluation_settings": evaluation_settings,
        "history_coverage": history_cov,
        "resources": resources_dict,
    }

    clean_payload = sanitize_for_json(payload)
    if output_json_path is not None:
        save_evaluation_json(clean_payload, output_json_path)

    return clean_payload


def run_detector_evaluation(
    detector: StreamAnomalyDetector,
    *,
    train_df: pd.DataFrame,
    target_df: pd.DataFrame,
    annotations_df: pd.DataFrame,
    warmup_df: pd.DataFrame | None = None,
    additional_prefix_dfs: Sequence[pd.DataFrame] = (),
    model_name: str,
    split: str = "val",
    seed: int = 42,
    batch_size: int = 500,
    train_applicable: bool = True,
    fit_detector: bool = True,
    output_dir: str | Path | None = None,
    config: Mapping[str, Any] | None = None,
    protocol_version: str = "03.3",
    data_version: str = "cert_r5.2",
    checkpoint_id: str | None = None,
    split_manifest: Mapping[str, Any] | None = None,
    budgets: Sequence[int] = DEFAULT_TRIAGE_BUDGETS,
    primary_k: int = PRIMARY_TRIAGE_BUDGET,
) -> tuple[pd.DataFrame, dict[str, Any], ResourceTracker]:
    """Execute the full causal lifecycle (fit -> reset -> prefix replay -> batch score -> evaluate).

    Strictly separates timing of training, prefix replay, causal target inference,
    and disk I/O + metric evaluation via ``ResourceTracker``.
    """
    validate_replay(train_df, warmup_df, target_df, additional_prefix_dfs, split, split_manifest)
    require_exact_ids(annotations_df, target_df.event_idx, context='Target annotations')
    if split == 'test' and (fit_detector or not checkpoint_id):
        raise ValueError('Test requires a restored checkpoint and fit_detector=False')
    if split_manifest is not None and annotations_df.attrs.get('preparation') != {k: split_manifest[k] for k in ('sha256', 'dataset')}:
        raise ValueError('Annotations use a different preparation')
    config = {**(detector.get_config() if hasattr(detector, 'get_config') else {}), **dict(config or {})}
    config['manifest_verified'] = split_manifest is not None
    tracker = ResourceTracker(
        train_applicable=train_applicable,
        batch_size=batch_size,
        precision_mode=config.get("precision", "float64"),
    )

    scores = np.full(len(target_df), np.nan)
    reasons = [None] * len(target_df)
    failure = None
    offset = 0
    try:
        if fit_detector:
            with tracker.measure_training(num_epochs=1, applicable=train_applicable):
                detector.fit(train_df, warmup=warmup_df)
        with tracker.measure_prefix_replay():
            detector.reset_state()
            for frame in (warmup_df, train_df, *additional_prefix_dfs):
                detector.update_state(frame)
        with tracker.measure_target_inference(num_events=len(target_df), also_record_as_validation=(split == 'val')):
            for batch in iter_timestamp_group_batches(target_df, batch_size=batch_size):
                chunk = np.asarray(detector.score_and_update(batch), dtype=float)
                if chunk.shape != (len(batch),):
                    raise ValueError('Detector returned the wrong score shape')
                scores[offset:offset+len(batch)] = chunk
                offset += len(batch)
    except Exception as exc:
        failure = f'{type(exc).__name__}: {exc}'
        for i in range(offset, len(scores)):
            reasons[i] = failure if i == offset else 'not_scored_after_failure: ' + failure
    for i, value in enumerate(scores):
        if not np.isfinite(value) and reasons[i] is None:
            reasons[i] = 'nonfinite_score'

    if hasattr(detector, 'get_config'):
        config.update(detector.get_config())

    # 4. Format predictions, evaluate metrics, and optionally write Parquet & JSON artifacts
    with tracker.measure_io_or_eval():
        pred_df = format_predictions_table(target_df, scores, error_reason=reasons)
        out_json_path: Path | None = None
        if output_dir is not None:
            out_dir = Path(output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            pred_filename = build_predictions_filename(model_name, split, seed)
            save_predictions_parquet(
                pred_df,
                out_dir / pred_filename,
                expected_event_idx=target_df["event_idx"],
            )
            eval_filename = build_evaluation_filename(model_name, split, seed)
            out_json_path = out_dir / eval_filename

        eval_dict = evaluate_predictions(
            pred_df,
            annotations_df,
            events_df=target_df,
            model_name=model_name,
            split=split,
            seed=seed,
            protocol_version=protocol_version,
            data_version=data_version,
            checkpoint_id=checkpoint_id,
            split_manifest=split_manifest,
            config=config,
            resources=tracker,
            budgets=budgets,
            primary_k=primary_k,
            strict=False,
            output_json_path=out_json_path,
        )

    if failure is not None:
        eval_dict["run_status"]["failure"] = failure
    eval_dict["resources"] = tracker.to_dict()
    if out_json_path is not None:
        save_evaluation_json(eval_dict, out_json_path)
    return pred_df, eval_dict, tracker


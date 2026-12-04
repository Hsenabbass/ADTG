#!/usr/bin/env python3
"""Run and evaluate Isolation Graph (R-off vs R-on) vs Direct Trees & M2.3 Neighbor on CERT."""

from __future__ import annotations

import argparse
from collections import defaultdict
import ctypes
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import torch

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from file_context_baselines import metric_slice
from file_context import DAY, SOURCES
from file_context_baselines import dump, selected_queue
from file_context import ACTIONS
from matched_r_training import LEARNING_RATE
import matched_r_training as model_code
from m2_isolation_graph import (
    IsolationTreeForest,
    RelationFeatureCatalog,
    build_causal_tape,
    fit_and_score_arm,
)
from m2_preprocessing import CERT_WINDOWS, Mark, Settings, TypedPreprocessing
from m2_validator_arrival import NeighborValidator, neighbor_inputs
from prepare_m1_splits import (
    DAILY_BUDGET,
    PAIRS,
    intervals,
    read_answers,
    read_observations,
)
from three_relation_study import focal_fields
from typed_evidence import EvidenceIndex, Query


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


def peak_rss_mb() -> float:
    """Return current process peak working set in MB on Windows (or 0.0 fallback)."""
    try:
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0)
    except Exception:
        pass
    return 0.0


def resolve_cert_roots(data_dir: Path) -> tuple[Path, Path]:
    """Support either CERT root (r5.2/ + answers/) or flat local_data/subset_dataset/."""
    r52_dir = data_dir / "r5.2" if (data_dir / "r5.2").is_dir() else data_dir
    ans_dir = data_dir / "answers"
    if not ans_dir.is_dir():
        raise FileNotFoundError(f"Expected answers directory under {data_dir}")
    return r52_dir, ans_dir


def load_cert_window(r52_dir: Path, ans_dir: Path, fold: str):
    """Load exact M1 fold boundaries (warmup + train + validation) without label leakage."""
    bounds = intervals()[fold]
    start = bounds["warmup"][0]
    stop = bounds["validation"][1]
    train_start_t = bounds["train"][0]
    val_start_t = bounds["validation"][0]

    observed = read_observations(r52_dir, start, stop)
    times = observed["timestamp"].to_numpy(dtype=np.int64)
    train_start = int(np.searchsorted(times, train_start_t, side="left"))
    val_start = int(np.searchsorted(times, val_start_t, side="left"))
    if np.any(np.diff(times) < 0) or times[train_start - 1] >= times[train_start] or times[val_start - 1] >= times[val_start]:
        raise ValueError(f"Broken chronological split boundaries on {fold}")

    answers = read_answers(ans_dir, val_start_t, stop, observed.iloc[val_start:])
    return observed, times, train_start, val_start, answers


def prepare_cert_features(observed: pd.DataFrame, times: np.ndarray, train_start: int, val_start: int):
    """Build EvidenceIndex, causal edge events, M2.1 TypedPreprocessing, and RelationFeatureCatalog."""
    logs = {
        name: observed.loc[observed["relation"] == name].rename(columns={"timestamp": "time"})
        for name in SOURCES
    }
    index = EvidenceIndex(logs, ACTIONS)
    events = model_code.observed_edges(index, ACTIONS, int(times[-1]) + 1)
    sorted_rows = np.concatenate([frame.index.to_numpy() for frame in logs.values()])
    order = sorted_rows[np.argsort(times[sorted_rows], kind="stable")]
    if not np.array_equal(events[0], times[order]) or not np.array_equal(events[0], times):
        raise ValueError("ADTG replay order disagrees with frozen CERT timestamps")

    rows = np.arange(len(times), dtype=np.int64)
    events = (*events[:-1], rows)
    query = Query(events[0], events[3], events[4] - index.users)
    focal_rel = events[1]
    action_codes = events[2]
    fields = focal_fields(index, events)

    # Mark objects aligned with CERT schema
    to_rem_all = np.where(focal_rel == 0, fields[:, 4 + len(ACTIONS)], np.nan).astype(np.float32)
    from_rem_all = np.where(focal_rel == 0, fields[:, 4 + len(ACTIONS) + 1], np.nan).astype(np.float32)
    marks = (
        Mark("activity", "file", action_codes[focal_rel == 0].astype(np.float32), (0, 1)),
        Mark("activity", "logon", action_codes[focal_rel == 1].astype(np.float32), (2, 3)),
        Mark("activity", "device", action_codes[focal_rel == 2].astype(np.float32), (4, 5)),
        Mark("to_removable_media", "file", logs["file"]["to_removable_media"].eq("True").to_numpy(dtype=np.float32), (0, 1)),
        Mark("from_removable_media", "file", logs["file"]["from_removable_media"].eq("True").to_numpy(dtype=np.float32), (0, 1)),
    )
    settings = Settings(observation_start=int(times[0]), windows=CERT_WINDOWS, ticks_per_second=1, calendar=True)
    prep = TypedPreprocessing(index, events, settings, marks)
    focal_marks = {
        "activity": action_codes.astype(np.float32),
        "to_removable_media": to_rem_all,
        "from_removable_media": from_rem_all,
    }
    catalog = RelationFeatureCatalog.build(
        prep, query, focal_rel, focal_marks, fields, slice(train_start, val_start)
    )
    target_order = order[val_start:] - val_start
    if not np.array_equal(np.sort(target_order), np.arange(len(rows) - val_start)):
        raise ValueError("Validation target permutation invalid")
    return index, prep, query, events, focal_rel, focal_marks, catalog, order, target_order


def run_direct_trees(
    forest_ord: IsolationTreeForest,
    forest_ord_r: IsolationTreeForest,
    catalog: RelationFeatureCatalog,
    focal_rel: np.ndarray,
    val_start: int,
    target_order: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Score validation events using direct random trees (F_ord and F_ord_r)."""
    n_val = len(focal_rel) - val_start
    val_rel = focal_rel[val_start:]

    def score_forest(forest: IsolationTreeForest) -> np.ndarray:
        raw_scores = np.full(n_val, np.nan, dtype=np.float64)
        for r in range(catalog.n_relations):
            loc = np.flatnonzero(val_rel == r)
            if not len(loc):
                continue
            g_ix = val_start + loc
            tr = forest.forests[r].trace_paths(catalog.raw_values[g_ix], catalog.available[g_ix])
            raw_scores[loc] = tr.direct_scores
        mapped = np.empty_like(raw_scores)
        mapped[target_order] = raw_scores
        return mapped

    return score_forest(forest_ord), score_forest(forest_ord_r)


def run_neighbor_baseline(
    prep: TypedPreprocessing,
    query: Query,
    focal_rel: np.ndarray,
    focal_marks: dict[str, np.ndarray],
    times: np.ndarray,
    val_start: int,
    target_order: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Run standalone M2.3 32-neighbor validator (4d fit + 3d calibration strictly < val_start)."""
    t0 = perf_counter()
    start_7d = int(np.searchsorted(times, times[val_start] - 7 * DAY, side="left"))
    cut_3d = int(np.searchsorted(times, times[val_start] - 3 * DAY, side="left"))
    sub_query = query.take(slice(start_7d, len(times)))
    sub_rel = focal_rel[start_7d:]
    sub_marks = {k: v[start_7d:] for k, v in focal_marks.items()}
    names, values = neighbor_inputs(prep, sub_query, sub_rel, sub_marks)
    sub_times = times[start_7d:]
    split_local = val_start - start_7d
    fit_rows = cut_3d - start_7d
    model = NeighborValidator(names, values[:split_local], sub_rel[:split_local], sub_times[:split_local], fit_rows)
    raw_scores = model.score(names, values[split_local:], sub_rel[split_local:], sub_times[split_local:])
    mapped = np.empty_like(raw_scores)
    mapped[target_order] = raw_scores
    return mapped, perf_counter() - t0


def evaluate_scores(observed_val: pd.DataFrame, answers: pd.DataFrame, scores_dict: dict[str, np.ndarray]) -> dict:
    """Evaluate every arm cleanly with deterministic tie-breaking and case exchange counts."""
    n_val = len(observed_val)
    found = answers.merge(
        observed_val[["relation", "id"]].assign(position=np.arange(n_val)),
        on=["relation", "id"],
        how="left",
        validate="many_to_one",
    )
    if found["position"].isna().any():
        raise ValueError("Missing validation score position for an answer entry")

    labels = np.zeros(n_val, dtype=bool)
    labels[found["position"].to_numpy(dtype=int)] = True
    membership: dict[int, set[str]] = defaultdict(set)
    for row in found.itertuples(index=False):
        membership[int(row.position)].add(str(row.case_id))

    relations = observed_val["relation"].to_numpy()
    tie_keys = (observed_val["relation"] + ":" + observed_val["id"]).to_numpy()
    days = observed_val["timestamp"].to_numpy(dtype=np.int64) // DAY

    eval_out = {}
    for arm_name, scores in scores_dict.items():
        queue = selected_queue(scores, days, tie_keys, DAILY_BUDGET)
        overall = metric_slice(np.ones(n_val, dtype=bool), scores, labels, membership, queue)
        overall["auroc"] = float(roc_auc_score(labels, scores))
        by_rel = {}
        for rname in SOURCES:
            rmask = relations == rname
            sl = metric_slice(rmask, scores, labels, membership, queue)
            sl["auroc"] = float(roc_auc_score(labels[rmask], scores[rmask])) if sl["positives"] else None
            by_rel[rname] = sl
        eval_out[arm_name] = {"overall": overall, "by_relation": by_rel}

    # Compute case exchanges vs Direct Trees (ord+R), R-off (S_surprise), and Neighbor
    ref_main = set(eval_out["r_on_surprise"]["overall"]["detected_cases"])
    exchanges = {}
    for base_key in ("direct_ord", "direct_ord_r", "r_off_surprise", "neighbor_32"):
        base_set = set(eval_out[base_key]["overall"]["detected_cases"])
        exchanges[f"r_on_surprise_vs_{base_key}"] = {
            "gained": len(ref_main - base_set),
            "lost": len(base_set - ref_main),
            "shared": len(ref_main & base_set),
            "r_on_cases": len(ref_main),
            "baseline_cases": len(base_set),
        }
    return {"arms": eval_out, "exchanges": exchanges}


def run_fold_seed(
    fold: str,
    seed: int,
    r52_dir: Path,
    ans_dir: Path,
    out_dir: Path,
    *,
    epochs: int,
    trees: int,
    psi: int,
    lam: float,
    lr: float,
    resume: bool,
) -> dict:
    fold_dir = out_dir / fold / f"seed-{seed}"
    summary_path = fold_dir / "summary.json"
    if resume and summary_path.exists():
        print(f"[{fold} seed={seed}] reusing completed {summary_path}", flush=True)
        return json.loads(summary_path.read_text())

    fold_dir.mkdir(parents=True, exist_ok=True)
    t_all = perf_counter()

    t0 = perf_counter()
    observed, times, train_start, val_start, answers = load_cert_window(r52_dir, ans_dir, fold)
    load_sec = perf_counter() - t0
    print(
        f"[{fold} seed={seed}] loaded warmup={train_start:,}, train={val_start - train_start:,}, "
        f"val={len(times) - val_start:,} ({load_sec:.1f}s)",
        flush=True,
    )

    t0 = perf_counter()
    index, prep, query, events, focal_rel, focal_marks, catalog, order, target_order = prepare_cert_features(
        observed, times, train_start, val_start
    )
    prep_sec = perf_counter() - t0
    print(
        f"[{fold} seed={seed}] M2.1 catalog ready: {catalog.n_features} non-pooled features, "
        f"{catalog.focal_attrs.shape[1]} focal attrs ({prep_sec:.1f}s)",
        flush=True,
    )

    # Fit F_ord and F_ord_r strictly on unlabeled training rows
    t0 = perf_counter()
    train_rel = focal_rel[train_start:val_start]
    f_ord = IsolationTreeForest.fit(catalog, train_rel, train_start, trees=trees, psi=psi, use_cross=False, seed=seed)
    f_ord_r = IsolationTreeForest.fit(catalog, train_rel, train_start, trees=trees, psi=psi, use_cross=True, seed=seed)
    forest_sec = perf_counter() - t0

    # Score direct trees + standalone M2.3 neighbor baseline
    t0 = perf_counter()
    s_direct_ord, s_direct_ord_r = run_direct_trees(f_ord, f_ord_r, catalog, focal_rel, val_start, target_order)
    direct_sec = perf_counter() - t0
    s_neighbor, neighbor_sec = run_neighbor_baseline(prep, query, focal_rel, focal_marks, times, val_start, target_order)

    # Build shared genuine causal tape once for both R-off and R-on
    t0 = perf_counter()
    shape = (index.users + index.hosts, catalog.n_relations, model_code.HIDDEN)
    n_tot = len(times)
    rows = events[-1]
    ev_fit = (*events[:-1], np.where(rows < train_start, -1, rows))
    ev_val = (*events[:-1], np.where(rows < val_start, -1, rows))
    tape_args = (shape[0], shape[1], len(ACTIONS), train_start)
    training_blocks = build_causal_tape(ev_fit, (0, train_start, val_start), *tape_args)
    scoring_blocks = build_causal_tape(ev_val, (0, train_start, val_start, n_tot), *tape_args)
    tape_sec = perf_counter() - t0
    print(f"[{fold} seed={seed}] forests={forest_sec:.1f}s, tape={tape_sec:.1f}s, neighbor={neighbor_sec:.1f}s", flush=True)

    # Fit & score R-off
    res_off = fit_and_score_arm(
        "r_off",
        catalog,
        f_ord,
        events,
        training_blocks,
        scoring_blocks,
        shape,
        (train_start, val_start, n_tot),
        len(ACTIONS),
        lam=0.0,
        epochs=epochs,
        lr=lr,
        seed=seed,
        out_dir=fold_dir / "r_off",
    )
    gc.collect()

    # Fit & score R-on
    res_on = fit_and_score_arm(
        "r_on",
        catalog,
        f_ord_r,
        events,
        training_blocks,
        scoring_blocks,
        shape,
        (train_start, val_start, n_tot),
        len(ACTIONS),
        lam=lam,
        epochs=epochs,
        lr=lr,
        seed=seed,
        out_dir=fold_dir / "r_on",
    )
    gc.collect()

    def remap(arr: np.ndarray) -> np.ndarray:
        out = np.empty_like(arr)
        out[target_order] = arr
        return out

    scores_map = {
        "direct_ord": s_direct_ord,
        "direct_ord_r": s_direct_ord_r,
        "r_off_surprise": remap(res_off["s_surprise"]),
        "r_off_depth": remap(res_off["s_depth"]),
        "r_on_surprise": remap(res_on["s_surprise"]),
        "r_on_surprise_ord": remap(res_on["s_surprise_ord"]),
        "r_on_depth": remap(res_on["s_depth"]),
        "neighbor_32": s_neighbor,
    }
    eval_res = evaluate_scores(observed.iloc[val_start:].reset_index(drop=True), answers, scores_map)

    summary = {
        "fold": fold,
        "seed": seed,
        "config": {"epochs": epochs, "trees": trees, "psi": psi, "lambda": lam, "lr": lr},
        "timings_seconds": {
            "load": load_sec,
            "m2_preprocessing": prep_sec,
            "forest_fit": forest_sec,
            "direct_trees_score": direct_sec,
            "neighbor_32": neighbor_sec,
            "tape_build": tape_sec,
            "r_off_trace": res_off["details"]["trace_seconds"],
            "r_off_train": res_off["details"]["training_seconds"],
            "r_off_score": res_off["details"]["scoring_seconds"],
            "r_on_trace": res_on["details"]["trace_seconds"],
            "r_on_train": res_on["details"]["training_seconds"],
            "r_on_score": res_on["details"]["scoring_seconds"],
            "total_wall": perf_counter() - t_all,
        },
        "peak_rss_mb": peak_rss_mb(),
        "pretext": {
            "r_off": {"train_final": res_off["details"]["trace"][-1], "val": res_off["details"]["val_pretext"]},
            "r_on": {"train_final": res_on["details"]["trace"][-1], "val": res_on["details"]["val_pretext"]},
        },
        "evaluation": eval_res,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    dump(summary_path, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("local_data/subset_dataset"))
    parser.add_argument("--folds", type=str, default="october")
    parser.add_argument("--seeds", type=str, default="42")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--trees", type=int, default=64)
    parser.add_argument("--psi", type=int, default=256)
    parser.add_argument("--lambda-r", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/m2-isolation-graph"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    folds = [f.strip() for f in args.folds.split(",") if f.strip()]
    for f in folds:
        if f not in PAIRS:
            raise ValueError(f"Unknown CERT fold '{f}'; expected subset of {tuple(PAIRS)}")
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    r52_dir, ans_dir = resolve_cert_roots(args.data_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    all_runs = []
    with threadpool_limits(limits=args.threads):
        for fold in folds:
            for seed in seeds:
                all_runs.append(
                    run_fold_seed(
                        fold,
                        seed,
                        r52_dir,
                        ans_dir,
                        args.out_dir,
                        epochs=args.epochs,
                        trees=args.trees,
                        psi=args.psi,
                        lam=args.lambda_r,
                        lr=args.lr,
                        resume=args.resume,
                    )
                )

    dump(args.out_dir / "aggregate.json", {"runs": all_runs})
    print(f"Saved {args.out_dir / 'aggregate.json'}", flush=True)


if __name__ == "__main__":
    main()

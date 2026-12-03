"""Measure which context evidence a validator uses and how it handles lost focal marks."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from file_context import sha256
from file_context_baselines import dump
from m2_validator_finalists import local_distance
from m2_validator_periods import experiment
from m2_validator_review import calibrated
from run_m2_preprocessing import require_run_path


def views(names):
    groups = {}
    for i, key in enumerate(names):
        family, field = key.split(":", 1)
        if family == "temporal":
            groups.setdefault("timing", []).append(i)
        elif family == "context":
            role = "media" if "/activity/" not in field else "activity"
            groups.setdefault(role, []).append(i)
            if "/value/" in field:
                groups.setdefault("values", []).append(i)
            elif field.endswith("reference_support"):
                groups.setdefault("support", []).append(i)
            elif field.endswith("surprisal"):
                groups.setdefault("surprisal", []).append(i)
    return groups


def collapse_marks(x, names, rows):
    """Hide the focal report only. An applicable availability bit becomes an observed zero."""
    out = x.copy()
    for j, n in enumerate(names):
        if n.startswith("context:"):
            if n.endswith("/available"):
                available = rows & np.isfinite(x[:, j])
                out[available, j] = 0
            else:
                out[rows, j] = np.nan
    return out


def score(block):
    x, r, t = block["X"], block["relation"], block["time"]
    names, cut, split = block["names"], block["cut"], int(block["split"])
    # Strip later marks only. Histories remain the observed stream, as with focal packet loss.
    lost = (t // 3600) % 8 == 0
    lost[:split] = False
    sets = views(names)
    scores, diagnostics = {}, {}
    for arm, columns in (
        ("full", sets["timing"] + sets["activity"] + sets["media"]),
        ("timing", sets["timing"]),
        ("activity", sets["timing"] + sets["activity"]),
        ("media", sets["timing"] + sets["media"]),
        ("focal-values", sets["timing"] + sets["values"]),
        ("support", sets["timing"] + sets["support"]),
        ("surprisal", sets["timing"] + sets["surprisal"]),
        ("lost-reports", sets["timing"] + sets["activity"] + sets["media"]),
    ):
        begin = perf_counter()
        cols = sorted(columns)
        features = x[:, cols]
        if arm == "lost-reports":
            features = collapse_marks(features, np.asarray(names)[cols], lost)
        raw = local_distance(features, r, cut, 0, 42)
        tail = calibrated(raw[:split-cut], raw[split-cut:], r[cut:split], r[split:])
        scores[arm] = tail
        diagnostics[arm] = perf_counter() - begin
    # Simple prespecified fallback: on an unreported row, use the same relation-calibrated time-only score.
    scores["fallback"] = np.where(lost[split:], scores["timing"], scores["lost-reports"])
    np.testing.assert_allclose(scores["full"][~lost[split:]], scores["lost-reports"][~lost[split:]], atol=1e-6)
    diagnostics["lost_review_rows"] = int(lost.sum())
    return scores, diagnostics


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset", choices=["short", "archive"])
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    require_run_path(args.output)
    args.output.mkdir(parents=True, exist_ok=False)
    dump(args.output / "contract.json", {"seed": 42, "outage_hour_modulo": 8,
         "prediction_only": True, "code_sha256": sha256(Path(__file__))})
    with threadpool_limits(1):
        experiment(args.dataset, args.output, score)

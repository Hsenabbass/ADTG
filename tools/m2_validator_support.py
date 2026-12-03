"""Separate anomaly evidence from the growing amount of observed history in neighbor distances."""

import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from file_context import sha256
from file_context_baselines import dump
from m2_validator_finalists import local_distance
from m2_validator_periods import experiment
from m2_validator_replication import compare_frozen_periods
from m2_validator_review import calibrated
from run_m2_preprocessing import require_run_path


def study(block):
    names = [name for name in block["names"] if name.partition(":")[0] in ("context", "temporal")]
    wanted = [i for i, n in enumerate(block["names"]) if n.partition(":")[0] in ("context", "temporal")]
    x = block["X"][:, wanted]
    r, cut, s = block["relation"], block["cut"], int(block["split"])
    wide = np.array([name.endswith("/relation/reference_support") for name in names])
    supports = np.array([name.endswith(("/reference_support", "/gap_support", "/lag_support")) for name in names])
    relative = x.copy()
    category = {n.partition("/value/")[0] for n in names if "/value/" in n}
    for prefix in category:
        total_name = f"{prefix}/relation/reference_support"
        if total_name not in names:
            continue
        total = x[:, names.index(total_name)]
        for side in ("source", "target", "pair"):
            field = f"{prefix}/{side}/reference_support"
            if field in names:
                j = names.index(field)
                # Both existing categorical counts are log1p counts. Their difference is a smoothed log share.
                relative[:, j] = x[:, j] - total
    views = {"original": x, "drop_relation_total": x[:, ~wide], "drop_all_support": x[:, ~supports],
             "relative_categorical_support": relative[:, ~wide]}
    scores = {}
    for key, design in views.items():
        d = local_distance(design, r, cut, 0, 42)
        scores[key] = calibrated(d[:s-cut], d[s-cut:], r[cut:s], r[s:])
    anchor = calibrated(block["tgn"][cut:s], block["tgn"][s:], r[cut:s], r[s:])
    scores["relation_tgn"] = anchor
    return scores, {"removed_relation_totals": int(wide.sum()), "support_columns": int(supports.sum())}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset", choices=("short", "archive", "replication"))
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    require_run_path(args.output)
    args.output.mkdir(parents=True, exist_ok=False)
    dump(args.output/"contract.json", {"neighbors": 32, "fit_days": 4, "calibration_days": 3,
         "code_sha256": sha256(Path(__file__))})
    with threadpool_limits(1):
        if args.dataset == "replication":
            compare_frozen_periods(args.output, study)
        else:
            experiment(args.dataset, args.output, study)

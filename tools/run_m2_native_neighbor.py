"""Rebuild the standalone 32-neighbor validator on a frozen native sample."""

import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from file_context import sha256
from file_context_baselines import dump
from m1_fixed_preprocessing import BATCH, adapter
from m1_native_samples import export_scores, metrics, native_contract, new_sample, require_sample
from m2_study_inputs import require_run_path
from m2_validator_arrival import NeighborValidator, neighbor_inputs


def score(sample, bounds):
    fit, calibration, test = bounds
    time, relation = sample.events[:2]
    if not sample.first <= fit < calibration < test == sample.test:
        raise ValueError("Invalid standalone neighbor reference boundaries")
    if any(time[cut - 1] >= time[cut] for cut in bounds if cut):
        raise ValueError("A neighbor reference boundary cuts a timestamp group")

    prep, marks = adapter(sample)
    sample.index.relations.clear()

    def evidence(start, stop):
        rows = slice(start, stop)
        query = sample.query.take(rows)
        return neighbor_inputs(prep, query, relation[rows], marks(sample.fields[rows], query))

    reference = [evidence(lo, min(lo + BATCH, test)) for lo in range(fit, test, BATCH)]
    names = reference[0][0]
    if any(columns != names for columns, _ in reference):
        raise ValueError("Neighbor feature schema changed within the reference")
    model = NeighborValidator(names, np.concatenate([values for _, values in reference]),
                              relation[fit:test], time[fit:test], calibration - fit)
    del reference

    def score_batch(start, stop):
        columns, values = evidence(start, stop)
        return model.score(columns, values, relation[start:stop], time[start:stop])

    scores = np.concatenate([score_batch(lo, min(lo + BATCH, sample.end))
                             for lo in range(test, sample.end, BATCH)])
    return export_scores(sample, scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("cert", "spedia", "theia", "atlas"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-scores", type=Path, help="Optional frozen standalone score vector")
    args = parser.parse_args()
    require_run_path(args.output)
    args.output.mkdir(parents=True, exist_ok=False)
    with threadpool_limits(1):
        sample = new_sample(args.dataset)
        contract = native_contract(args.dataset)
        require_sample(sample, contract["sample"])
        values = score(sample, contract["neighbor_boundaries"])
        if args.verify_scores:
            np.testing.assert_array_equal(values, np.load(args.verify_scores, allow_pickle=False))
        path = args.output / "scores.npy"
        np.save(path, values, allow_pickle=False)
        dump(args.output / "results.json", {
            "sample": contract["sample"], "reference_boundaries": contract["neighbor_boundaries"],
            "score_sha256": sha256(path), "metrics": metrics(sample, values),
        })
    print(f"{args.dataset}: standalone neighbor results saved")

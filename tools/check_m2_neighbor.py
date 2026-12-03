"""Check the selected M2.3 validator and optionally replay the frozen CERT scores."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from file_context import DAY, sha256
from m2_preprocessing import Mark, Settings, TypedPreprocessing
from m2_validator_arrival import NeighborValidator, neighbor_inputs
from typed_evidence import Query


def check_fixed_history():
    # Include simultaneous arrivals, a rare relation and a previously unseen relation.
    t = np.arange(512) // 2
    r = (t % 19 == 0).astype(int)
    source, target = t % 7, t % 5
    mark = t % 3
    schema = SimpleNamespace(names=("common", "rare"), users=7, hosts=5)
    events = (t, r, r, source, target + schema.users, np.arange(len(t)))
    marks = tuple(Mark("action", name, mark[r == i], (0, 1, 2)) for i, name in enumerate(schema.names))
    prep = TypedPreprocessing(schema, events, Settings(0, (1, 4, 8, 32), calendar=False), marks)
    names, x = neighbor_inputs(prep, Query(t, source, target), r, {"action": mark})
    assert {name.partition(":")[0] for name in names} == {"temporal", "context"}
    model = NeighborValidator(names, x[:400], r[:400], t[:400], 256)
    assert model.support(0)["neighbors_used"] == 32
    assert model.support(0)["pooled_fit"] is False
    assert model.support(1)["pooled_fit"] and model.support(2)["pooled_calibration"]
    score = model.score(names, x[400:], r[400:], t[400:])
    assert np.all(np.isfinite(score)) and np.ptp(score) > 0
    np.testing.assert_array_equal(score[:2], model.score(names, x[400:402], r[400:402], t[400:402]))
    with np.testing.assert_raises(ValueError):
        model.score(names, x[398:400], r[398:400], t[398:400])
    with np.testing.assert_raises(ValueError):
        NeighborValidator(names, x[:400], r[:400], t[:400], 255)


def replay(runs):
    for fold in ("august", "october", "december"):
        evidence = runs / "m2-validator-evidence-v1" / fold / "evidence.npz"
        folder = runs / "m2-validator-finalists-short-v1" / fold
        scores = folder / "scores.npz"
        freeze = json.loads((folder / "freeze.json").read_text())
        assert sha256(evidence) == freeze["evidence_sha256"]
        assert sha256(scores) == freeze["score_sha256"]
        with np.load(evidence) as data:
            names = data["names"]
            keep = [i for i, name in enumerate(names) if name.partition(":")[0] in ("context", "temporal")]
            names, values = names[keep], data["X"][:, keep]
            time, relation, split = data["time"], data["relation"], int(data["split"])
        cut = time.searchsorted(time[split] - 3 * DAY)
        model = NeighborValidator(names, values[:split], relation[:split], time[:split], cut)
        actual = model.score(names, values[split:], relation[split:], time[split:])
        with np.load(scores) as frozen:
            np.testing.assert_array_equal(actual, frozen["neighbor"])
        print(f"{fold}: exact match on {len(actual):,} scores")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, help="Replay the three CERT folds from local run artifacts.")
    args = parser.parse_args()
    with threadpool_limits(1):
        check_fixed_history()
        print("Fixed-history validator checks passed.")
        if args.runs:
            replay(args.runs)

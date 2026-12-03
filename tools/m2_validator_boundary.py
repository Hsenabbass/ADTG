"""Retain observed state through the original archive's partial first validation date."""

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from file_context import sha256
from file_context_baselines import dump
from m2_validator_graph_review import load_long, review
from m2_validator_longitudinal import evaluate_long
from m2_validator_periods import later_periods
from m2_validator_transitions import study
from run_m2_preprocessing import ROOT, require_run_path


def run(out):
    runs = ROOT / "runs"
    cache = runs / "m2-validator-archive-cache-v1"
    base = runs / "m2-validator-transitions-archive-v1"
    names = ("neighbor", "source", "target", "profile_frequency")
    frozen = load_long(base, cache, names)
    _, block, meta = next(later_periods(cache, continuous=True))
    scores, _ = study(block, 8, 42)
    skip = meta["skip"]
    size = len(scores["source"]) - skip
    if skip <= 0:
        raise ValueError("Expected known observations before the first archive event on its source date")
    differences = {}
    for name in names:
        corrected = scores[name][skip:]
        changed = np.flatnonzero(corrected != frozen[name][:size])
        differences[name] = {"changed_rows": len(changed),
             "last_change_seconds_from_start": int(block["time"][block["split"]+skip+changed[-1]] -
                                                   block["time"][block["split"]+skip]) if len(changed) else None}
        if name in ("neighbor", "profile_frequency") and len(changed):
            raise ValueError("A state-independent score changed with the observation prefix")
        frozen[name][:size] = corrected
    spec = json.loads((cache / "cache.json").read_text())
    with np.load(cache / "stream.npz") as streams:
        start = spec["validation_offset"]
        time = streams["time"][start:]
        tie = np.char.add(np.char.add(streams["relations"][streams["relation"][start:]], ":"), streams["tie"][start:])
    arms, _ = review(frozen["neighbor"], {"graph": (frozen["source"]+frozen["target"])/2,
                       "marginal": frozen["profile_frequency"]}, time, tie)
    digests = {}
    for k in ("original", "graph-10", "marginal-10"):
        file = out / f"{k}.npy"
        np.save(file, arms[k])
        digests[k] = sha256(file)
    dump(out / "freeze.json", {"scores": digests, "start": 0, "cache_sha256": sha256(cache / "cache.json"),
         "extra_state_updates": int(skip), "changes": differences, "code_sha256": sha256(Path(__file__))})
    evaluate_long(cache, out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    require_run_path(args.output)
    args.output.mkdir(parents=True, exist_ok=False)
    with threadpool_limits(1):
        run(args.output)

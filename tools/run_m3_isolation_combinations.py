"""Combine paired native Isolation Graph fits with the standalone and anchored N-only validators."""
import argparse
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from file_context import sha256
from file_context_baselines import dump
from m1_fixed_preprocessing import adapter
from m1_native_samples import export_scores, metrics, native_contract, new_sample, read, require_sample
from m2_anchored_neighbor_graph import fit_anchored_validators
from m2_study_inputs import require_run_path
from run_m2_native_neighbor import score as standalone_scores


def combine_arm(inputs, use_r, contract, neighbor, n_only):
    saved = read(inputs / "contract.json")
    if (saved["sample"] != contract["sample"] or saved["stages"] != contract["fit_boundaries"]
            or saved["use_r"] != use_r):
        raise ValueError(f"Unexpected Isolation Graph sample, stages or R setting at {inputs}")
    result = read(inputs / "result.json")
    score_file = inputs / "scores.npz"
    if sha256(score_file) != result["score_sha256"]:
        raise ValueError(f"Isolation Graph score checksum differs at {inputs}")
    _, fit, _, _, test, _ = saved["stages"]
    scores = {}
    sources = {"scores": result["score_sha256"]}
    arm = "on" if use_r else "off"
    with np.load(score_file, allow_pickle=False) as frozen:
        for setting in ("default", "selected"):
            raw = frozen[setting]
            path = inputs / f"{setting}-reference.npy"
            ref = np.sort(np.load(path, allow_pickle=False))
            if (ref.shape != (test - fit,) or not np.isfinite(ref).all()
                    or raw.shape != neighbor.shape or not np.isfinite(raw).all()):
                raise ValueError(f"Expected finite, aligned IG reference and evaluation scores for {setting}")
            above = len(ref) - np.searchsorted(ref, raw, side="left")
            priority = np.log1p(len(ref)) - np.log1p(above)
            prefix = f"{setting}/{arm}/"
            scores[prefix + "ig"] = raw
            scores[prefix + "ig_tail_control"] = priority
            scores[prefix + "neighbor"] = (priority + neighbor) / 2
            scores[prefix + "neighbor_nonly"] = (priority + neighbor + n_only) / 3
            sources[setting + "_reference"] = sha256(path)
    return scores, sources


def run(dataset, off, on, output):
    require_run_path(output)
    if output.exists():
        raise FileExistsError(output)
    contract = native_contract(dataset)
    sample = new_sample(dataset)
    require_sample(sample, contract["sample"])
    _, fit, graph, cal, test, _ = contract["fit_boundaries"]
    prep, marks = adapter(replace(sample, stop=fit, test=fit))
    _, anchor = fit_anchored_validators(prep, sample.query, sample.events[1], sample.fields,
                                        marks, (fit, graph, cal, test), False)
    n_only = export_scores(sample, anchor["n_only"])
    del anchor, prep
    neighbor = standalone_scores(sample, contract["neighbor_boundaries"])
    if (neighbor.shape != n_only.shape or neighbor.shape != (sample.end - test,)
            or not np.isfinite(neighbor).all() or not np.isfinite(n_only).all()):
        raise ValueError("Invalid native validator scores")
    scores = {"standalone": neighbor, "n_only": n_only}
    inputs = {}
    for arm, folder in (("off", off), ("on", on)):
        combinations, inputs[arm] = combine_arm(folder, arm == "on", contract, neighbor, n_only)
        scores.update(combinations)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "results"
        stage.mkdir()
        path = stage / "scores.npz"
        np.savez_compressed(path, **scores)
        with np.load(path, allow_pickle=False) as frozen:
            measured = {name: metrics(sample, frozen[name]) for name in frozen.files}
        dump(stage / "results.json", {"sample": contract["sample"], "stages": contract["fit_boundaries"],
             "neighbor_boundaries": contract["neighbor_boundaries"], "inputs": inputs,
             "score_sha256": sha256(path), "metrics": measured})
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("cert", "spedia", "theia", "atlas"))
    parser.add_argument("--off", type=Path, required=True)
    parser.add_argument("--on", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(1):
        run(args.dataset, args.off, args.on, args.output)

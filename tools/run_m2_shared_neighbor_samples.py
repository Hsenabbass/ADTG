"""Fit one hybrid mode on a saved native four-cue development sample."""

import argparse
from dataclasses import replace
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from file_context import sha256
from file_context_baselines import dump
from m2_shared_neighbor_graph import fit_shared_validators
from run_m2_preprocessing import ROOT, require_run_path


def load_study():
    # The frozen runner resolves its companion dataset adapters relative to its own file.
    path = ROOT / "runs/m1-four-cue-validator-v1/run.py"
    if not path.is_file():
        raise FileNotFoundError(f"Native samples require the saved four-cue study adapter at {path}")
    spec = spec_from_file_location("four_cue_sample_adapter", path)
    study = module_from_spec(spec)
    spec.loader.exec_module(study)
    return study


def run(dataset, use_r, stage):
    study = load_study()
    sample = study.new_sample(dataset)
    previous = study.read(study.HERE / dataset / "contract.json")
    if sample.contract() != previous["sample"]:
        raise ValueError("Sample differs from the original four-cue run")
    fit, graph, calibration = study.splits(sample)
    bounds = (fit, graph, calibration, sample.test)
    if list((sample.first, *bounds, sample.end)) != previous["fit_boundaries"]:
        raise ValueError("Native sample stage boundaries changed")

    shortened = replace(sample, stop=fit, test=fit)
    plan = study.original_plan(shortened)
    counts, _ = study.recency_matched(shortened, plan)
    if counts.tolist() != previous["accepted_r_by_relation"]:
        raise ValueError("Matched R training population changed")
    plan.ordinary.histories = ()
    plan.r_fields = ()
    sample.index.relations.clear()
    genuine, plan = study.fixed_features(shortened, plan, stage)
    columns = study.read(stage / "features.json")["columns"]
    training, scoring = study.tapes(shortened, plan)
    work = genuine, plan, training, scoring[:2] + [scoring[3]], sample.shape, (sample.first, fit, sample.end)
    torch.manual_seed(study.tgn.SEED)
    network = study.FixedCompatibilityTGN(genuine, sample, columns, counts)
    arm = "on" if use_r else "off"
    ordinary, details = study.train_arm(arm, network, work, sample, stage / arm)
    r_scores = study.relation_cue(network, work, fit, sample.end) if use_r else None
    del work, genuine, training, scoring, plan

    # Use the same mark vocabulary frozen before TGN fit ended.
    prep, mark_values = study.adapter(shortened)
    models, arrays = fit_shared_validators(prep, sample.query, sample.events[1], sample.fields,
                                           mark_values, bounds, use_r, r_scores)
    arrays["ordinary"] = ordinary[sample.test-fit:]
    np.savez_compressed(stage / "scores.npz", **{k: study.export(sample, v) for k, v in arrays.items()})
    joblib.dump(models, stage / "validator.joblib")
    dump(stage / "contract.json", {
        "candidate": "tscr-shared32-v1", "sample": sample.contract(), "use_r": use_r,
        "row_boundaries": list((sample.first, *bounds, sample.end)), "relation_order": list(prep.names),
        "accepted_swap_counts": counts.tolist(), "r_weight": details["r_weight"],
        "initialization_sha256": details["initialization_sha256"],
        "core_edges": {name: model.graph.edges for name, model in models.items()},
        "r_parent": {name: model.graph.parent for name, model in models.items()},
        "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in (
            Path(__file__).resolve(), ROOT / "tools/m2_shared_neighbor_graph.py", ROOT / "tools/m2_tscr_graph.py",
            study.HERE / "run.py", study.FROZEN / "runner.py", study.FROZEN / "fixed.py")},
        "files": {f: sha256(stage / f) for f in ("scores.npz", "validator.joblib", f"{arm}/checkpoint.pt")},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("cert", "spedia", "theia", "atlas"), required=True)
    parser.add_argument("--use-r", action=argparse.BooleanOptionalAction, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require_run_path(args.output)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with TemporaryDirectory(dir=args.output.parent) as scratch, threadpool_limits(1):
        stage = Path(scratch) / "candidate"
        stage.mkdir()
        run(args.dataset, args.use_r, stage)
        stage.rename(args.output)

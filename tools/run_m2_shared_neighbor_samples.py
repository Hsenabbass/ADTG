"""Fit one hybrid mode on a saved native four-cue development sample."""

import argparse
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import torch

import m2_native_validator_training as study
from threadpoolctl import threadpool_limits

from file_context import sha256
from file_context_baselines import dump
from m1_native_samples import export_scores
from m2_anchored_neighbor_graph import fit_anchored_validators
from m2_shared_neighbor_graph import fit_shared_validators
from m2_study_inputs import ROOT, require_run_path


def run(dataset, use_r, stage, *, anchored=False):
    sample = study.new_sample(dataset)
    contract = study.native_contract(dataset)
    study.require_sample(sample, contract["sample"])
    fit, graph, calibration = study.checked_boundaries(sample, contract)
    bounds = (fit, graph, calibration, sample.test)

    shortened = replace(sample, stop=fit, test=fit)
    plan = study.original_plan(shortened)
    counts, _ = study.checked_training_pairs(shortened, plan, contract)
    plan.ordinary.histories = ()
    plan.r_fields = ()
    sample.index.relations.clear()
    genuine, plan = study.fixed_features(shortened, plan, stage)
    columns = study.read(stage / "features.json")["columns"]
    study.check_columns(columns, contract)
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
    fit_validator = fit_anchored_validators if anchored else fit_shared_validators
    models, arrays = fit_validator(prep, sample.query, sample.events[1], sample.fields,
                                  mark_values, bounds, use_r, r_scores)
    arrays["ordinary"] = ordinary[sample.test-fit:]
    np.savez_compressed(stage / "scores.npz", **{k: export_scores(sample, v) for k, v in arrays.items()})
    joblib.dump(models, stage / "validator.joblib")
    graph_details = models.contract(prep.names) if anchored else {
        "core_edges": {name: model.graph.edges for name, model in models.items()},
        "r_parent": {name: model.graph.parent for name, model in models.items()},
    }
    dump(stage / "contract.json", {
        "candidate": "anchored32-v1" if anchored else "tscr-shared32-v1",
        "sample": sample.contract(), "use_r": use_r,
        "row_boundaries": list((sample.first, *bounds, sample.end)), "relation_order": list(prep.names),
        "accepted_swap_counts": counts.tolist(), "r_weight": details["r_weight"],
        "initialization_sha256": details["initialization_sha256"],
        **graph_details,
        "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in (
            Path(__file__).resolve(), ROOT / "tools/m2_shared_neighbor_graph.py", ROOT / "tools/m2_tscr_graph.py",
            ROOT / "tools/m2_anchored_neighbor_graph.py", ROOT / "tools/m2_validator_arrival.py",
            Path(study.__file__), ROOT / "tools/m1_native_samples.py",
            ROOT / "tools/m1_fixed_preprocessing.py", ROOT / "manifests/m1-native-development-v1.json")},
        "files": {f: sha256(stage / f) for f in ("scores.npz", "validator.joblib", f"{arm}/checkpoint.pt")},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("cert", "spedia", "theia", "atlas"), required=True)
    parser.add_argument("--use-r", action=argparse.BooleanOptionalAction, required=True)
    parser.add_argument("--anchored", action="store_true", help="Export N-only, N-R and N-R-S together")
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
        run(args.dataset, args.use_r, stage, anchored=args.anchored)
        stage.rename(args.output)

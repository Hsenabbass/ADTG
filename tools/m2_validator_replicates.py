"""Apply fixed calibration and the same evidence forest to alternate recorded TGN fits."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from file_context import DAY, sha256
from file_context_baselines import dump
from m2_validator_review import calibrated
from m2_validator_study import evaluate, freeze, load_cache
from prepare_m1_splits import DAILY_BUDGET, PAIRS
from run_m1_baselines import score_metrics
from run_m2_preprocessing import ROOT, read_manifest, require_run_path


def load_upstream(backbone,pair,meta,reference_rows):
    base=backbone/pair
    if (base/"metadata.json").exists():
        record=json.loads((base/"metadata.json").read_text())
        model=Path(record["model_folder"])
        refpath=base/"scores.npy"
        valpath=model/"scores.npy"
        if (record["fold"]!=pair or record["reference_start_inclusive"]!=meta["reference_start"]
                or record["manifest_sha256"]!=meta["manifest_sha256"] or record["reference_rows"]!=reference_rows
                or not record["validation_replay_exact"] or sha256(refpath)!=record["reference_sha256"]
                or sha256(valpath)!=record["validation_sha256"] or sha256(model/"checkpoint.pt")!=record["checkpoint_sha256"]):
            raise ValueError("Shared checkpoint, reference, or validation population changed")
        result=np.concatenate((np.load(refpath),np.load(valpath)))
        return result,record
    fit=json.loads((base/"fit.json").read_text())
    spath=base/"scores.npy"
    if (sha256(spath)!=fit["scores_sha256"] or fit["manifest_sha256"]!=meta["manifest_sha256"]
            or fit["reference_rows"]!=reference_rows or fit["pair"]!=pair
            or sha256(base/"checkpoint.pt")!=fit["checkpoint_sha256"]):
        raise ValueError("Held-out reference or checkpoint changed")
    return np.load(spath),{k:v for k,v in fit.items() if k!="trace"}


def prepare(backbone, forest, cache, output, finalists=None):
    output.mkdir(parents=True,exist_ok=False)
    dump(output/"contract.json",{"backbone":str(backbone),"forest":str(forest),"calibration_days":3,
                                 "code_sha256":sha256(Path(__file__))})
    for pair in PAIRS:
        began=perf_counter()
        arrays,meta=load_cache(cache,pair)
        underlying,fit=load_upstream(backbone,pair,meta,int(arrays["split"]))
        frozen_forest=json.loads((forest/pair/"freeze.json").read_text())
        path=forest/pair/"scores.npz"
        if meta["sha256"]!=frozen_forest["evidence_sha256"] or sha256(path)!=frozen_forest["score_sha256"]:
            raise ValueError("Replicate alignment or provenance changed")
        if len(underlying)!=len(arrays["time"]):
            raise ValueError("Scores must cover the full reference and validation periods")
        s=int(arrays["split"])
        cut=int(np.searchsorted(arrays["time"],arrays["time"][s]-3*DAY))
        r=arrays["relation"]
        with np.load(path) as f:
            standalone=f["full_forest"]
        anchor=calibrated(underlying[cut:s],underlying[s:],r[cut:s],r[s:])
        scores={"tgn":underlying[s:],"relation_tgn":anchor,"full_forest":standalone,
                "anchor_full_forest":.5*(anchor+standalone)}
        if finalists:
            frozen=json.loads((finalists/pair/"freeze.json").read_text())
            path=finalists/pair/"scores.npz"
            if frozen["evidence_sha256"]!=meta["sha256"] or sha256(path)!=frozen["score_sha256"]:
                raise ValueError("Frozen finalist changed")
            with np.load(path) as earlier:
                scores["neighbor"]=earlier["neighbor"]
                scores["anchor_neighbor"]=(anchor+scores["neighbor"])/2
                scores["context_temporal"]=earlier["context_temporal"]
                scores["anchor_context_temporal"]=(anchor+2*scores["context_temporal"])/3
            fit["finalists_sha256"]=frozen["score_sha256"]
        freeze(output,pair,meta,scores,{"calibration_and_loading":perf_counter()-began})
        dump(output/pair/"upstream.json",{**fit,"forest_sha256":frozen_forest["score_sha256"]})
    evaluate(output)


def compare_suite(suite, finalists, cache, output, pairs, full_fit_index=None):
    """Verify training provenance, then freeze all compared scores before evaluating."""
    held_arms = ("standard-r", "r-rank", "mark-confidence-r", "anchored-r-interaction")
    if full_fit_index:
        entries = json.loads(full_fit_index.read_text())
        expected = {(seed, fold, arm) for seed in (42, 43, 44) for fold in PAIRS
                    for arm in ("ordinary", "standard-r", "r-rank", "anchored-r-interaction")}
        if len(entries) != len(expected) or {(v["seed"], v["fold"], v["arm"]) for v in entries} != expected:
            raise ValueError("Incomplete full-fit M3 handoff")
        for entry in entries:
            if entry["reference_used_for_backbone_fit"] is not True:
                raise ValueError("The indexed fit period differs from the expected one")
            for kind in ("checkpoint", "validation", "reference"):
                if sha256(ROOT / entry[kind]["path"]) != entry[kind]["sha256"]:
                    raise ValueError(f"Changed indexed {kind}")
    data = ROOT / "local_data/m1-development-v1"
    records, manifest_hash = read_manifest(data)
    frozen = {}
    provenance = {}
    for pair in pairs:
        meta = json.loads((cache / pair / "metadata.json").read_text())
        evidence_path = cache / pair / "evidence.npz"
        finalist_path = finalists / pair / "scores.npz"
        finalist_info = json.loads((finalist_path.parent / "freeze.json").read_text())
        if (meta["pair"] != pair or meta["manifest_sha256"] != manifest_hash
                or finalist_info["manifest_sha256"] != manifest_hash
                or sha256(evidence_path) != meta["sha256"]
                or finalist_info["evidence_sha256"] != meta["sha256"]
                or sha256(finalist_path) != finalist_info["score_sha256"]):
            raise ValueError(f"Changed population or finalist for {pair}")
        with np.load(evidence_path) as evidence, np.load(finalist_path) as prior:
            timestamps, relation = evidence["time"], evidence["relation"]
            split = int(evidence["split"])
            scores = {"neighbor": prior["neighbor"]}
        cut = int(np.searchsorted(timestamps, timestamps[split] - 3 * DAY))
        upstream = {}
        if full_fit_index:
            plans = [(v["arm"], v["seed"], (ROOT / v["reference"]["path"]).parent.parent, v)
                     for v in entries if v["fold"] == pair]
        else:
            plans = [(arm, 42, suite / arm, None) for arm in held_arms]
        for arm, seed, folder, entry in plans:
            values, info = load_upstream(folder, pair, meta, split)
            if (info["reference_used_for_backbone_fit"] is not bool(full_fit_index) or info["arm"] != arm
                    or info["initialization_seed"] != seed or values.shape != timestamps.shape):
                raise ValueError(f"Invalid reference for {arm}/{pair}")
            if entry and any(info[f"{kind}_sha256"] != entry[kind]["sha256"]
                             for kind in ("checkpoint", "validation", "reference")):
                raise ValueError("Verified replay and indexed triplet disagree")
            if not full_fit_index and arm == "standard-r":
                control = ROOT / "runs/m2-validator-backbones-v1/r_tgn-42" / pair / "scores.npy"
                np.testing.assert_array_equal(values, np.load(control))
            anchor = calibrated(values[cut:split], values[split:], relation[cut:split], relation[split:])
            label = f"seed{seed}/{arm}" if full_fit_index else arm
            scores[f"{label}/raw"] = values[split:]
            scores[f"{label}/calibrated"] = anchor
            scores[f"{label}/neighbor_blend"] = (anchor + scores["neighbor"]) / 2
            upstream[label] = info
        digests = {}
        for name, values in scores.items():
            if values.shape != (meta["validation_rows"],) or not np.isfinite(values).all():
                raise ValueError(f"Incomplete scores for {pair}/{name}")
            values.setflags(write=False)
            digests[name] = {"dtype": str(values.dtype), "rows": len(values),
                             "sha256": hashlib.sha256(values.tobytes()).hexdigest()}
        frozen[pair] = scores
        provenance[pair] = {"scores": digests, "upstream": upstream, "finalist_sha256": finalist_info["score_sha256"],
                            "evidence_sha256": meta["sha256"], "reference_calibration_rows": split - cut}
    output.mkdir(parents=True, exist_ok=False)
    dump(output / "freeze.json", {"code_sha256": sha256(Path(__file__)), "manifest_sha256": manifest_hash,
                                  "training_index_sha256": sha256(full_fit_index) if full_fit_index else None,
                                  "daily_budget": DAILY_BUDGET, "folds": provenance})
    results = {}
    for pair, scores in frozen.items():
        for name, values in scores.items():
            metrics, seconds = score_metrics(data, records[pair], values, DAILY_BUDGET)
            results.setdefault(name, {})[pair] = {**metrics, "evaluation_seconds": seconds}
    dump(output / "results.json", results)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache",type=Path,default=ROOT/"runs/m2-validator-evidence-v1")
    cli.add_argument("--forest",type=Path,default=ROOT/"runs/m2-validator-review-v1")
    inputs = cli.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--backbone", type=Path)
    inputs.add_argument("--held-suite", type=Path, help="Compare the four seed-42 heads with a reserved reference week")
    inputs.add_argument("--full-fit-index", type=Path, help="Compare all recorded backbones in the M3 training index")
    cli.add_argument("--pairs", choices=tuple(PAIRS), nargs="+", help="Folds for the held-reference comparison")
    cli.add_argument("--finalists",type=Path)
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    require_run_path(args.output)
    if args.held_suite or args.full_fit_index:
        if args.finalists is None:
            cli.error("The compact comparisons require --finalists")
        compare_suite(args.held_suite, args.finalists, args.cache, args.output, args.pairs or PAIRS, args.full_fit_index)
    else:
        if args.pairs:
            cli.error("--pairs applies to --held-suite")
        prepare(args.backbone,args.forest,args.cache,args.output,args.finalists)

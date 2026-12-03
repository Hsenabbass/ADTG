"""Fit recorded TGN recipes before the common unlabeled reference week."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from file_context import sha256
from file_context_baselines import dump
from file_context_order import ACTIONS
from m2_tgn_forest_head import TGNForestCandidate
from matched_r_training import RelationTGN
from prepare_m1_splits import PAIRS, timestamp
from run_m1_baselines import load_fold
from run_m2_preprocessing import ROOT, read_manifest, require_run_path
from run_m2_score_fusion import calibration_start
import three_relation_study as study


def fit_fold(data, pair, rec, manifest_sha, output, seeds, r_on):
    observed, times, first, validation = load_fold(data, rec)
    stop = calibration_start(times, first, validation, timestamp(rec["validation"]["start_inclusive"]))
    candidate = TGNForestCandidate(r_on=r_on)
    prepared = candidate.prepare(observed, times, first, stop)
    del observed
    dest_order = prepared.export_rows[stop:] - stop
    np.testing.assert_array_equal(np.sort(dest_order), np.arange(len(times)-stop))
    for seed in seeds:
        folder = output / f"{candidate.tgn_method}-{seed}" / pair
        if folder.exists():
            meta = json.loads((folder/"fit.json").read_text())
            if (meta["seed"] != seed or meta["manifest_sha256"] != manifest_sha
                    or meta["method"] != candidate.tgn_method or meta["epochs"] != study.EPOCHS
                    or sha256(folder/"scores.npy") != meta["scores_sha256"]
                    or sha256(folder/"checkpoint.pt") != meta["checkpoint_sha256"]):
                raise ValueError("Pending continuation encountered a changed checkpoint")
            continue
        folder.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=folder.parent) as temp:
            stage = Path(temp)/pair
            stage.mkdir()
            started = perf_counter()
            torch.manual_seed(seed)
            model = RelationTGN(prepared.work[0], len(ACTIONS))
            scores, fit = study.fit_tgn(candidate.tgn_method, stage, prepared.work, network=model)
            export = np.empty_like(scores)
            export[dest_order] = scores
            np.save(stage/"scores.npy", export)
            dump(stage/"fit.json", {**fit, "seed": seed, "contrast_seed": study.SEED, "method": candidate.tgn_method,
                "manifest_sha256": manifest_sha, "pair": pair, "fit_rows": stop-first, "epochs": study.EPOCHS,
                "reference_rows": validation-stop, "validation_rows": len(times)-validation,
                "scores_sha256": sha256(stage/"scores.npy"), "checkpoint_sha256": sha256(stage/"checkpoint.pt"),
                "seconds": perf_counter()-started, "code_sha256": {f: sha256(Path(__file__).with_name(f)) for f in
                 ("three_relation_study.py", "matched_r_training.py", "m2_tgn_forest_head.py",
                  "run_m2_score_fusion.py", Path(__file__).name)}})
            stage.rename(folder)
            print(candidate.tgn_method, seed, pair, "frozen", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42,43,44])
    parser.add_argument("--pair", choices=tuple(PAIRS), action="append")
    parser.add_argument("--r-off", action="store_true")
    args = parser.parse_args()
    require_run_path(args.output)
    data = ROOT/"local_data/m1-development-v1"
    records, manifest_sha = read_manifest(data)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1):
        for pair in args.pair or PAIRS:
            fit_fold(data, pair, records[pair], manifest_sha, args.output, args.seeds, not args.r_off)

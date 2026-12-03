"""Export pre-validation calibration scores aligned to the M2.3 CERT reference population."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from file_context import DAY, sha256
from file_context_baselines import dump
from file_context_order import ACTIONS
import matched_r_training as tgn
from m2_tgn_forest_head import prepare_observations
from prepare_m1_splits import timestamp
from run_m1_baselines import load_fold
from run_m2_preprocessing import read_manifest, require_run_path
from run_m2_training_objectives import DATA, frozen_group, read
import three_relation_study as study


def export(models, output):
    require_run_path(output)
    output.mkdir(parents=True, exist_ok=True)
    records, manifest = read_manifest(DATA)
    for folder in models:
        require_run_path(folder)
        cfg = read(folder.parent / "contract.json")
        _, frozen = frozen_group(folder.parent)
        fit = frozen["arms"][folder.name]
        if cfg["manifest_sha256"] != manifest:
            raise ValueError(f"Upstream population differs from the validator at {folder}")
        fold = cfg["fold"]
        held = cfg.get("reserved_reference_rows", 0)
        provenance = dict(fold=fold, arm=folder.name, initialization_seed=cfg["initialization_seed"],
            model_folder=str(folder.resolve()), manifest_sha256=manifest, checkpoint_sha256=fit["checkpoint_sha256"],
            validation_sha256=fit["score_sha256"], reference_used_for_backbone_fit=not bool(held),
            validation_replay_exact=True)
        destination = output / fold
        if destination.exists():
            saved = read(destination/"metadata.json")
            reference_hash = sha256(destination/"scores.npy")
            if (all(saved.get(k) == v for k, v in provenance.items())
                    and saved["reference_sha256"] == reference_hash
                    and (not held or fit["reference_sha256"] == reference_hash)):
                continue
            raise ValueError(f"Conflicting reference at {destination}")
        record = records[fold]
        observed, times, first, stop = load_fold(DATA, record)
        boundary = timestamp(record["validation"]["start_inclusive"])-7*DAY
        ref = int(np.searchsorted(times, boundary))
        if not first < ref < stop:
            raise ValueError("Expected a full reference week within the fitting period")
        index, events, query, fields, shape, order = prepare_observations(observed, times, first, stop)
        genuine = study.examples(index, query, fields)
        model = tgn.RelationTGN(genuine, len(ACTIONS)).eval()
        saved = torch.load(folder/"checkpoint.pt", weights_only=True, map_location="cpu")
        model.load_state_dict(saved["model"])
        targets = np.where(events[-1] >= ref, events[-1], -1)
        if held and held != stop-ref:
            raise ValueError("Reserved reference differs from the validator's source-clock week")
        fit_stop = ref if held else stop
        periods = tgn.tape((*events[:-1],targets),(0,first,fit_stop,len(times)),*shape[:2],len(ACTIONS),first,None)
        state = torch.zeros(shape)
        tgn.replay_path(model,state,periods[0])
        if held:
            tgn.replay_path(model,state,periods[1])
            tail = tgn.replay_path(model,state,periods[2],genuine,ref,len(times))[np.argsort(order[ref:])]
            aligned, validation = tail[:held], tail[held:]
            np.testing.assert_array_equal(aligned,np.load(folder/"reference.npy",allow_pickle=False))
        else:
            reference = tgn.replay_path(model,state,periods[1],genuine,ref,stop)
            aligned = reference[np.argsort(order[ref:stop])]
            scores = tgn.replay_path(model,state,periods[2],genuine,stop,len(times))
            validation = scores[np.argsort(order[stop:])]
        np.testing.assert_array_equal(validation,np.load(folder/"scores.npy",allow_pickle=False))
        with TemporaryDirectory(dir=output) as temporary:
            stage = Path(temporary) / fold
            stage.mkdir()
            np.save(stage/"scores.npy", aligned, allow_pickle=False)
            dump(stage/"metadata.json", dict(**provenance, reference_sha256=sha256(stage/"scores.npy"),
                reference_start_inclusive=boundary, split_rows=[first, ref, stop, len(times)], reference_rows=len(aligned),
                export_order="M1 observation export, final seven pre-validation source days",
                reference_score="negative genuine compatibility logit"))
            stage.rename(destination)
        print(f"{fold} {folder.name}: {len(aligned)} pre-validation scores, exact validation replay",flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(1):
        export(**vars(p.parse_args()))

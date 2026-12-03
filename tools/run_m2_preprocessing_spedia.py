#!/usr/bin/env python3
"""Evaluate the M2 preprocessing correction on the pinned SPEDIA R-on TGN."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import torch
from torch.nn import functional as F

from file_context import sha256
from file_context_baselines import dump
from m2_preprocessing import FAMILIES, Mark, Settings, TypedPreprocessing
import matched_r_training as tgn
import run_m1_spedia as spedia
from run_m2_preprocessing import (
    ARMS, CODE_FILES, ROOT, corrected_scores, fit_correction, load_correction, materialize, ordinary_logits,
    require_run_path,
)
from three_relation_study import make_plan
from typed_evidence import Query


def action_marks(fields):
    return {"activity": fields[:, 4:].argmax(axis=1)}


def scorer(genuine, actions, saved):
    network = tgn.RelationTGN(genuine, len(actions))
    network.load_state_dict(saved["model"])
    return network.requires_grad_(False).eval()


def prepare(data, baseline, output):
    started = perf_counter()
    contract_path = baseline / "contract.json"
    contract = json.loads(contract_path.read_text())
    results = json.loads((baseline / "results.json").read_text())
    fit = results["models"]["r_on"]
    model_path = baseline / "r_on" / "checkpoint.pt"
    validation_path = baseline / "r_on" / "validation-scores.npy"
    score_path = baseline / "r_on" / "test-scores.npy"
    fit_stop, val_stop, stop = spedia.FIT_STOP, spedia.VAL_STOP, spedia.EVENTS
    if (sha256(data) != spedia.SOURCE_SHA256 or contract["dataset_sha256"] != spedia.SOURCE_SHA256
            or contract["split_cut_indices"] != [fit_stop, val_stop]
            or results["contract_sha256"] != sha256(contract_path)
            or sha256(model_path) != fit["checkpoint_sha256"]
            or sha256(validation_path) != fit["validation_score_sha256"]
            or sha256(score_path) != fit["test_score_sha256"] or fit["r_weight"] != tgn.R_WEIGHT):
        raise ValueError("Expected pinned SPEDIA observations and frozen M1 R-on scores")
    observed, actions, _ = spedia.load_observations(data)
    saved = torch.load(model_path, map_location="cpu", weights_only=True)
    if saved["epoch"] != fit["selected_epoch"] or saved["trace"] != fit["trace"][:saved["epoch"]]:
        raise ValueError("The checkpoint differs from the selected M1 epoch")

    index, events, query, fields, genuine, shape, tape_shape, _ = spedia.prepare_events(
        observed.iloc[:val_stop], actions)
    plan = make_plan(index, events, query, fields, 0, fit_stop)
    if plan.audit != json.loads((baseline / "swap-coverage.json").read_text()):
        raise ValueError("The reconstructed SPEDIA contrast counts differ from M1")
    train = tgn.tape(tuple(v[:fit_stop] for v in events), (0, 0, fit_stop), *tape_shape, plan)
    base_fit = ordinary_logits(scorer(genuine, actions, saved), torch.zeros(shape), train[1],
                               genuine, plan, 0, fit_stop)
    fit_rows = np.flatnonzero(plan.ordinary_valid)
    alternate = plan.ordinary.endpoints[fit_rows]
    alternate_query = Query(query.time[fit_rows], alternate[:, 0], alternate[:, 1] - index.users)
    alternate_fields = plan.ordinary.clock_marks[fit_rows].numpy()
    del index, genuine, train, plan

    index, events, query, fields, genuine, shape, tape_shape, order = spedia.prepare_events(observed, actions)
    prefix, validation, test = tgn.tape(events, (0, fit_stop, val_stop, stop), *tape_shape, None)
    network = scorer(genuine, actions, saved)
    state = torch.zeros(shape)
    tgn.replay_path(network, state, prefix)
    for blocks, start, end, source in ((validation, fit_stop, val_stop, validation_path),
                                        (test, val_stop, stop, score_path)):
        logits = tgn.replay_path(network, state, blocks, genuine, start, end)
        frozen = np.load(source, allow_pickle=False)
        np.testing.assert_array_equal(spedia.chronological(logits, order, start, end), frozen)
    del network, genuine, prefix, validation, test

    settings = Settings(int(events[0][0]))
    marks = tuple(Mark("activity", name, events[2][events[1] == i],
                       tuple(j for j, (kind, _) in enumerate(actions) if kind == name))
                  for i, name in enumerate(index.names))
    with TemporaryDirectory(prefix=".features-", dir=output) as temporary:
        scratch = Path(temporary)
        began = perf_counter()
        preprocessing = TypedPreprocessing(index, events, settings, marks)
        schema, fitting = materialize(preprocessing, events[1][fit_rows], {
            "fit": (query.take(fit_rows), fields[fit_rows]), "ordinary": (alternate_query, alternate_fields),
        }, scratch, encode_marks=action_marks)
        test_schema, testing = materialize(preprocessing, events[1][val_stop:], {
            "test": (query.take(slice(val_stop, None)), fields[val_stop:]),
        }, scratch, encode_marks=action_marks)
        if schema != test_schema:
            raise ValueError("The SPEDIA feature schema changed between fit and test")
        feature_seconds = perf_counter() - began
        relations = F.one_hot(torch.from_numpy(events[1]), num_classes=len(index.names)).float()
        head, trace = fit_correction(schema, fitting["fit"], fitting["ordinary"], relations[fit_rows],
                                     torch.from_numpy(base_fit[:, fit_rows]))
        checkpoint = output / "correction.pt"
        torch.save({"model": head.state_dict(), "schema": schema, "relations": index.names,
                    "families": FAMILIES, "settings": asdict(settings)}, checkpoint)
        head = load_correction(checkpoint)
        base = torch.from_numpy(logits.astype(np.float32))
        enabled = torch.ones(len(FAMILIES), dtype=torch.bool)
        def score(mask):
            return corrected_scores(head, testing["test"], relations[val_stop:], base, mask)
        np.testing.assert_array_equal(score(torch.zeros_like(enabled)), logits)
        scores = {"baseline": frozen, "all": spedia.chronological(score(enabled), order, val_stop, stop)}
        for i, family in enumerate(FAMILIES):
            mask = enabled.clone()
            mask[i] = False
            scores[f"without-{family}"] = spedia.chronological(score(mask), order, val_stop, stop)

    digests = {}
    for arm, values in scores.items():
        if len(values) != stop - val_stop or not np.isfinite(values).all():
            raise ValueError(f"Invalid SPEDIA scores for {arm}")
        path = output / f"{arm}.npy"
        np.save(path, values, allow_pickle=False)
        digests[arm] = sha256(path)
    dump(output / "scores.json", {
        "baseline_contract_sha256": sha256(contract_path), "baseline_checkpoint_sha256": fit["checkpoint_sha256"],
        "baseline_selected_epoch": saved["epoch"], "correction_checkpoint_sha256": sha256(checkpoint),
        "dataset_sha256": spedia.SOURCE_SHA256, "split_cut_indices": [fit_stop, val_stop],
        "settings": asdict(settings), "ordinary_pairs": len(fit_rows), "score_sha256": digests, "trace": trace,
        "feature_columns": dict(zip(FAMILIES, map(len, schema), strict=True)),
        "evidence_seconds": feature_seconds, "total_through_score_freeze_seconds": perf_counter() - started,
        "code_sha256": {name: sha256(Path(__file__).with_name(name)) for name in
                        (*CODE_FILES, "run_m1_spedia.py", Path(__file__).name)},
    })
    print("SPEDIA test scores frozen", flush=True)


def evaluate(data, output):
    scores_path = output / "scores.json"
    frozen = json.loads(scores_path.read_text())
    if sha256(data) != frozen["dataset_sha256"] or set(frozen["score_sha256"]) != set(ARMS):
        raise ValueError("Expected the original data and complete frozen SPEDIA scores")
    methods = {}
    for arm in ARMS:
        path = output / f"{arm}.npy"
        if sha256(path) != frozen["score_sha256"][arm]:
            raise ValueError(f"Frozen scores changed for {arm}")
        methods[arm] = np.load(path, allow_pickle=False)
    observed, _, _ = spedia.load_observations(data)
    test = observed.iloc[spedia.VAL_STOP:]
    labels = spedia.labels_for(data, test["id"])
    seen = test["pc"].isin(observed["pc"].iloc[:spedia.FIT_STOP]).to_numpy()
    models = {arm: {"full_test_auroc": float(roc_auc_score(labels, values)),
                    "seen_agent_auroc": float(roc_auc_score(labels[seen], values[seen]))}
              for arm, values in methods.items()}
    dump(output / "results.json", {"scores_sha256": sha256(scores_path), "models": models,
         "full_test": {"events": len(labels), "positives": int(labels.sum())},
         "seen_agent_test": {"events": int(seen.sum()), "positives": int(labels[seen].sum())}})
    print(json.dumps(models, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "Data/SPEDIA/v2/logs_SPEDIA_annotated_en.csv")
    parser.add_argument("--baseline", type=Path, default=ROOT / "runs/m1-spedia-v2")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    require_run_path(args.output)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1), TemporaryDirectory(prefix=".spedia-prep-", dir=args.output.parent) as scratch:
        stage = Path(scratch) / "run"
        stage.mkdir()
        prepare(args.data, args.baseline, stage)
        stage.rename(args.output)
        evaluate(args.data, args.output)


if __name__ == "__main__":
    main()

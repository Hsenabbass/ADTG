#!/usr/bin/env python3
"""Compare forest and adaptive R guidance on three predeclared data windows."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits
import torch

import file_context as clock
from file_context_baselines import dump, selected_queue
from file_context_order import ACTIONS
from file_context_tgn import BLOCK_EDGES, LEARNING_RATE
from m2_donor_activity import ActivityMatch, RARITY_BUDGET_FRACTION
import m2_forest_sampler as sampler
import matched_r_training as tgn
from prepare_m1_splits import SOURCE_HASHES, read_answers, read_observations, timestamp
from run_m1_tgn import prepare_adtg_observations
from run_m2_forest_hybrids import assert_matched_tapes, assert_same_ordinary
from run_m2_preprocessing import ROOT, require_run_path
import run_m1_spedia as spedia
import run_m1_theia as theia
import three_relation_study as study
from typed_evidence import Query


GUIDED = "forest-guided"
ARMS = (GUIDED, sampler.ADAPTIVE_ARM)
GUIDANCE = 0.5
CERT_START = "2011-03-15 00:00:00"
CERT_BEFORE = 210_000
CERT_WARMUP = 50_000
CERT_TEST = 140_000
THEIA_BEFORE = 200_000
THEIA_WARMUP = 50_000
THEIA_TEST = 150_000
SMOKE_FOLD = "december"


def edge_cut(time, i, side="left"):
    if i == len(time):
        return i
    return int(np.searchsorted(time, time[i], side=side))


def fit_references(references):
    for reference in references:
        if reference is not None:
            reference.forest.fit(reference.reference)
    return references


def survey_guidance(index, events, query, genuine, first, stop, calibration, references, *, activity=None):
    use = sampler.guidance_mask(stop - first, GUIDANCE, sampler.R_GUIDANCE_STREAM)
    use &= np.arange(first, stop) >= calibration
    return sampler.ForestGuidance(index, query, genuine, references, first, stop, use,
                                  activity=activity if activity is not None else ActivityMatch(int(query.time[0]), clock.DAY))


def paired_plans(guide, standard, events, query, first, stop, *, compact=False):
    args = standard, query.take(slice(first, stop)), events[1][first:stop]
    forest, a = guide.materialize(*args, compact=compact)
    adaptive, b = guide.materialize(*args, adaptive=True, compact=compact)
    assert_same_ordinary(forest, adaptive)
    np.testing.assert_array_equal(forest.r_relation, adaptive.r_relation)
    unguided = ~guide.guided_rows
    for result in (forest, adaptive):
        np.testing.assert_array_equal(result.r_endpoints[unguided], standard.r_endpoints[unguided])
    if a["eligible_pool_sha256"] != b["eligible_pool_sha256"] or a["accepted"] != b["accepted"]:
        raise ValueError("Guidance altered the admitted proposal pool")
    audit = guide.activity_audit(events[1][first:stop])
    audit.update({"eligible_r": a["accepted"], "assigned_to_guidance": a["assigned_to_guidance"],
                  "ordinary": int(standard.ordinary_valid.sum()), "pool_sha256": a["eligible_pool_sha256"],
                  "forest": a, "adaptive": b})
    return dict(zip(ARMS, (forest, adaptive), strict=True)), audit


def tapes(events, shape, n_actions, first, plan=None, alternate=None, *, time_scale=1, cuts):
    """Keep the timestamp wave structure shared across both training arms."""
    periods = []
    last = np.full(shape[0] * shape[1], -1, dtype=np.int64)
    for j, (lo, hi) in enumerate(zip(cuts[:-1], cuts[1:], strict=True)):
        blocks = []
        while lo < hi:
            end = min(lo + BLOCK_EDGES, hi)
            if end < hi:
                end = int(np.searchsorted(events[0], events[0][end - 1], side="right"))
            values = tuple(x[lo:end] for x in events)
            active = plan if j == 1 else None
            blocks.append(tgn.make_block(values, shape[0], shape[1], n_actions, last, first, active,
                                         time_scale=time_scale,
                                         alternate_r_endpoints=alternate.r_endpoints if active is not None else None))
            lo = end
        periods.append(blocks)
    return periods


def score_after_validation(genuine, scoring, shape, saved, n_actions, validation, test, stop):
    model = tgn.RelationTGN(genuine, n_actions)
    model.load_state_dict(saved["model"])
    model.eval()
    state = torch.zeros(shape)
    for blocks in scoring[:2]:
        tgn.replay_path(model, state, blocks)
    tgn.replay_path(model, state, scoring[2], genuine, validation, test)
    return tgn.replay_path(model, state, scoring[3], genuine, test, stop)


def cert_metrics(data, observed, scores, stop):
    from evaluate_three_relation import metric_slice

    test = observed.iloc[stop:]
    days = test["timestamp"].to_numpy() // clock.DAY
    upper = int(test["timestamp"].iat[-1]) + 1
    answers = read_answers(data / "answers", int(test["timestamp"].iat[0]), upper, test)
    keys = test[["relation", "id"]].assign(position=np.arange(len(test)))
    found = answers.merge(keys, on=["relation", "id"], how="left", validate="many_to_one")
    if found["position"].isna().any():
        raise ValueError("A CERT annotation could not be aligned to its scored row")
    membership = defaultdict(set)
    for row in found.itertuples(index=False):
        membership[row.position].add(row.case_id)
    labels = np.zeros(len(test), dtype=bool)
    labels[list(membership)] = True
    relation = test["relation"].to_numpy()
    ties = (test["relation"] + ":" + test["id"]).to_numpy()
    result = {}
    for arm, values in scores.items():
        queue = selected_queue(values, days, ties, 50)
        overall = metric_slice(np.ones(len(test), dtype=bool), values, labels, membership, queue)
        if 0 < labels.sum() < len(labels):
            overall["auroc"] = float(roc_auc_score(labels, values))
        result[arm] = {"overall": overall, "by_relation": {
            name: metric_slice(relation == name, values, labels, membership, queue) for name in clock.SOURCES}}
    return result


def cert_observations(data, smoke):
    if smoke:
        from run_m1_baselines import load_fold
        directory = ROOT / "local_data/m1-development-v1"
        manifest = json.loads((directory / "manifest.json").read_text())
        frame, time, first, _ = load_fold(directory, manifest["pairs"][SMOKE_FOLD])
        stop = edge_cut(time, first + 5999, "right")
        end = edge_cut(time, stop + 1999, "right")
        return frame.iloc[:end], first, stop
    frame = read_observations(data / "r5.2", timestamp("2011-01-15"), timestamp("2011-04-30"))
    time = frame["timestamp"].to_numpy()
    boundary = int(np.searchsorted(time, timestamp(CERT_START)))
    base = edge_cut(time, boundary - CERT_BEFORE)
    end = edge_cut(time, boundary + CERT_TEST - 1, "right")
    fit = edge_cut(time, base + CERT_WARMUP) - base
    return frame.iloc[base:end].reset_index(drop=True), fit, boundary - base


def cert_case(data, output, smoke=False):
    observed, first, stop = cert_observations(data, smoke)
    time = observed["timestamp"].to_numpy()
    index, events, query, fields, order = prepare_adtg_observations(observed, time)
    shape = index.users + index.hosts, len(index.names), tgn.HIDDEN
    genuine = study.examples(index, query, fields)
    references = fit_references(sampler.rarity_references(index, events, query, genuine, first,
                                                         allow_unsupported=True))
    guide = survey_guidance(index, events, query, genuine, first, stop, first, references)
    plan = study.make_plan(index, events, query, fields, first, stop, observe_matches=guide.observe)
    plans, audit = paired_plans(guide, plan, events, query, first, stop)
    cuts = (0, first, stop, len(time))
    dataset = {"name": "CERT r5.2", "source_sha256": SOURCE_HASHES,
               "test_start": int(clock.DAY * (time[stop] // clock.DAY)),
               "first_observation": int(time[0]), "last_observation": int(time[-1]),
               "prior_exposure": "A file-only study previously evaluated part of this chronological test period"}
    if smoke:
        dataset["name"] += " December integration fixture"
    return execute(output, dataset, genuine, events, shape, len(ACTIONS), cuts, plans, audit, order,
                   lambda scores: {} if smoke else cert_metrics(data, observed, scores, stop))


def spedia_case(data, output):
    if clock.sha256(data) != spedia.SOURCE_SHA256:
        raise ValueError("Expected the pinned SPEDIA v2 release")
    observed, actions, _ = spedia.load_observations(data)
    first, stop, val_end = 0, spedia.FIT_STOP, spedia.VAL_STOP
    index, events, query, fields, genuine, shape, _, _ = spedia.prepare_events(observed.iloc[:val_end], actions)
    calibration = edge_cut(query.time, stop // 5)
    references = fit_references(sampler.rarity_references(index, events, query, genuine, calibration,
                                                         allow_unsupported=True))
    guide = survey_guidance(index, events, query, genuine, first, stop, calibration, references)
    plan = study.make_plan(index, events, query, fields, first, stop, observe_matches=guide.observe)
    plans, audit = paired_plans(guide, plan, events, query, first, stop)
    prefix_users = index.users
    del guide, plan, index, genuine
    index, events, _, _, genuine, shape, _, order = spedia.prepare_events(observed, actions)
    # New test users shift the computer namespace by a constant. Source role keys remain stable.
    if index.users != prefix_users:
        from dataclasses import replace
        delta = np.array([0, index.users - prefix_users])
        plans = {arm: replace(p, ordinary=replace(p.ordinary, endpoints=p.ordinary.endpoints + delta),
                              r_endpoints=p.r_endpoints + delta) for arm, p in plans.items()}
    cuts = (0, 0, stop, val_end, len(observed))
    calibration_labels = spedia.labels_for(data, observed["id"].iloc[stop:val_end])[order[stop:val_end] - stop]

    def evaluate(scores):
        test = observed.iloc[val_end:]
        labels = spedia.labels_for(data, test["id"])
        seen = test["pc"].isin(observed["pc"].iloc[:stop]).to_numpy()
        return {arm: {"full_test_auroc": float(roc_auc_score(labels, v)),
                      "seen_agent_auroc": float(roc_auc_score(labels[seen], v[seen])),
                      "full_test_ap": float(average_precision_score(labels, v)),
                      "positives": int(labels.sum()), "events": len(labels),
                      "seen_agent_events": int(seen.sum()), "seen_agent_positives": int(labels[seen].sum())}
                for arm, v in scores.items()}

    dataset = {"name": "SPEDIA v2", "source_sha256": spedia.SOURCE_SHA256, "forest_calibration_rows": calibration,
               "prior_exposure": "The original M1 test period was previously evaluated"}
    return execute(output, dataset, genuine, events, shape, len(actions), cuts, plans, audit, order, evaluate,
                   validation_metric=lambda v: roc_auc_score(calibration_labels, v))


def execute(output, dataset, genuine, events, shape, n_actions, cuts, plans, audit, order, evaluate,
            *, validation_metric=None, time_scale=1, activity_window=clock.DAY):
    first, stop, final = cuts[1], cuts[2], cuts[-1]
    test_start = cuts[3] if len(cuts) == 5 else stop
    phase = perf_counter()
    ids = events[-1]
    training = {arm: tapes((*events[:-1], np.where(ids < first, -1, ids)), shape, n_actions, first,
                           plans[arm], plans[ARMS[1 - k]], time_scale=time_scale, cuts=cuts[:3])
                for k, arm in enumerate(ARMS)}
    assert_matched_tapes(training[ARMS[0]], training[ARMS[1]])
    scoring = tapes((*events[:-1], np.where(ids < stop, -1, ids)), shape, n_actions, first,
                    time_scale=time_scale, cuts=cuts)
    contract = {"dataset": dataset, "cuts": cuts, "seed": study.SEED, "epochs": study.EPOCHS,
                "learning_rate": LEARNING_RATE, "r_weight": tgn.R_WEIGHT, "guidance_fraction": GUIDANCE,
                "rarity_budget_fraction": RARITY_BUDGET_FRACTION, "activity_window_ticks": activity_window,
                "score": "negative genuine compatibility logit", "test_annotations": "after score freeze",
                "checkpoint_selection": "validation AUROC" if validation_metric is not None else "fixed final epoch",
                "code_sha256": {name: clock.sha256(Path(__file__).with_name(name)) for name in
                                (Path(__file__).name, "m2_donor_activity.py", "m2_forest_sampler.py",
                                 "three_relation_study.py", "matched_r_training.py", "m1_theia_tgn.py",
                                 "typed_evidence.py", "run_m1_spedia.py", "run_m1_tgn.py", "m2_adaptive_theia.py")}}
    if (output / "contract.json").exists():
        if json.loads((output / "contract.json").read_text()) != json.loads(json.dumps(contract)):
            raise ValueError("Use a fresh directory for a changed comparison contract")
    else:
        output.mkdir(parents=True, exist_ok=False)
        dump(output / "contract.json", contract)
    dump(output / "donor-audit.json", audit)
    print(f"{dataset['name']}: {stop-first:,} fit, {final-test_start:,} test, {audit['eligible_r']:,} R rows, "
          f"{audit['changed_from_forest']:,} adaptive donor changes; waves in {perf_counter()-phase:.1f}s", flush=True)
    fitted, scores = {}, {}
    for arm in ARMS:
        folder = output / arm
        if not folder.exists():
            with TemporaryDirectory(prefix=f".{arm}-", dir=output) as temporary:
                stage = Path(temporary) / "fit"
                stage.mkdir()
                print(f"{dataset['name']}: fitting {arm}", flush=True)
                selected_stop = test_start if validation_metric is not None else final
                values, fit = study.fit_tgn("r_tgn", stage, (genuine, plans[arm], training[arm], scoring[:3], shape,
                                                            (first, stop, selected_stop)), n_actions=n_actions,
                                            validation_metric=validation_metric)
                if validation_metric is not None:
                    state = torch.load(stage / "checkpoint.pt", map_location="cpu", weights_only=True)
                    values = score_after_validation(genuine, scoring, shape, state, n_actions, stop, test_start, final)
                aligned = spedia.chronological(values, order, test_start, final)
                np.save(stage / "scores.npy", aligned, allow_pickle=False)
                fit.update({"score_sha256": clock.sha256(stage / "scores.npy"),
                            "checkpoint_sha256": clock.sha256(stage / "checkpoint.pt"),
                            "contract_sha256": clock.sha256(output / "contract.json")})
                dump(stage / "fit.json", fit)
                stage.rename(folder)
        fitted[arm] = json.loads((folder / "fit.json").read_text())
        if (clock.sha256(folder / "scores.npy") != fitted[arm]["score_sha256"]
                or clock.sha256(folder / "checkpoint.pt") != fitted[arm]["checkpoint_sha256"]
                or clock.sha256(output / "contract.json") != fitted[arm]["contract_sha256"]):
            raise ValueError(f"{arm} checkpoint or scores differ from the frozen fit")
        scores[arm] = np.load(folder / "scores.npy", allow_pickle=False)
        if scores[arm].shape != (final - test_start,) or not np.isfinite(scores[arm]).all():
            raise ValueError(f"{arm} failed to score the declared test population")
    a, b = (fitted[arm] for arm in ARMS)
    if a["initialization_sha256"] != b["initialization_sha256"] or any(
            left[key] != right[key] for left, right in zip(a["trace"], b["trace"], strict=True)
            for key in ("targets", "ordinary", "cross", "optimizer_steps")):
        raise ValueError("The arms differed in initialization or the matched training schedule")
    results = {"contract_sha256": clock.sha256(output / "contract.json"), "fits": fitted,
               "donor_audit_sha256": clock.sha256(output / "donor-audit.json"), "models": evaluate(scores)}
    temporary = output / ".results.json"
    dump(temporary, results)
    temporary.replace(output / "results.json")
    print(f"{dataset['name']}: both arms scored and verified", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("cert", "spedia", "theia", "smoke"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require_run_path(args.output)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1):
        if args.dataset in ("smoke", "cert"):
            smoke = args.dataset == "smoke"
            if smoke:
                study.EPOCHS = 1
            cert_case(ROOT / "Data/CERT", args.output, smoke=smoke)
        elif args.dataset == "spedia":
            spedia_case(ROOT / "Data/SPEDIA/v2/logs_SPEDIA_annotated_en.csv", args.output)
        else:
            from m2_adaptive_theia import theia_case
            theia_case(ROOT / theia.DATA, args.output)


if __name__ == "__main__":
    main()

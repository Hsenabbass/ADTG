#!/usr/bin/env python3
"""Run matched competitor jobs and compare frozen scores on the SPEDIA split."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import multiprocessing as mp
from pathlib import Path
from shutil import copyfile
import sys
from time import perf_counter

import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import torch

from file_context import sha256
from file_context_baselines import dump
from run_m1_baselines import BATCH, EPOCHS, LEARNING_RATE, SEED, TGB, UPSTREAM, midas
from run_m1_spedia import EVENTS, FIT_STOP, SOURCE_SHA256, VAL_STOP, chronological, labels_for, load_observations, prepare_events


GRAPH_ARMS = {"graphmixer-off": (False, True), "graphmixer-strict": (True, True),
              "graphmixer-relaxed": (True, False)}
DYG_ARMS = {name.replace("graphmixer", "dygformer"): options for name, options in GRAPH_ARMS.items()}
LEARNED_ARMS = GRAPH_ARMS | DYG_ARMS
JOBS = ("isolation-forest", "midas-r", *GRAPH_ARMS)
READY = None


def start_workers(ready):
    global READY
    READY = ready


def score_graph_checkpoint(model_name, frame, actions, times, stage, val_scores):
    from m1_cert_learned import history, inputs, make_model, score_model

    src, dst, stamps, nodes, marks = inputs(frame, times, action_schema=actions, mark_columns=())
    restored = make_model(model_name, nodes, marks, history(src, dst, stamps, VAL_STOP))
    checkpoint = torch.load(stage / "checkpoint.pt", map_location="cpu", weights_only=True)
    restored.load_state_dict(checkpoint["model"])
    # Preserve the final validation batch size when replaying the chosen checkpoint.
    validation = score_model(restored, src[:VAL_STOP], dst[:VAL_STOP], stamps[:VAL_STOP], FIT_STOP)
    np.testing.assert_array_equal(validation, val_scores)
    test = score_model(restored, src, dst, stamps, VAL_STOP)
    return np.concatenate((validation, test))


def run_graph(arm, data, frame, actions, times, stage, contract_sha):
    from m1_cert_learned import fit_model

    model_name = "DyGFormer" if arm in DYG_ARMS else "GraphMixer"
    selection = stage / "selection.json"
    scores_path = stage / "validation-scores.npy"
    checkpoint = stage / "checkpoint.pt"
    if selection.exists():
        fit = json.loads(selection.read_text())
        if (fit["contract_sha256"] != contract_sha or fit["checkpoint_sha256"] != sha256(checkpoint)
                or fit["validation_score_sha256"] != sha256(scores_path)):
            raise ValueError(f"The saved selection does not match the run contract for {arm}")
        val_scores = np.load(scores_path, allow_pickle=False)
        print(f"Reusing the selected checkpoint for {arm}", flush=True)
    else:
        validation = labels_for(data, frame["id"].iloc[FIT_STOP:VAL_STOP])
        r_on, preserve_positions = LEARNED_ARMS[arm]
        relations = tuple(sorted(frame["relation"].unique()))
        val_scores, fit = fit_model(model_name, f"SPEDIA {arm}", frame.iloc[:VAL_STOP], times[:VAL_STOP],
                                    0, FIT_STOP, stage, r_on=r_on, configure_threads=False,
                                    preserve_positions=preserve_positions, relation_names=relations,
                                    validation_metric=lambda scores: roc_auc_score(validation, scores),
                                    action_schema=actions, mark_columns=())
        np.save(scores_path, val_scores, allow_pickle=False)
        fit.update(checkpoint=checkpoint.name, contract_sha256=contract_sha, checkpoint_sha256=sha256(checkpoint),
                   validation_score_sha256=sha256(scores_path))
        staged = selection.with_suffix(".tmp")
        dump(staged, fit)
        staged.replace(selection)
    scores = score_graph_checkpoint(model_name, frame, actions, times, stage, val_scores)
    return scores, fit


def verify_job(folder, contract_sha):
    fit = json.loads((folder / "fit.json").read_text())
    if (fit["contract_sha256"] != contract_sha or fit["score_sha256"] != sha256(folder / "scores.npy")
            or (fit.get("checkpoint") and sha256(folder / fit["checkpoint"]) != fit["checkpoint_sha256"])
            or (fit.get("validation_score_sha256")
                and sha256(folder / "validation-scores.npy") != fit["validation_score_sha256"])):
        raise ValueError(f"Saved job artifacts failed verification in {folder}")
    return fit


def fit_job(arm, data, sources, output, contract_sha, reuse, reuse_sha):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sys.path.extend(str(sources / revision) for revision in (UPSTREAM, TGB))
    with threadpool_limits(limits=1):
        frame, actions, _ = load_observations(data)
        times = frame["time"].to_numpy()
        READY.wait(timeout=90)
        started = datetime.now(timezone.utc).isoformat()
        begin = perf_counter()
        stage = output / f".{arm}-pending"
        stage.mkdir(exist_ok=True)
        print(f"Started {arm}", flush=True)
        if reuse is not None and (reuse / arm).exists():
            previous = reuse / arm
            fit = verify_job(previous, reuse_sha)
            scores = np.load(previous / "scores.npy", allow_pickle=False)
            if fit.get("checkpoint"):
                copyfile(previous / fit["checkpoint"], stage / fit["checkpoint"])
            if arm in LEARNED_ARMS:
                model_name = "DyGFormer" if arm in DYG_ARMS else "GraphMixer"
                scores = score_graph_checkpoint(model_name, frame, actions, times, stage, scores[:VAL_STOP - FIT_STOP])
            fit["reused_fit_contract_sha256"] = reuse_sha
            print(f"Reused completed fit or replay for {arm}", flush=True)
        elif arm == "midas-r":
            scores, fit = midas(frame, times, FIT_STOP)
        elif arm == "isolation-forest":
            import three_relation_study as study

            _, _, _, _, genuine, _, _, order = prepare_events(frame, actions)
            study.WORK = (genuine, None, None, None, None, (0, FIT_STOP, EVENTS))
            scores, fit = study.fit_forest(stage)
            scores = chronological(scores, order, FIT_STOP, EVENTS)
        else:
            scores, fit = run_graph(arm, data, frame, actions, times, stage, contract_sha)
        if scores.shape != (EVENTS - FIT_STOP,) or not np.isfinite(scores).all():
            raise ValueError(f"Incomplete scores for {arm}")
        np.save(stage / "scores.npy", scores, allow_pickle=False)
        finished = datetime.now(timezone.utc).isoformat()
        fit.update(contract_sha256=contract_sha, score_sha256=sha256(stage / "scores.npy"),
                   started_utc=started, finished_utc=finished, wall_seconds=perf_counter() - begin)
        if fit.get("checkpoint"):
            fit["checkpoint_sha256"] = sha256(stage / fit["checkpoint"])
        dump(stage / "fit.json", fit)
        stage.rename(output / arm)
        print(f"Frozen scores for {arm}", flush=True)


def run(data, sources, tgn_run, output, reuse=None, prior_competitors=None):
    from m1_cert_r import R_WEIGHT
    from three_relation_study import TREE_SAMPLE, TREES_PER_STAGE

    prior_contract = json.loads((tgn_run / "contract.json").read_text())
    prior = json.loads((tgn_run / "results.json").read_text())
    if (sha256(data) != SOURCE_SHA256 or prior_contract["dataset_sha256"] != SOURCE_SHA256
            or prior_contract["split_cut_indices"] != [FIT_STOP, VAL_STOP]
            or prior["contract_sha256"] != sha256(tgn_run / "contract.json")):
        raise ValueError("Expected the same dataset and split as the frozen SPEDIA TGN comparison")
    frame, actions, _ = load_observations(data)
    if [list(action) for action in actions] != prior_contract["actions"]:
        raise ValueError("SPEDIA action encoding changed since the TGN run")
    earlier = None
    family = "graphmixer"
    graph_arms = GRAPH_ARMS
    jobs = JOBS
    if prior_competitors is not None:
        previous_contract_path = prior_competitors / "contract.json"
        previous_contract = json.loads(previous_contract_path.read_text())
        earlier = json.loads((prior_competitors / "results.json").read_text())
        if (earlier["contract_sha256"] != sha256(previous_contract_path)
                or previous_contract["dataset_sha256"] != SOURCE_SHA256
                or previous_contract["split_cut_indices"] != [FIT_STOP, VAL_STOP]
                or previous_contract["frozen_tgn_results_sha256"] != sha256(tgn_run / "results.json")
                or previous_contract["jobs"] != list(JOBS)):
            raise ValueError("The prior competitor comparison uses a different SPEDIA contract")
        family, graph_arms, jobs = "dygformer", DYG_ARMS, tuple(DYG_ARMS)
    code = Path(__file__).resolve().parent
    contract = {"dataset_sha256": SOURCE_SHA256, "split_cut_indices": [FIT_STOP, VAL_STOP],
                "frozen_tgn_results_sha256": sha256(tgn_run / "results.json"), "jobs": list(jobs),
                "worker_threads": 1, "seed": SEED, f"{family}_epochs": EPOCHS, f"{family}_batch": BATCH,
                f"{family}_learning_rate": LEARNING_RATE, "r_weight": R_WEIGHT,
                f"{family}_checkpoint": "maximum validation AUROC with earliest epoch breaking ties",
                "isolation_forest": {"trees": EPOCHS * TREES_PER_STAGE, "max_samples": TREE_SAMPLE},
                "midas_r": {"tick_seconds": 3600, "decay": 0.5, "sort_by_relation": True},
                "trainer": UPSTREAM, "dataset_infrastructure": TGB,
                "code_sha256": {name: sha256(code / name) for name in (Path(__file__).name,
                                 "run_m1_spedia.py", "m1_cert_learned.py", "m1_cert_r.py",
                                 "run_m1_baselines.py", "three_relation_study.py", "file_context_classical.py")}}
    if earlier is not None:
        contract["prior_competitor_results_sha256"] = sha256(prior_competitors / "results.json")
    reuse_sha = None
    if reuse is not None:
        reuse_contract = json.loads((reuse / "contract.json").read_text())
        for name, value in contract.items():
            if name != "code_sha256" and reuse_contract.get(name) != value:
                raise ValueError(f"Reuse contract differs in {name}")
        for name, value in contract["code_sha256"].items():
            if name != Path(__file__).name and reuse_contract["code_sha256"].get(name) != value:
                raise ValueError(f"Reusable model code changed in {name}")
        reuse_sha = sha256(reuse / "contract.json")
        contract["reused_run_contract_sha256"] = reuse_sha
    output.mkdir(parents=True, exist_ok=True)
    path = output / "contract.json"
    if path.exists():
        if json.loads(path.read_text()) != contract:
            raise ValueError("Use a fresh output directory for a changed run contract")
    else:
        dump(path, contract)
    contract_sha = sha256(path)
    pending = [arm for arm in jobs if not (output / arm).exists()]
    if pending:
        ctx = mp.get_context("spawn")
        ready = ctx.Barrier(len(pending))
        with ProcessPoolExecutor(max_workers=len(pending), mp_context=ctx, initializer=start_workers,
                                 initargs=(ready,)) as pool:
            work = [pool.submit(fit_job, arm, data, sources, output, contract_sha, reuse, reuse_sha)
                    for arm in pending]
            for job in as_completed(work):
                job.result()
    results = {arm: verify_job(output / arm, contract_sha) for arm in jobs}
    overlap = (not any("reused_fit_contract_sha256" in row for row in results.values())
               and max(row["started_utc"] for row in results.values()) < min(row["finished_utc"] for row in results.values()))
    graph = [results[arm] for arm in graph_arms]
    if len({row["initialization_sha256"] for row in graph}) != 1:
        raise ValueError(f"{family} variants did not start from the same initialization")
    strict, relaxed = (r["swap_coverage"] for r in graph[1:])
    r_on_overlap = max(row["started_utc"] for row in graph[1:]) < min(row["finished_utc"] for row in graph[1:])
    for relation, replacements in strict.items():
        for replacement, counts in replacements.items():
            other = relaxed[relation][replacement]
            assert all(counts[key] == other[key] for key in ("requested", "visible"))
            assert counts["accepted"] <= other["accepted"]

    val_y = labels_for(data, frame["id"].iloc[FIT_STOP:VAL_STOP])
    test_y = labels_for(data, frame["id"].iloc[VAL_STOP:])
    seen = frame["pc"].iloc[VAL_STOP:].isin(frame["pc"].iloc[:FIT_STOP]).to_numpy()
    cut = VAL_STOP - FIT_STOP

    def metrics(test):
        return {"full_test_auroc": roc_auc_score(test_y, test),
                "seen_agent_auroc": roc_auc_score(test_y[seen], test[seen])}

    comparison = {}
    for arm, result in results.items():
        scores = np.load(output / arm / "scores.npy", allow_pickle=False)
        result.update(metrics(scores[cut:]), validation_auroc=roc_auc_score(val_y, scores[:cut]))
        if arm in graph_arms:
            chosen = min(result["training_trace"], key=lambda row: (-row["selection_metric"], row["epoch"]))
            assert (result["selected_epoch"], result["validation_auroc"]) == (chosen["epoch"], chosen["selection_metric"])
        comparison[arm] = result
    for arm, fit in prior["models"].items():
        path = tgn_run / arm / "test-scores.npy"
        assert sha256(path) == fit["test_score_sha256"]
        assert all(fit[key] == value for key, value in metrics(np.load(path, allow_pickle=False)).items())
        comparison[f"adtg-tgn-{arm}"] = fit
    path = tgn_run / "unseen-agent-scores.npy"
    np.testing.assert_array_equal(np.load(path, allow_pickle=False), ~seen)
    assert sha256(path) == prior["unseen_agent_baseline"]["score_sha256"]
    comparison["unseen-agent"] = prior["unseen_agent_baseline"]
    if earlier is not None:
        for arm in JOBS:
            old = earlier["models"][arm]
            saved = verify_job(prior_competitors / arm, earlier["contract_sha256"])
            assert old["score_sha256"] == saved["score_sha256"]
            scores = np.load(prior_competitors / arm / "scores.npy", allow_pickle=False)
            assert all(old[key] == value for key, value in metrics(scores[cut:]).items())
            comparison[arm] = old
        for arm in (*[f"adtg-tgn-{name}" for name in prior["models"]], "unseen-agent"):
            assert earlier["models"][arm] == comparison[arm]
    overlap_field = "all_five_jobs_overlapped" if earlier is None else "all_dygformer_jobs_overlapped"
    dump(output / "results.json", {"contract_sha256": contract_sha, overlap_field: overlap,
                                   f"{family}_r_on_jobs_overlapped": r_on_overlap,
                                   "full_test": prior["full_test"], "seen_agent_test": prior["seen_agent_test"],
                                   "models": comparison})
    print(f"Wrote {output / 'results.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "sources", "tgn-run", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--reuse", type=Path)
    parser.add_argument("--prior-competitors", type=Path, help="add DyGFormer to the saved SPEDIA comparison")
    run(**vars(parser.parse_args()))

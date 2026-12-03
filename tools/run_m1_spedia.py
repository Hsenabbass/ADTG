#!/usr/bin/env python3
"""Fit and compare the matched ADTG TGN arms on full SPEDIA v2."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import torch

import file_context as clock
from file_context_baselines import dump
import file_context_tgn as tgn
import matched_r_training as model
from three_relation_study import EPOCHS, R_WEIGHTS, examples, fit_tgn, make_plan
from typed_evidence import EvidenceIndex, Query


SOURCE_SHA256 = "04d26536dd8fc85cb8f97ce3ef491725a19544400e86a6ebf56a4857c2e15c6c"
FIT_STOP = 50_575
VAL_STOP = 61_414
EVENTS = 72_250
ARMS = {"r_off": "plain_tgn", "r_on": "r_tgn"}
OTHER_ACTION = "<unseen action>"


def load_observations(path):
    frame = pd.read_csv(path, usecols=["id", "Timestamp", "Activity", "Action", "User", "Agent_name"],
                        dtype=str, keep_default_na=False)
    frame["stamp"] = pd.to_datetime(frame.pop("Timestamp"), format="mixed")
    frame = frame.sort_values(["stamp", "id"]).reset_index(drop=True)
    frame["time"] = frame["stamp"].astype("datetime64[s]").astype(np.int64)
    if (len(frame) != EVENTS or not frame["id"].is_unique or frame["Agent_name"].eq("").any()
            or any(frame["time"].iat[i - 1] >= frame["time"].iat[i] for i in (FIT_STOP, VAL_STOP))):
        raise ValueError("The expected SPEDIA v2 population or split boundaries changed")

    # A missing user has its own identity on each agent, so unrelated hosts do not share memory.
    frame["user"] = np.where(frame["User"].str.strip().eq(""), "unknown:" + frame["Agent_name"],
                             "user:" + frame["User"])
    frame = frame.rename(columns={"Activity": "relation", "Action": "activity", "Agent_name": "pc"})
    prefix = frame.iloc[:FIT_STOP]
    observed_actions = set(zip(prefix["relation"], prefix["activity"], strict=True))
    actions = tuple(sorted(observed_actions | {(r, OTHER_ACTION) for r in prefix["relation"].unique()}))
    observed = pd.MultiIndex.from_frame(frame[["relation", "activity"]]).isin(observed_actions)
    frame.loc[~observed, "activity"] = OTHER_ACTION
    return frame[["id", "stamp", "time", "relation", "activity", "user", "pc"]], actions, int((~observed).sum())


def labels_for(path, ids):
    source = pd.read_csv(path, usecols=["id", "Anomaly"], dtype={"id": str}).set_index("id")
    labels = source.loc[ids, "Anomaly"].to_numpy()
    if not np.array_equal(np.unique(labels), [0, 1]):
        raise ValueError("The evaluated period must have both SPEDIA labels")
    return labels


def prepare_events(observations, actions):
    logs = {r: observations[observations["relation"].eq(r)] for r in sorted(observations["relation"].unique())}
    index = EvidenceIndex(logs, actions)
    times = observations["time"].to_numpy()
    events = model.observed_edges(index, actions, int(times[-1]) + 1)
    relation_order = np.concatenate([frame.index.to_numpy() for frame in logs.values()])
    order = relation_order[np.argsort(times[relation_order], kind="stable")]
    np.testing.assert_array_equal(events[0], times[order])
    np.testing.assert_array_equal(events[0], times)
    events = (*events[:-1], np.arange(len(times)))
    query = Query(events[0], events[3], events[4] - index.users)
    hour = events[0] % clock.DAY
    marks = np.eye(len(actions), dtype=np.float32)[events[2]]
    fields = np.column_stack((np.sin(hour / clock.DAY * 2 * np.pi),
                              np.cos(hour / clock.DAY * 2 * np.pi),
                              (events[0] // clock.DAY + 3) % 7 >= 5,
                              (hour < 8 * clock.HOUR) | (hour >= 18 * clock.HOUR), marks)).astype(np.float32)
    genuine = examples(index, query, fields)
    shape = (index.users + index.hosts, len(index.names), model.HIDDEN)
    tape_shape = (shape[0], shape[1], len(actions), 0)
    return index, events, query, fields, genuine, shape, tape_shape, order


def chronological(scores, order, start, stop):
    result = np.empty_like(scores)
    indices = order[start:stop] - start
    np.testing.assert_array_equal(np.sort(indices), np.arange(len(scores)))
    result[indices] = scores
    return result


def run(data, output):
    started = perf_counter()
    if clock.sha256(data) != SOURCE_SHA256:
        raise ValueError("Expected the pinned SPEDIA v2 CSV")
    frame, actions, unknown_actions = load_observations(data)
    periods = {name: {"events": hi - lo, "first": frame["stamp"].iat[lo].isoformat(),
                      "last": frame["stamp"].iat[hi - 1].isoformat()}
               for name, lo, hi in (("train", 0, FIT_STOP), ("validation", FIT_STOP, VAL_STOP),
                                    ("test", VAL_STOP, EVENTS))}
    output.mkdir()
    contract = {
        "dataset_sha256": SOURCE_SHA256, "periods": periods, "split_cut_indices": [FIT_STOP, VAL_STOP],
        "relation": "Activity", "endpoints": ["User", "Agent_name"], "actions": actions,
        "unknown_actions": unknown_actions, "missing_user": "agent-scoped unknown identity",
        "timestamp_resolution": "whole source-clock seconds, no same-second history",
        "seed": model.SEED, "epochs": EPOCHS, "learning_rate": tgn.LEARNING_RATE, "r_weight": model.R_WEIGHT,
        "checkpoint_selection": "highest validation AUROC, earliest epoch on ties",
        "test_baseline": "score 1 for an agent unseen in training, otherwise 0",
        "code_sha256": {name: clock.sha256(Path(__file__).with_name(name)) for name in
                        (Path(__file__).name, "three_relation_study.py", "matched_r_training.py",
                         "file_context_tgn.py", "typed_evidence.py", "typed_history_counts.py",
                         "structural_negatives.py")},
    }
    dump(output / "contract.json", contract)
    print(f"Loaded {len(frame):,} events. Preparing the fit and validation replay.", flush=True)
    index, events, query, fields, genuine, shape, tape_shape, order = prepare_events(frame.iloc[:VAL_STOP], actions)
    plan = make_plan(index, events, query, fields, 0, FIT_STOP)
    training = model.tape(tuple(v[:FIT_STOP] for v in events), (0, 0, FIT_STOP), *tape_shape, plan)
    scoring = model.tape(events, (0, 0, FIT_STOP, VAL_STOP), *tape_shape, None)
    work = (genuine, plan, training, scoring, shape, (0, FIT_STOP, VAL_STOP))
    del index, events, query, fields, genuine, training, scoring
    val_labels = labels_for(data, frame["id"].iloc[FIT_STOP:VAL_STOP])
    validation_order = order[FIT_STOP:VAL_STOP] - FIT_STOP
    matched = int((plan.r_relation >= 0).sum())
    print(f"Prepared {int(plan.ordinary_valid.sum()):,} ordinary and {matched:,} R contrasts.", flush=True)
    dump(output / "swap-coverage.json", plan.audit)

    results = {}
    for arm, method in ARMS.items():
        stage = output / arm
        stage.mkdir()
        print(f"Fitting {arm}", flush=True)
        scores, fit = fit_tgn(method, stage, work, n_actions=len(actions),
                              validation_metric=lambda s: roc_auc_score(val_labels[validation_order], s))
        np.save(stage / "validation-scores.npy", chronological(scores, order, FIT_STOP, VAL_STOP))
        fit["validation_auroc"] = fit["trace"][fit["selected_epoch"] - 1]["selection_metric"]
        fit["checkpoint_sha256"] = clock.sha256(stage / "checkpoint.pt")
        fit["validation_score_sha256"] = clock.sha256(stage / "validation-scores.npy")
        dump(stage / "fit.json", fit)
        results[arm] = fit
        print(f"Selected {arm} epoch {fit['selected_epoch']} by validation AUROC", flush=True)

    assert results["r_off"]["initialization_sha256"] == results["r_on"]["initialization_sha256"]
    for off, on in zip(results["r_off"]["trace"], results["r_on"]["trace"], strict=True):
        assert all(off[key] == on[key] for key in ("targets", "ordinary", "optimizer_steps"))
        assert off["cross"] == 0 and on["cross"] == matched
    del work, plan

    print("Both selected checkpoints are frozen. Replaying all observed periods for test scoring.", flush=True)
    _, events, _, _, genuine, shape, tape_shape, order = prepare_events(frame, actions)
    prefix, validation, test = model.tape(events, (0, FIT_STOP, VAL_STOP, EVENTS), *tape_shape, None)
    for arm, fit in results.items():
        stage = output / arm
        checkpoint = stage / "checkpoint.pt"
        assert clock.sha256(checkpoint) == fit["checkpoint_sha256"]
        network = model.RelationTGN(genuine, len(actions))
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        network.load_state_dict(saved["model"])
        network.eval()
        state = torch.zeros(shape)
        model.replay_path(network, state, prefix)
        val_scores = model.replay_path(network, state, validation, genuine, FIT_STOP, VAL_STOP)
        np.testing.assert_array_equal(chronological(val_scores, order, FIT_STOP, VAL_STOP),
                                      np.load(stage / "validation-scores.npy", allow_pickle=False))
        scores = model.replay_path(network, state, test, genuine, VAL_STOP, EVENTS)
        path = stage / "test-scores.npy"
        np.save(path, chronological(scores, order, VAL_STOP, EVENTS), allow_pickle=False)
        fit["test_score_sha256"] = clock.sha256(path)

    test_observed = frame.iloc[VAL_STOP:]
    seen = test_observed["pc"].isin(frame["pc"].iloc[:FIT_STOP]).to_numpy()
    baseline = (~seen).astype(np.float64)
    np.save(output / "unseen-agent-scores.npy", baseline, allow_pickle=False)
    test_labels = labels_for(data, test_observed["id"])

    def metrics(scores):
        return {"full_test_auroc": roc_auc_score(test_labels, scores),
                "seen_agent_auroc": roc_auc_score(test_labels[seen], scores[seen])}

    for arm, fit in results.items():
        fit.update(metrics(np.load(output / arm / "test-scores.npy", allow_pickle=False)))
    dump(output / "results.json", {
        "contract_sha256": clock.sha256(output / "contract.json"), "periods": periods,
        "full_test": {"events": len(test_labels), "positives": int(test_labels.sum())},
        "seen_agent_test": {"events": int(seen.sum()), "positives": int(test_labels[seen].sum())},
        "unseen_agent_baseline": {**metrics(baseline), "score_sha256": clock.sha256(output / "unseen-agent-scores.npy")},
        "accepted_r_swaps": matched, "models": results, "wall_seconds": perf_counter() - started,
    })
    print(f"Wrote {output / 'results.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1):
        run(args.data, args.output)

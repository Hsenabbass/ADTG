"""Evaluate the frozen R-on epoch-20 continuation under the original 10/day budget."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

import evaluate_matched_r_checkpoints as previous_eval
import file_context as replay
import file_context_baselines as frozen
import file_context_order as earlier
import file_context_typing as evaluation


def evaluate_extension(data, sources, baselines, epoch_one, previous, extension):
    started = perf_counter()
    original, _ = earlier.read_reference(data, sources, baselines)
    training = json.loads((extension / "results.json").read_text())
    history = json.loads((previous / "results.json").read_text())
    prior = json.loads((previous / "evaluation.json").read_text())
    if (training["epoch"] != 20 or training["annotations_used"]
            or training["checkpoint_selection"] != "fixed epoch 20"):
        raise ValueError("Expected the predeclared annotation-free continuation")
    if replay.sha256(previous / "results.json") != training["parent_training_report_sha256"]:
        raise ValueError("The reference run changed")
    for field in ("data_sha256", "target_indices", "cutoffs_seconds", "genuine_tsc_sha256",
                  "genuine_replay_sha256", "contrast_plan_sha256"):
        if training[field] != history[field]:
            raise ValueError(f"Continuation changed {field}")
    if training["data_sha256"] != original["data_sha256"]:
        raise ValueError("Unexpected dataset")
    checkpoint = extension / "epoch-20"
    metadata = json.loads((checkpoint / "checkpoint.json").read_text())
    if metadata != training["checkpoint"] or not metadata["exact_reload"] or not metadata["optimizer_state_exact_reload"]:
        raise ValueError("The frozen checkpoint failed replay verification")
    for name, field in (("weights.npz", "weights_sha256"), ("scores.npz", "scores_sha256"),
                        ("training-state.pt", "training_state_sha256")):
        if replay.sha256(checkpoint / name) != metadata[field]:
            raise ValueError(f"Epoch-20 artifact changed: {name}")
    verified_prior = {}
    for epoch in (1, 5, 10):
        pair, records = previous_eval.read_checkpoint_scores(epoch, epoch_one, previous)
        if training["reconstructed_weights_exact"][str(epoch)] != records["r_on"]["weights_sha256"]:
            raise ValueError(f"Original R-on epoch {epoch} weights changed")
        verified_prior[epoch] = pair["r_on"]
    with np.load(checkpoint / "scores.npz") as scores:
        learned = scores["validation"].copy()
    with np.load(extension / "target-ids.npz") as current, np.load(previous / "target-ids.npz") as saved:
        ids = current["validation"].copy()
        for name in ("validation", "tuning"):
            np.testing.assert_array_equal(current[name], saved[name])

    fit, tune, first, stop = training["target_indices"]
    logs = replay.load_sources(data / "r5.2")
    target = logs["file"]
    days, splits = replay.chronology(target["time"].to_numpy())
    np.testing.assert_array_equal(splits, [fit, first, stop])
    np.testing.assert_array_equal(days[[fit, tune, first, stop]] * replay.DAY, training["cutoffs_seconds"])
    np.testing.assert_array_equal(target["id"].iloc[first:stop].to_numpy(dtype=str), ids)
    data_prefix = {name: rows.loc[rows["time"] < training["cutoffs_seconds"][-1]] for name, rows in logs.items()}
    fields = replay.make_features(data_prefix)["additive_context"]
    rule = json.loads((baselines / "file-context-rule.json").read_text())
    fixed = frozen.score_rule(rule, {name: fields[name][first:stop] for name in rule["conditions"]})
    predictions = {f"r_on_{epoch}": vector for epoch, vector in verified_prior.items()}
    predictions.update(fixed_rule=fixed, r_on_20=learned)
    if any(prediction.shape != (len(ids),) for prediction in predictions.values()):
        raise ValueError("Score vector does not cover the complete saved validation population")
    labels, membership = replay.label_period(data / "answers", target, first, stop)
    if int(labels.sum()) != original["periods"]["validation"]["positives"]:
        raise ValueError("Annotation join changed")
    reports = evaluation.evaluate(predictions, target.iloc[first:stop], days[first:stop],
                                  labels, membership, replay.BUDGET)
    if reports["fixed_rule"] != prior["validation"]["10"]["fixed_rule"]:
        raise ValueError("Deterministic rule evaluation changed")
    for epoch in verified_prior:
        if reports[f"r_on_{epoch}"] != prior["validation"][str(epoch)]["r_on"]:
            raise ValueError(f"Prior epoch-{epoch} coverage changed")
    paired = {
        key: earlier.paired_changes(reports, name, "r_on_20")
        for key, name in (("epoch_10_to_20", "r_on_10"), ("epoch_5_to_20", "r_on_5"),
                          ("fixed_rule_to_epoch_20", "fixed_rule"))
    }
    event_cases = {str(ids[row]): sorted(members) for row, members in membership.items()}
    exchanged = {event: event_cases[event] for delta in paired.values() for name, ids in delta.items()
                 if name.endswith("events") for event in ids}
    return {
        "checkpoint": 20, "annotations_evaluator_only": True, "daily_budget": replay.BUDGET,
        "seed": training["seed"], "period": original["periods"]["validation"],
        "validation": reports, "paired_changes": paired, "case_memberships_for_exchanged_events": exchanged,
        "extension_sha256": replay.sha256(extension / "results.json"),
        "prior_evaluation_sha256": replay.sha256(previous / "evaluation.json"),
        "evaluator_code_sha256": replay.sha256(Path(__file__)),
        "evaluator_seconds": perf_counter() - started,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "reference-run", "baselines", "epoch-one", "previous-run", "extension", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    report = evaluate_extension(args.data, args.reference_run, args.baselines, args.epoch_one,
                                args.previous_run, args.extension)
    frozen.dump(args.output, report)
    latest = report["validation"]["r_on_20"]
    outside = latest["rule_negative"]
    print(f"Epoch 20: AP {latest['average_precision']:.4f}, {latest['event_hits']} hits, "
          f"{latest['case_hits']} cases, {outside['event_hits_in_full_queue']} rule-negative hits, "
          f"{len(outside['hit_cases_in_full_queue'])} rule-negative cases")

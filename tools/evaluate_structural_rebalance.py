"""Compare the frozen structural rebalance checkpoints on the same annotated validation queue."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

import evaluate_matched_r_checkpoints as checkpoints
import file_context as replay
import file_context_baselines as frozen
import file_context_order as earlier
import file_context_typing as evaluation

ARMS = ("r_off", "r_on")
SETTINGS = ("better_search", "balanced_loss")


def load_new_scores(run, setting, arm, metadata):
    checkpoint = run / setting / arm / "epoch-10"
    record = json.loads((checkpoint / "checkpoint.json").read_text())
    if (record["setting"], record["arm"], record["epoch"]) != (setting, arm, 10):
        raise ValueError("Unexpected held-fixed checkpoint")
    if not record["exact_reload"] or record != metadata["fits"][setting][arm]["checkpoint"]:
        raise ValueError("A trained checkpoint failed its independent replay")
    for name, sha in record["artifacts"].items():
        if replay.sha256(checkpoint / name) != sha:
            raise ValueError(f"Checkpoint artifact changed: {checkpoint / name}")
    with np.load(checkpoint / "scores.npz") as values:
        return values["validation"]


def run(data, references, baselines, epoch_one, previous, trial):
    started = perf_counter()
    original, _ = earlier.read_reference(data, references, baselines)
    baseline = json.loads((previous / "results.json").read_text())
    archived = json.loads((previous / "evaluation.json").read_text())
    current = json.loads((trial / "results.json").read_text())
    if current["epochs"] != 10 or current["annotations_used"] or current["settings"] != list(SETTINGS):
        raise ValueError("Expected the fixed, self-supervised four-arm experiment")
    if current["original_run_sha256"] != replay.sha256(previous / "results.json"):
        raise ValueError("Original training report changed")
    for name in ("target_indices", "cutoffs_seconds", "genuine_tsc_sha256", "genuine_replay_sha256", "data_sha256"):
        if current[name] != baseline[name]:
            raise ValueError(f"Shared scoring evidence changed: {name}")
    if current["data_sha256"] != original["data_sha256"]:
        raise ValueError("Source hashes changed")
    if current["original_contrast_sha256"] != baseline["contrast_plan_sha256"]:
        raise ValueError("Original negative set changed")
    if current["contrast_sha256"]["cross"] != baseline["contrast_plan_sha256"]["cross"]:
        raise ValueError("The R examples changed between experiments")
    saved, _ = checkpoints.read_checkpoint_scores(10, epoch_one, previous)
    scores = {f"original_{name}": values for name, values in saved.items()}
    for setting in SETTINGS:
        for arm in ARMS:
            scores[f"{setting}_{arm}"] = load_new_scores(trial, setting, arm, current)
    with np.load(trial / "target-ids.npz") as new, np.load(previous / "target-ids.npz") as old:
        for name in ("tuning", "validation"):
            np.testing.assert_array_equal(new[name], old[name])
        ids = new["validation"]

    fit, tune, val, stop = current["target_indices"]
    logs = replay.load_sources(data / "r5.2")
    targets = logs["file"]
    days, splits = replay.chronology(targets["time"].to_numpy())
    np.testing.assert_array_equal(splits, [fit, val, stop])
    np.testing.assert_array_equal(days[[fit, tune, val, stop]] * replay.DAY, current["cutoffs_seconds"])
    np.testing.assert_array_equal(targets["id"].iloc[val:stop].to_numpy(dtype=str), ids)
    limited = {name: rows.loc[rows["time"] < current["cutoffs_seconds"][-1]] for name, rows in logs.items()}
    features = replay.make_features(limited)["additive_context"]
    rule = json.loads((baselines / "file-context-rule.json").read_text())
    scores["fixed_rule"] = frozen.score_rule(rule, {name: features[name][val:stop] for name in rule["conditions"]})
    if any(np.shape(values) != ids.shape for values in scores.values()):
        raise ValueError("A checkpoint does not score every declared target")

    labels, membership = replay.label_period(data / "answers", targets, val, stop)
    if int(labels.sum()) != original["periods"]["validation"]["positives"]:
        raise ValueError("Validation annotations changed")
    reports = evaluation.evaluate(scores, targets.iloc[val:stop], days[val:stop], labels, membership, replay.BUDGET)
    for key, saved_key in (("fixed_rule", "fixed_rule"), *((f"original_{arm}", arm) for arm in ARMS)):
        if reports[key] != archived["validation"]["10"][saved_key]:
            raise ValueError(f"Archived validation result changed: {saved_key}")
    comparisons = {}
    for arm in ARMS:
        comparisons[f"{arm}_search"] = (f"original_{arm}", f"better_search_{arm}")
        comparisons[f"{arm}_weighting"] = (f"better_search_{arm}", f"balanced_loss_{arm}")
        comparisons[f"{arm}_combined"] = (f"original_{arm}", f"balanced_loss_{arm}")
    for setting in ("original", *SETTINGS):
        comparisons[f"{setting}_r_off_to_r_on"] = (f"{setting}_r_off", f"{setting}_r_on")
    pairs = {name: earlier.paired_changes(reports, left, right)
             for name, (left, right) in comparisons.items()}
    cases = {str(ids[row]): sorted(values) for row, values in membership.items()}
    sides = {event: cases[event] for delta in pairs.values() for name, events in delta.items()
             if name.endswith("events") for event in events}
    return {
        "epochs": current["epochs"], "seed": current["seed"], "daily_budget": replay.BUDGET,
        "annotations_evaluator_only": True, "validation": reports, "comparisons": comparisons,
        "paired_changes": pairs, "case_memberships_for_exchanged_events": sides,
        "run_sha256": replay.sha256(trial / "results.json"),
        "audit_sha256": replay.sha256(trial / "audit.json"),
        "prior_evaluation_sha256": replay.sha256(previous / "evaluation.json"),
        "code_sha256": replay.sha256(Path(__file__)), "seconds": perf_counter() - started,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "reference-run", "baselines", "epoch-one", "previous-run", "trial", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    comparison = run(args.data, args.reference_run, args.baselines, args.epoch_one,
                     args.previous_run, args.trial)
    frozen.dump(args.output, comparison)
    for name, report in comparison["validation"].items():
        sub = report["rule_negative"]
        print(f"{name}: AP {report['average_precision']:.4f}, {report['event_hits']} hits, "
              f"{report['case_hits']} cases, {sub['event_hits_in_full_queue']} rule-negative hits, "
              f"{len(sub['hit_cases_in_full_queue'])} rule-negative cases")

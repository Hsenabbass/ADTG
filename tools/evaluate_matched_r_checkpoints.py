"""Evaluate fixed self-supervised checkpoints using CERT labels only in the evaluator."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

import file_context as replay
import file_context_baselines as frozen
import file_context_order as earlier
import file_context_typing as evaluation

ARMS = ("r_off", "r_on")
CHECKPOINTS = (1, 5, 10)


def read_checkpoint_scores(epoch, legacy, trained):
    if trained is None:
        if epoch != 1:
            raise ValueError("Epochs 5 and 10 require the fixed-checkpoint training run")
        with np.load(legacy / "scores.npz") as arrays:
            return {arm: arrays[f"{arm}_validation"] for arm in ARMS}, None

    scores, metadata = {}, {}
    for arm in ARMS:
        path = trained / arm / f"epoch-{epoch}"
        report = json.loads((path / "checkpoint.json").read_text())
        if not report["exact_reload"] or (report["epoch"], report["arm"]) != (epoch, arm):
            raise ValueError(f"Invalid checkpoint {path}")
        for artifact in ("scores", "weights"):
            if replay.sha256(path / f"{artifact}.npz") != report[f"{artifact}_sha256"]:
                raise ValueError(f"Checkpoint artifact changed: {path / artifact}")
        metadata[arm] = report
        with np.load(path / "scores.npz") as arrays:
            scores[arm] = arrays["validation"]
    if metadata["r_off"]["initialization_sha256"] != metadata["r_on"]["initialization_sha256"]:
        raise ValueError("Checkpoint initialization differs between arms")
    if epoch == 1:
        with np.load(legacy / "scores.npz") as original:
            for arm in ARMS:
                np.testing.assert_array_equal(scores[arm], original[f"{arm}_validation"])
    return scores, metadata


def evaluate_checkpoints(data, references, baseline, legacy, trained, epochs):
    began = perf_counter()
    previous, _ = earlier.read_reference(data, references, baseline)
    archived = json.loads((legacy / "results.json").read_text())
    if archived["run_type"] != "matched_development" or archived["data_sha256"] != previous["data_sha256"]:
        raise ValueError("Wrong saved development population")
    if not archived["exact_checkpoint_replay"] or archived["epochs"] != 1:
        raise ValueError("Expected fixed, verified epoch-1 checkpoints")
    fit, tune, val, stop = archived["target_indices"]
    with np.load(legacy / "scores.npz") as arrays:
        ids = arrays["validation_event_id"].copy()
    if trained is not None:
        metadata = json.loads((trained / "manifest.json").read_text())
        if metadata["checkpoints"] != list(CHECKPOINTS) or metadata["annotations_used"]:
            raise ValueError("The fixed checkpoint schedule changed")
        for name in ("target_indices", "genuine_tsc_sha256", "genuine_replay_sha256", "contrast_plan_sha256"):
            if metadata[name] != archived[name]:
                raise ValueError(f"Paired checkpoint run changed {name}")
        with np.load(trained / "target-ids.npz") as arrays:
            np.testing.assert_array_equal(ids, arrays["validation"])
    # Load the raw file population and reconstruct the established deterministic rule.
    logs = replay.load_sources(data / "r5.2")
    targets = logs["file"]
    days, bounds = replay.chronology(targets["time"].to_numpy())
    if list(bounds) != [fit, val, stop] or val - tune != archived["rows"]["tuning"]:
        raise ValueError("Saved development split does not match the source")
    np.testing.assert_array_equal(targets["id"].iloc[val:stop].to_numpy(dtype=str), ids)
    np.testing.assert_array_equal(days[[fit, tune, val, stop]] * replay.DAY, archived["cutoffs_seconds"])
    limited = {name: rows.loc[rows["time"] < archived["cutoffs_seconds"][-1]] for name, rows in logs.items()}
    del logs
    features = replay.make_features(limited)["additive_context"]
    rule = json.loads((baseline / "file-context-rule.json").read_text())
    fixed = frozen.score_rule(rule, {key: features[key][val:stop] for key in rule["conditions"]})
    del features, limited
    # Annotations enter only after score arrays have been defined by fixed checkpoints.
    all_scores = {epoch: read_checkpoint_scores(epoch, legacy, trained) for epoch in epochs}
    labels, membership = replay.label_period(data / "answers", targets, val, stop)
    days = days[val:stop]
    target = targets.iloc[val:stop]
    if int(labels.sum()) != previous["periods"]["validation"]["positives"]:
        raise ValueError("The annotation join differed from the archived split")
    case_by_event = {str(ids[i]): sorted(value) for i, value in membership.items()}
    reports, paired, details = {}, {}, {}
    for epoch, (scores, reloaded) in all_scores.items():
        if any(score.shape != (len(ids),) for score in scores.values()):
            raise ValueError(f"Incomplete validation vector at epoch {epoch}")
        checks = evaluation.evaluate({"fixed_rule": fixed, **scores}, target, days, labels, membership, replay.BUDGET)
        if epoch != epochs[0] and checks["fixed_rule"] != reports[epochs[0]]["fixed_rule"]:
            raise ValueError("Fixed rule rankings changed across epochs")
        changes = earlier.paired_changes(checks, "r_off", "r_on")
        reports[epoch] = checks
        paired[epoch] = changes
        details[epoch] = reloaded
    exchanges = {raw_id: case_by_event[raw_id] for cohort in paired.values()
                 for name, values in cohort.items() if name.endswith("events") for raw_id in values}
    return {
        "epochs": epochs, "seed": archived["seed"], "target_indices": archived["target_indices"],
        "validation_period": previous["periods"]["validation"], "daily_budget": replay.BUDGET,
        "validation_days": int(len(np.unique(days))), "annotations_evaluator_only": True,
        "checkpoint_selection": "predeclared epoch numbers", "validation": reports,
        "paired_changes_r_off_to_r_on": paired, "case_memberships_for_exchanged_events": exchanges,
        "checkpoint_verification": details,
        "source_sha256": archived["data_sha256"],
        "epoch_one_sha256": {name: replay.sha256(legacy / name)
                             for name in ("results.json", "scores.npz", "r_off-weights.npz", "r_on-weights.npz")},
        "fixed_rule_sha256": replay.sha256(baseline / "file-context-rule.json"),
        "evaluator_sha256": {Path(file).name: replay.sha256(Path(file)) for file in (
            __file__, replay.__file__, frozen.__file__, earlier.__file__, evaluation.__file__
        )},
        "evaluator_seconds": perf_counter() - began,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "reference-run", "baselines", "epoch-one", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--training-run", type=Path)
    parser.add_argument("--epochs", nargs="+", type=int, choices=CHECKPOINTS, default=list(CHECKPOINTS))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    epochs = sorted(set(args.epochs))
    report = evaluate_checkpoints(args.data, args.reference_run, args.baselines,
                                  args.epoch_one, args.training_run, epochs)
    frozen.dump(args.output, report)
    for epoch, results in report["validation"].items():
        for arm in ARMS:
            row = results[arm]
            outside = row["rule_negative"]
            print(f"Epoch {epoch}, {arm}: AP {row['average_precision']:.4f}, {row['event_hits']} hits, "
                  f"{row['case_hits']} cases, {outside['event_hits_in_full_queue']} rule-negative hits, "
                  f"{len(outside['hit_cases_in_full_queue'])} rule-negative cases")

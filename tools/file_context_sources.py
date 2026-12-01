"""Compare individual context sources and a fixed rule on r5.2 validation."""

import argparse
import csv
import json
import tempfile
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import file_context as replay


def feature_sets(features):
    base = features["additive_file"]
    context = features["additive_context"]
    logon = {k: v for k, v in context.items() if k.startswith("logon_") or k == "recent_pair_logon"}
    device = {k: v for k, v in context.items() if k.startswith("device_") or k == "recent_pair_device"}
    if set(base) | set(logon) | set(device) != set(context):
        raise ValueError("Unexpected context feature names")
    return {
        "file": base,
        "logon": base | logon,
        "device": base | device,
        "both": context,
    }


def family_summary(memberships, raw_ids, hits):
    by_family = {}
    for family in sorted({case.split("-")[1] for cases in memberships.values() for case in cases}):
        prefix = f"r5.2-{family}-"
        eligible = {
            str(raw_ids[index]): {case for case in cases if case.startswith(prefix)}
            for index, cases in memberships.items()
            if any(case.startswith(prefix) for case in cases)
        }
        matched = hits & eligible.keys()
        by_family[family] = {
            "eligible_events": len(eligible),
            "eligible_cases": len(set().union(*eligible.values())),
            "hit_events": len(matched),
            "hit_cases": len(set().union(*(eligible[raw_id] for raw_id in matched))),
        }
    return by_family


def run(data, output):
    if output.exists():
        raise FileExistsError(output)
    replay.history_check()
    logs = replay.load_sources(data / "r5.2")
    file = logs["file"]
    days, bounds = replay.chronology(file["time"].to_numpy())
    train, validation, stop = map(int, bounds)
    point = train + int(np.ceil(0.80 * (validation - train))) - 1
    tune = int(np.searchsorted(days, days[point]))
    if not train < tune < validation < stop:
        raise ValueError("Training, tuning, and validation periods must be nonempty")
    exclusive_end = days[stop] * replay.DAY
    logs = {name: log[log["time"] < exclusive_end] for name, log in logs.items()}
    features = replay.make_features(logs)
    arms = feature_sets(features)
    if len(logs["file"]) != stop:
        raise ValueError("Features must stop at the original test boundary")

    early = replay.label_period(data / "answers", file, train, tune)[0]
    tuning = replay.label_period(data / "answers", file, tune, validation)[0]
    if any(len(np.unique(labels)) != 2 for labels in (early, tuning)):
        raise ValueError("Fitting and tuning require both classes")
    predictions, results, checks = {}, {}, {}
    with threadpool_limits(limits=2):
        for name, predictors in arms.items():
            predictions[name], results[name] = replay.fit_arm(
                predictors, (early, tuning), (train, tune, validation)
            )
            print(f"Completed {name}", flush=True)

    base, context = arms["file"], arms["both"]
    predictions["rule"] = (
        base["file_open"][validation:]
        & ~base["from_removable_media"][validation:]
        & context["recent_pair_logon"][validation:]
        & ~context["recent_pair_device"][validation:]
    ).astype(np.int8)
    labels, memberships = replay.label_period(data / "answers", file, validation, stop)
    target = file.iloc[validation:stop]
    raw_ids = target["id"].to_numpy()
    cases = set().union(*memberships.values())
    results["rule"] = {
        "triggered": int(predictions["rule"].sum()),
        "matched_triggers": int(labels[predictions["rule"] == 1].sum()),
        "trigger_days": int(np.unique(days[validation:stop][predictions["rule"] == 1]).size),
    }
    for name, score in predictions.items():
        evaluated = replay.evaluate(
            score, labels, memberships, days[validation:stop], target["activity"].to_numpy(), raw_ids
        )
        hits = set(evaluated["hit_event_ids"])
        evaluated["by_family"] = family_summary(memberships, raw_ids, hits)
        audit = target.assign(day=days[validation:stop], score=score, label=labels)
        audit = audit.sort_values(["day", "score", "id"], ascending=[True, False, True])
        queue = audit.groupby("day", sort=False).head(replay.BUDGET)
        if (
            len(queue) != evaluated["queue_rows"]
            or set(queue.loc[queue["label"] == 1, "id"]) != hits
            or not np.isclose(average_precision_score(labels, score), evaluated["average_precision"])
        ):
            raise ValueError(f"Independent queue verification failed for {name}")
        if name == "rule":
            results[name]["trigger_slots"] = int(queue["score"].sum())
            results[name]["matched_trigger_slots"] = int(queue.loc[queue["score"] == 1, "label"].sum())
        results[name]["validation"] = evaluated
        checks[name] = "independent daily queue and average precision matched"

    changes = {}
    for reference, challenger in (("file", "logon"), ("file", "device"), ("file", "both"),
                                   ("logon", "both"), ("device", "both"), ("rule", "both")):
        earlier, later = (results[name]["validation"] for name in (reference, challenger))
        key = f"{reference}_to_{challenger}"
        changes[key] = {}
        for unit, field in (("events", "hit_event_ids"), ("cases", "hit_cases")):
            before, after = set(earlier[field]), set(later[field])
            changes[key][f"gained_{unit}"] = sorted(after - before)
            changes[key][f"lost_{unit}"] = sorted(before - after)
    periods = {}
    for name, start, end, y in (("fit", train, tune, early), ("tuning", tune, validation, tuning),
                                ("validation", validation, stop, labels)):
        periods[name] = {"rows": end - start, "positives": int(y.sum()),
                         "first_source_time": file["date"].iloc[start],
                         "last_source_time": file["date"].iloc[end - 1]}

    evidence = {
        "budget": replay.BUDGET,
        "periods": periods,
        "validation_cases": len(cases),
        "cases_in_training_or_tuning": len(cases & previous_cases(data / "answers", file.iloc[train:validation])),
        "arms": results,
        "paired_changes": changes,
        "verification": checks,
        "code_sha256": {p.name: replay.sha256(p) for p in (Path(__file__), Path(replay.__file__))},
    }
    inputs = [data / "r5.2" / f"{name}.csv" for name in replay.SOURCES]
    inputs += sorted((data / "answers").glob("r5.2-*/*.csv"))
    evidence["data_sha256"] = {str(p.relative_to(data)): replay.sha256(p) for p in inputs}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".source-check-") as staging:
        bundle = Path(staging) / "bundle"
        bundle.mkdir()
        (bundle / "results.json").write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")
        arrays = {f"score_{name}": score for name, score in predictions.items()}
        np.savez_compressed(bundle / "validation-scores.npz", **arrays)
        bundle.rename(output)
    print("Saved verified validation evidence", flush=True)


def previous_cases(answers, frame):
    ids = set(frame["id"])
    cases = set()
    for path in answers.glob("r5.2-*/*.csv"):
        with path.open(newline="", encoding="utf-8-sig") as stream:
            if any(row and row[0] == "file" and row[1] in ids for row in csv.reader(stream)):
                cases.add(path.stem)
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    run(arguments.data, arguments.output)


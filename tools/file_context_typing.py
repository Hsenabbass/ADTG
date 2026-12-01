"""Compare pooled and typed summaries of identical r5.2 event histories."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import file_context as replay
import file_context_baselines as frozen
import file_context_sources as earlier


FOCAL_FIELDS = (
    "file_open", "day_sin", "day_cos", "weekend", "after_hours",
    "to_removable_media", "from_removable_media",
)
HISTORY_FIELDS = ("known", "gap", "hour", "day")


def matched_features(logs):
    reference = replay.make_features(logs)["additive_context"]
    common = {field: reference[field] for field in FOCAL_FIELDS}
    typed_fields = (
        f"{source}_{scope}_{field}"
        for source in replay.SOURCES
        for scope in replay.SCOPES
        for field in HISTORY_FIELDS
    )
    typed = common | {field: reference[field] for field in typed_fields}
    rows = pd.concat(
        [logs[source][["time", *replay.SCOPES]] for source in replay.SOURCES], ignore_index=True
    ).sort_values("time", kind="stable", ignore_index=True)
    pooled = common.copy()
    for scope in replay.SCOPES:
        prefix = replay.prior_history(logs["file"], rows, scope)
        pooled[f"{scope}_known"] = prefix["known"]
        pooled[f"{scope}_gap"] = np.log1p(prefix["gap"])
        pooled[f"{scope}_hour"] = np.log1p(prefix[replay.HOUR])
        pooled[f"{scope}_day"] = np.log1p(prefix[replay.DAY])

        known = [typed[f"{source}_{scope}_known"] for source in replay.SOURCES]
        np.testing.assert_array_equal(prefix["known"], np.logical_or.reduce(known))
        gaps = [np.where(seen, typed[f"{source}_{scope}_gap"], np.inf)
                for source, seen in zip(replay.SOURCES, known, strict=True)]
        np.testing.assert_array_equal(pooled[f"{scope}_gap"],
                                      np.where(prefix["known"], np.minimum.reduce(gaps), 0))
        for field, length in (("hour", replay.HOUR), ("day", replay.DAY)):
            counts = [np.rint(np.expm1(typed[f"{source}_{scope}_{field}"])) for source in replay.SOURCES]
            np.testing.assert_array_equal(prefix[length], np.sum(counts, axis=0))
    return {"pooled": pooled, "typed": typed}, reference


def case_ids(event_ids, event_cases):
    return set().union(*(event_cases[event_id] for event_id in event_ids))


def score_changes(reference, challenger):
    delta = {}
    for field, unit in (("hit_event_ids", "events"), ("hit_cases", "cases")):
        first, second = set(reference[field]), set(challenger[field])
        delta[f"gained_{unit}"] = sorted(second - first)
        delta[f"lost_{unit}"] = sorted(first - second)
    return delta


def evaluate(predictions, target, days, labels, membership, budget):
    ids = target["id"].to_numpy()
    actions = target["activity"].to_numpy()
    event_cases = {str(ids[index]): cases for index, cases in membership.items()}
    rule_off = predictions["fixed_rule"] == 0
    missed_events = {str(ids[index]) for index in membership if rule_off[index]}
    eligible_cases = case_ids(missed_events, event_cases)
    if len(np.unique(labels[rule_off])) != 2:
        raise ValueError("The fixed-rule-negative population needs both classes")
    reports = {}
    for name, score in predictions.items():
        if not np.isfinite(score).all():
            raise ValueError(f"Nonfinite validation score in {name}")
        report = replay.evaluate(score, labels, membership, days, actions, ids)
        hits = set(report["hit_event_ids"])
        queue = target.assign(day=days, score=score, label=labels)
        queue = queue.sort_values(["day", "score", "id"], ascending=[True, False, True])
        queue = queue.groupby("day", sort=False).head(budget)
        if len(queue) != report["queue_rows"] or set(queue.loc[queue["label"] == 1, "id"]) != hits:
            raise ValueError(f"Independent queue check failed in {name}")
        report["by_family"] = earlier.family_summary(membership, ids, hits)
        outside = hits & missed_events
        report["rule_negative"] = {
            "targets": int(rule_off.sum()),
            "positives": len(missed_events),
            "eligible_cases": len(eligible_cases),
            "average_precision": float(average_precision_score(labels[rule_off], score[rule_off])),
            "event_hits_in_full_queue": len(outside),
            "hit_cases_in_full_queue": sorted(case_ids(outside, event_cases)),
            "hit_event_ids_in_full_queue": sorted(outside),
            "by_family": earlier.family_summary(
                {index: cases for index, cases in membership.items() if rule_off[index]}, ids, outside
            ),
        }
        reports[name] = report
    return reports


def run(data, reference_run, baselines, output):
    if output.exists():
        raise FileExistsError(output)
    evidence = json.loads((reference_run / "results.json").read_text(encoding="utf-8"))
    manifest_path = baselines / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["logistic_arm"] != "both" or manifest["verification"]["daily_budget"] != replay.BUDGET:
        raise ValueError("Use the active three-history baseline and its queue budget")
    for filename, digest in manifest["comparison_sha256"].items():
        if replay.sha256(reference_run / filename) != digest:
            raise ValueError(f"Comparison evidence changed: {filename}")
    for filename, digest in manifest["artifacts"].items():
        if replay.sha256(baselines / filename) != digest:
            raise ValueError(f"Baseline checksum mismatch: {filename}")
    for filename, digest in evidence["data_sha256"].items():
        if replay.sha256(data / filename) != digest:
            raise ValueError(f"Input checksum mismatch: {filename}")
    for module in (replay, earlier):
        path = Path(module.__file__)
        if replay.sha256(path) != evidence["code_sha256"][path.name]:
            raise ValueError(f"Comparison replay code changed: {path.name}")

    replay.history_check()
    logs = replay.load_sources(data / "r5.2")
    file_events = logs["file"]
    days, bounds = replay.chronology(file_events["time"].to_numpy())
    fit, start, stop = map(int, bounds)
    tune = fit + evidence["periods"]["fit"]["rows"]
    periods = evidence["periods"]
    for name, a, b in (("fit", fit, tune), ("tuning", tune, start), ("validation", start, stop)):
        saved = periods[name]
        observed = (b - a, file_events["date"].iloc[a], file_events["date"].iloc[b - 1])
        expected = (saved["rows"], saved["first_source_time"], saved["last_source_time"])
        if observed != expected:
            raise ValueError(f"Different {name} population")
    logs = {name: rows[rows["time"] < days[stop] * replay.DAY] for name, rows in logs.items()}
    arms, reference_features = matched_features(logs)
    print("Verified pooled counts and gaps against the typed histories", flush=True)

    training = replay.label_period(data / "answers", file_events, fit, tune)[0]
    tuning = replay.label_period(data / "answers", file_events, tune, start)[0]
    if any(len(np.unique(y)) != 2 for y in (training, tuning)):
        raise ValueError("Fitting and tuning require both classes")
    predictions, choices = {}, {}
    with threadpool_limits(limits=2):
        for name, features in arms.items():
            predictions[name], choices[name] = replay.fit_arm(features, (training, tuning), (fit, tune, start))
            print(f"Completed {name} fit", flush=True)
        feature_slice = {name: rows[start:stop] for name, rows in reference_features.items()}
        model = json.loads((baselines / manifest["logistic_model"]).read_text(encoding="utf-8"))
        rule = json.loads((baselines / "file-context-rule.json").read_text(encoding="utf-8"))
        predictions["saved_logistic"] = frozen.score_logistic(model, feature_slice)
        predictions["fixed_rule"] = frozen.score_rule(rule, feature_slice)
    with np.load(reference_run / "validation-scores.npz") as references:
        np.testing.assert_array_equal(predictions["saved_logistic"], references["score_both"])
        np.testing.assert_array_equal(predictions["fixed_rule"], references["score_rule"])
    labels, membership = replay.label_period(data / "answers", file_events, start, stop)
    if int(labels.sum()) != periods["validation"]["positives"]:
        raise ValueError("Different validation annotation population")
    reports = evaluate(predictions, file_events.iloc[start:stop], days[start:stop], labels, membership, replay.BUDGET)
    changes = {
        "pooled_to_typed": score_changes(reports["pooled"], reports["typed"]),
        **{
            f"{reference}_to_{challenger}": score_changes(reports[reference], reports[challenger])
            for reference in ("fixed_rule", "saved_logistic") for challenger in ("pooled", "typed")
        },
    }
    metrics = {
        "periods": periods,
        "daily_budget": replay.BUDGET,
        "validation_cases": evidence["validation_cases"],
        "fit": choices,
        "feature_counts": {name: len(features) for name, features in arms.items()},
        "validation": reports,
        "paired_changes": changes,
        "input_sha256": evidence["data_sha256"],
        "baseline_manifest_sha256": replay.sha256(manifest_path),
        "code_sha256": {
            Path(mod.__file__).name: replay.sha256(Path(mod.__file__)) for mod in (replay, frozen, earlier)
        } | {Path(__file__).name: replay.sha256(Path(__file__))},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".typed-pooled-") as staging:
        bundle = Path(staging) / "bundle"
        bundle.mkdir()
        frozen.dump(bundle / "results.json", metrics)
        np.savez_compressed(bundle / "validation-scores.npz",
                            **{f"score_{name}": values for name, values in predictions.items()})
        bundle.rename(output)
    print("Saved verified typed and pooled comparison", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--reference-run", type=Path, required=True)
    parser.add_argument("--baselines", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    run(arguments.data, arguments.reference_run, arguments.baselines, arguments.output)


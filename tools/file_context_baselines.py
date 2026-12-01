"""Export both file-context baselines and verify them against saved validation scores."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

import file_context as replay
import file_context_sources as comparison


LOGISTIC_VARIANTS = {
    "device": (1, "file-device-logistic"),
    "both": (2, "file-logon-device-logistic"),
}


def score_logistic(artifact, features):
    terms = artifact["features"]
    x = np.column_stack([features[term["name"]] for term in terms])
    means = np.array([term["mean"] for term in terms])
    scales = np.array([term["scale"] for term in terms])
    weights = np.array([term["weight"] for term in terms])
    if np.any(scales <= 0) or not np.isfinite(x).all():
        raise ValueError("The scaler needs positive scales and finite input features")
    return ((x - means) / scales) @ weights + artifact["intercept"]


# The classical comparison imports the original name for its v1 reference.
score_device_logistic = score_logistic


def score_rule(artifact, features):
    conditions = artifact["conditions"]
    matches = np.column_stack([features[key] == value for key, value in conditions.items()])
    return matches.all(axis=1).astype(np.int8)


def selected_queue(scores, days, ids, budget):
    order = np.lexsort((ids, -scores, days))
    counts = np.unique(days, return_counts=True)[1]
    day_start = np.repeat(np.cumsum(counts) - counts, counts)
    return order[np.arange(len(order)) - day_start < budget]


def dump(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def verify_and_save(data, run, output, logistic_arm="both"):
    if output.exists():
        raise FileExistsError(output)
    version, model_name = LOGISTIC_VARIANTS[logistic_arm]
    evidence = json.loads((run / "results.json").read_text(encoding="utf-8"))
    for module in (replay, comparison):
        path = Path(module.__file__)
        if replay.sha256(path) != evidence["code_sha256"][path.name]:
            raise ValueError(f"Replay code differs from the validation run: {path.name}")
    source_digests = {f"r5.2/{source}.csv": replay.sha256(data / "r5.2" / f"{source}.csv")
                      for source in replay.SOURCES}
    if any(digest != evidence["data_sha256"][path] for path, digest in source_digests.items()):
        raise ValueError("Observation files differ from the validation run")
    logistic = evidence["arms"][logistic_arm]
    model = {
        "version": version,
        "release": "CERT r5.2",
        "kind": "additive_" + model_name.replace("-", "_"),
        "C": logistic["selected_C"],
        "fit_period": evidence["periods"]["fit"],
        "regularization_selection_period": evidence["periods"]["tuning"],
        "intercept": logistic["intercept"],
        "features": [
            {"name": name, "mean": logistic["scaler_mean"][name],
             "scale": logistic["scaler_scale"][name], "weight": weight}
            for name, weight in logistic["coefficients"].items()
        ],
    }
    rule = {
        "version": 1,
        "release": "CERT r5.2",
        "kind": "file_open_recent_logon_no_recent_device_connect",
        "conditions": {
            "file_open": True,
            "from_removable_media": False,
            "recent_pair_logon": True,
            "recent_pair_device": False,
        },
    }
    logs = replay.load_sources(data / "r5.2")
    targets = logs["file"]
    days, (_, start, stop) = replay.chronology(targets["time"].to_numpy())
    period = evidence["periods"]["validation"]
    if period["rows"] != stop - start or (
        targets["date"].iloc[start], targets["date"].iloc[stop - 1]
    ) != (period["first_source_time"], period["last_source_time"]):
        raise ValueError("Validation population differs from the saved scores")
    logs = {name: log[log["time"] < days[stop] * replay.DAY] for name, log in logs.items()}
    replayed = replay.make_features(logs)["additive_context"]
    validation = {name: values[start:stop] for name, values in replayed.items()}
    ids = targets["id"].to_numpy()[start:stop]
    budget = evidence["budget"]

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".file-baselines-") as staging:
        bundle = Path(staging) / "bundle"
        bundle.mkdir()
        model_path = bundle / f"{model_name}.json"
        rule_path = bundle / "file-context-rule.json"
        dump(model_path, model)
        dump(rule_path, rule)
        loaded_model = json.loads(model_path.read_text(encoding="utf-8"))
        loaded_rule = json.loads(rule_path.read_text(encoding="utf-8"))
        with threadpool_limits(limits=2), np.load(run / "validation-scores.npz") as scores:
            fitted = score_logistic(loaded_model, validation)
            fixed = score_rule(loaded_rule, validation)
            expected_logistic = scores[f"score_{logistic_arm}"]
            np.testing.assert_allclose(fitted, expected_logistic, atol=1e-12, rtol=1e-12)
            np.testing.assert_array_equal(fixed, scores["score_rule"])
            for actual, expected in ((fitted, expected_logistic), (fixed, scores["score_rule"])):
                np.testing.assert_array_equal(
                    selected_queue(actual, days[start:stop], ids, budget),
                    selected_queue(expected, days[start:stop], ids, budget),
                )
            maximum_error = float(np.max(np.abs(fitted - expected_logistic)))
        dump(bundle / "manifest.json", {
            "version": version,
            "logistic_arm": logistic_arm,
            "logistic_model": model_path.name,
            "artifacts": {path.name: replay.sha256(path) for path in (model_path, rule_path)},
            "observation_sha256": source_digests,
            "code_sha256": evidence["code_sha256"] | {Path(__file__).name: replay.sha256(Path(__file__))},
            "comparison_sha256": {name: replay.sha256(run / name)
                                  for name in ("results.json", "validation-scores.npz")},
            "verification": {
                "validation_targets": period["rows"],
                "logistic_maximum_absolute_score_difference": maximum_error,
                "rule_scores_identical": True,
                "daily_queues_identical": True,
                "daily_budget": budget,
                "tie_break": "ascending raw file ID",
            },
        })
        bundle.rename(output)
    print("Both saved baselines reproduced their validation review queues.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--logistic-arm", choices=LOGISTIC_VARIANTS, default="both")
    args = parser.parse_args()
    verify_and_save(args.data, args.comparison, args.output, args.logistic_arm)


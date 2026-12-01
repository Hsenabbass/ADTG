"""Run classical file-event baselines on the original r5.2 validation period."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import file_context as replay
import file_context_baselines as frozen
import file_context_sources as comparison


EDGE_CONFIGS = ("infinite_binary", "seven_day_binary", "seven_day_inverse_count")
TICK_SECONDS = (60, 300, 3600)
FOREST_SAMPLES = (256, 1024, 4096)
DECAY = 0.5
EPSILON = 1e-12


def edgebank(target):
    week = 7 * replay.DAY
    history = replay.prior_history(target, target, "pair_key", windows=(week,))
    if np.any(history[week][~history["known"]]):
        raise ValueError("EdgeBank counts cannot be positive for an unseen pair")
    return [
        (EDGE_CONFIGS[0], (~history["known"]).astype(float)),
        (EDGE_CONFIGS[1], (history[week] == 0).astype(float)),
        (EDGE_CONFIGS[2], 1 / (1 + history[week])),
    ]


def grouped_keys(times, keys):
    order = np.lexsort((times, keys))
    ordered_times = times[order]
    ordered_keys = keys[order]
    switches = (np.diff(ordered_times) != 0) | (np.diff(ordered_keys) != 0)
    starts = np.r_[0, np.flatnonzero(switches) + 1]
    sizes = np.diff(np.r_[starts, len(times)])
    return order, ordered_keys[starts], ordered_times[starts], sizes


def midas_scope(groups, origin, width, alpha):
    order, keys, times, sizes = groups
    ticks = (times - origin) // width + 1
    scores = np.zeros(len(keys))
    previous_key = None
    previous_tick = 0
    total = 0
    recent = 0.0
    for index, (key, tick, size) in enumerate(zip(keys.tolist(), ticks.tolist(), sizes.tolist())):
        if key != previous_key:
            total = 0
            recent = 0.0
        elif tick != previous_tick:
            recent *= alpha ** (tick - previous_tick)
        cumulative = total + 1
        excess = recent + 1 - cumulative / tick
        if tick > 1 and excess > EPSILON:
            scores[index] = excess**2 * tick**2 / (cumulative * (tick - 1))
        total += size
        recent += size
        previous_key = key
        previous_tick = tick
    result = np.empty(len(order))
    result[order] = np.repeat(scores, sizes)
    return result


def midas(target):
    times = target["time"].to_numpy()
    groups = [grouped_keys(times, target[scope].to_numpy()) for scope in replay.SCOPES]
    for width in TICK_SECONDS:
        yield width, np.maximum.reduce([midas_scope(group, times[0], width, DECAY) for group in groups])


def check_midas():
    times = np.array([10, 10, 11, 70, 70, 70, 195])
    keys = np.array([1, 1, 2, 1, 1, 2, 1])
    width = 60
    ticks = (times - times[0]) // width + 1
    expected = []
    for stamp, key, tick in zip(times, keys, ticks):
        prefix = (times < stamp) & (keys == key)
        cumulative = 1 + int(prefix.sum())
        recent = 1 + np.sum(DECAY ** (tick - ticks[prefix]))
        excess = max(0, recent - cumulative / tick)
        expected.append(excess**2 * tick**2 / (cumulative * (tick - 1)) if tick > 1 else 0)
    np.testing.assert_allclose(midas_scope(grouped_keys(times, keys), times[0], width, DECAY), expected)


def forests(features, fit, tune):
    matrix = np.column_stack(list(features.values())).astype(np.float32)
    with threadpool_limits(limits=2):
        for samples in FOREST_SAMPLES:
            forest = IsolationForest(n_estimators=150, max_samples=samples, random_state=42, n_jobs=2)
            forest.fit(matrix[fit:tune])
            yield samples, -forest.score_samples(matrix[tune:])


def choose(candidates, tuning_labels, source):
    trials = []
    best_ap = -np.inf
    for setting, scores in candidates:
        if not np.isfinite(scores).all():
            raise ValueError(f"Nonfinite score in {source}")
        ap = float(average_precision_score(tuning_labels, scores[:len(tuning_labels)]))
        trials.append({"setting": setting, "tuning_average_precision": ap})
        if ap > best_ap:
            best_ap = ap
            selected = setting
            selected_scores = scores[len(tuning_labels):].copy()
    print(f"Completed {source}", flush=True)
    return selected_scores, {"selected": selected, "trials": trials}


def run(data, followup, baselines, output):
    if output.exists():
        raise FileExistsError(output)
    observation = json.loads((followup / "results.json").read_text())
    manifest = json.loads((baselines / "manifest.json").read_text())
    for name, digest in manifest["comparison_sha256"].items():
        if replay.sha256(followup / name) != digest:
            raise ValueError("Baseline bundle and source comparison differ")
    for name, digest in manifest["artifacts"].items():
        if replay.sha256(baselines / name) != digest:
            raise ValueError(f"Artifact checksum mismatch: {name}")
    for name, digest in observation["data_sha256"].items():
        if replay.sha256(data / name) != digest:
            raise ValueError(f"Input checksum mismatch: {name}")

    replay.history_check()
    check_midas()
    logs = replay.load_sources(data / "r5.2")
    target = logs["file"]
    days, boundaries = replay.chronology(target["time"].to_numpy())
    fit, start, stop = map(int, boundaries)
    fit_rows = observation["periods"]["fit"]["rows"]
    tune = fit + fit_rows
    for name, a, b in (("fit", fit, tune), ("tuning", tune, start), ("validation", start, stop)):
        period = observation["periods"][name]
        if (b - a, target["date"].iloc[a], target["date"].iloc[b - 1]) != (
            period["rows"], period["first_source_time"], period["last_source_time"]
        ):
            raise ValueError(f"Comparison population changed: {name}")

    logs = {name: log[log["time"] < days[stop] * replay.DAY] for name, log in logs.items()}
    features = replay.make_features(logs)
    arms = comparison.feature_sets(features)
    tuning_labels = replay.label_period(data / "answers", target, tune, start)[0]
    candidate_groups = {
        "edgebank": ((setting, score[tune:]) for setting, score in edgebank(logs["file"])),
        "midas_r": ((setting, score[tune:]) for setting, score in midas(logs["file"])),
        "isolation_forest_file": forests(arms["file"], fit, tune),
        "isolation_forest_device": forests(arms["device"], fit, tune),
    }
    predictions, metrics = {}, {}
    for name, variants in candidate_groups.items():
        predictions[name], metrics[name] = choose(variants, tuning_labels, name)
    validation_features = {k: v[start:stop] for k, v in features["additive_context"].items()}
    model = json.loads((baselines / "file-device-logistic.json").read_text())
    rule = json.loads((baselines / "file-context-rule.json").read_text())
    with threadpool_limits(limits=2), np.load(followup / "validation-scores.npz") as earlier:
        predictions["logistic_device"] = frozen.score_device_logistic(model, validation_features)
        predictions["rule"] = frozen.score_rule(rule, validation_features)
        np.testing.assert_allclose(predictions["logistic_device"], earlier["score_device"], rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(predictions["rule"], earlier["score_rule"])
    metrics["logistic_device"] = {"selected": model["C"]}
    metrics["rule"] = {"selected": "fixed"}

    labels, memberships = replay.label_period(data / "answers", target, start, stop)
    rows = target.iloc[start:stop]
    ids = rows["id"].to_numpy()
    timestamps = days[start:stop]
    for name, scores in predictions.items():
        report = replay.evaluate(scores, labels, memberships, timestamps, rows["activity"].to_numpy(), ids)
        sorted_rows = rows.assign(day=timestamps, score=scores, label=labels)
        queue = sorted_rows.sort_values(["day", "score", "id"], ascending=[True, False, True])
        queue = queue.groupby("day", sort=False).head(replay.BUDGET)
        hits = set(queue.loc[queue["label"] == 1, "id"])
        if hits != set(report["hit_event_ids"]) or len(queue) != report["queue_rows"]:
            raise ValueError(f"Independent queue check failed for {name}")
        report["distinct_scores"] = int(np.unique(scores).size)
        report["by_family"] = comparison.family_summary(memberships, ids, hits)
        metrics[name]["validation"] = report
    for key, earlier_key in (("logistic_device", "device"), ("rule", "rule")):
        report = metrics[key]["validation"]
        previous = observation["arms"][earlier_key]["validation"]
        for metric in ("hit_event_ids", "hit_cases", "queue_rows", "average_precision"):
            if report[metric] != previous[metric]:
                raise ValueError(f"Frozen comparator changed: {key} {metric}")

    evidence = {
        "periods": observation["periods"],
        "validation_cases": observation["validation_cases"],
        "daily_budget": replay.BUDGET,
        "methods": metrics,
        "settings": {"midas_decay": DECAY, "forest_trees": 150, "forest_seed": 42},
        "verification": "MIDAS prefix oracle and independent queue checks passed",
        "baseline_manifest_sha256": replay.sha256(baselines / "manifest.json"),
        "code_sha256": {Path(module.__file__).name: replay.sha256(Path(module.__file__))
                        for module in (replay, frozen, comparison)}
        | {Path(__file__).name: replay.sha256(Path(__file__))},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".classical-baselines-") as staging:
        bundle = Path(staging) / "bundle"
        bundle.mkdir()
        frozen.dump(bundle / "results.json", evidence)
        np.savez_compressed(bundle / "validation-scores.npz",
                            **{f"score_{name}": score for name, score in predictions.items()})
        bundle.rename(output)
    print("Saved verified classical comparison", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--followup", type=Path, required=True)
    parser.add_argument("--baselines", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    run(arguments.data, arguments.followup, arguments.baselines, arguments.output)


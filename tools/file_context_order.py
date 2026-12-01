"""Compare a set and a chronological sequence of identical typed histories."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import file_context as replay
import file_context_baselines as frozen
import file_context_typing as typing_check


ACTIONS = (
    ("file", "File Open"), ("file", "File Write"), ("logon", "Logon"),
    ("logon", "Logoff"), ("device", "Connect"), ("device", "Disconnect"),
)
SLOTS = 16
SEEDS = (42, 43, 44)
WIDTH = 24
EPOCHS = 8
BATCH_SIZE = 2048
LEARNING_RATE = 0.003
POSITIVE_WEIGHT = 16.0
MAX_EVENT_HIT_LOSS = 0.05


def canonical_set(tokens):
    keys = tuple(tokens[:, :, k] for k in reversed(range(tokens.shape[2])))
    order = np.lexsort(keys, axis=1)
    return np.take_along_axis(tokens, order[:, :, None], axis=1)


def timestamp_groups(logs):
    action_ids = {pair: index for index, pair in enumerate(ACTIONS)}
    frames = []
    for name in replay.SOURCES:
        frame = logs[name]
        encode = {action: index for (source, action), index in action_ids.items() if source == name}
        frames.append(frame[["pair_key", "time"]].assign(action_id=frame["activity"].map(encode)))
    rows = pd.concat(frames, ignore_index=True)
    if rows["action_id"].isna().any():
        raise ValueError("Unexpected source action in sequence history")
    counts = rows.groupby(["pair_key", "time", "action_id"], sort=True).size().unstack(fill_value=0)
    counts = counts.reindex(columns=range(len(ACTIONS)), fill_value=0)
    if int(counts.to_numpy().sum()) != len(rows):
        raise ValueError("Timestamp grouping did not preserve event counts")
    return counts


def sequence_indices(groups, target):
    pairs = groups["pair_key"].to_numpy()
    if np.any(pairs[1:] < pairs[:-1]):
        raise ValueError("Timestamp groups must be contiguous within a sorted pair")
    target_pairs = target["pair_key"].to_numpy()
    first = np.searchsorted(pairs, target_pairs)
    indexed = groups.assign(group_index=np.arange(len(groups))).sort_values("time", kind="stable")
    previous = pd.merge_asof(
        target[["time", "pair_key"]], indexed, on="time", by="pair_key", allow_exact_matches=False
    )["group_index"].fillna(-1).to_numpy(dtype=np.int64)
    return first, previous


def history_block(groups, target_times, target_pairs, first, previous):
    candidate = previous[:, None] - np.arange(SLOTS - 1, -1, -1)
    usable = candidate >= first[:, None]
    indices = np.maximum(candidate, 0)
    times = groups["time"].to_numpy()[indices]
    usable &= times >= target_times[:, None] - replay.DAY
    if np.any((times >= target_times[:, None]) & usable):
        raise ValueError("A focal or later timestamp entered the history")
    pairs = groups["pair_key"].to_numpy()[indices]
    if np.any((pairs != target_pairs[:, None]) & usable):
        raise ValueError("A history crossed user–computer pairs")
    return np.where(usable, indices, -1)


def model_inputs(logs, targets, reference, fit_size):
    counts = timestamp_groups(logs)
    groups = counts.index.to_frame(index=False)
    first, previous = sequence_indices(groups, targets)
    group_values = np.log1p(counts.to_numpy(dtype=np.float32))
    common = np.column_stack(list(reference.values()))
    common = StandardScaler().fit(common[:fit_size]).transform(common).astype(np.float32)
    width = common.shape[1] + SLOTS * len(ACTIONS)
    order_input = np.empty((len(targets), width), dtype=np.float32)
    set_input = np.empty_like(order_input)
    occupancy = np.zeros(SLOTS + 1, dtype=np.int64)
    target_times = targets["time"].to_numpy()
    target_pairs = targets["pair_key"].to_numpy()
    for start in range(0, len(targets), 20000):
        batch = slice(start, start + 20000)
        indices = history_block(groups, target_times[batch], target_pairs[batch], first[batch], previous[batch])
        valid = indices >= 0
        occupancy += np.bincount(valid.sum(axis=1), minlength=1 + SLOTS)
        tokens = np.where(valid[:, :, None], group_values[np.maximum(indices, 0)], 0)
        ordered = tokens.reshape(len(tokens), -1)
        unordered = canonical_set(tokens).reshape(len(tokens), -1)
        order_input[batch, :common.shape[1]] = common[batch]
        set_input[batch, :common.shape[1]] = common[batch]
        order_input[batch, common.shape[1]:] = ordered
        set_input[batch, common.shape[1]:] = unordered
    return {"set": set_input, "chronological": order_input}, occupancy.tolist()


def check_history():
    groups = pd.DataFrame({"pair_key": [1, 1, 1, 1, 2, 2, 2],
                           "time": [1, 8, 200, replay.DAY + 8, 2, 9, replay.DAY + 8]})
    targets = pd.DataFrame({"pair_key": [1, 2, 1, 2, 1],
                            "time": [1, 9, 200, 200, replay.DAY + 8]})
    first, previous = sequence_indices(groups, targets)
    history = history_block(groups, targets["time"].to_numpy(), targets["pair_key"].to_numpy(),
                            first, previous)
    for row, expected in zip(history, ([], [4], [0, 1], [4, 5], [1, 2]), strict=True):
        np.testing.assert_array_equal(row[row >= 0], expected)
    tokens = np.array([[[0, 0], [2, 1], [1, 0], [2, 1]]])
    np.testing.assert_array_equal(canonical_set(tokens), canonical_set(tokens[:, ::-1]))


def logit(model, values):
    hidden = np.maximum(values @ model.coefs_[0] + model.intercepts_[0], 0)
    return (hidden @ model.coefs_[1] + model.intercepts_[1]).ravel()


def train(inputs, train, tune_labels, first_tune, first_validation, seed):
    model = MLPClassifier(
        hidden_layer_sizes=(WIDTH,), activation="relu", solver="adam", alpha=1e-4,
        batch_size=BATCH_SIZE, learning_rate_init=LEARNING_RATE, random_state=seed,
    )
    tune_slice = inputs[first_tune:first_validation]
    weights = np.where(train == 1, POSITIVE_WEIGHT, 1.0)
    tuning = []
    best = -np.inf
    for epoch in range(1, EPOCHS + 1):
        model.partial_fit(inputs[:first_tune], train, classes=np.array([0, 1]), sample_weight=weights)
        ap = float(average_precision_score(tune_labels, logit(model, tune_slice)))
        tuning.append(ap)
        if ap > best:
            best = ap
            checkpoint = epoch
            saved = ([x.copy() for x in model.coefs_], [x.copy() for x in model.intercepts_])
    model.coefs_, model.intercepts_ = saved
    score = logit(model, inputs[first_validation:])
    return score, {"checkpoint": checkpoint, "tuning_ap_by_epoch": tuning,
                   "parameters": sum(value.size for group in saved for value in group)}


def paired_changes(reports, first, second):
    source, target = reports[first], reports[second]
    delta = typing_check.score_changes(source, target)
    left, right = (item["rule_negative"] for item in (source, target))
    for unit, field in (("cases", "hit_cases_in_full_queue"), ("events", "hit_event_ids_in_full_queue")):
        before, after = set(left[field]), set(right[field])
        delta[f"rule_negative_gained_{unit}"] = sorted(after - before)
        delta[f"rule_negative_lost_{unit}"] = sorted(before - after)
    return delta


def decision(reports, changes):
    delta = changes["set_to_chronological"]
    gain = len(delta["rule_negative_gained_cases"]) - len(delta["rule_negative_lost_cases"])
    seed_gains = {}
    for seed in SEEDS:
        pair = changes[f"set_to_chronological_{seed}"]
        seed_gains[str(seed)] = len(pair["rule_negative_gained_cases"]) - len(pair["rule_negative_lost_cases"])
    set_hits = reports["set"]["event_hits"]
    order_hits = reports["chronological"]["event_hits"]
    return {
        "net_rule_negative_case_gain": gain,
        "net_rule_negative_case_gain_by_seed": seed_gains,
        "maximum_relative_total_hit_loss": MAX_EVENT_HIT_LOSS,
        "meets_prespecified_followup_criterion": (
            gain >= 1
            and sum(value >= 1 for value in seed_gains.values()) >= 2
            and order_hits >= (1 - MAX_EVENT_HIT_LOSS) * set_hits
        ),
    }


def read_reference(data, reference_run, baselines):
    evidence = json.loads((reference_run / "results.json").read_text())
    manifest = json.loads((baselines / "manifest.json").read_text())
    if manifest["logistic_arm"] != "both" or manifest["verification"]["daily_budget"] != replay.BUDGET:
        raise ValueError("Use the active baseline and its 10-per-day queue")
    for directory, digests in ((data, evidence["data_sha256"]),
                               (reference_run, manifest["comparison_sha256"]),
                               (baselines, manifest["artifacts"])):
        for name, digest in digests.items():
            if replay.sha256(directory / name) != digest:
                raise ValueError(f"Hash mismatch: {directory / name}")
    if replay.sha256(Path(replay.__file__)) != evidence["code_sha256"]["file_context.py"]:
        raise ValueError("File-event replay code changed")
    return evidence, manifest


def run(data, reference_run, baselines, output):
    if output.exists():
        raise FileExistsError(output)
    evidence, manifest = read_reference(data, reference_run, baselines)
    replay.history_check()
    check_history()
    logs = replay.load_sources(data / "r5.2")
    targets = logs["file"]
    days, boundaries = replay.chronology(targets["time"].to_numpy())
    fit, validation, stop = map(int, boundaries)
    periods = evidence["periods"]
    tune = fit + periods["fit"]["rows"]
    for name, a, b in (("fit", fit, tune), ("tuning", tune, validation), ("validation", validation, stop)):
        period = periods[name]
        if (b - a, targets["date"].iloc[a], targets["date"].iloc[b - 1]) != (
            period["rows"], period["first_source_time"], period["last_source_time"]
        ):
            raise ValueError(f"Different {name} population")
    logs = {name: frame[frame["time"] < days[stop] * replay.DAY] for name, frame in logs.items()}
    features = replay.make_features(logs)["additive_context"]
    sliced = {name: values[fit:stop] for name, values in features.items()}
    inputs, occupancy = model_inputs(logs, targets.iloc[fit:stop], sliced, tune - fit)
    print("Prepared identical typed history groups in both representations", flush=True)
    fit_labels = replay.label_period(data / "answers", targets, fit, tune)[0]
    tune_labels = replay.label_period(data / "answers", targets, tune, validation)[0]
    if any(len(np.unique(labels)) != 2 for labels in (fit_labels, tune_labels)):
        raise ValueError("Fit and tuning populations need both classes")
    scores, fitted = {}, {}
    with threadpool_limits(limits=2):
        for arm, matrix in inputs.items():
            for seed in SEEDS:
                name = f"{arm}_{seed}"
                scores[name], fitted[name] = train(
                    matrix, fit_labels, tune_labels, tune - fit, validation - fit, seed
                )
                print(f"Completed {name}", flush=True)
            scores[arm] = np.mean([scores[f"{arm}_{seed}"] for seed in SEEDS], axis=0, dtype=np.float64)
        focal = {name: values[validation:stop] for name, values in features.items()}
        logistic = json.loads((baselines / manifest["logistic_model"]).read_text())
        rule = json.loads((baselines / "file-context-rule.json").read_text())
        scores["saved_logistic"] = frozen.score_logistic(logistic, focal)
        scores["fixed_rule"] = frozen.score_rule(rule, focal)
    with np.load(reference_run / "validation-scores.npz") as saved:
        np.testing.assert_array_equal(scores["fixed_rule"], saved["score_rule"])
        np.testing.assert_array_equal(scores["saved_logistic"], saved["score_both"])
    labels, membership = replay.label_period(data / "answers", targets, validation, stop)
    if int(labels.sum()) != periods["validation"]["positives"]:
        raise ValueError("Different validation annotation population")
    reports = typing_check.evaluate(
        scores, targets.iloc[validation:stop], days[validation:stop], labels, membership, replay.BUDGET
    )
    changes = {
        "set_to_chronological": paired_changes(reports, "set", "chronological"),
        **{f"set_to_chronological_{seed}": paired_changes(reports, f"set_{seed}", f"chronological_{seed}")
           for seed in SEEDS},
        **{f"saved_logistic_to_{arm}": paired_changes(reports, "saved_logistic", arm) for arm in inputs},
    }
    metadata = {
        "periods": periods, "validation_cases": evidence["validation_cases"],
        "daily_budget": replay.BUDGET, "seeds": SEEDS, "history_slots": SLOTS,
        "history_seconds": replay.DAY, "history_counts_fit_tuning_validation": occupancy,
        "actions": ACTIONS, "width": WIDTH, "epochs": EPOCHS, "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE, "positive_weight": POSITIVE_WEIGHT, "fits": fitted,
        "validation": reports, "paired_changes": changes, "decision": decision(reports, changes),
        "data_sha256": evidence["data_sha256"],
        "baseline_manifest_sha256": replay.sha256(baselines / "manifest.json"),
        "code_sha256": {Path(module.__file__).name: replay.sha256(Path(module.__file__))
                        for module in (replay, frozen, typing_check)}
        | {Path(__file__).name: replay.sha256(Path(__file__))},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".file-context-order-") as staging:
        bundle = Path(staging) / "bundle"
        bundle.mkdir()
        frozen.dump(bundle / "results.json", metadata)
        np.savez_compressed(bundle / "validation-scores.npz", **{f"score_{name}": x for name, x in scores.items()})
        bundle.rename(output)
    print("Saved verified chronological and set comparisons", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--reference-run", type=Path, required=True)
    parser.add_argument("--baselines", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    run(arguments.data, arguments.reference_run, arguments.baselines, arguments.output)


"""Compare file-only and cross-relation features on a chronological CERT replay."""

import argparse
import csv
import hashlib
import json
import platform
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


SOURCES = ("file", "logon", "device")
SCOPES = ("user_key", "host_key", "pair_key")
DATE_FORMAT = "%m/%d/%Y %H:%M:%S"
DAY = 86_400
HOUR = 3_600
BUDGET = 10
STRENGTHS = (0.01, 0.1, 1.0)


def load_sources(root):
    logs = {}
    for name in SOURCES:
        columns = ["id", "date", "user", "pc", "activity"]
        if name == "file":
            columns += ["to_removable_media", "from_removable_media"]
        frame = pd.read_csv(root / f"{name}.csv", usecols=columns, dtype=str, keep_default_na=False)
        if frame[columns].eq("").any().any() or frame["id"].duplicated().any():
            raise ValueError(f"Empty field or duplicate ID in {name}")
        frame["time"] = pd.to_datetime(frame["date"], format=DATE_FORMAT).dt.as_unit("s").astype("int64")
        logs[name] = frame.sort_values("time", kind="stable", ignore_index=True)
    for raw, key in (("user", "user_key"), ("pc", "host_key")):
        codes, names = pd.factorize(pd.concat([logs[x][raw] for x in SOURCES], ignore_index=True))
        offset = 0
        for name in SOURCES:
            end = offset + len(logs[name])
            logs[name][key] = codes[offset:end]
            offset = end
        if raw == "pc":
            host_count = len(names)
    for frame in logs.values():
        frame["pair_key"] = frame["user_key"] * host_count + frame["host_key"]
    return logs


def chronology(times):
    days = times // DAY
    train_day = days[0] + 7
    eligible = days[days >= train_day]
    valid_day = eligible[int(np.ceil(0.70 * len(eligible))) - 1]
    test_day = eligible[int(np.ceil(0.85 * len(eligible))) - 1]
    boundaries = np.searchsorted(days, [train_day, valid_day, test_day])
    if not 0 < boundaries[0] < boundaries[1] < boundaries[2] < len(times):
        raise ValueError("Chronological periods must be nonempty")
    return days, boundaries


def prior_history(targets, history, key, windows=(HOUR, DAY)):
    table = history[["time", key]].rename(columns={"time": "stamp"})
    table["sequence"] = table.groupby(key, sort=False).cumcount() + 1
    query = targets[["time", key]]
    prior = pd.merge_asof(
        query, table, left_on="time", right_on="stamp", by=key, allow_exact_matches=False
    )
    known = prior["stamp"].notna().to_numpy()
    now = query["time"].to_numpy()
    gap = np.where(known, now - prior["stamp"].to_numpy(), 0)
    if np.any(gap[known] <= 0):
        raise ValueError("A history feature used a simultaneous or future event")
    total = prior["sequence"].fillna(0).to_numpy()
    result = {"known": known, "gap": gap}
    for length in windows:
        cutoff = query.assign(time=now - length)
        old = pd.merge_asof(
            cutoff, table, left_on="time", right_on="stamp", by=key, allow_exact_matches=False
        )["sequence"].fillna(0).to_numpy()
        result[length] = total - old
    return result


def make_features(logs):
    target = logs["file"]
    times = target["time"].to_numpy()
    clock = times % DAY
    angle = clock / DAY * 2 * np.pi
    expected = {
        "file": {"File Open", "File Write"},
        "logon": {"Logon", "Logoff"},
        "device": {"Connect", "Disconnect"},
    }
    for source, actions in expected.items():
        if set(logs[source]["activity"]) != actions:
            raise ValueError(f"Unexpected action vocabulary in {source}")
    is_open = target["activity"].eq("File Open").to_numpy()
    after_hours = (clock < 8 * HOUR) | (clock >= 18 * HOUR)
    file_features = {
        "file_open": is_open,
        "day_sin": np.sin(angle),
        "day_cos": np.cos(angle),
        "weekend": (times // DAY + 3) % 7 >= 5,
        "after_hours": after_hours,
    }
    for name in ("to_removable_media", "from_removable_media"):
        if not set(target[name]).issubset({"True", "False"}):
            raise ValueError(f"Unexpected flag values in {name}")
        file_features[name] = target[name].eq("True").to_numpy()
    context_features = {}
    for source in SOURCES:
        layer = file_features if source == "file" else context_features
        for scope in SCOPES:
            records = prior_history(target, logs[source], scope)
            prefix = f"{source}_{scope}"
            layer[f"{prefix}_known"] = records["known"]
            layer[f"{prefix}_gap"] = np.log1p(records["gap"])
            layer[f"{prefix}_hour"] = np.log1p(records[HOUR])
            layer[f"{prefix}_day"] = np.log1p(records[DAY])
    for source, action in (("logon", "Logon"), ("device", "Connect")):
        history = logs[source][logs[source]["activity"].eq(action)]
        records = prior_history(target, history, "pair_key", windows=(HOUR,))
        context_features[f"recent_pair_{source}"] = records[HOUR] > 0
    file_interactions = {
        "after_hours_open": after_hours & is_open,
        "after_hours_file_pair_hour": after_hours * file_features["file_pair_key_hour"],
    }
    context_interactions = {
        "after_hours_recent_logon": after_hours & context_features["recent_pair_logon"],
        "after_hours_recent_connect": after_hours & context_features["recent_pair_device"],
        "open_recent_connect": is_open & context_features["recent_pair_device"],
    }
    return {
        "additive_file": file_features,
        "additive_context": file_features | context_features,
        "interaction_file": file_features | file_interactions,
        "interaction_context": file_features | context_features | file_interactions | context_interactions,
    }


def label_period(root, frame, start, stop):
    period = frame.iloc[start:stop]
    lower, upper = period["time"].iloc[[0, -1]].to_numpy() // DAY
    positions = pd.Series(np.arange(len(period)), index=period["id"])
    membership = {}
    for case in sorted(root.glob("r5.2-*/*.csv")):
        with case.open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.reader(stream):
                if not row or row[0] != "file":
                    continue
                _, raw_id, date, user, host, *_ = row
                day = pd.to_datetime(date, format=DATE_FORMAT).value // (DAY * 10**9)
                if not lower <= day <= upper:
                    continue
                if raw_id not in positions:
                    raise ValueError(f"Unmatched file annotation in period: {raw_id}")
                location = int(positions[raw_id])
                record = period.iloc[location]
                if (date, user, host) != (record["date"], record["user"], record["pc"]):
                    raise ValueError(f"File annotation metadata mismatch: {raw_id}")
                membership.setdefault(location, set()).add(case.stem)
    labels = np.zeros(len(period), dtype=np.int8)
    labels[list(membership)] = 1
    return labels, membership


def fit_arm(features, development, sizes):
    train, validation, test = sizes
    array = np.column_stack(list(features.values()))
    if not np.isfinite(array).all():
        raise ValueError("Features must be finite")
    train_x = array[train:validation]
    validation_x = array[validation:test]
    test_x = array[test:]
    y_train, y_validation = development
    trials = []
    for strength in STRENGTHS:
        logistic = LogisticRegression(C=strength, solver="lbfgs", max_iter=500)
        model = make_pipeline(StandardScaler(), logistic)
        model.fit(train_x, y_train)
        if int(logistic.n_iter_[0]) >= logistic.max_iter:
            raise RuntimeError(f"Logistic model failed to converge at C={strength}")
        val_score = model.decision_function(validation_x)
        ap = float(average_precision_score(y_validation, val_score))
        trials.append((ap, strength, model))
    best = max(trials, key=lambda trial: (trial[0], -trial[1]))
    model = best[2]
    scaler = model["standardscaler"]
    weights = model["logisticregression"].coef_[0]
    return model.decision_function(test_x), {
        "selected_C": best[1],
        "validation_average_precision": {str(strength): ap for ap, strength, _ in trials},
        "coefficients": dict(zip(features, map(float, weights))),
        "scaler_mean": dict(zip(features, map(float, scaler.mean_))),
        "scaler_scale": dict(zip(features, map(float, scaler.scale_))),
        "intercept": float(model["logisticregression"].intercept_[0]),
    }


def evaluate(score, labels, membership, days, action, raw_ids):
    order = np.lexsort((raw_ids, -score, days))
    ordered_days = days[order]
    start = np.r_[0, np.flatnonzero(np.diff(ordered_days)) + 1]
    first = np.repeat(start, np.diff(np.r_[start, len(order)]))
    queue = order[np.arange(len(order)) - first < BUDGET]
    hit = set(queue[labels[queue] == 1])
    observed = sorted(set().union(*membership.values()))
    cases = sorted(set().union(*(membership[index] for index in hit)))
    by_action = {}
    for kind in sorted(set(action)):
        mask = action == kind
        positives = int(labels[mask].sum())
        reviewed = queue[mask[queue]]
        hits = int(labels[reviewed].sum())
        by_action[kind] = {
            "targets": int(mask.sum()), "positives": positives, "reviewed": len(reviewed), "hits": hits,
            "recall": hits / positives if positives else None,
        }
    return {
        "average_precision": float(average_precision_score(labels, score)),
        "queue_rows": len(queue),
        "queue_days": len(start),
        "event_hits": len(hit),
        "event_recall": len(hit) / int(labels.sum()),
        "queue_precision": len(hit) / len(queue),
        "case_hits": len(cases),
        "case_recall": len(cases) / len(observed),
        "hit_cases": cases,
        "hit_event_ids": sorted(str(raw_ids[i]) for i in hit),
        "by_action": by_action,
    }


def history_check():
    truth = pd.DataFrame({"time": [100, 200, 200, 201, 400, 3800], "key": [1, 1, 2, 1, 3, 1]})
    result = prior_history(truth, truth, "key")
    expected = {"known": [False, True, False, True, False, True], "gap": [0, 100, 0, 1, 0, 3599],
                HOUR: [0, 1, 0, 2, 0, 2], DAY: [0, 1, 0, 2, 0, 3]}
    for name, values in expected.items():
        np.testing.assert_array_equal(result[name], values)
    empty = truth.assign(key=10)
    missing = prior_history(empty, truth, "key")
    np.testing.assert_array_equal(missing["known"], [False] * len(truth))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(data, output):
    if output.exists():
        raise FileExistsError(output)
    history_check()
    logs = load_sources(data / "r5.2")
    target = logs["file"]
    days, bounds = chronology(target["time"].to_numpy())
    train, validation, test = map(int, bounds)
    arms = make_features(logs)
    print("Prepared causal features", flush=True)
    answers = data / "answers"
    training = label_period(answers, target, train, validation)
    tuning = label_period(answers, target, validation, test)
    if any(len(np.unique(period[0])) != 2 for period in (training, tuning)):
        raise ValueError("Each development period needs both benchmark classes")
    scores, results = {}, {}
    with threadpool_limits(limits=2):
        for name, features in arms.items():
            scores[name], results[name] = fit_arm(features, (training[0], tuning[0]), bounds)
            print(f"Completed {name}", flush=True)
    labels, cases = label_period(answers, target, test, len(target))
    if len(np.unique(labels)) != 2:
        raise ValueError("The test period needs both benchmark classes")
    membership_union = set().union(*cases.values())
    for name, score in scores.items():
        results[name]["test"] = evaluate(
            score, labels, cases, days[test:], target["activity"].to_numpy()[test:],
            target["id"].to_numpy()[test:],
        )
    changes = {}
    for comparison in ("additive", "interaction"):
        reference = results[f"{comparison}_file"]["test"]
        context = results[f"{comparison}_context"]["test"]
        delta = {"average_precision_delta": context["average_precision"] - reference["average_precision"]}
        for metric in ("event_hits", "case_hits", "event_recall", "case_recall", "queue_precision"):
            delta[f"{metric}_delta"] = context[metric] - reference[metric]
        for unit, field in (("events", "hit_event_ids"), ("cases", "hit_cases")):
            added, previous = set(context[field]), set(reference[field])
            delta[f"gained_{unit}"] = sorted(added - previous)
            delta[f"lost_{unit}"] = sorted(previous - added)
        changes[comparison] = delta
    period_data = {}
    for name, start, stop, info in (
        ("warmup", 0, train, None), ("train", train, validation, training),
        ("validation", validation, test, tuning), ("test", test, len(target), (labels, cases)),
    ):
        period_data[name] = {"rows": stop - start, "first_source_time": target["date"].iloc[start],
                             "last_source_time": target["date"].iloc[stop - 1]}
        if info is not None:
            y, memberships = info
            period_data[name].update(positives=int(y.sum()), cases=len(set().union(*memberships.values())))
    sources = [data / "r5.2" / f"{name}.csv" for name in SOURCES]
    sources += sorted(answers.glob("r5.2-*/*.csv"))
    report = {
        "data_sha256": {str(path.relative_to(data)): sha256(path) for path in sources},
        "code_sha256": sha256(Path(__file__)), "versions": {"python": platform.python_version(),
            "pandas": pd.__version__, "numpy": np.__version__, "sklearn": sklearn.__version__},
        "budget": BUDGET, "periods": period_data, "test_positive_cases": len(membership_union),
        "test_actions": dict(Counter(target["activity"].iloc[test:])),
        "arms": results, "paired_changes": changes,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".file-context-") as staging:
        bundle = Path(staging) / "bundle"
        bundle.mkdir()
        (bundle / "results.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        np.savez_compressed(bundle / "test-scores.npz", **scores)
        bundle.rename(output)
    print("Saved the run evidence", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    run(arguments.data, arguments.output)


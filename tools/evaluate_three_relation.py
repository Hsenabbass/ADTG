#!/usr/bin/env python3
"""Evaluate frozen three-relation scores against the separate CERT answer key."""

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import file_context as replay
from file_context_baselines import dump, selected_queue
from three_relation_study import DEFAULT_DAILY_BUDGET, EPOCHS, METHODS, hash_file


def read_validation(data, targets, manifest):
    sources = manifest["relations"]
    names = np.asarray(sources)[targets["relation"]]
    raw_ids = targets["raw_id"]
    clock = targets["time"]
    actions = np.asarray(manifest["actions"])[targets["action"]]
    if not np.array_equal(names, actions[:, 0]):
        raise ValueError("An action is inconsistent with its recorded relation")
    raw_keys = {}
    for name in sources:
        source = data / "r5.2" / f"{name}.csv"
        if hash_file(source) != manifest["source_sha256"][name]:
            raise ValueError(f"Source changed after fitting: {name}")
        frame = pd.read_csv(source, usecols=["id", "date", "user", "pc", "activity"],
                            dtype=str, keep_default_na=False)
        stamps = pd.to_datetime(frame["date"], format=replay.DATE_FORMAT).dt.as_unit("s").astype("int64")
        positions = np.flatnonzero(names == name)
        order = np.argsort(stamps.to_numpy(), kind="stable")
        observed = frame.iloc[order[targets["source_row"][positions]]]
        np.testing.assert_array_equal(observed["id"].to_numpy(), raw_ids[positions])
        np.testing.assert_array_equal(stamps.iloc[observed.index].to_numpy(), clock[positions])
        np.testing.assert_array_equal(observed["activity"].to_numpy(), actions[positions, 1])
        raw_keys[name] = {
            raw_id: (int(pos), stamp, user, pc)
            for pos, (raw_id, stamp, user, pc) in zip(
                positions, observed[["id", "date", "user", "pc"]].itertuples(index=False, name=None),
                strict=True)
        }
    return raw_keys, names, actions[:, 1]


def read_labels(answers, raw_keys, start, stop, n):
    labels = np.zeros(n, dtype=bool)
    membership = defaultdict(set)
    files = sorted(answers.glob("r5.2-*/*.csv"))
    if not files:
        raise ValueError("Extract the CERT r5.2 answer archive before validation")
    skipped = set()
    for case in files:
        with case.open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.reader(stream):
                if not row or row[0] not in raw_keys:
                    continue
                source, raw_id, stamp, user, pc, *_ = row
                second = int(datetime.strptime(stamp, replay.DATE_FORMAT).replace(tzinfo=timezone.utc).timestamp())
                if not start <= second < stop:
                    continue
                key = raw_keys[source].get(raw_id)
                if key is None:
                    # Some archive entries in a release have no corresponding source observation.
                    skipped.add((source, raw_id))
                    continue
                pos, *metadata = key
                if [stamp, user, pc] != metadata:
                    raise ValueError(f"Answer metadata differs from observation in {source}")
                labels[pos] = True
                membership[pos].add(case.stem)
    return labels, membership, sorted(skipped)


def metric_slice(mask, scores, labels, membership, chosen):
    found = chosen[mask[chosen]]
    hits = found[labels[found]]
    cases = {case for row in np.flatnonzero(mask & labels) for case in membership[row]}
    detected = {case for row in hits for case in membership[row]}
    positives = int((mask & labels).sum())
    return {
        "events": int(mask.sum()), "positives": positives, "cases": len(cases),
        "average_precision": float(average_precision_score(labels[mask], scores[mask])) if positives else None,
        "queue_rows": len(found), "event_hits": len(hits), "case_hits": len(detected),
        "queue_precision": len(hits) / len(found) if len(found) else None,
        "event_recall": len(hits) / positives if positives else None,
        "case_recall": len(detected) / len(cases) if cases else None,
        "detected_cases": sorted(detected),
    }


def evaluation(run, data, budget=DEFAULT_DAILY_BUDGET):
    if budget < 1:
        raise ValueError("The daily alert budget must be positive")
    start = perf_counter()
    manifest = json.loads((run / "manifest.json").read_text())
    fit = json.loads((run / "fit.json").read_text())
    if (fit["manifest_sha256"] != hash_file(run / "manifest.json")
            or manifest["epochs"] != EPOCHS or manifest["training_uses_annotations"]
            or set(fit["fits"]) != set(METHODS)):
        raise ValueError("Expected the complete frozen three-relation comparison")
    target_file = run / "validation-targets.npz"
    if hash_file(target_file) != manifest["validation_targets_sha256"]:
        raise ValueError("Validation targets changed after fitting")
    with np.load(target_file, allow_pickle=False) as saved:
        targets = dict(saved)
    raw_keys, names, actions = read_validation(data, targets, manifest)
    labels, membership, skipped = read_labels(data / "answers", raw_keys, *manifest["cutoffs"][1:], len(names))
    if len(names) != manifest["periods"]["validation"]["rows"]:
        raise ValueError("Validation target coverage changed")
    ids = targets["raw_id"]
    days = targets["time"] // replay.DAY
    tie_keys = np.char.add(np.char.add(names, ":"), ids)
    results = {}
    examined = {}
    for method in METHODS:
        folder = run / method
        record = fit["fits"][method]
        score_file = folder / "scores.npy"
        if (not record["score_reload_exact"] or len(record["trace"]) != EPOCHS
                or hash_file(score_file) != record["score_sha256"]
                or hash_file(folder / record["checkpoint"]) != record["checkpoint_sha256"]):
            raise ValueError(f"Missing or modified scores or checkpoints for {method}")
        score = np.load(score_file, allow_pickle=False)
        if score.shape != labels.shape or not np.isfinite(score).all():
            raise ValueError(f"Score coverage mismatch for {method}")
        queue = selected_queue(score, days, tie_keys, budget)
        frame = pd.DataFrame({"row": np.arange(len(names)), "day": days,
                              "score": score, "key": tie_keys})
        explicit = frame.sort_values(["day", "score", "key"], ascending=[True, False, True])
        independent = explicit.groupby("day", sort=False).head(budget)["row"].to_numpy()
        np.testing.assert_array_equal(queue, independent)
        full = metric_slice(np.ones(len(labels), dtype=bool), score, labels, membership, queue)
        relations = {name: metric_slice(names == name, score, labels, membership, queue)
                     for name in manifest["relations"]}
        relevant = [r["average_precision"] for r in relations.values() if r["average_precision"] is not None]
        results[method] = {
            "overall": full, "by_relation": relations,
            "macro_average_precision": float(np.mean(relevant)) if relevant else None,
            "by_action": {action: metric_slice(actions == action, score, labels, membership, queue)
                          for _, action in manifest["actions"]},
        }
        examined[method] = set(map(int, queue[labels[queue]]))
        np.save(folder / f"validation-queue-{budget}.npy", queue, allow_pickle=False)

    pairs = {}
    for base, other in (("plain_tgn", "r_tgn"), ("isolation_forest", "plain_tgn"),
                        ("isolation_forest", "r_tgn")):
        before, after = examined[base], examined[other]
        prev, following = (set(results[m]["overall"]["detected_cases"]) for m in (base, other))
        gained, lost = after - before, before - after

        def event_keys(rows):
            return [{"relation": str(names[i]), "id": str(ids[i]),
                     "case_ids": sorted(membership[i])} for i in sorted(rows)]

        pairs[f"{base}_to_{other}"] = {
            "gained_events": event_keys(gained), "lost_events": event_keys(lost),
            "gained_cases": sorted(following - prev), "lost_cases": sorted(prev - following),
            "by_relation": {
                name: {
                    "gained_events": int(sum(names[i] == name for i in gained)),
                    "lost_events": int(sum(names[i] == name for i in lost)),
                } for name in manifest["relations"]
            },
        }
    return {"annotations_evaluation_only": True, "days": len(np.unique(days)),
            "daily_budget": budget, "unmatched_annotation_keys": skipped, "results": results,
            "comparisons": pairs, "evaluator_sha256": hash_file(Path(__file__)),
            "fit_sha256": hash_file(run / "fit.json"), "seconds": perf_counter() - start}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--daily-budget", type=int, default=DEFAULT_DAILY_BUDGET,
                        help="Alerts per source day across all relations (default: %(default)s)")
    args = parser.parse_args()
    if args.daily_budget < 1:
        parser.error("--daily-budget must be positive")
    destination = args.run / f"validation-budget-{args.daily_budget}.json"
    if destination.exists():
        raise FileExistsError(destination)
    with threadpool_limits(limits=1):
        report = evaluation(args.run, args.data, args.daily_budget)
    dump(destination, report)
    names = {"isolation_forest": "Isolation Forest", "plain_tgn": "R-off TGN", "r_tgn": "R-on TGN"}
    for method, values in report["results"].items():
        stats = values["overall"]
        print(f"{names[method]} at {args.daily_budget}/day | AP {stats['average_precision']:.5f} | "
              f"{stats['event_hits']}/{stats['queue_rows']} alerts matched | "
              f"{stats['case_hits']}/{stats['cases']} cases")

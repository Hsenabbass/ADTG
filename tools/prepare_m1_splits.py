#!/usr/bin/env python3
"""Materialize the frozen M1 CERT r5.2 development windows."""

import argparse
from collections import Counter
import csv
from datetime import datetime
import hashlib
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from file_context import DATE_FORMAT, DAY, SOURCES, sha256
from file_context_order import ACTIONS


VERSION = "m1-development-v1"
WEEK = 7 * DAY
DAILY_BUDGET = 50
SOURCE_HASHES = {
    "file": "5614094ea54fd26fe1ace44e849c872a329541075cefba15dc0a11e8be367495",
    "logon": "36208b73e2ba1b3fedea3055491fccbe1fc3d7a4f9b60bb256e3ad610de0e944",
    "device": "a9f042493da53e7dc624b3efd899c6f7579312885daa6d572f959a69eda81be7",
}
ANSWER_ARCHIVE_DIGEST = "47d706bad9bb50cdcaa8224122d16d05d4d682a7c3b273af188ef3eb7ebf4c27"
# Each pair specifies the start of training and the final observed training second.
PAIRS = {
    "august": ("2010-06-29", "2010-08-10 23:56:43"),
    "october": ("2010-08-26", "2010-10-09 23:56:44"),
    "december": ("2010-10-24", "2010-12-08 23:56:57"),
}
MATCH = ["relation", "id", "date", "user", "pc"]
MARKS = ["to_removable_media", "from_removable_media"]
OBSERVATION_FIELDS = ["timestamp", *MATCH, "activity", *MARKS]
GZIP = {"method": "gzip", "compresslevel": 4, "mtime": 0}


def timestamp(text):
    """Encode a source-calendar second without applying a time-zone offset."""
    return pd.Timestamp(text).value // 10**9


def source_time(second):
    return str(pd.Timestamp(second, unit="s"))


def intervals():
    pairs = {}
    previous_stop = None
    for name, (first, last) in PAIRS.items():
        train_start, validation_start = timestamp(first), timestamp(last) + 1
        warmup_start, validation_stop = train_start - WEEK, validation_start + WEEK
        if previous_stop is not None and warmup_start < previous_stop:
            raise ValueError("Frozen pairs must have disjoint warmup, training, and validation intervals")
        pairs[name] = {
            "warmup": (warmup_start, train_start),
            "train": (train_start, validation_start),
            "validation": (validation_start, validation_stop),
        }
        previous_stop = validation_stop
    return pairs


def read_observations(root, start, stop):
    frames = []
    for relation in SOURCES:
        file = root / f"{relation}.csv"
        if sha256(file) != SOURCE_HASHES[relation]:
            raise ValueError(f"CERT r5.2 source checksum mismatch for {relation}")
        columns = [*MATCH[1:], "activity"]
        if relation == "file":
            columns.extend(MARKS)
        for chunk in pd.read_csv(file, usecols=columns, dtype=str, keep_default_na=False,
                                 chunksize=100_000):
            clock = pd.to_datetime(chunk["date"], format=DATE_FORMAT)
            seconds = clock.dt.as_unit("s").astype("int64")
            take = seconds.ge(start) & seconds.lt(stop)
            if not take.any():
                continue
            rows = chunk.loc[take].assign(relation=relation, timestamp=seconds.loc[take])
            if relation != "file":
                rows = rows.assign(**dict.fromkeys(MARKS, ""))
            frames.append(rows[OBSERVATION_FIELDS])
    observed = pd.concat(frames, ignore_index=True)
    if observed.duplicated(["relation", "id"]).any():
        raise ValueError("Duplicate source-qualified event keys")
    if set(zip(observed["relation"], observed["activity"])) != set(ACTIONS):
        raise ValueError("Unexpected CERT action vocabulary")
    return observed.sort_values(["timestamp", "relation", "id"], ignore_index=True)


def read_answers(root, start, stop, observed):
    rows = []
    checksums = hashlib.sha256()
    paths = sorted(root.glob("r5.2-*/*.csv"))
    if not paths:
        raise ValueError("Extract the CERT r5.2 answer archive")
    for path in paths:
        checksums.update(f"{path.relative_to(root).as_posix()} {sha256(path)}\n".encode())
        family = path.parent.name.removeprefix("r5.2-")
        with path.open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.reader(stream):
                if not row or row[0] not in SOURCES:
                    continue
                relation, event_id, stamp, user, pc, *_ = row
                second = timestamp(datetime.strptime(stamp, DATE_FORMAT))
                if start <= second < stop:
                    rows.append((relation, event_id, stamp, user, pc, path.stem, family))
    if checksums.hexdigest() != ANSWER_ARCHIVE_DIGEST:
        raise ValueError("CERT r5.2 answer archive checksum mismatch")
    answers = pd.DataFrame(rows, columns=[*MATCH, "case_id", "family"])
    if answers.duplicated(["relation", "id", "case_id"]).any():
        raise ValueError("Duplicate answer membership")
    joined = answers.merge(observed[[*MATCH, "timestamp", "activity"]], on=MATCH,
                           how="left", validate="many_to_one", indicator=True)
    if not joined["_merge"].eq("both").all():
        raise ValueError("Answer keys or metadata differ from the observed stream")
    return joined.drop(columns="_merge")


def within(rows, start, stop):
    return rows[rows["timestamp"].ge(start) & rows["timestamp"].lt(stop)]


def summarize(observed, labels):
    unique_labels = labels.drop_duplicates(["relation", "id"])
    by_action = observed.groupby(["relation", "activity"]).size()
    positives = unique_labels.groupby(["relation", "activity"]).size()
    cases = labels.drop_duplicates("case_id")
    return {
        "events": len(observed),
        "labeled_events": len(unique_labels),
        "cases": len(cases),
        "cases_by_family": dict(sorted(Counter(cases["family"]).items())),
        "first_event": source_time(observed["timestamp"].iloc[0]),
        "last_event": source_time(observed["timestamp"].iloc[-1]),
        "by_relation": {
            relation: {
                "events": int(by_action.loc[relation].sum()),
                "labeled_events": int(unique_labels["relation"].eq(relation).sum()),
                "actions": {
                    action: {
                        "events": int(by_action.get((relation, action), 0)),
                        "labeled_events": int(positives.get((relation, action), 0)),
                    }
                    for source, action in ACTIONS if source == relation
                },
            }
            for relation in SOURCES
        },
    }


def write_csv(frame, output, relative):
    path = output / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, lineterminator="\n", compression=GZIP)
    return {"path": relative.as_posix(), "sha256": sha256(path)}


def materialize(data, output):
    if output.exists():
        raise FileExistsError(output)
    pairs = intervals()
    start = next(iter(pairs.values()))["warmup"][0]
    stop = next(reversed(pairs.values()))["validation"][1]
    observed = read_observations(data / "r5.2", start, stop)
    answers = read_answers(data / "answers", start, stop, observed)
    manifest = {
        "version": VERSION,
        "purpose": "label-informed development",
        "source_sha256": SOURCE_HASHES,
        "answer_archive_digest": ANSWER_ARCHIVE_DIGEST,
        "source_day_alert_budget": DAILY_BUDGET,
        "validation_duration_seconds": WEEK,
        "pairs": {},
    }
    validation_cases = {}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".m1-splits-") as temporary:
        staging = Path(temporary) / VERSION
        for name, periods in pairs.items():
            record = manifest["pairs"][name] = {}
            case_sets = {}
            for period, (lo, hi) in periods.items():
                frame = within(observed, lo, hi)
                labels = within(answers, lo, hi)
                if frame.empty:
                    raise ValueError(f"Empty {period} partition in {name}")
                if period == "train" and (not 300_000 <= len(frame) <= 500_000
                                          or frame["timestamp"].iloc[-1] != hi - 1):
                    raise ValueError(f"Unexpected training size or final timestamp in {name}")
                if period == "validation":
                    daily_counts = (frame["timestamp"] // DAY).value_counts()
                    if len(daily_counts) != 7 or daily_counts.min() < DAILY_BUDGET:
                        raise ValueError(f"Expected seven full alert queues in {name}")
                    if set(labels["relation"]) != set(SOURCES):
                        raise ValueError(f"Expected validation annotations in all three relations in {name}")
                case_sets[period] = set(labels["case_id"])
                path = Path(name) / "observations" / f"{period}.csv.gz"
                record[period] = {
                    "start_inclusive": source_time(lo),
                    "stop_exclusive": source_time(hi),
                    **summarize(frame, labels),
                    "observations": write_csv(frame, staging, path),
                }
                if period == "validation":
                    label_table = labels[["relation", "id", "case_id"]].sort_values(
                        ["relation", "id", "case_id"]
                    )
                    record[period]["labels"] = write_csv(
                        label_table, staging, Path(name) / "evaluation" / "labels.csv.gz"
                    )
            validation_cases[name] = case_sets["validation"]
            record["cases_in_both_train_and_validation"] = len(
                case_sets["train"] & case_sets["validation"]
            )
        manifest["cross_validation_case_overlap"] = {
            f"{a}/{b}": len(validation_cases[a] & validation_cases[b])
            for a, b in combinations(validation_cases, 2)
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        staging.rename(output)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="CERT root with r5.2/ and answers/")
    parser.add_argument("--output", type=Path, required=True, help="New ignored output directory")
    arguments = parser.parse_args()
    materialize(arguments.data, arguments.output)
    print(f"Saved {VERSION} to {arguments.output}")

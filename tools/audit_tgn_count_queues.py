"""Audit existing plain and count-augmented TGN review queues without fitting."""

import argparse
import json
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

import file_context as replay
import file_context_baselines as frozen
from file_context_order import ACTIONS
import typed_history_counts as history


MODELS = ("plain_tgn", "raw_counts", "relative_counts")


def daily_ranks(score, days, ids):
    order = np.lexsort((ids, -score, days))
    counts = np.unique(days, return_counts=True)[1]
    first = np.repeat(np.cumsum(counts) - counts, counts)
    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.arange(len(order)) - first + 1
    return rank


def historical_counts(logs, focal):
    """Compute descriptive count features for the annotated focal rows."""
    times = focal["time"].to_numpy(dtype=np.int64)
    source_start = {name: int(frame["time"].iloc[0]) for name, frame in logs.items()}
    origin = min(source_start.values()) - (history.REFERENCE_WINDOWS + 1) * max(history.WINDOWS)
    span = max(int(frame["time"].iloc[-1]) for frame in logs.values()) - origin + 1
    result = {}
    for source, action in ACTIONS:
        frame = logs[source][logs[source]["activity"].eq(action)]
        for scope in replay.SCOPES:
            keys = focal[scope].to_numpy(dtype=np.int64)
            index = history.GroupedTimeCounts(
                frame[scope].to_numpy(dtype=np.int64), frame["time"].to_numpy(dtype=np.int64), origin, span
            )
            lower = index.first(keys)
            cumulative = index.before(keys, times, lower)
            for width in history.WINDOWS:
                _, support = history.window_support(times, source_start[source], width)
                older = index.before(keys, times - width, lower)
                earliest = index.before(keys, times - (support + 1) * width, lower)
                expected = np.divide(older - earliest, support, out=np.zeros(len(times)), where=support > 0)
                result[(source, action, scope, width)] = (cumulative - older, expected)
    return result


def group_cases(events):
    cases = defaultdict(list)
    for event in events:
        for case in event["cases"]:
            cases[case].append(event)
    summary = {}
    for case, rows in sorted(cases.items()):
        model_data = {}
        for name in MODELS:
            best = min(rows, key=lambda event: (event["ranks"][name], event["timestamp"]))
            hit = [event for event in rows if event["ranks"][name] <= replay.BUDGET]
            model_data[name] = {
                "hits": len(hit), "best_rank": best["ranks"][name], "best_event": best["event_id"],
                "first_hit_day": min((event["day"] for event in hit), default=None),
            }
        summary[case] = {"annotated_events": len(rows), "models": model_data}
    return summary


def breakdown(events):
    families = Counter(event["family"] for event in events)
    rule_status = Counter("triggered" if event["rule"] else "never_triggered" for event in events)
    return {"families": dict(families), "rule": dict(rule_status)}


def changes(events, cases, period_days, reference, candidate):
    gain = [e for e in events if e["ranks"][reference] > replay.BUDGET >= e["ranks"][candidate]]
    loss = [e for e in events if e["ranks"][candidate] > replay.BUDGET >= e["ranks"][reference]]
    dates = Counter(e["day"] for e in gain)
    subtract = Counter(e["day"] for e in loss)
    same_case_day = (
        {(c, e["day"]) for e in gain for c in e["cases"]}
        & {(c, e["day"]) for e in loss for c in e["cases"]}
    )
    changes_by_case = {}
    for name, row in cases.items():
        first, second = (row["models"][m] for m in (reference, candidate))
        changes_by_case[name] = {
            "hits_before": first["hits"], "hits_after": second["hits"],
            "hit_delta": second["hits"] - first["hits"],
            "first_review_day_before": first["first_hit_day"],
            "first_review_day_after": second["first_hit_day"],
        }
    day_delta = {day: dates[day] - subtract[day] for day in period_days}
    first_review_shift = [
        (date.fromisoformat(v["first_review_day_after"]) - date.fromisoformat(v["first_review_day_before"])).days
        for v in changes_by_case.values() if v["first_review_day_before"] and v["first_review_day_after"]
    ]
    return {
        "gained_event_ids": [e["event_id"] for e in gain], "lost_event_ids": [e["event_id"] for e in loss],
        "gains": breakdown(gain), "losses": breakdown(loss),
        "cases_added": [k for k, v in changes_by_case.items() if not v["hits_before"] and v["hits_after"]],
        "cases_lost": [k for k, v in changes_by_case.items() if v["hits_before"] and not v["hits_after"]],
        "case_changes": changes_by_case,
        "days_gain_loss_tied": [sum(x > 0 for x in day_delta.values()),
                                sum(x < 0 for x in day_delta.values()),
                                sum(x == 0 for x in day_delta.values())],
        "days_with_gains_and_losses": sum(dates[d] > 0 and subtract[d] > 0 for d in period_days),
        "first_review_earlier_later_same": [sum(x < 0 for x in first_review_shift),
                                            sum(x > 0 for x in first_review_shift),
                                            sum(x == 0 for x in first_review_shift)],
        "gained_with_loss_in_same_case_day": sum(any((c, e["day"]) in same_case_day for c in e["cases"]) for e in gain),
        "lost_with_gain_in_same_case_day": sum(any((c, e["day"]) in same_case_day for c in e["cases"]) for e in loss),
    }


def run(data, run_directory, output):
    if output.exists():
        raise FileExistsError(output)
    results_file = run_directory / "results.json"
    vector_file = run_directory / "validation-scores.npz"
    report = json.loads(results_file.read_text())
    for name, digest in report["data_sha256"].items():
        if replay.sha256(data / name) != digest:
            raise ValueError(f"Run inputs changed: {name}")
    if report["daily_budget"] != replay.BUDGET:
        raise ValueError("Review budget changed")
    logs = replay.load_sources(data / "r5.2")
    source = logs["file"]
    days, (_, start, stop) = replay.chronology(source["time"].to_numpy())
    period = report["periods"]["validation"]
    if (stop - start, source["date"].iloc[start], source["date"].iloc[stop - 1]) != (
        period["rows"], period["first_source_time"], period["last_source_time"]
    ):
        raise ValueError("Validation target population changed")
    labels, members = replay.label_period(data / "answers", source, start, stop)
    if int(labels.sum()) != period["positives"]:
        raise ValueError("Validation annotation population changed")
    file = source.iloc[start:stop]
    ids = file["id"].to_numpy()
    with np.load(vector_file) as scores:
        ranks = {name: daily_ranks(scores[f"score_{name}"], days[start:stop], ids) for name in MODELS}
        rule = scores["score_fixed_rule"]
    for name, values in ranks.items():
        actual = set(ids[(values <= replay.BUDGET) & (labels == 1)])
        if actual != set(report["validation"][name]["hit_event_ids"]):
            raise ValueError(f"Saved hits do not reproduce: {name}")
        if int(np.count_nonzero(values <= replay.BUDGET)) != report["validation"][name]["queue_rows"]:
            raise ValueError(f"Saved queue size does not reproduce: {name}")
    selected = np.array(sorted(members), dtype=np.int64)
    focal = file.iloc[selected]
    edges = {name: rows[rows["time"] < days[stop] * replay.DAY] for name, rows in logs.items()}
    counts = historical_counts(edges, focal)
    events = []
    for j, offset in enumerate(selected):
        row = focal.iloc[j]
        tags = sorted(members[offset])
        family = {tag.split("-")[1] for tag in tags}
        if len(family) != 1:
            raise ValueError("An event belongs to multiple scenario families")
        recent_logon = counts[("logon", "Logon", "pair_key", 3600)][0][j] > 0
        recent_connect = counts[("device", "Connect", "pair_key", 3600)][0][j] > 0
        flags = {
            "file_open": row["activity"] == "File Open",
            "from_media": row["from_removable_media"] == "True",
            "prior_pair_logon_1h": bool(recent_logon),
            "prior_pair_connect_1h": bool(recent_connect),
        }
        expected_rule = flags["file_open"] and not flags["from_media"] and recent_logon and not recent_connect
        if bool(rule[offset]) != expected_rule:
            raise ValueError("Rule reconstruction did not match the recorded score")
        timestamp = pd.to_datetime(row["date"], format=replay.DATE_FORMAT)
        events.append({
            "event_id": str(ids[offset]), "timestamp": timestamp.isoformat(), "day": timestamp.date().isoformat(),
            "family": family.pop(), "cases": tags, "rule": bool(rule[offset]), "flags": flags,
            "ranks": {name: int(values[offset]) for name, values in ranks.items()},
            "past_counts": {
                f"{relation}/{action}/{scope}/{window}": [int(total[j]), float(expectation[j])]
                for (relation, action, scope, window), (total, expectation) in counts.items()
            },
        })
    cases = group_cases(events)
    for name in MODELS:
        live = {c for c, row in cases.items() if row["models"][name]["hits"]}
        if live != set(report["validation"][name]["hit_cases"]):
            raise ValueError(f"Saved cases did not reproduce: {name}")
    days_iso = sorted(set(pd.to_datetime(file["date"], format=replay.DATE_FORMAT).dt.date.astype(str)))
    pairs = (("plain_tgn", "raw_counts"), ("plain_tgn", "relative_counts"), ("raw_counts", "relative_counts"))
    differences = {f"{a}_to_{b}": changes(events, cases, days_iso, a, b) for a, b in pairs}
    for pair, comparison in differences.items():
        earlier = report["paired_changes"][pair]
        for group in ("gained", "lost"):
            if set(comparison[f"{group}_event_ids"]) != set(earlier[f"{group}_events"]):
                raise ValueError(f"Paired event counts changed: {pair}")
    overlap = Counter("+".join(n for n in MODELS if e["ranks"][n] <= replay.BUDGET) or "none" for e in events)
    daily = {}
    for day in days_iso:
        rows = [e for e in events if e["day"] == day]
        daily[day] = {}
        for name in MODELS:
            reviewed = [e for e in rows if e["ranks"][name] <= replay.BUDGET]
            daily[day][name] = {
                "annotated_hits": len(reviewed),
                "cases": sorted({c for e in reviewed for c in e["cases"]}),
                "hits_by_family": breakdown(reviewed)["families"],
            }
    payload = {
        "validation": period, "daily_budget": replay.BUDGET, "fixed_queue_reproduced": True,
        "source_results_sha256": replay.sha256(results_file), "source_scores_sha256": replay.sha256(vector_file),
        "audit_code_sha256": replay.sha256(Path(__file__)),
        "overlap": dict(overlap), "comparisons": differences, "cases": cases,
        "daily": daily, "annotated_events": events,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    frozen.dump(output, payload)
    print("Reproduced all three recorded queues and saved case, rank, and history diagnostics.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.run, args.output)


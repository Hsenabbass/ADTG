"""Replay the same saved TGN scores concurrently at a different daily review cap."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import audit_tgn_count_queues as audit
import file_context as replay
import file_context_baselines as frozen


def case_set(events):
    return {case for event in events for case in event["cases"]}


def summarize(events, slots):
    negative = [event for event in events if not event["rule"]]
    return {
        "review_slots": int(slots),
        "event_hits": len(events),
        "hit_event_ids": sorted(event["event_id"] for event in events),
        "hit_cases": sorted(case_set(events)),
        "rule_negative_hits": len(negative),
        "rule_negative_cases": sorted(case_set(negative)),
        "events_by_family": dict(Counter(event["family"] for event in events)),
    }


def rerank(name, score, days, ids, annotated, cap, original):
    rank = audit.daily_ranks(score, days, ids)
    for row, event in annotated:
        if rank[row] != event["ranks"][name]:
            raise ValueError(f"Saved daily rank changed in {name}")
    initial = [event for row, event in annotated if rank[row] <= replay.BUDGET]
    expanded = [event for row, event in annotated if rank[row] <= cap]
    initial_result = summarize(initial, np.count_nonzero(rank <= replay.BUDGET))
    if (
        initial_result["hit_event_ids"] != sorted(original["hit_event_ids"])
        or initial_result["hit_cases"] != sorted(original["hit_cases"])
        or initial_result["review_slots"] != original["queue_rows"]
    ):
        raise ValueError(f"The original budget did not reproduce for {name}")
    result = summarize(expanded, np.count_nonzero(rank <= cap))
    cases = defaultdict(list)
    for row, event in annotated:
        for case in event["cases"]:
            cases[case].append(int(rank[row]))
    best_rank = {case: min(values) for case, values in sorted(cases.items())}
    result.update({
        "new_cases_since_original_budget": sorted(case_set(expanded) - case_set(initial)),
        "new_events_since_original_budget": len(expanded) - len(initial),
        "lowest_budget_for_all_annotated_cases": max(best_rank.values()),
        "best_daily_rank_by_case": best_rank,
        "cases_covered_by_budget": {
            str(b): sum(rank <= b for rank in best_rank.values()) for b in range(1, cap + 1)
        },
    })
    return result


def run(data, run_directory, cap, output):
    if output.exists():
        raise FileExistsError(output)
    if cap <= replay.BUDGET:
        raise ValueError("The expanded review budget must exceed the original one")
    summary_path = run_directory / "results.json"
    scores_path = run_directory / "validation-scores.npz"
    audit_path = run_directory / "queue-audit.json"
    original = json.loads(summary_path.read_text())
    saved_audit = json.loads(audit_path.read_text())
    if (
        saved_audit["source_results_sha256"] != replay.sha256(summary_path)
        or saved_audit["source_scores_sha256"] != replay.sha256(scores_path)
    ):
        raise ValueError("The audit and saved scores come from different runs")
    for name, digest in original["data_sha256"].items():
        if replay.sha256(data / name) != digest:
            raise ValueError(f"Run inputs changed: {name}")
    targets = replay.load_sources(data / "r5.2")["file"]
    days, (_, start, stop) = replay.chronology(targets["time"].to_numpy())
    period = original["periods"]["validation"]
    if (
        stop - start, targets["date"].iloc[start], targets["date"].iloc[stop - 1]
    ) != (period["rows"], period["first_source_time"], period["last_source_time"]):
        raise ValueError("Validation population changed")
    ids = targets["id"].to_numpy()[start:stop]
    position = {raw_id: row for row, raw_id in enumerate(ids)}
    annotated = [(position[event["event_id"]], event) for event in saved_audit["annotated_events"]]
    if len(annotated) != period["positives"]:
        raise ValueError("Annotation rows changed")
    with np.load(scores_path) as archive:
        scores = {name: archive[f"score_{name}"] for name in audit.MODELS}
    with ThreadPoolExecutor(max_workers=len(scores)) as pool:
        tasks = {
            name: pool.submit(rerank, name, score, days[start:stop], ids, annotated, cap, original["validation"][name])
            for name, score in scores.items()
        }
        model_results = {name: task.result() for name, task in tasks.items()}
    base = model_results["plain_tgn"]
    for result in model_results.values():
        result["cases_gained_vs_plain"] = sorted(set(result["hit_cases"]) - set(base["hit_cases"]))
        result["cases_lost_vs_plain"] = sorted(set(base["hit_cases"]) - set(result["hit_cases"]))
        result["rule_negative_cases_gained_vs_plain"] = sorted(
            set(result["rule_negative_cases"]) - set(base["rule_negative_cases"])
        )
    counts = model_results["raw_counts"]
    relative = model_results["relative_counts"]
    payload = {
        "budget": cap, "original_budget": replay.BUDGET, "period": period,
        "validation_cases": len(saved_audit["cases"]),
        "rule_negative_annotated_events": sum(not event["rule"] for _, event in annotated),
        "rule_negative_annotated_cases": len(case_set(event for _, event in annotated if not event["rule"])),
        "models": model_results,
        "relative_minus_raw": {
            "event_hit_difference": relative["event_hits"] - counts["event_hits"],
            "rule_negative_hit_difference": relative["rule_negative_hits"] - counts["rule_negative_hits"],
            "cases_gained": sorted(set(relative["hit_cases"]) - set(counts["hit_cases"])),
            "cases_lost": sorted(set(counts["hit_cases"]) - set(relative["hit_cases"])),
        },
        "code_sha256": {
            Path(module.__file__).name: replay.sha256(Path(module.__file__)) for module in (replay, audit, frozen)
        } | {Path(__file__).name: replay.sha256(Path(__file__))},
        "evidence_sha256": {path.name: replay.sha256(path) for path in (scores_path, summary_path, audit_path)},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    frozen.dump(output, payload)
    print(f"Reproduced the original queues and evaluated {len(model_results)} saved models concurrently at {cap} per day.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.run, args.budget, args.output)


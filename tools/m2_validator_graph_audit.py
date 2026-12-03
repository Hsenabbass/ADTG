"""Reconcile review queues against checksum-verified CERT memberships across development windows."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_three_relation import read_validation
from file_context import DAY, sha256
from file_context_baselines import dump
from m2_validator_audit import average_precision, ranks_by_day
from m2_validator_longitudinal import DATA as CERT, STUDY
from m2_validator_replication import DATA, boundaries
from prepare_m1_splits import PAIRS, read_answers, read_observations
from run_m1_baselines import read_export
from run_m2_preprocessing import ROOT, read_manifest, require_run_path


def read_json(path):
    return json.loads(path.read_text())


def open_fold(root, fold, names):
    path = root / fold / "scores.npz"
    record = read_json(path.with_name("freeze.json"))
    expected = record.get("score_sha256", record.get("scores_sha256"))
    if sha256(path) != expected:
        raise ValueError("Frozen fold scores changed")
    with np.load(path) as stored:
        return {name: stored[name] for name in names}


def open_archive(root, names):
    freeze = read_json(root / "freeze.json")
    result = {}
    for name in names:
        path = root / f"{name}.npy"
        if freeze["start"] != 0 or sha256(path) != freeze["scores"][name]:
            raise ValueError("Frozen archive scores changed")
        result[name] = np.load(path)
    return result


def archive_observations():
    manifest = read_json(STUDY / "manifest.json")
    path = STUDY / "validation-targets.npz"
    if sha256(path) != manifest["validation_targets_sha256"]:
        raise ValueError("Archive rows changed")
    with np.load(path) as data:
        lookup, relations, actions = read_validation(CERT, data, manifest)
        obs = pd.DataFrame({"timestamp": data["time"], "id": data["raw_id"],
                            "relation": relations, "activity": actions})
    metadata = [None] * len(obs)
    for entries in lookup.values():
        for position, date, user, pc in entries.values():
            metadata[position] = (date, user, pc)
    obs[["date", "user", "pc"]] = pd.DataFrame(metadata, columns=["date", "user", "pc"])
    return obs, manifest["cutoffs"][1:]


def measure(obs, answers, frozen, expected):
    keyed = obs.reset_index(names="row").set_index(["relation", "id"])
    if not keyed.index.is_unique:
        raise ValueError("Ambiguous observation rows")
    members = answers.join(keyed[["row"]], on=["relation", "id"], validate="many_to_one")
    days = obs.timestamp.to_numpy() // DAY
    ties = (obs.relation + ":" + obs.id).to_numpy()
    rel = obs.relation.to_numpy()
    positive = np.zeros(len(obs), dtype=bool)
    positive[members.row.to_numpy()] = True
    groups = {case: rows.to_numpy() for case, rows in members.groupby("case_id").row}
    evidence, queues, detections = {}, {}, {}
    for name, scores in frozen.items():
        if len(scores) != len(obs) or not np.isfinite(scores).all():
            raise ValueError("Invalid score population")
        ranks = ranks_by_day(scores, days, ties)
        selected = ranks <= 50
        reached = {case for case, rows in groups.items() if selected[rows].any()}
        current = {"slots": int(selected.sum()), "events_hit": int(positive[selected].sum()),
                   "cases_hit": len(reached), "average_precision": average_precision(scores, positive)}
        for key, original in (("slots", "queue_rows"), ("events_hit", "event_hits"), ("cases_hit", "case_hits")):
            if current[key] != expected[name][original]:
                raise ValueError(f"Queue discrepancy for {name}, {key}")
        np.testing.assert_allclose(current["average_precision"], expected[name]["average_precision"], rtol=1e-10)
        current["by_relation"] = {key: {"alerts": int((selected & (rel == key)).sum()),
                                        "hits": int((selected & positive & (rel == key)).sum())}
                                  for key in np.unique(rel)}
        evidence[name] = current
        queues[name], detections[name] = selected, reached
    for name, selected in queues.items():
        base = queues["original"]
        before, after = detections["original"], detections[name]
        entrants = selected & ~base
        removed = base & ~selected
        evidence[name]["versus_original"] = {
            "added_cases": len(after - before), "lost_cases": len(before - after),
            "added_alerts": int(entrants.sum()), "added_hits": int((entrants & positive).sum()),
            "removed_hits": int((removed & positive).sum()),
            "new_cases_only_device_annotations": sum((rel[groups[k]] == "device").all().item() for k in after-before),
            "dates_with_more_hits": sum(int(positive[entrants & (days == d)].sum()) >
                                        int(positive[removed & (days == d)].sum()) for d in np.unique(days)),
            "dates_with_fewer_hits": sum(int(positive[entrants & (days == d)].sum()) <
                                         int(positive[removed & (days == d)].sum()) for d in np.unique(days))}
    return {"rows": len(obs), "events_labeled": int(positive.sum()), "cases": len(groups),
            "dates": len(np.unique(days)), "methods": evidence}, set(groups), detections


def run(output):
    manifest, _ = read_manifest(DATA)
    report, populations, reached = {}, {}, {}
    runs = ROOT / "runs"
    for dataset in ("short", "replication", "archive"):
        base = runs / f"m2-validator-edge-ablation-{dataset}-v1"
        original = read_json(base / "results.json")
        arms = ("original", "full-10", "marginal-10", "observed_marks-10", "only_gap-10", "shuffled_fit-10")
        for fold in (("archive",) if dataset == "archive" else PAIRS):
            if dataset == "archive":
                frozen = open_archive(base, arms)
                obs, (start, end) = archive_observations()
                expected = {k: original[k]["overall"] for k in arms}
            else:
                frozen = open_fold(base, fold, arms)
                spec = manifest[fold]["validation" if dataset == "short" else "train"]
                obs = read_export(DATA, spec["observations"], dtype={"id": str})
                if dataset == "replication":
                    _, start, end = boundaries(manifest[fold])
                    obs = obs[(obs.timestamp >= start) & (obs.timestamp < end)].reset_index(drop=True)
                else:
                    start, end = int(obs.timestamp.min()), int(obs.timestamp.max()) + 1
                expected = {k: original[k][fold]["overall"] for k in arms}
            answers = read_answers(CERT / "answers", start, end, obs)
            label = dataset if dataset == "archive" else f"{dataset}-{fold}"
            results, populations[label], reached[label] = measure(obs, answers, frozen, expected)
            report[label] = results
            print(label, "matched", results["rows"], "rows", flush=True)
    all_cases = set.union(*populations.values())
    scopes = {name: [k for k in populations if k.startswith(name)] for name in ("short", "replication", "archive")}
    scopes["all"] = list(populations)
    coverage = {}
    for scope, names in scopes.items():
        unique = set.union(*(populations[k] for k in names))
        detected = {a: set.union(*(reached[k][a] for k in names)) for a in arms}
        coverage[scope] = {"unique_cases": len(unique), "methods": {a: {"hit": len(cases),
               "unique_added": len(cases-detected["original"]), "unique_lost": len(detected["original"]-cases)}
               for a, cases in detected.items()}}
    overlap = {a: {b: len(set.union(*(populations[k] for k in scopes[a])) &
                          set.union(*(populations[k] for k in scopes[b]))) for b in scopes} for a in scopes}
    dump(output / "verification.json", {"populations": report, "distinct": coverage, "overlap": overlap,
                                       "unique_cases": len(all_cases), "code_sha256": sha256(Path(__file__))})


def locked_periods():
    base = ROOT/"runs"
    folders = [base/"m2-validator-earlier-period-v1"]
    for series in ("replication", "endpoint-confirmation", "reserve-confirmation"):
        root = base/f"m2-validator-{series}-v1"
        suite = read_json(root/"freeze.json")
        for pair in PAIRS:
            if sha256(root/pair/"freeze.json") != suite["folds"][pair]:
                raise ValueError("Locked source no longer matches its global freeze")
            folders.append(root/pair)
    metadata = []
    for folder in folders:
        frozen = read_json(folder/"freeze.json")
        if sha256(folder/"scores.npz") != frozen["scores_sha256"]:
            raise ValueError("Frozen observation scores changed")
        bounds = frozen.get("time_range")
        if bounds is None:
            if sha256(folder/"contract.json") != frozen["contract_sha256"]:
                raise ValueError("Locked source configuration changed")
            bounds = read_json(folder/"contract.json")["bounds"][-2:]
        metadata.append((*bounds, folder, frozen))
    metadata.sort()
    if any(prev[1] > curr[0] for prev,curr in zip(metadata,metadata[1:])):
        raise ValueError("Source dates overlap across locked populations")
    return metadata


def locked_chronology(output, profile_encodings=False, centroid_repeats=False):
    """Count each case once across the disjoint complete-date comparisons and respect tied annotations."""
    metadata = locked_periods()
    methods = ("neighbor", "graph", "marginal", "context_temporal", "tgn", "relation_tgn", "midas")
    encodings = ("centroid-10","centroid-marginal-10","radius-10","radius-marginal-10") if profile_encodings else ()
    repeat_methods = ("centroid-10", "centroid-marginal-10")
    repeat_seeds = (43, 44) if centroid_repeats else ()
    extra = encodings + tuple(f"{name}-seed{seed}" for seed in repeat_seeds for name in repeat_methods)
    annotated = defaultdict(set)
    annotated_relations = defaultdict(set)
    found = {m:defaultdict(set) for m in methods+extra}
    hits = dict.fromkeys(methods+extra, 0)
    overlap = dict.fromkeys(methods+extra, 0)
    relation_counts = {method: defaultdict(lambda: {"alerts": 0, "event_hits": 0}) for method in methods+extra}
    reached_by_period = {method: [] for method in methods+extra}
    daily_hits = {method: [] for method in methods+extra}
    rank_histograms = []
    positive_ranks = {m:[] for m in methods+extra}
    schedule, total_rows, positives, slots = [], 0, 0, 0
    for start, end, folder, record in metadata:
        obs = read_observations(CERT/"r5.2", start, end)
        t = obs.timestamp.to_numpy()
        days = t//DAY
        tie = (obs.relation+":"+obs.id).to_numpy()
        if len(t)!=record["rows"] or len(np.unique(days))!=(end-start)//DAY:
            raise ValueError("Review dates or rows changed")
        with np.load(folder/"scores.npz") as stored:
            graph = "both-10-42" if "both-10-42" in stored else "neighbor_graph"
            marginal = "frequency-10-42" if "frequency-10-42" in stored else "neighbor_marginal"
            ranks = {m:ranks_by_day(stored[{"graph":graph,"marginal":marginal}.get(m,m)],days,tie)
                     for m in methods}
        if extra:
            if "time_range" in record:
                population, label = "replication", folder.name
            elif folder.name=="m2-validator-earlier-period-v1":
                population, label = "early56", "early56"
            else:
                suite = folder.parent.name.split("-")[2]
                population, label = "confirmation", f"{suite}-{folder.name}"
            source = ROOT/f"runs/m2-validator-profile-controls-{population}-v1"/label
            control = read_json(source/"freeze.json")
            if sha256(source/"scores.npz")!=control["scores_sha256"]:
                raise ValueError("Frozen profile ablation changed")
            with np.load(source/"scores.npz") as alternate:
                for old,new in (("neighbor","original"),("graph","mixture-10"),("marginal","mixture-marginal-10")):
                    np.testing.assert_array_equal(ranks[old],-alternate[new])
                ranks.update({m:-alternate[m] for m in encodings})
            for seed in repeat_seeds:
                root = ROOT/f"runs/m2-validator-centroid-{population}-{seed}-v1"
                registered = read_json(root/"freeze.json")
                config = read_json(root/"contract.json")
                fold = root/label
                frozen = read_json(fold/"freeze.json")
                if (sha256(root/"contract.json") != registered["contract_sha256"]
                        or config["seed"] != seed or not config["centroid_only"]
                        or sha256(fold/"freeze.json") != registered["folds"][label]
                        or sha256(fold/"scores.npz") != frozen["scores_sha256"]):
                    raise ValueError("Centroid repeat differs from the registered score freeze")
                with np.load(fold/"scores.npz") as repeat:
                    np.testing.assert_array_equal(ranks["neighbor"], -repeat["original"].astype(np.int32))
                    for name in repeat_methods:
                        ranks[f"{name}-seed{seed}"] = -repeat[name].astype(np.int32)
        chosen = {m:r<=50 for m,r in ranks.items()}
        dates, day_index = np.unique(days, return_inverse=True)
        daily_slots = len(dates)*50
        if any(np.any(np.bincount(day_index[q], minlength=len(dates)) != 50) for q in chosen.values()):
            raise ValueError("Daily budget changed")
        answers = read_answers(CERT/"answers", start, end, obs)
        rows = obs.reset_index(names="row").set_index(["relation","id"])
        joined = answers.join(rows[["row"]], on=["relation","id"], validate="many_to_one")
        labeled = np.unique(joined.row.to_numpy())
        relations = obs.relation.to_numpy()
        relation_names, relation_index = np.unique(relations, return_inverse=True)
        positives += len(labeled)
        total_rows += len(t)
        slots += daily_slots
        for method in chosen:
            reached_by_period[method].append(set())
        for case, members in joined.groupby("case_id").row:
            loc = members.to_numpy()
            annotated[case].update(t[loc].tolist())
            annotated_relations[case].update(obs.relation.to_numpy()[loc].tolist())
            for m,q in chosen.items():
                selected_rows = loc[q[loc]]
                if len(selected_rows):
                    reached_by_period[m][-1].add(case)
                    found[m][case].update(t[selected_rows].tolist())
        for m,q in chosen.items():
            hits[m] += int(q[labeled].sum())
            overlap[m] += int((q & chosen["neighbor"]).sum())
            positive_ranks[m].append(np.bincount(ranks[m][labeled]))
            alerts = np.bincount(relation_index[q], minlength=len(relation_names))
            selected_labels = labeled[q[labeled]]
            event_hits = np.bincount(relation_index[selected_labels], minlength=len(relation_names))
            daily_hits[m].extend(np.bincount(day_index[selected_labels], minlength=len(dates)).tolist())
            for relation, n_alerts, n_hits in zip(relation_names, alerts, event_hits, strict=True):
                relation_counts[m][relation]["alerts"] += int(n_alerts)
                relation_counts[m][relation]["event_hits"] += int(n_hits)
        rank_histograms.append(np.bincount(ranks["neighbor"]))
        schedule.append({"start":start, "end":end, "rows":len(t), "positives":len(labeled),
                         "cases":len(joined.case_id.unique()), "parent_scores_sha256":record["scores_sha256"]})
    methods_result = {}
    max_rank = max(map(len,rank_histograms))
    def combined(histograms):
        frequencies = np.zeros(max_rank, np.int64)
        for counts in histograms:
            frequencies[:len(counts)] += counts
        return frequencies[1:]
    all_at_depth = combined(rank_histograms)
    denominators = np.cumsum(all_at_depth)
    neighbor_cases = {c for c in annotated if found["neighbor"][c]}
    for m in methods+extra:
        counts = relation_counts[m].values()
        if sum(v["alerts"] for v in counts) != slots or sum(v["event_hits"] for v in counts) != hits[m]:
            raise ValueError("Per-relation totals disagree with the full queue")
        detected = {c for c in annotated if found[m][c]}
        per_period = reached_by_period[m]
        neighbor_periods = reached_by_period["neighbor"]
        if set.union(*per_period) != detected:
            raise ValueError("Per-period case coverage disagrees with the official join")
        changes = []
        for j in range(len(schedule)):
            retained = len(set.union(*(per_period[:j] + per_period[j+1:])))
            base = len(set.union(*(neighbor_periods[:j] + neighbor_periods[j+1:])))
            changes.append(retained - base)
        hit_delta = np.asarray(daily_hits[m]) - daily_hits["neighbor"]
        ahead = [min(found["neighbor"][c])-min(found[m][c]) for c in neighbor_cases & detected]
        rank = [int(np.searchsorted(sorted(annotated[c]),min(found[m][c])))+1 for c in detected]
        positives_at_depth = combined(positive_ranks[m])
        if positives_at_depth.sum() != positives:
            raise ValueError("Positive daily-rank histogram disagrees with the official join")
        precision = np.cumsum(positives_at_depth)/denominators
        negatives_at_depth = all_at_depth - positives_at_depth
        negatives_below = negatives_at_depth.sum() - np.cumsum(negatives_at_depth)
        auroc = (positives_at_depth @ (negatives_below + 0.5 * negatives_at_depth)
                 / (positives * negatives_at_depth.sum()))
        case_mix = {}
        for key, group in (("gained",detected-neighbor_cases),("lost",neighbor_cases-detected)):
            counts = defaultdict(int)
            for case in group:
                counts["+".join(sorted(annotated_relations[case]))] += 1
            case_mix[key] = dict(counts)
        methods_result[m] = {"cases":len(detected), "event_hits":hits[m], "same_alerts_as_neighbor":overlap[m],
            "daily_rank_average_precision":float(precision @ positives_at_depth / positives), "case_relations":case_mix,
            "daily_rank_auroc":float(auroc),
            "by_relation":dict(relation_counts[m]),
            "case_delta_vs_neighbor_omitting_each_period":changes,
            "dates_with_more_equal_fewer_hits_than_neighbor":[int((hit_delta > 0).sum()),
                int((hit_delta == 0).sum()),int((hit_delta < 0).sum())],
            "by_first_annotated_timestamp":rank.count(1), "by_fifth_annotated_timestamp":sum(k<=5 for k in rank),
            "added_cases":len(detected-neighbor_cases), "lost_cases":len(neighbor_cases-detected),
            "shared_earlier_source_date":sum(min(found[m][c])//DAY<min(found["neighbor"][c])//DAY for c in detected & neighbor_cases),
            "shared_later_source_date":sum(min(found[m][c])//DAY>min(found["neighbor"][c])//DAY for c in detected & neighbor_cases),
            "shared_summed_lead_hours":sum(ahead)/3600}
    dump(output/"chronology.json", {"periods":schedule, "dates":slots//50, "events":total_rows, "positives":positives,
         "cases":len(annotated), "slots":slots, "methods":methods_result, "code_sha256":sha256(Path(__file__))})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--locked-chronology", action="store_true", help="Audit distinct cases across the four disjoint locked suites")
    cli.add_argument("--profile-encodings", action="store_true", help="Also audit simpler profiles against the exact original day ranks")
    cli.add_argument("--centroid-repeats", action="store_true", help="Include both additional centroid initializations over the entire chronology")
    args = cli.parse_args()
    if args.centroid_repeats and not (args.locked_chronology and args.profile_encodings):
        cli.error("Centroid repeats use the locked chronology with profile encodings")
    require_run_path(args.output)
    args.output.mkdir(parents=True, exist_ok=False)
    if args.locked_chronology:
        locked_chronology(args.output,args.profile_encodings,args.centroid_repeats)
    else:
        run(args.output)

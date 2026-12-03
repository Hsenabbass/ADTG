"""Independently reconstruct frozen development queues, metrics and paired case changes."""

import argparse
from itertools import combinations
from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from file_context import DAY, sha256
from file_context_baselines import dump
from m2_preprocessing import History, PRIOR_STRENGTH
from m2_training_objectives import OBJECTIVES
from run_m1_baselines import read_export
from run_m2_preprocessing import require_run_path
from prepare_m1_splits import read_answers
from run_m2_training_objectives import DATA, ROOT, frozen_group, observations, read


def ap(scores, labels):
    if not np.any(labels):
        return None
    order = np.argsort(-scores, kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(scores[order]) != 0), len(order)-1]
    hits = np.cumsum(labels[order])[ends]
    return float(np.dot(np.diff(np.r_[0, hits]), hits/(ends+1)) / hits[-1])


def auc(scores, labels):
    positives = int(labels.sum())
    negatives = len(labels)-positives
    if not positives or not negatives:
        return None
    return float((rankdata(scores)[labels].sum()-positives*(positives+1)/2)/(positives*negatives))


def group_auc_terms(scores, labels, groups):
    """Attribute the fixed raw AUROC to positive-negative comparisons within and across groups."""
    names = np.unique(groups)
    negative = {name:np.sort(scores[(groups==name) & ~labels]) for name in names}
    terms = {}
    counts = {"within":[0,0.], "between":[0,0.]}
    for name in names:
        positive = scores[(groups==name) & labels]
        for other, pool in negative.items():
            pairs = len(positive)*len(pool)
            lower = np.searchsorted(pool,positive,side="left")
            upper = np.searchsorted(pool,positive,side="right")
            wins = float((lower+upper).sum()/2)
            terms[f"{name}/{other}"] = dict(pairs=pairs, tie_adjusted_wins=wins, auroc=wins/pairs if pairs else None)
            acc = counts["within" if name==other else "between"]
            acc[0] += pairs
            acc[1] += wins
    merged = {k:dict(pairs=n,auroc=w/n if n else None) for k,(n,w) in counts.items()}
    total = sum(n for n,_ in counts.values())
    merged["overall"] = sum(w for _,w in counts.values())/total if total else None
    merged["by_positive_then_negative_group"] = terms
    return merged


def boundary_ties(ordered, scores, labels, membership):
    """Bound how much a different ordering of exact cutoff ties could change the same 50-slot queue."""
    forced_cases, possible_cases = set(), set()
    hit_low = hit_high = split_days = tied_rows = 0
    for day in ordered.groupby("day", sort=False).indices.values():
        indices = ordered.index.to_numpy()[day]
        budget = min(50,len(indices))
        threshold = scores[indices[budget-1]]
        fixed = indices[scores[indices] > threshold]
        boundary = indices[scores[indices] == threshold]
        remaining = budget-len(fixed)
        n = len(boundary)
        assert 0 < remaining <= n
        certain = set().union(*(membership.get(j,set()) for j in fixed))
        forced_cases.update(certain)
        possible_cases.update(certain)
        pos = int(labels[boundary].sum())
        base = int(labels[fixed].sum())
        hit_low += base+max(0,remaining-(n-pos))
        hit_high += base+min(remaining,pos)
        if n > remaining:
            split_days += 1
            tied_rows += n
        counts = {}
        for j in boundary[labels[boundary]]:
            for case in membership[j]:
                counts[case] = counts.get(case,0)+1
        possible_cases.update(counts)
        forced_cases.update(c for c,m in counts.items() if m>n-remaining)
    return dict(days_with_split_ties=split_days, rows_in_split_ties=tied_rows,
                minimum_event_hits=hit_low, maximum_event_hits=hit_high,
                guaranteed_cases=len(forced_cases), individually_possible_cases=len(possible_cases))


def standard_fold_repeats(folds):
    """Measure paired effects across the same three development weeks at each initialization."""
    weeks = ("august", "october", "december")
    if not all(week in folds for week in weeks):
        return {}
    indexed = {week: {seed: (model, ref) for seed, model, ref in folds[week]} for week in weeks}
    common = set.intersection(*(set(by_seed) for by_seed in indexed.values()))
    complete = {}
    for seed in sorted(common, key=lambda s: int(s.removeprefix("seed"))):
        pairs = [indexed[week][seed] for week in weeks]
        gains = [m["overall"]["case_recall"] - r["overall"]["case_recall"] for m, r in pairs]
        model_cases, ref_cases = [set().union(*(row[i]["overall"]["detected_cases"] for row in pairs)) for i in (0, 1)]
        complete[seed] = dict(
            weeks=weeks, case_recall_change=mean(gains),
            distinct_cases=dict(candidate=len(model_cases), reference=len(ref_cases),
                                gained=len(model_cases-ref_cases), lost=len(ref_cases-model_cases)),
            leave_one_week_out_case_recall_change={
                week: mean(g for i, g in enumerate(gains) if i != excluded)
                for excluded, week in enumerate(weeks)},
            event_hits_change=sum(m["overall"]["event_hits"] - r["overall"]["event_hits"] for m, r in pairs),
            ap_change=mean(m["overall"]["average_precision"] - r["overall"]["average_precision"] for m, r in pairs),
            auroc_change=mean(m["auroc"] - r["auroc"] for m, r in pairs))
    return complete


def setting(cell):
    plan, _, fold, *policy = cell.split("/")
    if fold == "march":
        policy.append("march")
    return "/".join((plan, *policy))


def paired_summary(experiments):
    """Aggregate only cells with the candidate and its matched R-on or R-off reference."""
    comparison = {}
    for cell, methods in experiments.items():
        for arm, model in methods.items():
            ref_name = "standard-r" if model["r_on"] else "ordinary"
            if arm == ref_name or ref_name not in methods:
                continue
            ref = methods[ref_name]
            fields = cell.split("/")
            # Separate a changed contrast seed or restored forest policy from ordinary sampling.
            policy = setting(cell)
            groups = comparison.setdefault(policy, {}).setdefault(arm, {})
            groups.setdefault(fields[2], []).append((fields[1], model, ref))
    for arms in comparison.values():
        for arm, folds in arms.items():
            by_fold = {}
            for fold, trials in folds.items():
                trials = sorted(trials,key=lambda row:int(row[0].removeprefix("seed")))
                gains = [set(m["overall"]["detected_cases"]) - set(r["overall"]["detected_cases"])
                         for _,m,r in trials]
                losses = [set(r["overall"]["detected_cases"]) - set(m["overall"]["detected_cases"])
                          for _,m,r in trials]
                changes = [len(g)-len(l) for g,l in zip(gains,losses,strict=True)]
                rows = {r: dict(
                    positives=trials[0][1]["by_relation"][r]["positives"],
                    candidate_hits=[m["by_relation"][r]["event_hits"] for _,m,_ in trials],
                    reference_hits=[b["by_relation"][r]["event_hits"] for _,_,b in trials])
                    for r in trials[0][1]["by_relation"]}
                by_fold[fold] = dict(seeds=[s for s,_,_ in trials], case_change=changes,
                    case_gains=[len(x) for x in gains], case_losses=[len(x) for x in losses],
                    same_case_gained_each_seed=len(set.intersection(*gains)),
                    same_case_lost_each_seed=len(set.intersection(*losses)),
                    mean_case_recall_change=mean(m["overall"]["case_recall"]-b["overall"]["case_recall"] for _,m,b in trials),
                    mean_event_hits_change=mean(m["overall"]["event_hits"]-b["overall"]["event_hits"] for _,m,b in trials),
                    mean_ap_change=mean(m["overall"]["average_precision"]-b["overall"]["average_precision"] for _,m,b in trials),
                    mean_auroc_change=mean(m["auroc"]-b["auroc"] for _,m,b in trials), by_relation=rows)
            deltas = [d for group in by_fold.values() for d in group["case_change"]]
            arms[arm] = dict(folds=by_fold, matched_cells=len(deltas),
                standard_fold_repeats=standard_fold_repeats(folds),
                wins=sum(d>0 for d in deltas), ties=deltas.count(0), losses=sum(d<0 for d in deltas),
                equal_fold_case_recall_change=mean(v["mean_case_recall_change"] for v in by_fold.values()),
                equal_fold_ap_change=mean(v["mean_ap_change"] for v in by_fold.values()))
    return comparison


def seed_stability(experiments, queue_positions):
    grouped = {}
    for cell, models in experiments.items():
        plan, seed, fold, *sampler = cell.split("/")
        for arm, model in models.items():
            group = "/".join([plan, *sampler, fold, arm])
            grouped.setdefault(group, []).append((cell, seed, model))
    output = {}
    for group, trials in grouped.items():
        if len(trials) < 2:
            continue
        trials = sorted(trials,key=lambda row:int(row[1].removeprefix("seed")))
        population = {(m["contrast_plan"], m["alternate_fields_sha256"], m["objective_weights_sha256"])
                      for _, _, m in trials}
        if len(population) != 1:
            raise ValueError("Cannot measure seed sensitivity across different sampled plans")
        ranked = {seed: rankdata(np.load(Path(m["path"])/"scores.npy", allow_pickle=False)) for _,seed,m in trials}
        arm = group.split("/")[-1]
        pairs = []
        for (c1, s1, a), (c2, s2, b) in combinations(trials, 2):
            q1,_ = queue_positions[c1,arm]
            q2,_ = queue_positions[c2,arm]
            reached = [set(m["overall"]["detected_cases"]) for m in (a,b)]
            corr = float(np.corrcoef(ranked[s1],ranked[s2])[0,1]) if np.ptp(ranked[s1]) and np.ptp(ranked[s2]) else None
            pairs.append(dict(seeds=[s1,s2], spearman=corr, common_alerts=len(q1&q2), slots=len(q1),
                              common_cases=len(set.intersection(*reached)), total_distinct_cases=len(set.union(*reached))))
        output[group] = pairs
    return output


def sampler_factorials(experiments):
    """Measure each guidance change with the other sampler choice held fixed."""
    groups = {}
    for cell, models in experiments.items():
        if "/sampler-" in cell and "standard-r" in models:
            prefix, component = cell.rsplit("-",1)
            groups.setdefault(prefix,{})[component] = models["standard-r"]
    results = {}
    for key, g in groups.items():
        if set(g) != {"standard","ordinary","r","joint"}:
            continue
        invariants = ("sampler_wave_sha256","initialization","targets","ordinary","cross","steps","epochs")
        if any(len({v[k] for v in g.values()})!=1 for k in invariants) or not g["standard"]["sampler_wave_sha256"]:
            raise ValueError("Factorial arms do not share the verified training schedule")
        for field, comparisons in (("sampler_ordinary_sha256",(("standard","r"),("ordinary","joint"))),
                                   ("sampler_r_sha256",(("standard","ordinary"),("r","joint")))):
            if any(not g[a][field] or g[a][field]!=g[b][field] for a,b in comparisons):
                raise ValueError("A sampler factorial changed the supposedly fixed example family")
        metrics = {}
        for metric in ("case_hits","event_hits","average_precision","auroc"):
            values = {c:(v["auroc"] if metric=="auroc" else v["overall"][metric]) for c,v in g.items()}
            base,o,r,b = (values[k] for k in ("standard","ordinary","r","joint"))
            metrics[metric] = dict(values=values, ordinary_with_standard_r=o-base, ordinary_with_guided_r=b-r,
                r_with_standard_ordinary=r-base, r_with_guided_ordinary=b-o, additive_interaction=b-o-r+base)
        results[key] = metrics
    return results


def pair_history_counts(observed, stop):
    """Count strictly earlier events of the same relation on the ordered source-target pair."""
    times = observed.timestamp.to_numpy(dtype=np.int64)
    keys = observed.groupby(["relation", "user", "pc"], sort=False, dropna=False).ngroup().to_numpy()
    history = History(keys, times, int(times[0])-1, int(times[-1]-times[0])+3)
    _, cumulative = history.counts(keys[stop:], times[stop:])
    return cumulative


def support_slices(counts, selected, scores, labels, membership):
    masks = {"unseen": counts == 0, "below_prior_strength": (counts > 0) & (counts < PRIOR_STRENGTH),
             "at_least_prior_strength": counts >= PRIOR_STRENGTH}
    output = {}
    for name, mask in masks.items():
        picked = selected[mask[selected]]
        cases = set().union(*(membership.get(row, set()) for row in picked))
        output[name] = dict(events=int(mask.sum()), positives=int(labels[mask].sum()), alerts=len(picked),
                            hits=int(labels[picked].sum()), cases_reached=len(cases),
                            ap=ap(scores[mask], labels[mask]))
    return output


def review(outputs, output, history_support=False):
    require_run_path(output)
    # Validate the complete collection before opening annotations.
    bundles = [(folder, *frozen_group(folder)) for folder in outputs]
    experiments = {}
    queue_positions = {}
    seen = {}
    counts = {}
    for folder, record, frozen in bundles:
        contract = read(folder / "contract.json")
        evaluation = read(folder / "results.json")
        if evaluation["freeze_sha256"] != sha256(folder / "freeze.json"):
            raise ValueError("Evaluation belongs to another freeze")
        fold, seed, plan_seed = (contract[k] for k in ("fold", "initialization_seed", "contrast_seed"))
        key = f"plan{plan_seed}/seed{seed}/{fold}"
        if contract.get("sampler_contract_sha256"):
            key += "/sampler-" + contract["sampler_contract_sha256"][:12] + "-" + contract.get("sampler_component","joint")
        if contract.get("reserved_reference_days",0):
            key += f"/held-reference{contract['reserved_reference_days']}"
        models = experiments.setdefault(key, {})
        if fold not in seen:
            if "validation" in record:
                info = record["validation"]
                observed = read_export(DATA, info["observations"], dtype={"id": str})
                ann = read_export(DATA, info["labels"], dtype=str)
            else:
                source, times, _, stop, _ = observations(fold, record)
                observed = source.iloc[stop:].reset_index(drop=True)
                ann = read_answers(ROOT/"Data/CERT/answers", int(times[stop]), int(times[-1])+1, observed)
            index = pd.MultiIndex.from_frame(observed[["relation", "id"]])
            rows = index.get_indexer(pd.MultiIndex.from_frame(ann[["relation", "id"]]))
            if np.any(rows < 0) or not index.is_unique:
                raise ValueError("Ambiguous annotation join")
            membership = {}
            for row, case in zip(rows, ann.case_id, strict=True):
                membership.setdefault(row, set()).add(case)
            labels = np.zeros(len(observed), dtype=bool)
            labels[rows] = True
            table = pd.DataFrame(dict(day=observed.timestamp // DAY, relation=observed.relation, identifier=observed.id))
            seen[fold] = table, labels, membership
            if history_support:
                stream, _, _, stop, _ = observations(fold, record)
                if not np.array_equal(stream.iloc[stop:][["relation", "id"]], observed[["relation", "id"]]):
                    raise ValueError("History counts do not align with the frozen score rows")
                counts[fold] = pair_history_counts(stream, stop)
        table, labels, membership = seen[fold]
        for arm, hashes in frozen["arms"].items():
            scores = np.load(folder / arm / "scores.npy", allow_pickle=False)
            saved = evaluation["models"][arm]
            fit = read(folder / arm / "fit.json")
            if arm in models:
                raise ValueError(f"Duplicate model at {key}/{arm}")
            ordered = table.assign(score=scores).sort_values(["day", "score", "relation", "identifier"],
                ascending=[True, False, True, True])
            within_day = (ordered.groupby("day", sort=False).cumcount()+1).sort_index().to_numpy()
            selected = np.flatnonzero(within_day <= 50)
            case_ranks = {}
            for row, cases in membership.items():
                for case in cases:
                    case_ranks[case] = min(case_ranks.get(case, len(table)+1), int(within_day[row]))
            queue_positions[key, arm] = set(selected), case_ranks
            overall_auc = auc(scores,labels)
            np.testing.assert_allclose(overall_auc, saved["auroc"], atol=1e-12, rtol=0)
            auc_terms = group_auc_terms(scores,labels,table.relation.to_numpy())
            np.testing.assert_allclose(auc_terms["overall"],overall_auc,atol=1e-12,rtol=0)
            masks = {"overall": np.ones(len(table), dtype=bool),
                     **{r: table.relation.to_numpy() == r for r in table.relation.unique()}}
            for name, mask in masks.items():
                metrics = saved["overall"] if name == "overall" else saved["by_relation"][name]
                if name != "overall":
                    metrics["auroc"] = auc(scores[mask],labels[mask])
                picked = selected[mask[selected]]
                cases = set().union(*(membership.get(j, set()) for j in picked))
                if (len(picked), int(labels[picked].sum()), sorted(cases)) != (
                    metrics["queue_rows"], metrics["event_hits"], metrics["detected_cases"]
                ):
                    raise ValueError(f"Queue disagreement at {key}/{arm}/{name}")
                independent = ap(scores[mask], labels[mask])
                if independent is None:
                    assert metrics["average_precision"] is None
                else:
                    np.testing.assert_allclose(independent, metrics["average_precision"], atol=1e-12, rtol=0)
            ties = boundary_ties(ordered, scores, labels, membership)
            overall = saved["overall"]
            if not (ties["minimum_event_hits"] <= overall["event_hits"] <= ties["maximum_event_hits"] and
                    ties["guaranteed_cases"] <= overall["case_hits"] <= ties["individually_possible_cases"]):
                raise ValueError("Recorded queue falls outside exact tie bounds")
            trace = fit["trace"][-1]
            objective = OBJECTIVES[arm]
            alternate_fields = None
            if objective.prior_relation:
                alternate_fields = contract["signature_plan_field_sha256"]
            elif objective.prior_clock:
                alternate_fields = contract["clock_plan_field_sha256"]
            confidence = None
            if objective.confidence:
                confidence = contract["joint_confidence_sha256" if objective.joint_marks else "confidence_sha256"]
            models[arm] = dict(path=str(folder/arm), initialization=hashes["initialization_sha256"],
                contrast_plan=contract["contrast_plan_sha256"], sampler_wave_sha256=contract.get("sampler_wave_sha256"),
                alternate_fields_sha256=alternate_fields, objective_weights_sha256=confidence,
                sampler_ordinary_sha256=contract.get("sampler_ordinary_sha256"), sampler_r_sha256=contract.get("sampler_r_sha256"),
                r_on=objective.r_on, targets=trace["targets"], ordinary=trace["ordinary"],
                cross=trace["cross"], steps=trace["optimizer_steps"], epochs=contract["epochs"],
                ordinary_loss=trace["ordinary_loss_sum"]/trace["ordinary"],
                ordinary_accuracy=trace["ordinary_ordered"]/trace["ordinary"],
                r_loss=trace["cross_loss_sum"]/trace["cross"] if trace["cross"] else None,
                r_accuracy=trace["cross_ordered"]/trace["cross"] if trace["cross"] else None,
                score_sha256=hashes["score_sha256"], checkpoint_sha256=hashes["checkpoint_sha256"],
                training_seconds=fit["training_seconds"], replay_seconds=fit["score_replay_seconds"],
                preparation_seconds=contract["preparation_seconds"], auroc=overall_auc,
                overall=saved["overall"], by_relation=saved["by_relation"], cutoff_ties=ties, relation_auc_terms=auc_terms)
            if history_support:
                models[arm]["by_prior_pair_observations"] = support_slices(counts[fold], selected, scores, labels, membership)
    for key, models in experiments.items():
        invariant = ("initialization", "contrast_plan", "targets", "ordinary", "steps", "epochs")
        if any(len({m[k] for m in models.values()}) != 1 for k in invariant):
            raise ValueError(f"Unmatched arms at {key}")
        if len({m["cross"] for m in models.values() if m["r_on"]}) > 1:
            raise ValueError(f"Different R coverage at {key}")
        for arm, data in models.items():
            reference_name = "standard-r" if data["r_on"] else "ordinary"
            reference = models.get(reference_name)
            if reference:
                a, b = (set(x["overall"]["detected_cases"]) for x in (data, reference))
                data["paired_case_gains"], data["paired_case_losses"] = len(a-b), len(b-a)
                selected, case_ranks = queue_positions[key, arm]
                base_queue, base_ranks = queue_positions[key, reference_name]
                data["shared_alerts"] = len(selected & base_queue)
                data["gained_case_best_daily_ranks"] = sorted([base_ranks[c], case_ranks[c]] for c in a-b)
                data["lost_case_best_daily_ranks"] = sorted([base_ranks[c], case_ranks[c]] for c in b-a)
    summaries = {}
    for cohort in sorted({setting(key) for key in experiments}):
        cells = {key: group for key, group in experiments.items() if setting(key) == cohort}
        rows = {}
        for arm in sorted({arm for group in cells.values() for arm in group}):
            keys = sorted(key for key, group in cells.items() if arm in group)
            trials = [cells[key][arm] for key in keys]
            rows[arm] = dict(fold_seed_cells=len(trials), cells=keys,
                mean_case_recall=mean(x["overall"]["case_recall"] for x in trials),
                event_hits=sum(x["overall"]["event_hits"] for x in trials),
                mean_ap=mean(x["overall"]["average_precision"] for x in trials),
                mean_auroc=mean(x["auroc"] for x in trials), mean_fit_seconds=mean(x["training_seconds"] for x in trials))
        summaries[cohort] = rows
    single_setting = next(iter(summaries)) if len(summaries) == 1 else None
    output.parent.mkdir(parents=True, exist_ok=True)
    case_sets = {fold: set().union(*membership.values()) for fold, (_, _, membership) in seen.items()}
    populations = {fold: dict(events=len(table), positive_events=int(labels.sum()), cases=len(case_sets[fold]),
                              source_days=int(table.day.nunique()))
                   for fold, (table, labels, _) in seen.items()}
    overlap = {f"{a}/{b}": len(case_sets[a] & case_sets[b]) for a, b in combinations(sorted(case_sets), 2)}
    dump(output, dict(verified_bundles=len(bundles), experiments=experiments, summary=summaries.get(single_setting, {}),
                      summary_setting=single_setting, summaries_by_setting=summaries, paired=paired_summary(experiments),
                      populations=populations, overlapping_cases=overlap,
                      seed_stability=seed_stability(experiments, queue_positions), sampler_factorials=sampler_factorials(experiments)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--outputs", nargs="+", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--history-support", action="store_true", help="Attribute the same daily queue to earlier pair counts")
    review(**vars(cli.parse_args()))

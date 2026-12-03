#!/usr/bin/env python3
"""Audit a one-day activity match inside the existing CERT R donor pool."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from m2_donor_activity import RARITY_BUDGET_FRACTION, bounded_activity_choice, choose
from m2_forest_sampler import rarity_references
from m2_preprocessing import Settings, TypedPreprocessing
from prepare_m1_splits import PAIRS, timestamp
from run_m1_baselines import load_fold
from run_m1_tgn import prepare_adtg_observations
from run_m2_preprocessing import ROOT, read_manifest, require_run_path
from three_relation_study import SEED, examples, make_plan


POLICIES = ("first-admitted", "forest-rarity", "forest-rarity-with-day-match")
REVISED = ("day-match-with-forest-fallback", "timing-preference-with-day-match", "activity-match-with-rarity-budget")
PROBED_POLICIES = ("forest-rarity", *REVISED)
MIN_TIMING_SAMPLES = 8
MIN_DISTINCT_LAGS = 3


def window_counts(layer, keys, time, duration):
    prefix = [history.counts(key, time) for history, key in zip(layer.events, keys, strict=True)]
    return np.column_stack([
        n - history.scoped.index.before(key, time - duration, start)
        for history, key, (start, n) in zip(layer.events, keys, prefix, strict=True)
    ])


def rank_in_history(value, samples):
    """Midrank with a half-count at each boundary of the empirical distribution."""
    finite = np.isfinite(samples)
    count = finite.sum(axis=1)
    ordered = np.sort(samples, axis=1)
    distinct = (finite.any(axis=1).astype(int)
                + ((ordered[:, 1:] > ordered[:, :-1]) & np.isfinite(ordered[:, 1:])).sum(axis=1))
    rank = ((samples < value[:, None]).sum(axis=1) + 0.5 * (samples == value[:, None]).sum(axis=1) + 0.5)
    supported = (count >= MIN_TIMING_SAMPLES) & (distinct >= MIN_DISTINCT_LAGS)
    return rank / (count + 1), supported


def timing_checks(evidence, source, name, original, donors, original_keys, donor_keys, inverse,
                  prior, known, previous, donor_known):
    reference, lags = evidence.alignments[source, name]
    focal_samples = reference.recent_values(original_keys[2], original.time, lags)
    donor_samples = reference.recent_values(donor_keys[2], donors.time, lags)
    native = np.log1p(np.where(known[:, 0], original.time - prior[:, 0], 0))
    swapped = np.log1p(np.where(donor_known[:, 0], donors.time - previous[:, 0], 0))
    genuine_rank, focal_support = rank_in_history(native, focal_samples)
    swapped_rank, _ = rank_in_history(swapped, focal_samples[inverse])
    donor_rank, donor_support = rank_in_history(swapped, donor_samples)
    genuine_supported = focal_support & known[:, 0]
    supported = genuine_supported[inverse] & donor_support & donor_known[:, 0]
    genuine_typical = (genuine_rank >= 0.2) & (genuine_rank <= 0.8)
    donor_typical = (donor_rank >= 0.2) & (donor_rank <= 0.8)
    excess = 2 * (np.abs(swapped_rank - 0.5) - np.abs(genuine_rank[inverse] - 0.5))
    moderate = (excess >= 0.2) & (excess <= 0.5) & (swapped_rank >= 0.1) & (swapped_rank <= 0.9)
    eligible = supported & genuine_typical[inverse] & donor_typical & moderate
    return genuine_supported, supported, eligible, swapped_rank < 0.5


class ShortcutProbe:
    """Measure synthetic pair ordering from the replaced block and from focal context."""

    def __init__(self):
        self.targets = []
        self.genuine = []
        self.context = []
        self.replacements = {name: [] for name in PROBED_POLICIES}

    def add(self, targets, genuine, context, donors):
        self.targets.append(targets)
        self.genuine.append(genuine)
        self.context.append(context)
        for policy, values in donors.items():
            self.replacements[policy].append(values)

    def summarize(self, query, first, stop):
        targets = np.concatenate(self.targets)
        split = first + (stop - first) * 7 // 10
        cutoff = query.time[split]
        cut = np.searchsorted(query.time, cutoff, side="left")
        train = first + targets < cut
        if not train.any() or train.all():
            raise ValueError("The shortcut probe requires two nonempty chronological periods")
        genuine, context = np.concatenate(self.genuine), np.concatenate(self.context)

        def paired_accuracy(original, replacement):
            clf = HistGradientBoostingClassifier(max_iter=60, max_leaf_nodes=7, learning_rate=0.1,
                                                 min_samples_leaf=20, random_state=SEED)
            n = int(train.sum())
            clf.fit(np.concatenate((original[train], replacement[train])), np.repeat((1, 0), n))
            real = clf.decision_function(original[~train])
            synthetic = clf.decision_function(replacement[~train])
            return float(((real > synthetic) + 0.5 * (real == synthetic)).mean())

        with_context = np.column_stack((genuine, context))
        results = {}
        for name, blocks in self.replacements.items():
            replacement = np.concatenate(blocks)
            results[name] = {
                "replaced_block_only": paired_accuracy(genuine, replacement),
                "with_focal_context": paired_accuracy(with_context, np.column_stack((replacement, context))),
            }
        return {"fit_pairs": int(train.sum()), "assessment_pairs": int((~train).sum()),
                "assessment_start_source_second": int(cutoff), "policies": results}


def audit(data, pair, limit, *, review_timing=False):
    records, digest = read_manifest(data)
    record = records[pair]
    observed, times, first, fit_stop = load_fold(data, record)
    last = min(first + limit, fit_stop) - 1
    stop = int(np.searchsorted(times, times[last], side="right"))
    index, events, query, fields, _ = prepare_adtg_observations(observed.iloc[:stop], times[:stop])
    genuine = examples(index, query, fields)
    forests = rarity_references(index, events, query, genuine, first)
    for reference in forests:
        reference.forest.fit(reference.reference)
    evidence = TypedPreprocessing(index, events, Settings(timestamp(record["warmup"]["start_inclusive"])))
    policies = POLICIES + REVISED if review_timing else POLICIES
    totals = {name: defaultdict(float) for name in policies}
    timing_totals = defaultdict(int)
    timing_by_relation = defaultdict(lambda: defaultdict(int))
    adaptation = defaultdict(int)
    probe = ShortcutProbe() if review_timing else None
    eligible = alternative = 0

    def observe(source, relation, rows, proposals, donors):
        nonlocal eligible, alternative
        name = index.names[relation]
        layer = evidence.layers[name]
        reference = forests[relation]
        targets, standard, inverse = np.unique(rows, return_index=True, return_inverse=True)
        original = query.take(first + targets)
        original_values = genuine.histories[relation].numpy()[first + targets]
        donor_values = index.relations[name].summarize(donors).values
        visible = np.any(original_values[inverse] != donor_values, axis=1)
        if not visible[standard].all():
            raise ValueError("The shared proposal pool lost a standard donor")
        base_rarity = reference.forest.score_samples(original_values[:, reference.columns])
        gap = np.abs(base_rarity[inverse] - reference.forest.score_samples(donor_values[:, reference.columns]))
        original_keys = evidence.keys(original)
        donor_keys = evidence.keys(donors)
        duration = evidence.settings.windows[1]
        base_counts = window_counts(layer, original_keys, original.time, duration)[inverse]
        donor_counts = window_counts(layer, donor_keys, donors.time, duration)
        mismatches = (np.floor(np.log2(1 + base_counts)) != np.floor(np.log2(1 + donor_counts))).sum(axis=1)
        agreement = mismatches == 0
        day_gap = np.abs(np.log1p(base_counts) - np.log1p(donor_counts)).mean(axis=1)
        prior, known = layer.instants[2].recent_times(original_keys[2], original.time, 1)
        previous, donor_known = layer.instants[2].recent_times(donor_keys[2], donors.time, 1)
        usable_lag = known[inverse, 0] & donor_known[:, 0]
        changed_lag = usable_lag & (prior[inverse, 0] != previous[:, 0])
        ranking = np.lexsort((proposals, gap, rows))
        control_user, control_host = donors.user[standard][inverse], donors.computer[standard][inverse]
        different = (donors.user != control_user) | (donors.computer != control_host)
        eligible += len(targets)
        admissible = visible & (gap <= gap[standard][inverse])
        day_match = admissible & agreement
        alternative += len(np.unique(rows[day_match & different]))
        forest = choose(ranking, rows, inverse, admissible, standard)
        day = choose(ranking, rows, inverse, day_match, standard)
        selections = [standard, forest, day]
        if review_timing:
            reference_supported, dual_support, moderate_change, earlier = timing_checks(
                evidence, index.names[source], name, original, donors, original_keys, donor_keys, inverse,
                prior, known, previous, donor_known,
            )
            revised = choose(ranking, rows, inverse, day_match, forest)
            targetable = day_match & moderate_change
            timed = choose(ranking, rows, inverse, targetable, revised)
            covered = donors.time - evidence.settings.observation_start >= duration
            adaptive = bounded_activity_choice(rows, inverse, proposals, visible, gap, standard, forest,
                                               mismatches, day_gap, covered)
            selections.extend((revised, timed, adaptive))
            changed = (donors.user[adaptive] != donors.user[forest]) | (donors.computer[adaptive] != donors.computer[forest])
            adaptation["changed_from_forest"] += int(changed.sum())
            adaptation["partial_matches_selected"] += int((changed & (mismatches[adaptive] > 0)).sum())
            adaptation["improved_activity_distance"] += int((day_gap[adaptive] < day_gap[forest]).sum())
            adaptation["improved_bin_count"] += int((mismatches[adaptive] < mismatches[forest]).sum())
            timing_delta = {
                "admitted_targets": len(targets),
                "recipient_reference_supported": int(reference_supported.sum()),
                "targets_with_dual_reference_in_day_pool": len(np.unique(rows[day_match & dual_support])),
                "targets_with_moderate_shift": len(np.unique(rows[targetable])),
                "revised_fallback_to_forest": len(targets) - len(np.unique(rows[day_match])),
                "timing_preference_changed_selection": int(((donors.user[timed] != donors.user[revised])
                                                            | (donors.computer[timed] != donors.computer[revised])).sum()),
                "timing_preference_lower_tail": int((targetable[timed] & earlier[timed]).sum()),
                "timing_preference_upper_tail": int((targetable[timed] & ~earlier[timed]).sum()),
            }
            for key, value in timing_delta.items():
                timing_totals[key] += value
                timing_by_relation[f"{index.names[source]}->{name}"][key] += value
            names = np.broadcast_to(np.eye(len(index.names))[relation], (len(targets), len(index.names)))
            context = np.column_stack((fields[first + targets], genuine.histories[source].numpy()[first + targets]))
            probe.add(targets, np.column_stack((names, original_values)), context,
                      {policy: np.column_stack((names, donor_values[selection]))
                       for policy, selection in zip(PROBED_POLICIES, (forest, revised, timed, adaptive), strict=True)})
        for policy, selection in zip(policies, selections, strict=True):
            totals[policy]["changed_donors"] += int(different[selection].sum())
            totals[policy]["matched_day_profile"] += int(agreement[selection].sum())
            totals[policy]["rarity_gap_sum"] += float(gap[selection].sum())
            totals[policy]["day_activity_gap_sum"] += float(day_gap[selection].sum())
            totals[policy]["pair_lag_available"] += int(usable_lag[selection].sum())
            totals[policy]["pair_lag_changed"] += int(changed_lag[selection].sum())
            if review_timing:
                totals[policy]["moderate_shift"] += int((day_match[selection] & moderate_change[selection]).sum())

    plan = make_plan(index, events, query, fields, first, stop, observe_matches=observe)
    if eligible != int((plan.r_relation >= 0).sum()):
        raise ValueError("Probe did not cover the original contrast population")
    result = {"fold": pair, "manifest_sha256": digest, "fit_rows": stop - first,
            "admitted_r_targets": eligible, "targets_with_matching_alternative": alternative,
            "day_bin": "integer part of log2(1 + prior 24-hour count) per role and pair",
            "ordinary_contrasts": int(plan.ordinary_valid.sum()), "annotations_used": False,
            "policies": {name: {"changed_donors": int(metrics["changed_donors"]),
                                "matched_day_profile": int(metrics["matched_day_profile"]),
                                "mean_rarity_gap": metrics["rarity_gap_sum"] / eligible,
                                "mean_day_activity_gap": metrics["day_activity_gap_sum"] / eligible,
                                "pair_lag_available": int(metrics["pair_lag_available"]),
                                "pair_lag_changed": int(metrics["pair_lag_changed"])}
                         for name, metrics in totals.items()}}
    if review_timing:
        result["timing"] = dict(timing_totals, by_relation=timing_by_relation)
        result["adaptive_activity"] = dict(adaptation, rarity_budget_fraction=RARITY_BUDGET_FRACTION)
        result["synthetic_shortcut_probe"] = probe.summarize(query, first, stop)
        for name, metrics in totals.items():
            result["policies"][name]["moderate_shift"] = int(metrics["moderate_shift"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", default="december", choices=tuple(PAIRS))
    parser.add_argument("--rows", default=6000, type=int)
    parser.add_argument("--review-timing", action="store_true")
    parser.add_argument("--data", type=Path, default=ROOT / "local_data/m1-development-v1")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require_run_path(args.output)
    if args.rows < 1:
        parser.error("the fitting prefix must contain at least one row")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as pending:
        try:
            with threadpool_limits(limits=1):
                result = audit(args.data, args.pair, args.rows, review_timing=args.review_timing)
        except BaseException:
            args.output.unlink()
            raise
        pending.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

"""Assess synthetic-example shortcuts on a strictly later portion of the fitting observations."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

from file_context import DAY
from file_context_baselines import dump
from file_context_matched_r import digest
from m2_tgn_forest_head import prepare_observations
from m2_forest_sampler import endpoint_proposals
from m2_preprocessing import Columns, Settings, TypedPreprocessing
from m2_relation_examples import previous_clock_plan
from m2_preprocessing_groups import GroupSnapshots
from prepare_m1_splits import timestamp
from run_m1_baselines import load_fold
from run_m2_preprocessing import ROOT, read_manifest, require_run_path
import three_relation_study as study
from typed_evidence import SCOPES, Query


def fit_probe(pair, train, identity):
    true, false = pair
    if np.array_equal(true, false):
        return {"paired_accuracy": .5, "tie_fraction": 1., "change_fraction": 0.}
    x = np.vstack((true[train], false[train]))
    y = np.repeat([1, 0], train.sum())
    test = ~train
    a, b = true[test], false[test]
    if identity:
        encoder = OneHotEncoder(handle_unknown="ignore")
        x = encoder.fit_transform(x)
        a, b = encoder.transform(a), encoder.transform(b)
        clf = LogisticRegression(C=1, solver="liblinear", max_iter=160, random_state=102)
    else:
        clf = HistGradientBoostingClassifier(max_leaf_nodes=8, max_iter=35, min_samples_leaf=25,
                                             early_stopping=False, random_state=102)
    clf.fit(x, y)
    margin = clf.decision_function(a) - clf.decision_function(b)
    return {"paired_accuracy": float(np.mean((margin > 0) + .5 * (margin == 0))),
            "tie_fraction": float((margin == 0).mean()),
            "change_fraction": float(np.any(true[test] != false[test], axis=1).mean())}


def identity_fields(endpoints, nodes):
    return np.column_stack((endpoints, endpoints[:, 0] * nodes + endpoints[:, 1]))


def graph_opportunities(index, events, query, first, stop, plan, origin):
    """Compare earlier partners within the retained endpoint's ordinary structural pool."""
    settings = Settings(origin)
    views = {name: query.take(events[1] == r) for r, name in enumerate(index.names)}
    snapshots = GroupSnapshots(views, settings)
    def evidence(q, r):
        recent = []
        for layer in index.relations.values():
            counts = []
            for key, scoped in zip(layer.keys(q)[:2], layer.scopes[:2], strict=True):
                base = scoped.index.first(key)
                counts.append(scoped.index.before(key, q.time, base)-scoped.index.before(key, q.time-settings.windows[1], base))
            recent.append(counts)
        columns = Columns()
        snapshots.summarize(q, np.full(len(q.time), r), recent, columns)
        fields = dict(zip(columns.names, columns.values, strict=True))
        return fields["pair_log_affinity"], fields["same_component"]
    role_change = np.column_stack((query.user[first:stop], query.computer[first:stop]+index.users)) != plan.ordinary.endpoints
    rng = np.random.default_rng(634)
    stats = {}
    for r, (name, layer) in enumerate(index.relations.items()):
        for side in range(2):
            eligible = np.flatnonzero(role_change[:, side] & (events[1][first:stop] == r))
            rows = np.sort(rng.choice(eligible, min(3000, len(eligible)), replace=False))
            if not len(rows):
                continue
            now = query.take(rows+first)
            endpoints = plan.ordinary.endpoints[rows]
            baseline = Query(now.time, endpoints[:, 0], endpoints[:, 1]-index.users)
            owner, proposed = endpoint_proposals(layer, now, endpoints, index.users, side)
            a, comp_a = evidence(now, r)
            b, comp_b = evidence(baseline, r)
            gap = np.abs(a-b)
            supported = np.isfinite(gap)
            best = gap.copy()
            admitted = np.zeros(len(rows), dtype=bool)
            if len(owner):
                alt, component = evidence(proposed, r)
                vol = np.log1p(layer.activity(now)[:, side])
                standard = np.abs(np.log1p(layer.activity(baseline)[:, side])-vol)
                distance = np.abs(np.log1p(layer.activity(proposed)[:, side])-vol[owner])
                comparable = np.isfinite(alt) & supported[owner] & (component == comp_a[owner]) & (distance <= standard[owner])
                admitted[owner[comparable]] = True
                np.minimum.at(best, owner[comparable], np.abs(alt[comparable]-a[owner[comparable]]))
            changed = supported & (best < gap)
            both = np.isfinite(comp_a) & np.isfinite(comp_b)
            stats[f"{name}/{('source','target')[side]}"] = dict(eligible=len(eligible), sampled=len(rows),
                joint_affinity_support=int(supported.sum()), joint_component_support=int(both.sum()),
                differing_component=int((both & (comp_a != comp_b)).sum()),
                alternate_available=len(np.unique(owner)), comparable=int(admitted.sum()), improved=int(changed.sum()),
                original_gap_sum=float(gap[supported].sum()), best_gap_sum=float(best[supported].sum()),
                genuine_affinity_wins=int((a>b).sum()), affinity_ties=int((a==b).sum()))
    return stats


def clock_opportunities(index, events, query, fields, first, stop, plan, origin):
    """Compare the two displayed hours with the same scoped M2.1 calendar counts."""
    genuine = study.examples(index, query, fields)
    alternate, design = previous_clock_plan(genuine, plan, events[0], events[1], first, stop, index.names, DAY)
    changed = np.any(alternate.ordinary.clock_marks.numpy() != plan.ordinary.clock_marks.numpy(), axis=1)
    pre = TypedPreprocessing(index, events, Settings(origin), ())
    relative = np.flatnonzero(changed)
    rows = relative + first
    actual = fields[rows]
    foil = alternate.ordinary.clock_marks[relative].numpy()
    hours = []
    for clock in (actual, foil):
        phase = np.arctan2(clock[:,0].astype(float), clock[:,1].astype(float))/(2*np.pi)
        hours.append(np.rint(DAY*phase).astype(np.int64)%DAY//(DAY//24))
    np.testing.assert_array_equal(hours[0], (events[0][rows]%DAY)//(DAY//24))
    earlier_fit = events[0][rows] < events[0][first+(stop-first)*7//10]
    result = {}
    for r, name in enumerate(index.names):
        group = events[1][rows] == r
        before, later = group & earlier_fit, group & ~earlier_fit
        strata = {}
        if before.any() and later.any():
            sample = np.r_[np.flatnonzero(before)[::max(1,int(before.sum())//8000)][:8000],
                           np.flatnonzero(later)[::max(1,int(later.sum())//4000)][:4000]]
            strata["fitted_clock_and_mark_only"] = fit_probe((actual[sample], foil[sample]), earlier_fit[sample], False)
        q = query.take(rows[later])
        for scope, key, counter, history in zip(("source","target","pair"),pre.keys(q),pre.layers[name].hours,
                                               pre.layers[name].events,strict=True):
            for period, cutoff in (("arrival",q.time),("earlier_dates",q.time//DAY*DAY)):
                _, support = history.counts(key,cutoff)
                counts = []
                for h in hours:
                    k = 24*key + h[later]
                    counts.append(counter.before(k,cutoff,counter.first(k)))
                diff = counts[0]-counts[1]
                valid = support>0
                acc = (diff>0)+.5*(diff==0)
                strata[f"{scope}/{period}"] = dict(rows=len(acc), supported=int(valid.sum()),
                    paired_accuracy=float(acc.mean()) if len(acc) else None,
                    supported_accuracy=float(acc[valid].mean()) if valid.any() else None,
                    tied_hours=int((diff==0).sum()))
        result[name] = strata
    return dict(example_audit=design, groups=result)


def compare_plans(first, second, relations, names):
    """Measure how much target eligibility and the actual alternatives change with the plan seed."""
    result = {}
    eligible_a, eligible_b = first.r_relation >= 0, second.r_relation >= 0
    same_example = (np.all(first.ordinary.endpoints == second.ordinary.endpoints, axis=1) &
                    np.all(first.ordinary.clock_marks.numpy() == second.ordinary.clock_marks.numpy(), axis=1))
    same_donor = np.all(first.r_endpoints == second.r_endpoints, axis=1)
    for r, name in enumerate(names):
        selected = relations == r
        shared = selected & eligible_a & eligible_b
        same_layer = shared & (first.r_relation == second.r_relation)
        both = selected & first.ordinary_valid & second.ordinary_valid
        result[name] = dict(targets=int(selected.sum()), ordinary_admitted_both=int(both.sum()),
            ordinary_eligibility_changed=int((selected & (first.ordinary_valid != second.ordinary_valid)).sum()),
            same_ordinary_example=int((both & same_example).sum()), r_admitted_both=int(shared.sum()),
            r_only_first=int((selected & eligible_a & ~eligible_b).sum()),
            r_only_second=int((selected & ~eligible_a & eligible_b).sum()),
            r_same_layer=int(same_layer.sum()),
            r_same_layer_and_endpoints=int((same_layer & same_donor).sum()))
    return result


def run(fold, output, graph_only=False, clock_only=False, compare_plan_seed=None):
    require_run_path(output)
    data = ROOT / "local_data/m1-development-v1"
    records, manifest = read_manifest(data)
    observed, times, first, stop = load_fold(data, records[fold])
    index, events, query, fields, shape, _ = prepare_observations(observed, times, first, stop)
    plan = study.make_plan(index, events, query, fields, first, stop)
    if compare_plan_seed is not None:
        seed = study.SEED
        try:
            study.SEED = compare_plan_seed
            other = study.make_plan(index, events, query, fields, first, stop)
        finally:
            study.SEED = seed
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists():
            raise FileExistsError(output)
        checks = [digest(p.ordinary_valid, p.ordinary.endpoints, p.ordinary.clock_marks.numpy(),
                         p.r_relation, p.r_endpoints, *(x.numpy() for x in p.r_fields)) for p in (plan,other)]
        dump(output, dict(fold=fold, manifest_sha256=manifest, seeds=[seed,compare_plan_seed], plan_sha256=checks,
                          by_relation=compare_plans(plan,other,events[1][first:stop],index.names)))
        return
    if clock_only:
        record = clock_opportunities(index, events, query, fields, first, stop, plan, timestamp(records[fold]["warmup"]["start_inclusive"]))
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists():
            raise FileExistsError(output)
        dump(output, dict(fold=fold, manifest_sha256=manifest, **record))
        return
    if graph_only:
        stats = graph_opportunities(index, events, query, first, stop, plan, timestamp(records[fold]["warmup"]["start_inclusive"]))
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists():
            raise FileExistsError(output)
        dump(output, dict(fold=fold, manifest_sha256=manifest, groups=stats))
        return
    genuine = study.examples(index, query.take(slice(first, stop)), fields[first:stop])
    timeline = times[first:stop]
    cutoff = timeline[len(timeline) * 7 // 10]
    relation = events[1][first:stop]
    difference = genuine.endpoints != plan.ordinary.endpoints
    ordinary_kind = np.select([difference[:, 0], difference[:, 1]], ["source", "target"], default="mark")
    results = {}
    for r, name in enumerate(index.names):
        groups = [(kind, (ordinary_kind == kind) & plan.ordinary_valid, None) for kind in ("source", "target", "mark")]
        groups.extend((f"R-{other}", plan.r_relation == j, j) for j, other in enumerate(index.names) if j != r)
        for kind, active, j in groups:
            eligible = (relation == r) & active
            a = np.flatnonzero(eligible & (timeline < cutoff))
            b = np.flatnonzero(eligible & (timeline >= cutoff))
            rng = np.random.default_rng(20261203)
            chosen = [np.sort(rng.choice(pop, min(len(pop), cap), replace=False))
                      for pop, cap in ((a, 8000), (b, 4000))]
            group = results[f"{name}/{kind}"] = dict(eligible=int(eligible.sum()), fit=len(chosen[0]), later=len(chosen[1]))
            if min(map(len, chosen)) < 20:
                continue
            rows = np.concatenate(chosen)
            is_fit = timeline[rows] < cutoff
            truth, fake, activity, known = [], [], [], []
            scopes = {scope: [] for scope in SCOPES}
            for layer_id in (range(len(index.names)) if j is None else [j]):
                layer = index.relations[index.names[layer_id]]
                truth.append(genuine.histories[layer_id][rows].numpy())
                start = sum(block.shape[1] for block in truth[:-1])
                for k, f in enumerate(layer.fields):
                    if f.scope in scopes:
                        scopes[f.scope].append(start + k)
                    if f.name.endswith("/known"):
                        known.append(start + k)
                    if f.name.endswith(("/volume", "/prior_partners", "/cumulative")):
                        activity.append(start + k)
                fake.append((plan.ordinary.histories if j is None else plan.r_fields)[layer_id][rows].numpy())
            true, false = np.column_stack(truth), np.column_stack(fake)
            endpoints = (plan.ordinary.endpoints if j is None else plan.r_endpoints)[rows]
            mark = genuine.clock_marks[rows, 4:].numpy()
            alt_mark = plan.ordinary.clock_marks[rows, 4:].numpy() if j is None else mark
            families = {"endpoint_id": (identity_fields(genuine.endpoints[rows], shape[0]), identity_fields(endpoints, shape[0])),
                        "known_only": (true[:, known], false[:, known]), "activity_only": (true[:, activity], false[:, activity]),
                        "history_only": (true, false), "current_mark_only": (mark, alt_mark)}
            for scope, columns in scopes.items():
                if not columns:
                    raise ValueError(f"Missing expected history scope {scope}")
                families[f"{scope}_history"] = (true[:, columns], false[:, columns])
            for family, pair in families.items():
                group[family] = fit_probe(pair, is_fit, family == "endpoint_id")
    plan_hash = digest(plan.ordinary_valid, plan.ordinary.endpoints, plan.ordinary.clock_marks.numpy(),
                       plan.r_relation, plan.r_endpoints, *(b.numpy() for b in plan.r_fields))
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    dump(output, dict(fold=fold, manifest_sha256=manifest, plan_sha256=plan_hash, cutoff=int(cutoff),
                      fit_fraction=.7, groups=results))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fold", required=True, choices=("august", "october", "december"))
    p.add_argument("--output", required=True, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--graph-only", action="store_true")
    mode.add_argument("--clock-only", action="store_true")
    mode.add_argument("--compare-plan-seed", type=int)
    with threadpool_limits(1):
        run(**vars(p.parse_args()))

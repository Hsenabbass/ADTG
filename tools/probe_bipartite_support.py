"""Check whether third-party connections can distinguish plausible partner choices."""
import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.data.loaders import load_events
from tools.balanced_timing_trial import save
from tools.partner_clock import OUT, WINDOWS
from tools.preservation_review import RECORD


class PriorGraph:
    def __init__(self, edges):
        self.by_actor = defaultdict(set)
        self.by_resource = defaultdict(set)
        for actor, resource in edges:
            self.by_actor[actor].add(resource)
            self.by_resource[resource].add(actor)

    def support(self, actor, resource):
        actor_partners = self.by_actor.get(actor, set())
        resource_partners = self.by_resource.get(resource, set())
        other_resources = actor_partners - {resource}
        other_actors = resource_partners - {actor}
        paths, weight = 0, 0.
        for middle_resource in other_resources:
            adjacent = self.by_resource[middle_resource]
            for middle_actor in adjacent & other_actors:
                paths += 1
                weight += 1 / (len(adjacent) * len(self.by_actor[middle_actor]))
        new_node = (any(self.by_resource[r] - resource_partners - {actor} for r in other_resources)
                    or any(self.by_actor[u] - actor_partners - {resource} for u in other_actors))
        isolated_pair = actor_partners == {resource} and resource_partners == {actor}
        return paths, weight, new_node, isolated_pair


def measure(month, root):
    stream = load_events(root, "train").set_index("event_idx")
    pairs = pd.read_parquet(OUT.parent/"local_interaction_pilot"/f"{month}_choices.parquet")
    pairs = pairs.loc[pairs["eval"] & pairs.phase.eq(0)].set_index("event_idx")
    columns = ["src_id", "dst_id", "relation_id"]
    assert np.array_equal(pairs[columns], stream.loc[pairs.index, columns])
    block = "august" if month == "july" else "november"
    first, stop = stream.timestamp.searchsorted(pd.to_datetime(WINDOWS[block]))
    targets = pd.concat([stream.loc[pairs.index, columns + ["timestamp"]], stream.iloc[first:stop][columns + ["timestamp"]]])
    assert targets.index.is_unique
    targets["alternative"] = pairs.alternative.reindex(targets.index).fillna(-1).astype(int)
    trials, coverage = [], []
    for day, events in targets.groupby(targets.timestamp.dt.normalize(), sort=True):
        lo, hi = stream.timestamp.searchsorted([day - pd.Timedelta(days=56), day])
        prior = stream.iloc[lo:hi]
        assert prior.timestamp.iloc[0] >= day - pd.Timedelta(days=56) and prior.timestamp.iloc[-1] < day
        distinct = prior[columns].drop_duplicates()
        graphs = {"pooled": PriorGraph(distinct[columns[:2]].itertuples(index=False, name=None))}
        for relation, subset in distinct.groupby("relation_id", observed=True):
            graphs[int(relation)] = PriorGraph(subset[columns[:2]].itertuples(index=False, name=None))
        empty = PriorGraph([])
        for key in ["pooled", *events.relation_id.unique()]:
            graph = graphs.get(key, empty)
            sample = events if key == "pooled" else events.loc[events.relation_id.eq(key)]
            cache = {}
            def get(actor, resource):
                if (actor, resource) not in cache:
                    cache[actor, resource] = graph.support(actor, resource)
                return cache[actor, resource]
            for row in sample.itertuples():
                n, w, new, isolated = get(row.src_id, row.dst_id)
                family = "pooled" if key == "pooled" else "same_relation"
                if row.alternative >= 0:
                    an, aw, _, _ = get(row.src_id, row.alternative)
                    degree = len(graph.by_resource.get(row.dst_id, ()))
                    alternative_degree = len(graph.by_resource.get(row.alternative, ()))
                    trials.append((row.Index, family, row.src_id, pairs.at[row.Index, "first_tie"],
                                   n, an, w, aw, degree, alternative_degree))
                else:
                    coverage.append((row.Index, family, n, new, isolated))
    pairs_out = pd.DataFrame(trials, columns=["event_idx","graph","actor","first_tie","observed_paths",
                                             "alternative_paths","observed_weight","alternative_weight",
                                             "observed_degree","alternative_degree"])
    coverage_out = pd.DataFrame(coverage, columns=["event_idx","graph","paths","new_node","isolated"])
    assert len(pairs_out) == 2*len(pairs) and len(coverage_out) == 2*(stop-first)
    pairs_out.to_parquet(OUT/f"{month}_third_party_choices.parquet")
    coverage_out.to_parquet(OUT/f"{month}_third_party_coverage.parquet")


def choice_summary(pairs):
    difference = pairs.observed_weight - pairs.alternative_weight
    tie = difference.abs().le(1e-12)
    value = (difference.gt(0) & ~tie).astype(float) + .5*tie
    grouped = value.groupby(pairs.actor).agg(["sum","size"]).to_numpy()
    rng = np.random.default_rng(42)
    totals = grouped[rng.integers(len(grouped), size=(2000,len(grouped)))].sum(axis=1)
    return {"examples":len(value), "actors":len(grouped), "ties":int(tie.sum()),
            "wins":int((value==1).sum()), "weighted_accuracy":float(value.mean()),
            "cluster_interval":np.quantile(totals[:,0]/totals[:,1],[.025,.975]).tolist(),
            "examples_with_either_path":int((pairs.observed_paths.gt(0) | pairs.alternative_paths.gt(0)).sum())}


def evaluate(month):
    block = "august" if month == "july" else "november"
    prefix = f"{month}_{block}"
    cases = pd.read_csv(OUT/f"{prefix}_labeled_ranks.csv", index_col="event_idx")
    composition = pd.read_csv(OUT/f"{prefix}_composition_label_ranks.csv", index_col="event_idx")
    assert cases.index.equals(composition.index)
    cases = cases.join(composition[["composition_5","composition_10"]])
    arms = ("original","history","allocation","joint","original_clock","history_clock","composition")
    deep = cases[[f"{arm}_{step}" for arm in arms for step in (5,10)]].min(axis=1).gt(500)
    coverage = pd.read_parquet(OUT/f"{month}_third_party_coverage.parquet").set_index("event_idx")
    choices = pd.read_parquet(OUT/f"{month}_third_party_choices.parquet")
    results = {"choices":{}, "coverage":{}}
    for name, pairs in choices.groupby("graph"):
        results["choices"][name] = {k:choice_summary(pairs.loc[mask]) for k,mask in
                                    (("first",pairs.first_tie),("familiar",~pairs.first_tie))}
        for group, mask in (("first", pairs.first_tie), ("familiar", ~pairs.first_tie)):
            subset = pairs.loc[mask]
            degree_diff = subset.observed_degree - subset.alternative_degree
            record = results["choices"][name][group]
            record["less_shared_destination_accuracy"] = float(
                (degree_diff.lt(0).astype(float) + .5*degree_diff.eq(0)).mean())
            same_degree = subset.loc[degree_diff.eq(0)]
            if len(same_degree):
                record["same_degree_path_comparison"] = choice_summary(same_degree)
        graph = coverage.loc[coverage.graph.eq(name)]
        assert graph.index.is_unique and cases.index.isin(graph.index).all()
        results["coverage"][name] = {}
        for subset, ids in (("background",graph.index.difference(cases.index)),("labeled",cases.index),
                            ("deeper_than_500",cases.index[deep])):
            frame = graph.loc[ids]
            results["coverage"][name][subset] = {
                "n":len(frame),"third_party_path":int(frame.paths.gt(0).sum()),
                "new_second_hop_node":int(frame.new_node.sum()),"isolated_pair":int(frame.isolated.sum())}
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("month",choices=("july","october"))
    parser.add_argument("root",type=Path)
    args = parser.parse_args()
    start = perf_counter()
    measure(args.month,args.root)
    result = evaluate(args.month)
    result["elapsed_seconds"] = perf_counter()-start
    save(RECORD/f"{args.month}_third_party_support.json",result)

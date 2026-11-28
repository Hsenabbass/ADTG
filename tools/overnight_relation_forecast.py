"""Fit ordinary variation of relation counts for actors and pairs, then score past-only changes."""
from argparse import ArgumentParser
import json
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import expit

from src.models.relation_forecast import Postings, SCOPES, previous_counts, proportions, upper_surprise, weekly_cells, fit_counts
from src.data.loaders import load_events
from src.data.pipeline import sha256
from tools.compare_partner_allocation import block_labels, budget_results
from tools.overnight_review import read
from tools.overnight_study import PREPARED, OUT, RECORD


def run(origin, size):
    t0 = perf_counter()
    stream = load_events(PREPARED, "train")
    first, stop, end = read(RECORD / "split_lock.json")[f"overnight_{origin}_{size}k"]["offsets"]
    train = stream.iloc[first:stop]
    target = stream.iloc[stop:end].set_index("event_idx")
    history = pd.concat([load_events(PREPARED, "warmup"), stream.iloc[:end]], ignore_index=True)
    categories = sorted(train.relation_id.unique())
    postings = Postings(history, categories)
    # Hold one prior category for any previously unobserved relation.
    pop_count = [int((train.relation_id == v).sum()) for v in categories] + [0]
    population = (np.array(pop_count)+.5) / (len(train)+len(pop_count)*.5)
    col = pd.Index(categories).get_indexer(target.relation_id)
    col = np.where(col >= 0, col, len(categories))
    loc = np.arange(len(target)), col
    table = target[["timestamp", "relation_id", "action_id"]].copy()
    table["day"] = table.timestamp.dt.normalize()
    models = {}
    for name, keys in (("actor",SCOPES[0]), ("pair",SCOPES[2])):
        cells, counts = weekly_cells(train, keys, categories)
        params = fit_counts(previous_counts(postings, cells, keys), counts, population)
        old = previous_counts(postings, target, keys)
        q = proportions(params, old, population)[loc]
        kappa = np.exp(params[1])
        recent = postings.counts(target, keys, 7, 0)
        n = recent.sum(axis=1)
        k = recent[loc]
        pred = (k + kappa*q) / (n + kappa)
        table[f"{name}_ordinary_10"] = -np.log(q)
        table[f"{name}_increase_10"] = np.log(pred/q)
        table[f"{name}_tail_10"] = upper_surprise(q, kappa, k, n)
        info = dict(cells=len(cells), training_events=int(counts.sum()), endpoint_prior_weight=float(np.exp(params[0])),
                    kappa=float(kappa), validation_nll_old=float(-np.log(q).mean()),
                    validation_nll_with_recent=float(-np.log(pred).mean()))
        if len(params)==4:
            info.update(pair_prior_weight=float(np.exp(params[2])), actor_weight=float(expit(params[3])))
        models[name] = info
    elapsed = perf_counter()-t0
    base = OUT / "runs" / f"f{origin}_{size}_base_s42"
    job, = [j for j in read(base/"summary.json")["jobs"].values() if j["stage"] == "score" and j["step"] == 10]
    path = base / job["attempt"] / "predictions.parquet"
    assert sha256(path) == job["artifacts"][path.name]
    pred = pd.read_parquet(path).set_index("event_idx").score
    assert pred.index.equals(table.index)
    table["base_10"] = pred
    table.to_parquet(OUT / f"forecast_f{origin}_{size}.parquet")
    table = table.join(block_labels(PREPARED, table.index))
    results = {name[:-3]:budget_results(table, name[:-3], "base", 10)
               for name in table.columns if name.endswith("_10")}
    primary = results["pair_tail"]["100"]["gained_ids"]
    extra_incidents = sorted(set().union(*table.loc[primary, "incident_ids"]))
    report = dict(origin=origin, train=len(train), scored=len(target), fit_and_score_seconds=elapsed,
                  models=models, results=results, incremental_incidents_at_100=extra_incidents)
    (RECORD/f"forecast_f{origin}_{size}.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--origins", type=int, nargs="+", default=[1,2,3])
    p.add_argument("--size", type=int, default=200)
    args = p.parse_args()
    for origin in args.origins:
        run(origin, args.size)

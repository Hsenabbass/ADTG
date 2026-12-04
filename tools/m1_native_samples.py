"""Rebuild the four frozen M1 development samples and their matched TGN inputs."""

import hashlib
import json
from pathlib import Path
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score

from file_context import DAY, digest, sha256
from file_context_baselines import selected_queue
import matched_r_training as tgn
import three_relation_study as study
from typed_evidence import Query
import run_m1_spedia as spedia

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "manifests/m1-native-development-v1.json"
CERT = Path("local_data/m1-development-v1")
SPEDIA = Path("Data/SPEDIA/v2/logs_SPEDIA_annotated_en.csv")


def read(path):
    return json.loads(path.read_text())


def native_contract(dataset):
    return read(MANIFEST)[dataset]


def require_sample(sample, expected):
    if sample.contract() != expected:
        raise ValueError(f"{sample.dataset} sample differs from the frozen split")


def columns_digest(columns):
    values = json.dumps(columns, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(values.encode()).hexdigest()


@dataclass
class Sample:
    dataset: str
    events: tuple
    fields: np.ndarray
    query: Query
    index: object
    nodes: int
    first: int
    stop: int
    test: int
    time_scale: int
    order: np.ndarray
    gold: object
    source: dict
    native: object = None

    @property
    def end(self):
        return len(self.events[0])

    @property
    def shape(self):
        return (self.nodes, len(self.index.names), tgn.HIDDEN)

    @property
    def actions(self):
        return self.source["actions"]

    def contract(self):
        return {**self.source, "warmup": self.first, "fit": self.stop - self.first,
                "validation": self.test - self.stop, "evaluation": self.end - self.test,
                "total": self.end, "time_scale": self.time_scale, "seed": tgn.SEED,
                "epochs": study.EPOCHS, "R_weight": tgn.R_WEIGHT,
                "relations": list(self.index.names),
                "relations_fit": np.bincount(self.events[1][self.first:self.stop], minlength=len(self.index.names)).tolist(),
                "relations_evaluation": np.bincount(self.events[1][self.test:], minlength=len(self.index.names)).tolist(),
                "split_sha256": digest(*self.events[:-1], self.order)}


def cert_sample():
    from run_m1_baselines import load_fold, read_export
    from run_m1_tgn import prepare_adtg_observations
    from file_context import ACTIONS

    record = read(CERT / "manifest.json")["pairs"]["october"]
    obs, time, _, stop = load_fold(CERT, record)
    first = int(np.searchsorted(time, time[stop - 200_000], side="left"))
    begin = int(np.searchsorted(time, time[first - 38_000], side="left"))
    obs, time = obs.iloc[begin:].reset_index(drop=True), time[begin:]
    index, events, query, fields, order = prepare_adtg_observations(obs, time)
    stop -= begin
    target = obs.iloc[stop:]

    def gold(scores):
        from file_context_baselines import metric_slice
        from collections import defaultdict
        labels = read_export(CERT, record["validation"]["labels"], dtype=str)
        joined = labels.merge(target[["relation", "id"]].assign(row=np.arange(len(target))),
                              on=["relation", "id"], validate="many_to_one")
        membership = defaultdict(set)
        for row, case in joined[["row", "case_id"]].itertuples(index=False, name=None):
            membership[row].add(case)
        flags = np.zeros(len(target), dtype=bool)
        flags[list(membership)] = True
        assert flags.sum() == 81 and len(set(joined.case_id)) == 9
        days = target.timestamp.to_numpy() // DAY
        keys = target.relation.str.cat(target.id, sep=":").to_numpy()
        queue = selected_queue(scores, days, keys, 50)
        result = metric_slice(np.ones(len(flags), dtype=bool), scores, flags, membership, queue)
        result.pop("detected_cases")
        result["auroc"] = float(roc_auc_score(flags, scores))
        result["hits_by_relation"] = {name: int(flags[queue[target.relation.to_numpy()[queue] == name]].sum())
                                      for name in index.names}
        return result

    return Sample("cert", events, fields, query, index, index.users + index.hosts, first - begin,
                  stop, stop, 1, order, gold, {"actions": len(ACTIONS), "fold": "october",
                  "first_source_time": int(time[0]), "last_source_time": int(time[-1]),
                  "original_manifest": sha256(CERT / "manifest.json")})


def spedia_sample():
    if sha256(SPEDIA) != spedia.SOURCE_SHA256:
        raise ValueError("SPEDIA source checksum changed")
    obs, actions, _ = spedia.load_observations(SPEDIA)
    index, events, query, fields, _, shape, _, order = spedia.prepare_events(obs, actions)
    target = obs.iloc[spedia.VAL_STOP:]
    seen = target.pc.isin(obs.pc.iloc[:spedia.FIT_STOP]).to_numpy()

    def gold(scores):
        labels = spedia.labels_for(SPEDIA, target.id)
        return {"auroc": float(roc_auc_score(labels, scores)),
                "average_precision": float(average_precision_score(labels, scores)),
                "seen_auroc": float(roc_auc_score(labels[seen], scores[seen])),
                "seen_average_precision": float(average_precision_score(labels[seen], scores[seen])),
                "positives": int(labels.sum()), "seen_positives": int(labels[seen].sum()),
                "seen_events": int(seen.sum()), "events": len(labels)}

    return Sample("spedia", events, fields, query, index, shape[0], 0, spedia.FIT_STOP, spedia.VAL_STOP,
                  1, order, gold, {"actions": len(actions), "source_sha256": spedia.SOURCE_SHA256})


def shared_sample(dataset):
    from run_m1_theia import Observations, TEST, DATA, metrics as theia_metrics, load_data
    from run_m1_atlas import DATA as ATLAS, read_export, atlas_metrics
    from m1_theia_evidence import focal, relation_history

    if dataset == "theia":
        data, labels = load_data(DATA)
        time = data.time
        test = TEST
        first = int(np.searchsorted(time, time[test - 114_000]))
        begin = int(np.searchsorted(time, time[first - 29_000]))
        end = int(np.searchsorted(time, time[test + 150_000 - 1], side="right"))
        source = {"edge_sha256": sha256(DATA / "edges.csv"), "node_sha256": sha256(DATA / "attributed_nodes.csv")}
    else:
        data, old_split, labels, _, hashes = read_export(ATLAS)
        time = data.time
        end = len(time)
        # The July 20 partition and the end of July 19 retain multiple annotated scenarios.
        test = int(np.searchsorted(time, time[old_split.boundaries[2] + 585_000]))
        first = int(np.searchsorted(time, time[test - 99_000]))
        begin = int(np.searchsorted(time, time[first - 28_000]))
        source = {"dataset_sha256": hashes, "original_test_start": old_split.boundaries[2]}
    period = slice(begin, end)
    used, ids = np.unique(np.r_[data.source[period], data.target[period]], return_inverse=True)
    n = end - begin
    relations, rel = np.unique(data.relation[period], return_inverse=True)
    native = Observations(data.time[period].copy(), ids[:n], ids[n:], rel, data.node_types[used],
                          tuple(data.relation_names[i] for i in relations))
    events = (native.time, rel, rel, native.source, native.target, np.arange(n))

    if dataset == "theia":
        flags = labels[test:end].copy()
        source["fitting_labeled_events"] = int(labels[first:test].sum())

        def gold(scores):
            return theia_metrics(flags, scores, native.time[test - begin:])
    else:
        observed_test = np.unique(np.r_[data.source[test:end], data.target[test:end]])
        observed_fit = np.unique(np.r_[data.source[begin:test], data.target[begin:test]])
        new_labels = {case: set(np.searchsorted(used, list(matched)))
                      for case, ids in labels.items() if (matched := ids.intersection(observed_test))}
        source["labeled_processes_also_in_prefix"] = len(set.union(*labels.values()).intersection(observed_fit))

        def gold(scores):
            return atlas_metrics(native, test - begin, new_labels, scores)
    query = Query(native.time, native.source, native.target)
    index = SimpleNamespace(names=native.relation_names, users=0, hosts=native.nodes,
                            node_types=native.node_types,
                            relations={name: relation_history(native, i, n)
                                       for i, name in enumerate(native.relation_names)})
    source.update(actions=len(index.names), source_rows=[begin, first, test, end])
    return Sample(dataset, events, focal(native.time, rel, len(index.names)), query, index, native.nodes,
                  first - begin, test - begin, test - begin, 1000, np.arange(n), gold, source, native)


def new_sample(dataset):
    sample = {"cert": cert_sample, "spedia": spedia_sample}.get(dataset)
    sample = sample() if sample else shared_sample(dataset)
    if not 0 <= sample.first < sample.stop <= sample.test < sample.end <= 300_000:
        raise ValueError("Sample size or split invalid")
    for row in (sample.first, sample.stop, sample.test):
        if row > 0 and sample.events[0][row - 1] >= sample.events[0][row]:
            raise ValueError("A split cut a simultaneous group")
    return sample


def original_plan(sample):
    if sample.native is None:
        return study.make_plan(sample.index, sample.events, sample.query, sample.fields, sample.first, sample.stop)
    from m1_theia_tgn import typed_structural

    fit = sample.query.take(slice(sample.first, sample.stop))
    rel = sample.events[1][sample.first:sample.stop]
    ends = tgn.endpoint_matrix(sample.index, fit)
    ordinary, donors = ends.copy(), ends.copy()
    valid, swap = np.zeros(len(rel), dtype=bool), np.full(len(rel), -1, dtype=np.int64)
    rng = np.random.default_rng(tgn.SEED)
    audit = {}
    for i, (name, layer) in enumerate(sample.index.relations.items()):
        rows = np.flatnonzero(rel == i)
        q = fit.take(rows)
        if len(rows):
            a, b = (typed_structural(layer, q, sample.index.node_types, side) for side in (0, 1))
            choose_b = (a < 0) | ((b >= 0) & (rng.integers(0, 2, len(rows)) == 1))
            prior = np.where(choose_b, b, a)
            picked = prior[prior >= 0]
            selected = rows[prior >= 0]
            ordinary[selected] = np.column_stack((layer.user[picked], layer.computer[picked]))
            valid[selected] = True
            for start in range(0, len(rows), 4096):
                ids = rows[start:start + 4096]
                k, u, v, _ = study.cross_alternative(sample.index, i, fit.take(ids), valid[ids], rng)
                swap[ids], donors[ids, 0], donors[ids, 1] = k, u, v
        audit[str(name)] = {"targets": len(rows), "ordinary": int(valid[rows].sum()),
                            "r": int((swap[rows] >= 0).sum())}
    assert np.all((swap < 0) | (valid & (swap != rel)))
    ex = tgn.Examples(torch.from_numpy(sample.fields[sample.first:sample.stop]), (), ordinary)
    return tgn.TrainingPlan(ex, valid, donors, swap, (), audit)


def tapes(sample, plan):
    if sample.native is None:
        rows = sample.events[-1]
        args = (*sample.shape[:2], sample.actions, sample.first)
        training = tgn.tape((*sample.events[:-1], np.where(rows < sample.first, -1, rows)),
                            (0, sample.first, sample.stop), *args, plan)
        scoring = tgn.tape((*sample.events[:-1], np.where(rows < sample.stop, -1, rows)),
                           (0, sample.first, sample.stop, sample.test, sample.end), *args, None)
        return training, scoring
    from m1_theia_tgn import blocks

    def tape(cuts, scoring):
        last = np.full(sample.nodes * len(sample.index.names), -1, dtype=np.int64)
        return [[b for b, _ in blocks(sample.native, lo, hi, lo if scoring and lo >= sample.stop else
                                      sample.first if not scoring and j == 1 else hi,
                                      last, plan if not scoring and j == 1 else None)]
                for j, (lo, hi) in enumerate(zip(cuts[:-1], cuts[1:], strict=True))]
    return tape((0, sample.first, sample.stop), False), tape((0, sample.first, sample.stop, sample.test, sample.end), True)

def export_scores(sample, scores):
    out = np.empty_like(scores)
    out[sample.order[sample.test:] - sample.test] = scores
    return out


def metrics(sample, scores):
    result = sample.gold(scores)
    if sample.dataset == "spedia":
        frame, _, _ = spedia.load_observations(SPEDIA)
        test = frame.iloc[sample.test:]
        flags = spedia.labels_for(SPEDIA, test.id)
        queue = selected_queue(scores, test.time.to_numpy() // DAY, test.id.to_numpy(), 50)
        result.update(event_hits=int(flags[queue].sum()), alerts=len(queue))
    return result

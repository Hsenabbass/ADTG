"""Bounded THEIA observations and the existing type-preserving contrast policy."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

import matched_r_training as tgn
from m1_theia_evidence import BATCH, MILLISECONDS, focal, relation_history
from m1_theia_tgn import typed_structural
from m2_donor_activity import ActivityMatch
import m2_forest_sampler as sampler
from run_m1_theia import DAY, END, TEST, Observations, metrics
from run_m2_adaptive_sampler import THEIA_BEFORE, THEIA_TEST, THEIA_WARMUP, edge_cut, execute, paired_plans, survey_guidance
import three_relation_study as study
from typed_evidence import Query
from sklearn.ensemble import IsolationForest
from file_context import sha256


EDGE_SHA256 = "29b2e69de82d3087283bf90cd97086211532e932f0f13286ca2e240111643fd1"
NODE_SHA256 = "52c65fcd1351bae800a1bcd7ce49fb51b00e54c1096c521bc875b455365c70ad"


@dataclass(frozen=True)
class SharedIndex:
    names: tuple[int, ...]
    relations: dict
    node_types: np.ndarray
    users: int = 0  # A common namespace has no target-role offset.


@dataclass(frozen=True)
class SharedExamples:
    first: int
    clock_marks: torch.Tensor
    histories: tuple
    warmup_means: tuple = ()

    def read(self, rows):
        local = rows - self.first
        return self.clock_marks[local], tuple(values[local] for values in self.histories)


def load_window(root):
    edge_path, node_path = root / "edges.csv", root / "attributed_nodes.csv"
    if sha256(edge_path) != EDGE_SHA256 or sha256(node_path) != NODE_SHA256:
        raise ValueError("Expected the pinned THEIA E3 export")
    metadata = pd.read_csv(edge_path, usecols=["src", "dst", "syscall", "time"],
                           dtype={"src": np.int32, "dst": np.int32, "syscall": np.int8})
    raw_time = metadata["time"].to_numpy()
    if not np.isfinite(raw_time).all():
        raise ValueError("The pinned THEIA stream contains an invalid clock value")
    time = raw_time.astype(np.int64)  # M1 uses whole milliseconds from the exported source clock.
    if len(time) != END or np.any(np.diff(time) < 0) or time[TEST - 1] >= time[TEST]:
        raise ValueError("The published THEIA test boundary or event order changed")
    start = edge_cut(time, TEST - THEIA_BEFORE)
    first = edge_cut(time, start + THEIA_WARMUP) - start
    end = edge_cut(time, TEST + THEIA_TEST - 1, "right")
    rows = metadata.iloc[start:end]
    seen = np.unique(np.r_[rows["src"], rows["dst"]])
    source = np.searchsorted(seen, rows["src"])
    target = np.searchsorted(seen, rows["dst"])
    node_types = pd.read_csv(node_path, usecols=["type"], dtype=np.int8)["type"].to_numpy()
    kinds, relation = np.unique(rows["syscall"], return_inverse=True)
    data = Observations(time[start:end].copy(), source, target, relation.astype(np.int64),
                        node_types[seen], tuple(map(int, kinds)))
    return data, first, TEST - start, start, end


def build_examples(index, events, query, first, *, include_warmup_means=False):
    rows = query.take(slice(first, None))
    hist = []
    means = []
    for history in index.relations.values():
        matrix = np.empty((len(rows.time), len(history.fields)), dtype=np.float32)
        for offset in range(0, len(matrix), BATCH):
            section = slice(offset, offset + BATCH)
            matrix[section] = history.summarize(rows.take(section)).values
        hist.append(torch.from_numpy(matrix))
        if include_warmup_means and first:
            prefix = query.take(slice(0, first))
            values = history.summarize(prefix).values
            means.append(torch.tensor(values, dtype=torch.float32).mean(dim=0))
    return SharedExamples(first, torch.from_numpy(focal(events[0][first:], events[1][first:], len(index.names))),
                          tuple(hist), tuple(means))


def warmup_forests(index, events, query, first):
    output = []
    for i, (name, history) in enumerate(index.relations.items()):
        columns = np.array([j for j, field in enumerate(history.fields) if field.dimension != "support"])
        non_focal = np.flatnonzero(events[1][:first] != i)
        supported = non_focal[history.activity(query.take(non_focal)).sum(axis=1) > 0]
        if len(supported) < 2:
            output.append(None)
            continue
        features = history.summarize(query.take(supported)).values[:, columns]
        model = IsolationForest(n_estimators=sampler.TREES, max_samples=min(sampler.SAMPLES_PER_TREE, len(supported)),
                                random_state=study.SEED, n_jobs=1)
        model.fit(features)
        output.append(sampler.RarityReference(name, columns, features, model))
    return output


def shared_plan(index, events, query, genuine, first, stop, observer):
    """Use M1's typed endpoint replacement and R proposal order for shared namespaces."""
    rng = np.random.default_rng(study.SEED)
    fit = query.take(slice(first, stop))
    relations = events[1][first:stop]
    ordinary = tgn.endpoint_matrix(index, fit)
    donors = ordinary.copy()
    valid = np.zeros(len(relations), dtype=bool)
    replaced = np.full(len(relations), -1, dtype=np.int64)
    counts = {}
    for i, (name, layer) in enumerate(index.relations.items()):
        rows = np.flatnonzero(relations == i)
        q = fit.take(rows)
        a, b = (typed_structural(layer, q, index.node_types, role) for role in (0, 1))
        choose_b = (a < 0) | ((b >= 0) & (rng.integers(0, 2, len(rows)) == 1))
        preceding = np.where(choose_b, b, a)
        take = preceding >= 0
        chosen = preceding[take]
        ordinary[rows[take]] = np.column_stack((layer.user[chosen], layer.computer[chosen]))
        if np.any(layer.time[chosen] >= q.time[take]):
            raise ValueError("A typed ordinary contrast used tied or future evidence")
        valid[rows[take]] = True
        assigned = np.zeros(len(index.names), dtype=int)
        for offset in range(0, len(rows), 4096):
            batch = rows[offset:offset + 4096]
            rel, u, v, requested = study.cross_alternative(index, i, fit.take(batch), valid[batch], rng,
                                                           observe_matches=observer, target_rows=batch)
            replaced[batch] = rel
            donors[batch] = np.column_stack((u, v))
            assigned += np.bincount(requested, minlength=len(index.names))
        counts[name] = {"r_assigned": dict(zip(index.names, map(int, assigned), strict=True))}
        print(f"THEIA operation {name}: {len(rows):,} targets, "
              f"{int((replaced[rows] >= 0).sum()):,} R proposals admitted", flush=True)
    if np.any((replaced >= 0) & (~valid | (replaced == relations))):
        raise ValueError("R needs an ordinary pair and one other relation")
    alternate = Query(fit.time, ordinary[:, 0], ordinary[:, 1])
    fit_rows = np.flatnonzero(valid)
    histories = []
    for i, layer in enumerate(index.relations.values()):
        tensor = genuine.histories[i][:stop-first].clone()
        for offset in range(0, len(fit_rows), BATCH):
            rows = fit_rows[offset:offset + BATCH]
            tensor[rows] = torch.from_numpy(layer.summarize(alternate.take(rows)).values)
        histories.append(tensor)
    examples = tgn.Examples(genuine.clock_marks[:stop-first], tuple(histories), ordinary)
    return tgn.TrainingPlan(examples, valid, donors, replaced, (), counts)


def theia_case(root, output, *, run=execute, include_warmup_means=False):
    data, first, stop, source_start, source_end = load_window(root)
    final = len(data.time)
    events = data.time, data.relation, data.relation, data.source, data.target, np.arange(final)
    query = Query(data.time, data.source, data.target)
    index = SharedIndex(data.relation_names, {name: relation_history(data, i, final)
                                            for i, name in enumerate(data.relation_names)}, data.node_types)
    shape = data.nodes, len(index.names), tgn.HIDDEN
    genuine = build_examples(index, events, query, first, include_warmup_means=include_warmup_means)
    references = warmup_forests(index, events, query, first)
    # Derive a native-clock duration from warmup only when a day exceeds this window's scale.
    half_warmup = max(1, int(data.time[first] - data.time[0]) // 2)
    window = min(DAY, 1 << (half_warmup.bit_length() - 1))
    descriptor = ActivityMatch(int(data.time[0]), window)
    guide = survey_guidance(index, events, query, genuine, first, stop, first, references, activity=descriptor)
    plan = shared_plan(index, events, query, genuine, first, stop, guide.observe)
    plans, audit = paired_plans(guide, plan, events, query, first, stop, compact=True)
    cuts = (0, first, stop, final)
    dataset = {"name": "THEIA E3", "edge_sha256": EDGE_SHA256, "node_sha256": NODE_SHA256,
               "source_row_range": [source_start, source_end], "original_test_start_row": TEST,
               "native_time_scale": MILLISECONDS, "operation_codes": data.relation_names,
               "prior_exposure": "The bounded test is the first part of the previously evaluated M1 test; "
                                 "the bounded fitting prefix was in the M1 validation period"}

    def evaluate(scores):
        labels = pd.read_csv(root / "edges.csv", usecols=["malicious"], dtype=bool)["malicious"].to_numpy()
        y = labels[TEST:source_end]
        if not 0 < y.sum() < len(y):
            raise ValueError("The predeclared bounded THEIA test needs both event classes")
        return {arm: {"events": len(y), **metrics(y, values, data.time[stop:])}
                for arm, values in scores.items()}

    n_actions = len(index.names)
    # Training consumes the frozen contrast tensors and replay plans. The historical lookup
    # indices and fitted proposal forests can be released before the first optimizer step.
    del guide, references, index, query, plan
    run(output, dataset, genuine, events, shape, n_actions, cuts, plans, audit, events[-1], evaluate,
        time_scale=MILLISECONDS, activity_window=window)

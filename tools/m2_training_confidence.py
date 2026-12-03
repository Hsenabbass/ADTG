"""Measure the support for a proposed contrast using only the event's causal M2.1 references."""

from dataclasses import dataclass
from math import prod

import numpy as np
import torch
from torch.nn import functional as F

from audit_m2_sampler_preprocessing import rank_in_history
from m2_preprocessing import Columns, Mark, MarkHistory, PRIOR_STRENGTH
from typed_evidence import Query


@dataclass
class Confidence:
    ordinary: np.ndarray
    cross: np.ndarray
    audit: dict


def summarize_weights(weights, supported):
    active = weights[supported]
    return dict(rows=len(weights), supported=len(active), raised=int((weights > 1).sum()),
                lowered=int((weights < 1).sum()), neutral=int((weights == 1).sum()),
                mean=float(weights.mean()) if len(weights) else None,
                supported_quantiles=np.quantile(active, [.1, .5, .9]).tolist() if len(active) else [])


def mark_confidence(pipeline, query, relation, actual, altered, eligible, *, references=None):
    total = np.zeros(len(relation))
    count = np.zeros(len(relation), dtype=np.int64)
    details = {}
    active_references = pipeline.marks if references is None else references
    for ref in active_references:
        mark = ref.mark
        if not mark.categories:
            continue
        i = pipeline.names.index(mark.relation)
        a, b = actual[mark.name], altered[mark.name]
        rows = np.flatnonzero(eligible & (relation == i) & np.isin(a, mark.categories)
                              & np.isin(b, mark.categories) & (a != b))
        supported = np.zeros(len(rows), dtype=bool)
        differences = np.zeros(len(rows))
        for first in range(0, len(rows), 4096):
            select = slice(first, first + 4096)
            idx = rows[select]
            now = query.take(idx)
            keys = pipeline.keys(now)
            probabilities = []
            tag = f"{mark.relation}/{mark.name}"
            for values in (a[idx], b[idx]):
                columns = Columns()
                ref.categorical(keys, now.time, values, tag, np.ones(len(idx), bool), columns)
                fields = dict(zip(columns.names, columns.values, strict=True))
                probabilities.append(fields[f"{tag}/pair/surprisal"])
            _, n = ref.indices[2].counts(keys[2], now.time)
            valid = (n > 0) & np.isfinite(probabilities).all(axis=0)
            delta = probabilities[1] - probabilities[0]
            differences[select] = np.where(valid, n/(n+PRIOR_STRENGTH) * np.tanh(delta/2), 0)
            supported[select] = valid
        total[rows] += differences
        count[rows[supported]] += 1
        details[f"{mark.relation}/{mark.name}"] = summarize_weights(1 + .5*differences, supported)
    weights = (1 + .5 * total / np.maximum(count, 1)).astype(np.float32)
    return weights, count > 0, details


def signature_codes(marks, values):
    """Encode a complete categorical tuple in the declared schema, with NaN for missing fields."""
    size = len(values[marks[0].name])
    codes = np.zeros(size, dtype=np.int64)
    complete = np.ones(size, dtype=bool)
    for mark in marks:
        vocabulary = np.sort(np.asarray(mark.categories))
        current = np.asarray(values[mark.name])
        position = np.searchsorted(vocabulary, current)
        matches = (position < len(vocabulary)) & (vocabulary[np.minimum(position,len(vocabulary)-1)] == current)
        complete &= matches
        codes = codes * len(vocabulary) + np.where(matches,position,0)
    return np.where(complete,codes,np.nan)


def joint_mark_confidence(pipeline, query, relation, actual, altered, eligible, fallback):
    """Estimate a whole signature where the finite joint schema and prior complete pair history support it."""
    weights = fallback.copy()
    audit = {}
    for i, name in enumerate(pipeline.names):
        marks = [ref.mark for ref in pipeline.marks if ref.mark.relation == name and ref.mark.categories]
        cardinality = prod(len(mark.categories) for mark in marks)
        rows = np.flatnonzero((relation == i) & eligible)
        item = audit[name] = dict(fields=[m.name for m in marks], cardinality=cardinality, eligible=len(rows),
                                  supported=0, changed_weight=0)
        if len(marks)<2 or cardinality>256 or not len(rows):
            continue
        history = signature_codes(marks,{m.name:m.values for m in marks})
        field = Mark("signature", name, history, tuple(range(cardinality)))
        reference = MarkHistory(field,pipeline.records[name],pipeline)
        a = signature_codes(marks,{m.name:actual[m.name][rows] for m in marks})
        b = signature_codes(marks,{m.name:altered[m.name][rows] for m in marks})
        proposed, supported, _ = mark_confidence(pipeline,query.take(rows),relation[rows],{"signature":a},
                {"signature":b},np.ones(len(rows),bool),references=(reference,))
        target = rows[supported]
        weights[target] = proposed[supported]
        item.update(supported=len(target), changed_weight=int(np.count_nonzero(weights[target]!=fallback[target])),
            direction_reversed=int(np.sum((weights[target]-1)*(fallback[target]-1)<0)),
            mean_absolute_change=float(np.abs(weights[target]-fallback[target]).mean()) if len(target) else None)
    return weights, audit


def timing_confidence(pipeline, query, donors, relation, selected):
    weights = np.ones(len(relation), dtype=np.float32)
    supported = np.zeros(len(relation), dtype=bool)
    for i, focal in enumerate(pipeline.names):
        for j, other in enumerate(pipeline.names):
            if i == j:
                continue
            rows = np.flatnonzero((relation == i) & (selected == j))
            alignment, lags = pipeline.alignments[focal, other]
            previous = pipeline.layers[other].instants[2]
            for first in range(0, len(rows), 4096):
                idx = rows[first:first+4096]
                now = query.take(idx)
                key = pipeline.keys(now)[2]
                samples = alignment.recent_values(key, now.time, lags)
                ranks = []
                usable = np.ones(len(idx), dtype=bool)
                for pair_key in (key, pipeline.keys(donors.take(idx))[2]):
                    last, known = previous.recent_times(pair_key, now.time, 1)
                    age = np.log1p(np.where(known[:, 0], now.time-last[:, 0], 0) / pipeline.settings.ticks_per_second)
                    rank, calibrated = rank_in_history(age, samples)
                    ranks.append(rank)
                    usable &= known[:, 0] & calibrated
                # Positive difference means that the donor lag is further into a reference tail.
                difference = np.abs(ranks[1]-.5) - np.abs(ranks[0]-.5)
                weights[idx] += np.where(usable, difference, 0)
                supported[idx] = usable
    return weights, supported


def contrast_confidence(pipeline, query, relation, genuine, plan, first, stop, decode_marks, host_offset):
    q = query.take(slice(first, stop))
    relations = relation[first:stop]
    same = np.all(genuine.endpoints[first:stop] == plan.ordinary.endpoints, axis=1)
    mark_rows = same & plan.ordinary_valid
    ordinary, ordinary_support, details = mark_confidence(
        pipeline, q, relations, decode_marks(genuine.clock_marks[first:stop].numpy()),
        decode_marks(plan.ordinary.clock_marks.numpy()), mark_rows)
    donors = Query(q.time, plan.r_endpoints[:, 0], plan.r_endpoints[:, 1] - host_offset)
    cross, r_support = timing_confidence(pipeline, q, donors, relations, plan.r_relation)
    audit = {"categorical_fields": details, "by_relation": {}}
    for i, name in enumerate(pipeline.names):
        focal = relations == i
        row = {}
        for kind, subset in (("mark", mark_rows), ("endpoint", ~same & plan.ordinary_valid)):
            subset = focal & subset
            row[kind] = summarize_weights(ordinary[subset], ordinary_support[subset])
        for j, other in enumerate(pipeline.names):
            if i != j:
                subset = focal & (plan.r_relation == j)
                row[f"R-{other}"] = summarize_weights(cross[subset], r_support[subset])
        audit["by_relation"][name] = row
    if not all(np.all(np.isfinite(w) & (w >= .5) & (w <= 1.5)) for w in (ordinary, cross)):
        raise ValueError("Confidence outside declared bounds")
    return Confidence(ordinary, cross, audit)


def weighted_penalty(pairs):
    if not pairs:
        return None, 0, 0
    p, n, w = (torch.cat(x) for x in zip(*pairs, strict=True))
    loss = F.softplus(-p) + F.softplus(n)
    return (w * loss).sum() / w.sum(), len(p), int((p > n).sum())


def within_relation_penalty(pairs):
    """Preserve unit rows and the total ordinary loss weight of each active focal relation."""
    if not pairs:
        return None, 0, 0
    p, n, weight, relation = (torch.cat(x) for x in zip(*pairs, strict=True))
    active = weight != 1
    loss = F.softplus(-p) + F.softplus(n)
    if active.any():
        groups = relation[active]
        count = torch.bincount(groups)
        mass = weight.new_zeros(len(count)).index_add(0, groups, weight[active])
        normalized = torch.ones_like(weight)
        normalized[active] = weight[active] * (count[groups] / mass[groups])
        loss = normalized * loss
    return loss.mean(), len(p), int((p > n).sum())

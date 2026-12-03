#!/usr/bin/env python3
"""Use genuine cross-relation history to propose sparse exchanges on frozen rankings."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F

from file_context import DAY, sha256
from file_context_baselines import dump, selected_queue
from run_m1_baselines import read_export
from run_m1_guarded_r import BUDGET, MODELS, ROOT, labels_and_observations, read
import run_m1_spedia as spedia

SEED = 42
EPOCHS = 8
BATCH = 2048
CLOSE_SLOTS = 5
LOG_RATIO = np.log(2)
MIN_TYPE_ROWS = 30


@dataclass
class HistoryFeatures:
    own: torch.Tensor
    extra: torch.Tensor
    previous_type: torch.Tensor
    other_age: torch.Tensor
    support: np.ndarray

    def take(self, rows):
        return tuple(x[rows] for x in (self.own, self.extra, self.previous_type, self.other_age))


def history_features(sample):
    n, n_types = sample.end, len(sample.index.names)
    clock = sample.events[0]
    count = np.zeros((n, n_types, 3), dtype=np.int32)
    last = np.full((n, n_types, 3), -1, dtype=np.int64)
    for relation, layer in enumerate(sample.index.relations.values()):
        for scope, (key, history) in enumerate(zip(layer.keys(sample.query), layer.scopes, strict=True)):
            first, stop = history.bounds(key, clock)
            count[:, relation, scope] = stop - first
            known = stop > first
            if known.any():
                last[known, relation, scope] = layer.time[history.rows[stop[known] - 1]]
    if np.any((last >= 0) & (last >= clock[:, None, None])):
        raise ValueError("History included an observation that did not precede the event")
    own = np.empty((n, n_types, 11), dtype=np.float32)
    own[:, :, :3] = np.log1p(count) / 12
    own[:, :, 3:6] = np.where(last >= 0, np.log1p((clock[:, None, None] - last) / sample.time_scale) / 16, 0)
    own[:, :, 6:9] = last >= 0
    own[:, :, 9:] = sample.fields[:, None, :2]

    others = count.sum(axis=1, keepdims=True) - count
    relative = np.empty((n, n_types, 6), dtype=np.float32)
    relative[:, :, :3] = np.log1p(others) / 12
    relative[:, :, 3:] = others > 0
    focal = sample.events[1]
    support = others[np.arange(n), focal]
    level = np.where(support[:, 2] > 0, 2, np.where((support[:, :2] >= 2).all(axis=1), 1, 0))
    del others, count

    other_type = np.empty((n, n_types, 3), dtype=np.int64)
    other_age = np.zeros((n, n_types, 3), dtype=np.float32)
    ar = np.arange(n)
    kinds = np.arange(n_types)[None, :]
    for scope in range(3):
        previous = last[:, :, scope]
        most_recent = previous.argmax(axis=1)
        latest = previous[ar, most_recent].copy()
        previous[ar, most_recent] = -1
        second = previous.argmax(axis=1)
        next_latest = previous[ar, second]
        staying = kinds != most_recent[:, None]
        chronology = np.where(staying, latest[:, None], next_latest[:, None])
        other_type[:, :, scope] = np.where(chronology >= 0,
            np.where(staying, most_recent[:, None], second[:, None]), n_types)
        other_age[:, :, scope] = np.where(chronology >= 0,
            np.log1p((clock[:, None] - chronology) / sample.time_scale) / 16, 0)
    return HistoryFeatures(torch.from_numpy(own), torch.from_numpy(relative),
                           torch.from_numpy(other_type), torch.from_numpy(other_age), level)


class TypePredictors(nn.Module):
    """Each candidate type uses its own history unless cross-relation context is enabled."""

    def __init__(self, frequencies):
        super().__init__()
        n = len(frequencies)
        bias = torch.from_numpy(np.log1p(frequencies).astype(np.float32))
        self.ordinary = nn.Parameter(torch.zeros(2, n, 11))
        self.bias = nn.Parameter(bias.repeat(2, 1))
        self.increment = nn.Parameter(torch.zeros(n, 6))
        self.previous = nn.Parameter(torch.zeros(2, n, n + 1, 3))
        self.register_buffer("candidate", torch.arange(n)[None, :, None])
        self.register_buffer("role", torch.arange(3)[None, None, :])

    def forward(self, own, extra, previous, age):
        base = torch.einsum("brf,hrf->hbr", own, self.ordinary) + self.bias[:, None, :]
        observed = previous < self.ordinary.shape[1]
        transition = self.previous[:, self.candidate, previous, self.role]
        other = (observed * (transition[0] + transition[1] * age)).sum(dim=2)
        context = torch.einsum("brf,rf->br", extra, self.increment)
        return base[0], base[1] + context + other


def fit_predictors(sample, features, fit_end, output):
    source = slice(sample.first, fit_end)
    labels = sample.events[1]
    frequencies = np.bincount(labels[source], minlength=len(sample.index.names))
    torch.manual_seed(SEED)
    model = TypePredictors(frequencies)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.02, weight_decay=.002)
    answers = torch.from_numpy(labels.astype(np.int64, copy=False))
    rng = np.random.default_rng(SEED)
    trace = []
    for epoch in range(1, EPOCHS + 1):
        train = rng.permutation(np.arange(sample.first, fit_end))
        total = np.zeros(2)
        for start in range(0, len(train), BATCH):
            rows = train[start:start + BATCH]
            logits = model(*features.take(rows))
            losses = [F.cross_entropy(score, answers[rows]) for score in logits]
            optimizer.zero_grad(set_to_none=True)
            sum(losses).backward()
            optimizer.step()
            total += np.array([float(loss.detach()) for loss in losses]) * len(rows)
        trace.append((total / len(train)).tolist())
    artifact = output / "predictors.pt"
    torch.save(model.state_dict(), artifact)
    reloaded = TypePredictors(frequencies)
    reloaded.load_state_dict(torch.load(artifact, weights_only=True))
    model.eval()
    reloaded.eval()

    @torch.no_grad()
    def predictions(network):
        logits = []
        for start in range(fit_end, sample.end, BATCH):
            rows = np.arange(start, min(start+BATCH, sample.end))
            scores = network(*features.take(rows))
            logits.append(np.stack([F.log_softmax(s, dim=1)[np.arange(len(rows)), answers[rows]].numpy()
                                    for s in scores], axis=1))
        return np.concatenate(logits)

    scores = predictions(model)
    np.testing.assert_array_equal(scores, predictions(reloaded))
    support = features.support[fit_end:].copy()
    support[frequencies[labels[fit_end:]] < MIN_TYPE_ROWS] = 0
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite predictive R scores")
    return scores[:, 0] - scores[:, 1], support, {
        "train_rows": fit_end-sample.first, "fit_counts": frequencies.tolist(), "trace_nll": trace,
        "predictors_sha256": sha256(artifact),
        "reference_nll": (-scores[:sample.test-fit_end].mean(axis=0)).tolist(),
        "evaluation_nll": (-scores[sample.test-fit_end:].mean(axis=0)).tolist(),
    }


@dataclass(frozen=True)
class Population:
    days: np.ndarray
    keys: np.ndarray
    flags: np.ndarray
    endpoints: tuple | None = None
    labeled_nodes: np.ndarray | None = None


def atlas_populations(sample, first):
    from run_m1_atlas import DATA, read_export as read_atlas

    original, _, cases, _, _ = read_atlas(DATA)
    labeled = np.array(sorted(set().union(*cases.values())))
    anchor = sample.source["source_rows"][0]
    calendar = sample.events[0] // (DAY * sample.time_scale)

    def window(lo, hi):
        ids = slice(anchor+lo, anchor+hi)
        endpoints = tuple(x[ids].copy() for x in (original.source, original.target))
        flags = np.isin(endpoints[0], labeled) | np.isin(endpoints[1], labeled)
        return Population(calendar[lo:hi], np.arange(lo, hi), flags, endpoints, labeled)

    return window(first, sample.test), window(sample.test, sample.end)


def populations(sample, first, cert, spedia_path):
    if sample.dataset == "atlas":
        return atlas_populations(sample, first)
    gate, observed = labels_and_observations(sample, first, cert, spedia_path)
    test_slice = slice(sample.test, None)
    days = sample.events[0][test_slice] // (DAY * sample.time_scale)
    if sample.dataset == "cert":
        frame, clock, base = observed
        focal = frame.iloc[base+sample.test:]
        assert np.array_equal(clock[base+sample.test:], sample.events[0][test_slice])
        record = read(cert / "manifest.json")["pairs"]["october"]["validation"]
        labels = read_export(cert, record["labels"], dtype=str)
        distinct = pd.MultiIndex.from_frame(labels[["relation", "id"]])
        flags = pd.MultiIndex.from_frame(focal[["relation", "id"]]).isin(distinct)
        keys = focal.relation.str.cat(focal.id, sep=":").to_numpy()
    elif sample.dataset == "spedia":
        frame = observed[0].iloc[test_slice]
        keys = frame.id.to_numpy()
        flags = spedia.labels_for(spedia_path, frame.id).astype(bool)
    else:
        from run_m1_theia import DATA
        rows = sample.source["source_rows"]
        labeled = pd.read_csv(DATA / "edges.csv", usecols=["malicious"], dtype={"malicious": bool})
        flags = labeled.malicious.to_numpy()[rows[2]:rows[3]]
        keys = np.arange(len(days))
    assert len(flags) == len(days)
    return Population(gate.day, gate.ties, gate.positive.astype(bool)), Population(days, keys, flags)


def queue_proposals(scores, cue, support, population):
    order = np.lexsort((population.keys, -scores, population.days))
    partitions = np.r_[0, 1 + np.flatnonzero(np.diff(population.days[order])), len(order)]
    pairs = []
    for lo, hi in zip(partitions[:-1], partitions[1:], strict=True):
        ordered = order[lo:hi]
        if len(ordered) <= BUDGET:
            continue
        _, inverse, counts = np.unique(scores[ordered], return_inverse=True, return_counts=True)
        unique = counts[inverse] == 1
        inside = slice(BUDGET-CLOSE_SLOTS, BUDGET)
        outside = slice(BUDGET, BUDGET+CLOSE_SLOTS)
        a = ordered[inside][unique[inside]]
        b = ordered[outside][unique[outside]]
        if not len(a) or not len(b):
            continue
        difference = cue[b][None, :] - cue[a][:, None]
        comparable = (support[a, None] > 0) & (support[a, None] == support[b][None, :])
        choice = np.where(comparable & (cue[b][None, :] >= LOG_RATIO), difference, -np.inf)
        x, y = np.unravel_index(choice.argmax(), choice.shape)
        if choice[x, y] >= LOG_RATIO:
            pairs.append((a[x], b[y]))
    return np.asarray(pairs, dtype=np.int64).reshape(-1, 2)


def rank_proposals(scores, cue, support, days, keys):
    order = np.lexsort((keys, -scores))
    before, after = order[:-1], order[1:]
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    unique = counts[inverse] == 1
    eligible = np.flatnonzero(
        unique[before] & unique[after] & (days[before] == days[after])
        & (support[before] > 0) & (support[before] == support[after])
        & (cue[after] >= LOG_RATIO) & ((cue[after] - cue[before]) >= LOG_RATIO))
    pairs = []
    last = -2
    for location in eligible:
        if location > last + 1:
            pairs.append((before[location], after[location]))
            last = location
    return np.asarray(pairs, dtype=np.int64).reshape(-1, 2)


def swap(scores, pairs):
    modified = scores.copy()
    modified[pairs[:, 0]] = scores[pairs[:, 1]]
    modified[pairs[:, 1]] = scores[pairs[:, 0]]
    return modified


def evidence(pairs, flags, day):
    benefit = flags[pairs[:, 1]].astype(int) - flags[pairs[:, 0]].astype(int)
    dates, groups = np.unique(day[pairs[:, 0]], return_inverse=True)
    net_by_day = np.zeros(len(dates), dtype=int)
    np.add.at(net_by_day, groups, benefit)
    wins = int((net_by_day > 0).sum())
    losses = int((net_by_day < 0).sum())
    p = float(binomtest(wins, wins+losses, .5, alternative="greater").pvalue) if wins+losses else None
    return {"proposed_exchanges":len(pairs), "beneficial":int((benefit>0).sum()),
            "harmful":int((benefit<0).sum()), "net":int(benefit.sum()),
            "positive_days":wins, "negative_days":losses, "p_value":p,
            "passed":bool(p is not None and p <= .05 and benefit.sum() > 0)}


def ranking(scores, cue, support, population):
    if population.endpoints is None:
        return scores, cue, support, population.days, population.keys, population.flags
    ends = np.concatenate(population.endpoints)
    node_ids, index = np.unique(ends, return_inverse=True)
    peak = np.full(len(node_ids), -np.inf, dtype=scores.dtype)
    np.maximum.at(peak, index, np.tile(scores, 2))
    positions = np.tile(np.arange(len(scores)), 2)
    valid = scores[positions] == peak[index]
    representative = np.full(len(node_ids), len(scores), dtype=np.int64)
    np.minimum.at(representative, index[valid], positions[valid])
    assert (representative < len(scores)).all()
    return (peak, cue[representative], support[representative], population.days[representative], node_ids,
            np.isin(node_ids, population.labeled_nodes))


def auroc(scores, flags):
    return None if not flags.any() or flags.all() else float(roc_auc_score(flags, scores))


def check_queue(before, after, pairs, population):
    a = selected_queue(before, population.days, population.keys, BUDGET)
    b = selected_queue(after, population.days, population.keys, BUDGET)
    np.testing.assert_array_equal(np.sort(np.setdiff1d(a, b)), np.sort(pairs[:, 0]))
    np.testing.assert_array_equal(np.sort(np.setdiff1d(b, a)), np.sort(pairs[:, 1]))
    return int(population.flags[a].sum()), int(population.flags[b].sum())


def apply_model(ds, name, folder, old, fit_end, gate, test, cue, support):
    folder.mkdir()
    archived = old / ds / name.lower()
    record = read(archived / "results.json")
    source = archived / "scores.npz"
    if sha256(source) != record["score_sha256"]:
        raise ValueError(f"Earlier R-off scores have changed at {source}")
    with np.load(source, allow_pickle=False) as saved:
        ref, off = saved["gate_r_off"], saved["r_off"]
    assert record["reference_rows"] == [fit_end, fit_end+len(ref)]
    assert len(ref) == len(gate.days) and len(off) == len(test.days)
    at = len(ref)
    cue0, support0, cue1, support1 = cue[:at], support[:at], cue[at:], support[at:]

    q0 = queue_proposals(ref, cue0, support0, gate)
    ah0, ah1 = check_queue(ref, swap(ref, q0), q0, gate)
    qgate = evidence(q0, gate.flags, gate.days)
    assert ah1-ah0 == qgate["net"]
    test_q = queue_proposals(off, cue1, support1, test)
    queue_candidate = swap(off, test_q)
    hh0, hh1 = check_queue(off, queue_candidate, test_q, test)
    e_queue = evidence(test_q, test.flags, test.days)
    assert hh1-hh0 == e_queue["net"]
    queue_on = queue_candidate if qgate["passed"] else off.copy()

    sr, cr, pr, dr, kr, lr = ranking(ref, cue0, support0, gate)
    s, c, p, d, k, label = ranking(off, cue1, support1, test)
    r0 = rank_proposals(sr, cr, pr, dr, kr)
    rgate = evidence(r0, lr, dr)
    test_r = rank_proposals(s, c, p, d, k)
    auc_candidate = swap(s, test_r)
    e_auc = evidence(test_r, label, d)
    auc_on = auc_candidate if rgate["passed"] else s.copy()
    base_auc = auroc(s, label)
    candidate_auc = auroc(auc_candidate, label)
    assert base_auc is not None and candidate_auc is not None
    change = e_auc["net"] / (label.sum() * (~label).sum())
    assert abs(candidate_auc - base_auc - change) < 1e-12
    if not qgate["passed"]:
        assert queue_on.tobytes() == off.tobytes()
    if not rgate["passed"]:
        assert auc_on.tobytes() == s.tobytes()
    artifact = folder / "scores.npz"
    np.savez_compressed(artifact, queue_r_off=off, queue_candidate=queue_candidate,
                        queue_r_on=queue_on, auc_r_off=s, auc_candidate=auc_candidate, auc_r_on=auc_on)
    values = {"old_r_off_sha256": record["source_sha256"], "bundle_sha256":sha256(artifact),
              "queue_gate":qgate, "auroc_gate":rgate, "queue_exchanges_evaluation":e_queue,
              "auroc_exchanges_evaluation":e_auc, "auroc":[base_auc, candidate_auc, auroc(auc_on,label)],
              "alert_hits":[hh0, hh1, hh1 if qgate["passed"] else hh0]}
    dump(folder / "results.json", values)
    print(ds, name, values["auroc"], values["alert_hits"], flush=True)


def run(ds, samples, old, output):
    sys.path.insert(0, str(samples))
    from runner import CERT, SPEDIA, new_sample

    started = perf_counter()
    sample = new_sample(ds)
    assert sample.contract() == read(old / ds / "sample.json")
    fit_end = read(old / ds / "graphmixer/results.json")["reference_rows"][0]
    assert sample.first < fit_end < sample.test and sample.events[0][fit_end-1] < sample.events[0][fit_end]
    output.mkdir()
    features = history_features(sample)
    cue, support, train = fit_predictors(sample, features, fit_end, output)
    del features
    print(ds, "trained shared predictive R", train["train_rows"], "rows", flush=True)
    gate, test = populations(sample, fit_end, CERT, SPEDIA)
    np.savez_compressed(output / "predictive_r.npz", scores=cue, support=support)
    dump(output / "contract.json", {"sample":sample.contract(), "reference_first":fit_end,
         "reference_rows":sample.test-fit_end, "train":train, "evaluation_supported":int((support[len(gate.days):]>0).sum()),
         "gate":"one-sided sign test across days with net exchange gains or losses at alpha 0.05, with positive total gain",
         "cue_sha256":sha256(output / "predictive_r.npz"), "seconds_before_comparisons":perf_counter()-started})
    with ThreadPoolExecutor(max_workers=2) as pool:
        for task in [pool.submit(apply_model,ds,name,output / name.lower(),old,fit_end,gate,test,cue,support)
                     for name in MODELS]:
            task.result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("cert", "spedia", "theia", "atlas"))
    parser.add_argument("--samples", type=Path, default=ROOT / "runs/m1-fixed-preprocessing-comparison-v1")
    parser.add_argument("--previous", type=Path, default=ROOT / "runs/m1-guarded-r-v1")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(1):
        run(args.dataset, args.samples.resolve(), args.previous.resolve(), args.output.resolve())

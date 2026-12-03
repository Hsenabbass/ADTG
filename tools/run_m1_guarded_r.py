#!/usr/bin/env python3
"""Fit a guarded relation reranker around a frozen M1 graph encoder."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import torch

from file_context import DAY, sha256
from file_context_baselines import dump, selected_queue
from file_context_order import ACTIONS
from m1_theia_graph import make_model as make_provenance_model
from m1_cert_learned import history, inputs, make_model, score_model
from m1_cert_r import BatchHistory, build_swap_plan, opposite_endpoints
from prepare_m1_splits import MARKS, read_answers, timestamp
from run_m1_baselines import load_fold
from run_m1_theia import TEST as THEIA_TEST
import run_m1_spedia as spedia

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("GraphMixer", "DyGFormer")
WIDTH = {"GraphMixer": 20, "DyGFormer": 31}
MIN_SUPPORT = 30
MAX_FIT_PAIRS = 20_000
RESIDUAL_SCALE = 0.10
SEED = 42
BUDGET = 50
MIN_GATE_BLOCKS = 5
MIN_GATE_POSITIVES = 5


def read(path):
    return json.loads(path.read_text())


def verified_array(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"Frozen scores changed at {path}")
    return np.load(path, allow_pickle=False, mmap_mode="r")


@dataclass(frozen=True)
class Gate:
    day: np.ndarray
    ties: np.ndarray
    positive: np.ndarray
    endpoints: tuple | None = None

    def units(self, scores, rows):
        if self.endpoints is None:
            return self.positive[rows], scores[rows]
        src, dst = (a[rows] for a in self.endpoints)
        ids, inverse = np.unique(np.r_[src, dst], return_inverse=True)
        priority = np.full(len(ids), -np.inf)
        np.maximum.at(priority, inverse, np.tile(scores[rows], 2))
        return np.isin(ids, self.positive), priority

    def compare(self, base, candidate):
        rows = np.arange(len(base))
        labels, a = self.units(base, rows)
        _, b = self.units(candidate, rows)
        metric = None if not labels.any() or labels.all() else [
            float(roc_auc_score(labels, x)) for x in (a, b)
        ]
        flags = self.positive if self.endpoints is None else (
            np.isin(self.endpoints[0], self.positive) | np.isin(self.endpoints[1], self.positive)
        )
        hits = [int(flags[selected_queue(x, self.day, self.ties, BUDGET)].sum()) for x in (base, candidate)]
        deltas = []
        for block in np.array_split(rows, MIN_GATE_BLOCKS):
            y, original = self.units(base, block)
            if y.sum() < MIN_GATE_POSITIVES or (~y).sum() < MIN_GATE_POSITIVES:
                continue
            _, proposed = self.units(candidate, block)
            deltas.append(float(roc_auc_score(y, proposed) - roc_auc_score(y, original)))
        passed = (metric is not None and metric[1] > metric[0] and hits[1] >= hits[0]
                  and len(deltas) == MIN_GATE_BLOCKS and min(deltas) > 0)
        return {"passed": bool(passed), "auroc_off_candidate": metric, "hits_off_candidate": hits,
                "positives": int(labels.sum()), "evaluable_block_deltas": deltas}


def gate_start(sample):
    if sample.dataset == "spedia":
        return sample.stop
    target = sample.test - min(20_000, (sample.stop - sample.first) // 4)
    return int(np.searchsorted(sample.events[0], sample.events[0][target]))


def labels_and_observations(sample, first, cert_root, spedia_path):
    times = sample.events[0]
    scope = slice(first, sample.test)
    day = times[scope] // (DAY * sample.time_scale)
    position = np.arange(first, sample.test)
    if sample.dataset == "cert":
        record = read(cert_root / "manifest.json")["pairs"]["october"]
        observed, clock, _, test = load_fold(cert_root, record)
        begin = len(observed) - sample.end
        assert np.array_equal(clock[begin:], times) and test == begin + sample.test
        reference = observed.iloc[begin+first:test]
        labels = read_answers(ROOT / "Data/CERT/answers", int(times[first]),
                              timestamp(record["validation"]["start_inclusive"]), reference)
        keys = pd.MultiIndex.from_frame(reference[["relation", "id"]])
        labels = pd.MultiIndex.from_frame(labels[["relation", "id"]])
        flags = keys.isin(labels)
        ties = reference.relation.str.cat(reference.id, sep=":").to_numpy()
        return Gate(day, ties, flags), (observed, clock, begin)
    if sample.dataset == "spedia":
        observed, actions, _ = spedia.load_observations(spedia_path)
        query = observed.iloc[scope]
        flags = spedia.labels_for(spedia_path, query.id)
        return Gate(day, query.id.to_numpy(), flags), (observed, actions)
    if sample.dataset == "theia":
        from run_m1_theia import DATA
        flags = pd.read_csv(DATA / "edges.csv", usecols=["malicious"], dtype={"malicious": bool})
        a = sample.source["source_rows"][0]
        return Gate(day, position, flags["malicious"].to_numpy()[a+first:a+sample.test]), None

    from run_m1_atlas import CASES, DATA, read_export as read_atlas
    original, _, labels, _, _ = read_atlas(DATA)
    a = sample.source["source_rows"][0]
    span = slice(a + first, a + sample.test)
    relevant = np.array(sorted(set().union(*(labels[case] for case in CASES))))
    return Gate(day, position, relevant, (original.source[span].copy(), original.target[span].copy())), None


def state_for(checkpoint, epoch, expected=None):
    if expected and sha256(checkpoint) != expected:
        raise ValueError(f"Frozen checkpoint changed at {checkpoint}")
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if "model" not in saved:
        return saved
    if saved["epoch"] != epoch:
        raise ValueError(f"Expected epoch {epoch} at {checkpoint}")
    return saved["model"]


def frozen_model(sample, name, first, observations):
    canonical = read(ROOT / "runs/m1-canonical-results-v2/results.json")
    if sample.dataset in ("cert", "spedia"):
        if sample.dataset == "cert":
            full, full_time, begin = observations
            epochs = 10
            folder = canonical["cert"]["models"][f"{name} R-off"]["folds"]["october"]
            frame = full.iloc[begin:]
            actions, mark_cols = ACTIONS, MARKS
        else:
            frame, actions = observations
            mark_cols = ()
            folder = canonical["spedia"]["models"][f"{name} R-off"]
            epochs = folder["selected_epoch"]
        path = ROOT / folder["score_file"]
        fit = read(path.parent / "fit.json")
        checkpoint = path.parent / "checkpoint.pt"
        state = state_for(checkpoint, epochs, fit.get("checkpoint_sha256"))
        full_scores = verified_array(path, folder["score_sha256"])
        off = np.array(full_scores[-(sample.end-sample.test):], copy=True)
        if sample.dataset == "cert":
            # The original CERT run saved validation scores. Replay only the extra gate rows.
            upto = begin + sample.test
            src, dst, time, nodes, marks = inputs(full.iloc[:upto], full_time[:upto])
            probe = make_model(name, nodes, marks, None)
            probe.load_state_dict(state)
            ref = score_model(probe, src, dst, time, begin + first)
        else:
            ref = np.array(full_scores[:sample.test-first], copy=True)
        src, dst, time, nodes, marks = inputs(frame, sample.events[0], action_schema=actions, mark_columns=mark_cols)
        backbone = make_model(name, nodes, marks, None)
        dense_codes = np.unique(marks, axis=0, return_inverse=True)[1]
        types = None
    else:
        root = ROOT / f"runs/m1-{sample.dataset}-v1"
        contract = read(root / "contract.json")
        model_dir = root / (name.lower() + "-off")
        record = read(model_dir / "result.json")
        checkpoint = model_dir / f"epoch-{record['selected_epoch']}.pt"
        state = state_for(checkpoint, record["selected_epoch"])
        full_scores = verified_array(model_dir / "test-scores.npy", record["test_sha256"])
        original_first = sample.source["source_rows"][0]
        official_test = THEIA_TEST if sample.dataset == "theia" else contract["split"]["boundaries"][2]
        offset = original_first + sample.test - official_test
        off = np.array(full_scores[offset:offset + sample.end-sample.test], copy=True)
        if sample.dataset == "theia":
            ref_source = verified_array(model_dir / "validation-scores.npy", record["validation_sha256"])
            ref = np.array(ref_source[-(sample.test-first):], copy=True)
            original_ops = contract["syscalls"]
        else:
            ref = np.array(full_scores[original_first+first-official_test:offset], copy=True)
            original_ops = contract["operations"]
        src, dst, time = sample.native.source + 1, sample.native.target + 1, sample.native.time
        types = np.r_[-1, sample.native.node_types]
        lookup = np.array([original_ops.index(name)+1 for name in sample.index.names])
        dense_codes = np.r_[0, lookup[sample.events[1]]]
        backbone = make_provenance_model(name, None, dense_codes, len(original_ops))
    backbone.load_state_dict(state)
    backbone.eval().requires_grad_(False)
    assert len(off) == sample.end-sample.test and len(ref) == sample.test-first
    assert np.isfinite(off).all() and np.isfinite(ref).all()
    return backbone, (src, dst, time, dense_codes, types), off, ref, path if sample.native is None else model_dir / "test-scores.npy", checkpoint


@torch.inference_mode()
def embeddings(model, name, plan, source, target, time, offsets):
    """Encode identical batches twice, differing only in one typed history."""
    if not len(offsets):
        return np.empty((0, 0), dtype=np.float32)
    network = model[0]
    differences = []
    for i in range(0, len(offsets), 200):
        part = offsets[i:i+200]
        absolute = plan.start + part
        endpoints = np.column_stack((source[absolute], target[absolute]))
        clock = time[absolute]
        output = []
        for swapped in (False, True):
            ids = (plan.alternate if swapped else plan.genuine)[part]
            neighbors = (plan.alternate_neighbors[part] if swapped else
                         opposite_endpoints(plan.endpoints_by_edge, ids, endpoints))
            stamps = plan.times_by_edge[ids]
            sampler = BatchHistory(endpoints, clock, neighbors.astype(np.int64), ids.astype(np.int64),
                                   stamps if plan.shared_nodes else stamps.astype(np.float32))
            network.set_neighbor_sampler(sampler)
            options = {"num_neighbors": 20, "time_gap": 2000} if name == "GraphMixer" else {}
            a, b = network.compute_src_dst_node_temporal_embeddings(*endpoints.T, clock, **options)
            if sampler.side != 2:
                raise ValueError("Expected two native history reads")
            output.append(torch.cat((a, b), dim=1).numpy())
        differences.append(output[0] - output[1])
    return np.concatenate(differences)


def propose(model, name, sample, model_inputs, off, ref, gate, folder):
    src, dst, clock, codes, types = model_inputs
    began = perf_counter()
    plan = build_swap_plan(name, sample.events[1], src, dst, clock, codes, sample.first, sample.end,
                           WIDTH[name], SEED, preserve_positions=name == "DyGFormer",
                           relation_names=sample.index.names, node_types=types,
                           time_scale=sample.time_scale, guarded=True)
    rng = np.random.default_rng(SEED)
    relation = sample.events[1][plan.start:]
    left = gate - plan.start
    right = sample.test - plan.start
    available = np.flatnonzero(plan.admitted[:left])
    if len(available) > MAX_FIT_PAIRS:
        available = np.sort(rng.choice(available, MAX_FIT_PAIRS, replace=False))
    support = np.bincount(relation[available], minlength=len(sample.index.names))
    held = np.flatnonzero(plan.admitted & (np.arange(len(plan.admitted)) >= left)
                          & (support[relation] >= MIN_SUPPORT))
    print(sample.dataset, name, f"{len(available):,} fitting swaps, {len(held):,} supported later swaps",
          flush=True)
    candidate_gate, candidate_test = ref.astype(np.float64), off.astype(np.float64)
    iterations = 0
    if len(available) >= MIN_SUPPORT:
        x = embeddings(model, name, plan, src, dst, clock, available).astype(np.float64)
        scale = np.maximum(x.std(axis=0), np.maximum(np.abs(x).mean(axis=0), 1e-6))
        z = np.clip(x / scale, -8, 8)
        head = LogisticRegression(fit_intercept=False, C=1, max_iter=1000)
        head.fit(np.concatenate((z, -z)), np.repeat([1, 0], len(z)))
        iterations = int(head.n_iter_[0])
        if iterations >= head.max_iter:
            raise ValueError("The paired R head did not converge")
        coefs = head.coef_.ravel()
        np.savez(folder / "r_head.npz", coefs=coefs, scale=scale)
        if len(held):
            observed = embeddings(model, name, plan, src, dst, clock, held)
            gaps = z @ coefs
            inferred = np.clip(observed / scale, -8, 8) @ coefs
            residual = np.zeros(len(held))
            for r in np.unique(relation[held]):
                ref_gap = gaps[relation[available] == r]
                q10, median, q90 = np.quantile(ref_gap, [0.1, 0.5, 0.9])
                rows = relation[held] == r
                residual[rows] = np.clip((median-inferred[rows]) / max(q90-q10, 1e-12), 0, 1)
            earlier_scale = float(np.subtract(*np.quantile(ref, [0.75, 0.25])))
            offsets = RESIDUAL_SCALE * earlier_scale * residual
            calibration = held < right
            candidate_gate[held[calibration]-left] += offsets[calibration]
            candidate_test[held[~calibration]-right] += offsets[~calibration]
    return candidate_gate, candidate_test, {
        "fit_pairs": len(available), "fit_support_by_relation": support.tolist(),
        "accepted_fit_before_cap": int(plan.admitted[:left].sum()),
        "accepted_gate": int(plan.admitted[left:right].sum()),
        "accepted_evaluation": int(plan.admitted[right:].sum()),
        "supported_evaluation": int((held >= right).sum()),
        "supported_gate": int((held < right).sum()),
        "optimizer_iterations": iterations,
        "seconds": perf_counter() - began,
    }


def run_model(sample, name, gate, labels, observations, output, metrics_spedia):
    output.mkdir(exist_ok=False)
    model, raw, off, ref, anchor_source, checkpoint = frozen_model(sample, name, gate, observations)
    gate_candidate, candidate, fit = propose(model, name, sample, raw, off, ref, gate, output)
    decision = labels.compare(ref, gate_candidate)
    deployed = candidate if decision["passed"] else off.copy()
    if not decision["passed"]:
        assert deployed.dtype == off.dtype and deployed.tobytes() == off.tobytes()
    score_file = output / "scores.npz"
    np.savez_compressed(score_file, r_off=off, proposed_r_on=candidate, guarded_r_on=deployed,
                        gate_r_off=ref, gate_r_on=gate_candidate)
    hash_scores = sha256(score_file)
    result = {}
    with np.load(score_file, allow_pickle=False) as saved:
        for key in ("r_off", "proposed_r_on", "guarded_r_on"):
            scores = saved[key]
            assert scores.shape == off.shape and np.isfinite(scores).all()
            row = sample.gold(scores)
            if metrics_spedia:
                days, ties, flags = metrics_spedia
                queue = selected_queue(scores, days, ties, BUDGET)
                row.update(event_hits=int(flags[queue].sum()), alerts=len(queue))
            result[key] = row
    dump(output / "results.json", {"metrics": result, "gate": decision, "fit": fit,
                                   "reference_rows": [gate, sample.test],
                                   "changed_evaluation": int((candidate != off).sum()),
                                   "source": str(anchor_source.relative_to(ROOT)),
                                   "source_sha256": sha256(anchor_source),
                                   "checkpoint_sha256": sha256(checkpoint), "score_sha256": hash_scores})
    print(sample.dataset, name, "complete, gate passed:", decision["passed"], flush=True)


def run(dataset, sample_root, output, models):
    sys.path.insert(0, str(sample_root))
    from runner import CERT, SPEDIA, new_sample

    sample = new_sample(dataset)
    if sample.contract() != read(sample_root / dataset / "fixed" / "sample.json"):
        raise ValueError("This sample differs from the four earlier capped splits")
    gate = gate_start(sample)
    labels, observed = labels_and_observations(sample, gate, CERT, SPEDIA)
    test = None
    if dataset == "spedia":
        frame = observed[0].iloc[sample.test:]
        test = frame.time.to_numpy() // DAY, frame.id.to_numpy(), spedia.labels_for(SPEDIA, frame.id)
    output.mkdir(exist_ok=True)
    dump(output / "sample.json", sample.contract())
    with ThreadPoolExecutor(max_workers=len(models)) as pool:
        jobs = [pool.submit(run_model, sample, name, gate, labels, observed, output / name.lower(), test)
                for name in models]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("cert", "spedia", "theia", "atlas"))
    parser.add_argument("--samples", type=Path, default=ROOT / "runs/m1-fixed-preprocessing-comparison-v1")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=MODELS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(1):
        run(args.dataset, args.samples.resolve(), args.output.resolve(), (args.model,) if args.model else MODELS)

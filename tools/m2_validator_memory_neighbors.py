"""Condition preprocessing neighborhoods on the strictly earlier state of a recorded TGN."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits
import torch

import matched_r_training as tgn
import three_relation_study as study
from file_context import DAY, sha256
from file_context_baselines import dump
from file_context_order import ACTIONS
from m2_tgn_forest_head import prepare_observations
from m2_validator_graph_review import review
from m2_validator_neighbors import coordinates
from m2_validator_replication import DATA
from m2_validator_review import calibrated
from m2_validator_study import evaluate, freeze, load_cache
from prepare_m1_splits import PAIRS
from probe_m2_frozen_objectives import observation_memory
from run_m1_baselines import load_fold
from run_m2_preprocessing import ROOT, read_manifest, require_run_path


def prior_memory(folder, obs, time, first, ref, meta):
    spec = json.loads((folder/"fit.json").read_text())
    if (spec["manifest_sha256"] != meta["manifest_sha256"] or
            sha256(folder/"checkpoint.pt") != spec["checkpoint_sha256"] or
            sha256(folder/"scores.npy") != spec["scores_sha256"]):
        raise ValueError("Frozen backbone changed")
    index, events, query, fields, shape, order = prepare_observations(obs, time, first, ref)
    genuine = study.examples(index, query, fields)
    row = events[-1]
    tape = tgn.tape((*events[:-1], np.where(row<ref,-1,row)), (0,first,ref,len(time)), *shape[:2],
                    len(ACTIONS), first, None)
    net = tgn.RelationTGN(genuine, len(ACTIONS))
    net.load_state_dict(torch.load(folder/"checkpoint.pt", map_location="cpu", weights_only=True)["model"])
    net.requires_grad_(False).eval()
    actual, before = observation_memory(net, tape, shape, genuine, time, ref)
    mapping = order[ref:]-ref
    np.testing.assert_array_equal(actual, np.load(folder/"scores.npy")[mapping])
    endpoints = np.stack((events[3][ref:], events[4][ref:]), axis=1)
    memory = before(endpoints, time[ref:]).numpy().reshape(len(actual), -1)
    return memory[np.argsort(mapping)], spec["checkpoint_sha256"]


def conditional_distance(train, query, indices):
    delta = train[indices] - query[:, None, :]
    squared = np.einsum("ijk,ijk->ij", delta, delta)
    closest = np.partition(squared, 31, axis=1)[:, :32]
    return np.sqrt(closest).mean(axis=1)


def neighbors(evidence, memory, relation, cut):
    raw = {}
    for g in np.unique(relation[cut:]):
        bank = np.flatnonzero(relation[:cut] == g)
        if len(bank) < 128:
            bank = np.arange(cut)
        target = np.flatnonzero(relation[cut:] == g)
        ex, ey = coordinates(evidence[bank], evidence[target+cut])
        mx, my = coordinates(memory[bank], memory[target+cut])
        width = min(256, len(bank))
        ei = NearestNeighbors(n_neighbors=width, algorithm="brute", n_jobs=1).fit(ex)
        mi = NearestNeighbors(n_neighbors=width, algorithm="brute", n_jobs=1).fit(mx)
        shuffled = np.random.default_rng([704, int(g)]).permutation(len(bank))
        for start in range(0, len(target), 128):
            part = slice(start, start+128)
            de, iz = ei.kneighbors(ey[part])
            dm, im = mi.kneighbors(my[part])
            values = {"evidence": de[:, :32].mean(axis=1), "memory": dm[:, :32].mean(axis=1),
                      "memory_to_evidence": conditional_distance(ex, ey[part], im),
                      "shuffled_memory_to_evidence": conditional_distance(ex, ey[part], shuffled[im]),
                      "evidence_to_memory": conditional_distance(mx, my[part], iz),
                      "shuffled_evidence_to_memory": conditional_distance(mx, my[part], shuffled[iz])}
            for k, v in values.items():
                raw.setdefault(k, np.empty(len(relation)-cut))[target[part]] = v
    return raw


def run(backbone, out):
    records, digest = read_manifest(DATA)
    for fold in PAIRS:
        begin = perf_counter()
        block, meta = load_cache(ROOT/"runs/m2-validator-evidence-v1", fold)
        obs, time, first, validation = load_fold(DATA, records[fold])
        if digest != meta["manifest_sha256"]:
            raise ValueError("Evidence and observation manifests differ")
        ref = int(np.searchsorted(time, meta["reference_start"]))
        s = int(block["split"])
        np.testing.assert_array_equal(time[ref:], block["time"])
        if validation-ref != s:
            raise ValueError("Validation start changed")
        mem, checkpoint = prior_memory(backbone/fold, obs, time, first, ref, meta)
        replay_seconds = perf_counter()-begin
        r = block["relation"]
        cut = int(np.searchsorted(block["time"], time[validation]-3*DAY))
        cols = [i for i,n in enumerate(block["names"]) if n.partition(":")[0] in ("context","temporal")]
        raw = neighbors(block["X"][:,cols], mem, r, cut)
        scores = {k: calibrated(v[:s-cut], v[s-cut:], r[cut:s], r[s:]) for k,v in raw.items()}
        canonical = ROOT/"runs/m2-validator-finalists-short-v1"/fold
        f = json.loads((canonical/"freeze.json").read_text())
        if sha256(canonical/"scores.npz") != f["score_sha256"] or meta["sha256"] != f["evidence_sha256"]:
            raise ValueError("Neighbor control changed")
        with np.load(canonical/"scores.npz") as previous:
            np.testing.assert_array_equal(scores["evidence"], previous["neighbor"])
        scores["additive"] = .5*(scores["evidence"]+scores["memory"])
        tie = (obs.relation+":"+obs.id).iloc[validation:].to_numpy()
        lanes = {k:scores[k] for k in ("memory","memory_to_evidence","shuffled_memory_to_evidence",
                                       "evidence_to_memory","shuffled_evidence_to_memory")}
        revised,_ = review(scores["evidence"],lanes,time[validation:],tie)
        scores.update({k:v for k,v in revised.items() if k=="original" or k.endswith("-10")})
        freeze(out, fold, meta, scores, {"replay":replay_seconds,"total":perf_counter()-begin})
        dump(out/fold/"upstream.json", {"checkpoint_sha256":checkpoint, "exact_reference_and_validation_replay":True})
        print(fold, "frozen", round(perf_counter()-begin,1), flush=True)
    evaluate(out)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--backbone", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    args=cli.parse_args()
    require_run_path(args.output)
    args.output.mkdir(parents=True,exist_ok=False)
    dump(args.output/"contract.json", {"backbone":str(args.backbone), "conditional_neighbors":256,
         "distance_neighbors":32,"paired_permutation_seed":704,"code_sha256":sha256(Path(__file__))})
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(1):
        run(args.backbone,args.output)

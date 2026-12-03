"""Test the optional historical department clue and the generic profile review on identical CERT queues."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from file_context import DAY, sha256
from file_context_baselines import dump
from m2_validator_graph_audit import open_archive, open_fold, read_json
from m2_validator_longitudinal import DATA as CERT, STUDY, evaluate_long
from m2_validator_queue import daily_rank
from m2_validator_replication import DATA, boundaries, evaluate as evaluate_replication
from m2_validator_study import evaluate, freeze
from prepare_m1_splits import PAIRS, read_observations
from run_m1_baselines import load_fold
from run_m2_preprocessing import ROOT, read_manifest, require_run_path

RUNS = ROOT / "runs"
DIRECTORY = CERT / "r5.2/LDAP/2009-12.csv"


def strict_count(key, time):
    order = np.lexsort((time, key))
    k, t = key[order], time[order]
    rows = np.arange(len(order))
    new_key = np.r_[True, k[1:] != k[:-1]]
    new_time = new_key | np.r_[True, t[1:] != t[:-1]]
    count = np.empty(len(order), dtype=int)
    count[order] = (np.maximum.accumulate(np.where(new_time, rows, 0)) -
                    np.maximum.accumulate(np.where(new_key, rows, 0)))
    return count


def department(obs, directory):
    dept, _ = pd.factorize(obs.user.map(directory))
    relation, names = pd.factorize(obs.relation)
    pc, machines = pd.factorize(obs.pc)
    key = dept * len(names) + relation
    times = obs.timestamp.to_numpy()
    support = strict_count(key, times)
    count = strict_count(key * len(machines) + pc, times)
    available = (dept >= 0) & (support > 0)
    values = np.full(len(obs), -1, dtype=np.float32)
    values[available] = 1 / (1 + count[available])
    return values


def reserve(base_rank, other_rank):
    order = np.lexsort((base_rank, other_rank > 10))
    result = np.empty(len(order), dtype=np.int32)
    result[order] = -np.arange(1, len(order)+1)
    return result


def rank_all(ordinal, graph, dates, ties):
    priority = {**ordinal, "graph": graph}
    out = {k: np.empty(len(dates), dtype=np.int32) for k in
           ("neighbor", "department", "neighbor_graph", "department_graph", "neighbor_department",
            "department_neighbor", "reciprocal_rank", "reciprocal_rank_graph")}
    for day in np.unique(dates):
        rows = np.flatnonzero(dates == day)
        ranks = {k: daily_rank(v[rows], ties[rows]) for k, v in priority.items()}
        n, d, g = (ranks[k] for k in ("neighbor", "department", "graph"))
        joint = daily_rank(1/(60+n) + 1/(60+d), ties[rows])
        values = {"neighbor": -n, "department": -d, "reciprocal_rank": -joint,
                  "neighbor_graph": reserve(n, g), "department_graph": reserve(d, g),
                  "neighbor_department": reserve(n, d), "department_neighbor": reserve(d, n),
                  "reciprocal_rank_graph": reserve(joint, g)}
        for k, rank in values.items():
            out[k][rows] = rank
    # Save the continuous priorities as a separate AP control from the day-relative ranks.
    out["department_arrival"] = ordinal["department"]
    out["neighbor_arrival"] = ordinal["neighbor"]
    return out


def state(dataset, pair=None):
    graph = RUNS / f"m2-validator-transitions-{dataset}-v1"
    fields = ("neighbor", "source", "target")
    if dataset == "replication":
        arms = open_fold(RUNS / "m2-validator-replication-priorities-v1", pair, fields)
    elif dataset == "short":
        arms = open_fold(graph, pair, fields)
    else:
        arms = open_archive(graph, fields)
    return arms["neighbor"], .5 * (arms["source"] + arms["target"])


def short_folds(dataset, output, directory):
    manifest, digest = read_manifest(DATA)
    parent = RUNS / "m2-validator-replication-v1"
    for pair in PAIRS:
        obs, times, _, validation = load_fold(DATA, manifest[pair])
        clue = department(obs, directory)
        if dataset == "short":
            section = slice(validation, None)
        else:
            _, start, end = boundaries(manifest[pair])
            section = slice(*np.searchsorted(times, [start, end]))
        base, profile = state(dataset, pair)
        observed = obs.iloc[section]
        tie = (observed.relation + ":" + observed.id).to_numpy()
        if len(base) != len(observed):
            raise ValueError("Mismatched CERT scoring rows")
        scores = rank_all({"neighbor": base, "department": clue[section]}, profile, times[section]//DAY, tie)
        if dataset == "short":
            meta = read_json(RUNS / f"m2-validator-evidence-v1/{pair}/metadata.json")
            freeze(output, pair, meta, scores, {})
        else:
            folder = output / pair
            folder.mkdir()
            np.savez_compressed(folder / "scores.npz", **scores)
            dump(folder / "freeze.json", {"scores_sha256": sha256(folder / "scores.npz"),
                 "manifest_sha256": digest, "parent_sha256": sha256(parent / pair / "freeze.json")})
    if dataset == "replication":
        dump(output / "freeze.json", {"contract_sha256": sha256(output / "contract.json"),
             "folds": {p: sha256(output / p / "freeze.json") for p in PAIRS}})
        evaluate_replication(output)
    else:
        evaluate(output)


def archived(output, directory):
    manifest = read_json(STUDY / "manifest.json")
    start, stop = manifest["cutoffs"][1:]
    # Match the M2.1 observation origin. The published branch also had longer cumulative history.
    obs = read_observations(CERT / "r5.2", (start//DAY-35)*DAY, stop)
    limited = department(obs, directory)
    observed = obs[obs.timestamp >= start]
    cache = RUNS / "m2-validator-archive-cache-v1"
    info = read_json(cache / "cache.json")
    if sha256(cache / "stream.npz") != info["stream_sha256"]:
        raise ValueError("Archive export changed")
    with np.load(cache / "stream.npz") as raw:
        s = info["validation_offset"]
        relation, ids = raw["relations"][raw["relation"][s:]], raw["tie"][s:]
        time = raw["time"][s:]
    lookup = observed.reset_index(names="position").set_index(["relation", "id"])
    positions = lookup.loc[pd.MultiIndex.from_arrays([relation, ids]), "position"].to_numpy()
    np.testing.assert_array_equal(obs.timestamp.to_numpy()[positions], time)
    tie = np.char.add(np.char.add(relation, ":"), ids)
    base, profile = state("archive")
    original = open_archive(RUNS / "m2-validator-branch-controls-v1", ("dept_dst_crossing",))["dept_dst_crossing"]
    scores = rank_all({"neighbor": base, "department": original}, profile, time//DAY, tie)
    limited_scores = rank_all({"neighbor": base, "department": limited[positions]}, profile, time//DAY, tie)
    scores.update({"matched_history_"+k: v for k, v in limited_scores.items()
                   if k not in ("neighbor", "neighbor_arrival", "neighbor_graph")})
    hashes = {}
    for name, scoreset in scores.items():
        path = output / f"{name}.npy"
        np.save(path, scoreset)
        hashes[name] = sha256(path)
    dump(output / "freeze.json", {"start": 0, "scores": hashes, "cache_sha256": sha256(cache / "cache.json")})
    evaluate_long(cache, output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset", choices=["short", "replication", "archive"])
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    require_run_path(args.output)
    args.output.mkdir(parents=True, exist_ok=False)
    digest = sha256(DIRECTORY)
    source = read_json(RUNS / "m2-validator-branch-controls-v1/freeze.json")
    if digest != source["source_sha256"]["2009-12.csv"]:
        raise ValueError("Pinned directory changed")
    directory = pd.read_csv(DIRECTORY, usecols=["user_id", "department"], dtype=str).set_index("user_id").department
    dump(args.output / "contract.json", {"code_sha256": sha256(Path(__file__)), "directory_sha256": digest,
          "branch": source["branch"], "reserved": 10, "budget": 50, "rank_fusion_offset": 60})
    if args.dataset == "archive":
        archived(args.output, directory)
    else:
        short_folds(args.dataset, args.output, directory)

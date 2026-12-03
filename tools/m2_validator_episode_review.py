"""Review earlier event priorities at day close using repeated-source and repeated-pair controls."""

import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
from file_context import DAY, sha256
from file_context_baselines import dump
from m2_validator_longitudinal import evaluate_long
from m2_validator_periods import fixed_periods
from m2_validator_study import evaluate, freeze
from run_m2_preprocessing import ROOT, require_run_path


def occurrence(keys):
    counts = Counter()
    result = np.empty(len(keys), dtype=int)
    for i, key in enumerate(keys):
        result[i] = counts[key]
        counts[key] += 1
    return result


def episode_keys(time, source, target, relation):
    keys = list(zip(source, target, relation))
    last, number = {}, {}
    bins = []
    for key, t in zip(keys, time):
        if key not in last or t - last[key] > 3600:
            number[key] = number.get(key, 0) + 1
        last[key] = t
        bins.append((*key, number[key]))
    return bins


def rerank(time, src, dst, rel, tie, scores):
    scores_out, diagnostics = {}, []
    for d in np.unique(time // DAY):
        ix = np.flatnonzero(time // DAY == d)
        order = np.lexsort((tie[ix], -scores[ix]))
        base = np.arange(len(ix))
        groups = {"source": src[ix], "episode": episode_keys(time[ix], src[ix], dst[ix], rel[ix])}
        def rank(name, ordered):
            rank_array = scores_out.setdefault(name, np.empty(len(time), dtype=np.int32))
            rank_array[ix[order[ordered]]] = -base - 1

        rank("initial", base)
        for name, group in groups.items():
            occ = occurrence([group[i] for i in order])
            for limit in (200, len(order)):
                candidate = base < limit
                for capacity in (1, 2):
                    # Give the highest ranked member(s) of each group first review within the eligible set.
                    reviewed = np.lexsort((base, (occ >= capacity) & candidate, ~candidate))
                    tag = f"{name}-{capacity}-" + ("short" if limit == 200 else "full")
                    rank(tag, reviewed)
                    entered = reviewed[:50][reviewed[:50] >= 50]
                    diagnostics.append({"day": int(d), "arm": tag, "eligible": int(candidate.sum()),
                                        "entered": len(entered), "deepest_entry": int(1+entered.max()) if len(entered) else None})
    return scores_out, diagnostics


def run(dataset, out):
    source = ROOT / f"runs/m2-validator-finalists-{dataset}-v1"
    start = perf_counter()
    diagnostics = {}
    if dataset == "short":
        for pair, data, meta in fixed_periods():
            s = int(data["split"])
            path = source / pair / "scores.npz"
            record = json.loads((path.parent / "freeze.json").read_text())
            if sha256(path) != record["score_sha256"] or record["evidence_sha256"] != meta["sha256"]:
                raise ValueError("Upstream shortlist changed")
            with np.load(path) as frozen:
                priority = frozen["neighbor"]
            scores, diagnostics[pair] = rerank(data["time"][s:], data["source"][s:], data["target"][s:],
                data["relation"][s:], data["tie"], priority)
            freeze(out, pair, meta, scores, {"elapsed_including_load": perf_counter()-start})
        evaluate(out)
    else:
        cache = ROOT / "runs/m2-validator-archive-cache-v1"
        check = json.loads((cache / "cache.json").read_text())
        record = json.loads((source / "freeze.json").read_text())
        path = source / "neighbor.npy"
        if (record["start"] != 0 or sha256(path) != record["scores"]["neighbor"]
                or record["cache_sha256"] != sha256(cache / "cache.json")
                or check["stream_sha256"] != sha256(cache / "stream.npz")):
            raise ValueError("Archive or finalist changed")
        s = check["validation_offset"]
        with np.load(cache / "stream.npz") as d:
            times, src, dst, rel = [d[k][s:] for k in ("time","source","target","relation")]
            ids = np.char.add(np.char.add(d["relations"][rel], ":"), d["tie"][s:])
        scores, diagnostics["archive"] = rerank(times, src, dst, rel, ids, np.load(path))
        hashes = {}
        for k, values in scores.items():
            path = out / f"{k}.npy"
            np.save(path,values)
            hashes[k] = sha256(path)
        dump(out/"freeze.json", {"scores": hashes, "start": 0, "cache_sha256": sha256(cache/"cache.json"),
                                 "upstream_sha256": sha256(source/"freeze.json"), "seconds": perf_counter()-start})
        evaluate_long(cache,out)
    dump(out/"diagnostics.json",diagnostics)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset", choices=["short", "archive"])
    cli.add_argument("--output", type=Path, required=True)
    opts = cli.parse_args()
    require_run_path(opts.output)
    opts.output.mkdir(parents=True, exist_ok=False)
    run(opts.dataset, opts.output)

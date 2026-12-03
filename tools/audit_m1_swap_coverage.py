#!/usr/bin/env python3
"""Measure strict and relaxed R swap coverage without fitting or scoring models."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from file_context import SOURCES, sha256
from file_context_baselines import dump
from m1_cert_r import RELATIONS, build_swap_plan
from run_m1_baselines import SEED, TGB, UPSTREAM, load_fold
from run_m1_r import LEARNED, coverage_total


def verify_relaxed(plan, relations, clock, start, stop):
    focal = relations[start:stop]
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 1]))
    requested = (focal + rng.integers(1, RELATIONS, len(focal))) % RELATIONS
    relation_by_edge = np.r_[-1, relations[:stop]]
    chosen_rows = np.flatnonzero(plan.admitted)
    for chunk in np.array_split(chosen_rows, max(1, (len(chosen_rows) + 4095) // 4096)):
        before, after = plan.genuine[chunk], plan.alternate[chunk]
        selected = requested[chunk, None, None]
        selected_before = relation_by_edge[before] == selected
        selected_after = relation_by_edge[after] == selected
        np.testing.assert_array_equal(before == 0, after == 0)
        np.testing.assert_array_equal(selected_before.sum(axis=2), selected_after.sum(axis=2))
        np.testing.assert_array_equal(np.sort(np.where(selected_before, 0, before), axis=2),
                                      np.sort(np.where(selected_after, 0, after), axis=2))
        if np.any((after != 0) & (plan.times_by_edge[after] >= clock[start + chunk, None, None])):
            raise ValueError("A relaxed swap includes history at or after the focal timestamp")
        if np.any(np.diff(after, axis=2) < 0):
            raise ValueError("A relaxed swap is out of chronological order")

    for i, source in enumerate(SOURCES):
        for j, replacement in enumerate(SOURCES):
            if i != j:
                mask = (focal == i) & (requested == j)
                pair = plan.coverage[source][replacement]
                if pair["requested"] != int(mask.sum()) or pair["accepted"] != int((mask & plan.admitted).sum()):
                    raise ValueError("Reported swap coverage does not match the plan")


def audit(data, sources, strict_run, output):
    sys.path.extend(str(sources / revision) for revision in (UPSTREAM, TGB))
    from m1_cert_learned import GRAPHMIXER_NEIGHBORS, inputs

    manifest_path = data / "manifest.json"
    contract_path = strict_run / "contract.json"
    strict = json.loads(contract_path.read_text())
    if strict["partition_manifest_sha256"] != sha256(manifest_path) or strict["seed"] != SEED:
        raise ValueError("Strict and relaxed runs must use the same frozen folds and seed")
    folds = json.loads(manifest_path.read_text())["pairs"]
    models = {name: {} for name in LEARNED}
    for pair, split in folds.items():
        observed, times, start, stop = load_fold(data, split)
        relation_codes = {name: i for i, name in enumerate(SOURCES)}
        relations = observed["relation"].map(relation_codes).to_numpy(dtype=np.int64)
        src, dst, clock, _, marks = inputs(observed, times)
        for name, folder in LEARNED.items():
            width = GRAPHMIXER_NEIGHBORS if name == "GraphMixer" else 31
            args = (name, relations, src, dst, clock, marks, start, stop, width, SEED)
            baseline = build_swap_plan(*args)
            prior = json.loads((strict_run / folder / pair / "fit.json").read_text())
            if baseline.coverage != prior["swap_coverage"]:
                raise ValueError(f"Strict coverage changed for {name} {pair}")
            genuine, admitted, coverage = baseline.genuine, baseline.admitted, baseline.coverage
            del baseline
            relaxed = build_swap_plan(*args, preserve_positions=False)
            np.testing.assert_array_equal(relaxed.genuine, genuine)
            if np.any(admitted & ~relaxed.admitted):
                raise ValueError(f"A previously accepted target was lost for {name} {pair}")
            verify_relaxed(relaxed, relations, clock, start, stop)
            models[name][pair] = {"strict": coverage, "relaxed": relaxed.coverage}
            print(f"{name} {pair}: {admitted.sum():,} → {relaxed.admitted.sum():,} accepted swaps", flush=True)
            del genuine, admitted, relaxed

    summary = {
        name: {mode: coverage_total({pair: {"swap_coverage": stats[mode]} for pair, stats in results.items()})
               for mode in ("strict", "relaxed")}
        for name, results in models.items()
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    dump(output, {"manifest_sha256": sha256(manifest_path), "strict_contract_sha256": sha256(contract_path),
                  "planner_sha256": sha256(Path(__file__).with_name("m1_cert_r.py")),
                  "seed": SEED, "folds": models, "summary": summary})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("data", "sources", "strict-run", "output"):
        parser.add_argument(f"--{option}", type=lambda path: Path(path).resolve(), required=True)
    audit(**vars(parser.parse_args()))

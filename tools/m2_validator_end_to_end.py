"""Time both CERT finalists from the admitted observation prefix through the fitted scores."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from file_context import DAY, sha256
from file_context_baselines import dump
from m2_preprocessing import FAMILIES, Settings, TypedPreprocessing
from m2_validator_arrival import NeighborValidator
from m2_validator_graph_review import load_short
from m2_validator_graph_stream import ProfileGraph
from m2_validator_periods import fixed_periods
from m2_validator_replication import DATA
from prepare_m1_splits import timestamp
from run_m1_baselines import load_fold
from run_m1_tgn import prepare_adtg_observations
from run_m2_preprocessing import ROOT, cert_marks, focal_marks, read_manifest, require_run_path


def prefix_evidence(obs, t, begin, end, origin):
    at = perf_counter()
    index, events, query, fields, order = prepare_adtg_observations(obs.iloc[:end], t[:end])
    prep = TypedPreprocessing(index, events, Settings(origin), cert_marks(index, events, fields))
    indexed = perf_counter()
    rows = slice(begin, end)
    schema, values = prep.summarize(query.take(rows), events[1][rows], focal_marks(fields[rows]))
    names = tuple(f"{family}:{n}" for family, cols in zip(FAMILIES, schema, strict=True) for n in cols)
    export = np.argsort(order[rows])
    np.testing.assert_array_equal(order[rows][export], np.arange(begin, end))
    return (names, np.column_stack(values)[export], events[1][rows][export], query.user[rows][export],
            query.computer[rows][export], indexed-at, perf_counter()-indexed)


def verify_fold(name, block, meta, manifest, out, width, limit):
    obs, t, _, s = load_fold(DATA, manifest)
    split = int(block["split"])
    names = tuple(block["names"])
    graph_ref = load_short(ROOT / "runs/m2-validator-transitions-short-v1", name, meta["sha256"],
                           ("neighbor", "source", "target"))
    density = NeighborValidator(names, block["X"][:split], block["relation"][:split], block["time"][:split], block["cut"])
    graph = ProfileGraph(block)
    bins = (t[s:] // width)
    starts = np.r_[0, np.flatnonzero(bins[1:] != bins[:-1])+1, len(bins)]
    origin = timestamp(manifest["warmup"]["start_inclusive"])
    stages, delays, families = [], [], {}
    completed = 0.
    checks = []
    for number, (lo, hi) in enumerate(zip(starts[:-1], starts[1:], strict=True)):
        if limit and number >= limit:
            break
        begin = perf_counter()
        cols, x, relation, source, target, indexing, summary = prefix_evidence(obs, t, s+lo, s+hi, origin)
        source_time = t[s+lo:s+hi]
        actual = slice(split+lo, split+hi)
        if cols != names:
            raise ValueError("Prefix feature schema changed")
        np.testing.assert_array_equal(relation, block["relation"][actual])
        np.testing.assert_array_equal(source, block["source"][actual])
        np.testing.assert_array_equal(target, block["target"][actual])
        before = perf_counter()
        d = density.score(names, x, relation, source_time)
        scored = perf_counter()
        g = graph.score(x, relation, source_time, source, target)
        ready = perf_counter()
        # Verification below is outside simulated service. Endpoint remapping checks are negligible.
        for family in FAMILIES:
            columns = [i for i, n in enumerate(names) if n.partition(":")[0] == family]
            current, expected = x[:, columns], block["X"][actual][:, columns]
            unequal = (current != expected) & ~(np.isnan(current) & np.isnan(expected))
            families[family] = families.get(family, 0) + int(unequal.sum())
        discrepancies = [np.count_nonzero(v != graph_ref[k][lo:hi]) for k,v in
                         (("neighbor", d), ("source", g[0]), ("target", g[1]))]
        if any(discrepancies) or any(families.values()):
            dump(out / f"{name}-difference.json", {"bin_number": number, "family_cells": families,
                                                  "score_differences": list(map(int, discrepancies))})
            raise ValueError(f"Prefix feature or score discrepancy at batch {number}")
        available = (int(bins[lo])+1)*width
        completed = max(completed, available) + (ready-begin)
        delays.extend(completed-source_time)
        stages.append((indexing, summary, scored-before, ready-scored, ready-begin))
        checks.append(int(hi-lo))
        if (number+1) % 24 == 0:
            print(name, number+1, "batches", sum(checks), "rows", round(np.sum(stages,axis=0)[-1],1),
                  "service seconds", flush=True)
    aggregate = np.asarray(stages)
    delay = np.asarray(delays)
    report = {"rows": sum(checks), "batches": len(checks), "total_possible_batches": len(starts)-1,
              "source_width_seconds": width, "elapsed_by_stage": dict(zip(
              ("prefix_and_index", "all_evidence", "density", "graph", "total_service"), aggregate.sum(axis=0).tolist())),
              "service_seconds_p50_p95_p99_max": np.quantile(aggregate[:, -1], [.5,.95,.99,1]).tolist(),
              "delay_seconds_p50_p95_p99_max": np.quantile(delay, [.5,.95,.99,1]).tolist(),
              "after_one_hour": int((delay>3600).sum()), "after_two_hours": int((delay>7200).sum()),
              "after_five_minutes": int((delay>300).sum()), "after_ten_minutes": int((delay>600).sum()),
              "different_feature_cells": families, "different_scores": 0}
    if len(delay) == len(t)-s:
        from file_context import DAY
        from file_context_baselines import selected_queue
        from m2_validator_graph_review import review
        days = t[s:]//DAY
        ready = t[s:]+delay <= (days+1)*DAY
        heads, _ = review(graph_ref["neighbor"], {"graph": (graph_ref["source"]+graph_ref["target"])/2}, t[s:], block["tie"])
        controls = {"neighbor": heads["original"], "graph":heads["graph-10"]}
        report["late_at_day_close"] = int((~ready).sum())
        report["unavailable_selected_rows"] = {
            name: int((~ready[selected_queue(v, days, block["tie"], 50)]).sum()) for name,v in controls.items()}
    dump(out / f"{name}.json", report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--width", type=int, default=3600)
    cli.add_argument("--max-batches", type=int, default=0, help="Optional per-fold limit beginning at the official boundary")
    cli.add_argument("--pair", choices=("august", "october", "december"), help="Limit the raw-prefix replay to one standard fold")
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    if args.width <= 0 or args.max_batches < 0:
        cli.error("Width must be positive and the per-fold limit must be nonnegative")
    require_run_path(args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    contract = {"code_sha256": sha256(Path(__file__)), "width": args.width, "max_batches": args.max_batches, "pair":args.pair}
    path = args.output / "contract.json"
    if path.exists() and json.loads(path.read_text()) != contract:
        raise ValueError("Existing run uses a different contract")
    dump(path, contract)
    manifests, _ = read_manifest(DATA)
    with threadpool_limits(1):
        for pair, data, info in fixed_periods():
            if args.pair and pair != args.pair:
                continue
            if not (args.output / f"{pair}.json").exists():
                verify_fold(pair, data, info, manifests[pair], args.output, args.width, args.max_batches)

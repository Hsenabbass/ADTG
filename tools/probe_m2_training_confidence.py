"""Audit training confidence on observed CERT rows before fitting or using annotations."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from file_context_baselines import dump
from file_context_matched_r import digest
from m2_preprocessing import Settings, TypedPreprocessing
from m2_tgn_forest_head import prepare_observations
from m2_training_confidence import contrast_confidence, joint_mark_confidence
from prepare_m1_splits import timestamp
from run_m1_baselines import load_fold
from run_m2_preprocessing import ROOT, cert_marks, focal_marks, read_manifest, require_run_path
import three_relation_study as study


def measure(index, events, fields, query, genuine, plan, first, stop, warmup):
    pre = TypedPreprocessing(index, events, Settings(warmup), cert_marks(index, events, fields))
    return contrast_confidence(pre, query, events[1], genuine, plan, first, stop, focal_marks, index.users)


def measure_joint(index, events, fields, query, genuine, plan, first, stop, warmup, ordinary):
    pre = TypedPreprocessing(index, events, Settings(warmup), cert_marks(index, events, fields))
    same = np.all(genuine.endpoints[first:stop] == plan.ordinary.endpoints, axis=1)
    return joint_mark_confidence(pre, query.take(slice(first,stop)),events[1][first:stop],
        focal_marks(genuine.clock_marks[first:stop].numpy()),focal_marks(plan.ordinary.clock_marks.numpy()),
        same & plan.ordinary_valid, ordinary)


def probe(fold, output):
    started = perf_counter()
    require_run_path(output)
    output.mkdir(parents=True, exist_ok=False)
    data = ROOT / "local_data/m1-development-v1"
    records, manifest = read_manifest(data)
    record = records[fold]
    obs, time, first, stop = load_fold(data, record)
    index, events, query, fields, _, _ = prepare_observations(obs, time, first, stop)
    genuine = study.examples(index, query, fields)
    plan = study.make_plan(index, events, query, fields, first, stop)
    weight_start = perf_counter()
    weights = measure(index, events, fields, query, genuine, plan, first, stop, timestamp(record["warmup"]["start_inclusive"]))
    weight_seconds = perf_counter()-weight_start
    np.savez_compressed(output/"weights.npz", ordinary=weights.ordinary, cross=weights.cross)
    dump(output/"audit.json", dict(fold=fold, manifest_sha256=manifest, first=first, stop=stop,
        plan_sha256=digest(plan.ordinary_valid, plan.ordinary.endpoints, plan.ordinary.clock_marks.numpy(),
                           plan.r_relation, plan.r_endpoints, *(b.numpy() for b in plan.r_fields)),
        weight_sha256=digest(weights.ordinary, weights.cross), weighting_seconds=weight_seconds,
        preparation_seconds=perf_counter()-started, **weights.audit))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", required=True, choices=("august","october","december"))
    parser.add_argument("--output", type=Path, required=True)
    with threadpool_limits(1):
        probe(**vars(parser.parse_args()))

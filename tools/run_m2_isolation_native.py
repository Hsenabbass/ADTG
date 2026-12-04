"""Fit Isolation Graph on a frozen native development sample."""
import argparse
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import m2_native_validator_training as study
from m1_native_samples import ROOT, metrics
from m2_study_inputs import require_run_path
from m2_isolation_native_training import train
from m2_isolation_graph import RelationFeatureCatalog, IsolationTreeForest
from file_context import sha256


def load_sample(name, contract):
    """Recover tuning labels in replay order exclusively in the pre-test interval."""
    fit, test = contract["fit_boundaries"][1], contract["fit_boundaries"][-2]
    if name in ("theia", "atlas"):
        import run_m1_theia, run_m1_atlas
        module, func = ((run_m1_theia, "load_data") if name == "theia" else (run_m1_atlas, "read_export"))
        original = getattr(module, func)
        earlier = []
        def read(*args, **kwargs):
            res = original(*args, **kwargs)
            start, _, eval_start, end = contract["sample"]["source_rows"]
            assert start + test == eval_start
            if name == "theia":
                earlier.append(res[1][start + fit:eval_start].copy())
            else:
                data = res[0]
                ids = np.unique(np.r_[data.source[start:end], data.target[start:end]])
                earlier.append(np.isin(ids, list(set.union(*res[2].values()))))
            return res
        with patch.object(module, func, read):
            sample = study.new_sample(name)
        return sample, earlier[0]
    sample = study.new_sample(name)
    if name == "spedia":
        frame, _, _ = study.spedia.load_observations(study.SPEDIA)
        return sample, study.spedia.labels_for(study.SPEDIA, frame.id.iloc[sample.order[fit:test]])
    import pandas as pd
    from prepare_m1_splits import read_answers
    from run_m1_baselines import load_fold
    obs, time, _, stop = load_fold(study.CERT, study.read(study.CERT / "manifest.json")["pairs"]["october"])
    obs = obs.iloc[stop-test:].reset_index(drop=True).iloc[sample.order[fit:test]]
    assert np.array_equal(obs.timestamp, sample.events[0][fit:test])
    answers = read_answers(ROOT / "Data/CERT/answers", int(sample.events[0][fit]), int(sample.events[0][test]), obs)
    keys = ["relation","id"]
    return sample, pd.MultiIndex.from_frame(obs[keys]).isin(pd.MultiIndex.from_frame(answers[keys]))


def chunk_features(sample, prep, marker, a, b):
    sl = slice(a, b)
    q = sample.query.take(sl)
    return RelationFeatureCatalog.build(prep, q, sample.events[1][sl], marker(sample.fields[sl], q),
                                       sample.fields[sl], slice(0, 0))


def run(name, out, use_r=True):
    from time import perf_counter
    started = perf_counter()
    contract = study.native_contract(name)
    sample, labels = load_sample(name, contract)
    study.require_sample(sample, contract["sample"])
    fit, graph, cal = study.checked_boundaries(sample, contract)
    out.mkdir(parents=True)
    prep, marker = study.adapter(replace(sample, stop=fit, test=fit))
    sample.index.relations.clear()
    print(f"{name}: verified boundaries {contract['fit_boundaries']}; preparing fit features", flush=True)
    a0 = sample.first
    for a in range(a0, fit, 4096):
        b = min(fit, a + 4096)
        batch = chunk_features(sample, prep, marker, a, b)
        if a == a0:
            schema = batch
            raw = np.empty((fit-a0, batch.n_features), dtype=np.float32)
            focal = np.empty((fit-a0, batch.focal_attrs.shape[1]), dtype=np.float32)
        assert batch.names == schema.names
        raw[a-a0:b-a0], focal[a-a0:b-a0] = batch.raw_values, batch.focal_attrs
    available = np.isfinite(raw)
    mean = np.zeros(raw.shape[1], dtype=np.float32)
    std = np.ones_like(mean)
    for j in range(len(mean)):
        v = raw[available[:,j],j]
        if len(v):
            mean[j] = np.mean(v)
            scale = np.std(v)
            std[j] = scale if scale > 1e-4 else 1.
    forest = IsolationTreeForest.fit(replace(schema, raw_values=raw, available=available),
                                     sample.events[1][a0:fit], 0, trees=64, psi=256, use_cross=use_r, seed=42)
    del available, batch
    print(f"{name}: fitted 64 trees per relation on {fit-a0:,} events, {raw.shape[1]} features", flush=True)
    train(sample, labels, (fit, graph, cal), prep, marker, chunk_features,
          schema, raw, focal, mean, std, forest, out, started, use_r)
    print(f"{name}: finished", flush=True)


def replay(name, folder):
    contract = study.native_contract(name)
    record = study.read(folder / "contract.json")
    if record["sample"] != contract["sample"] or record["stages"] != contract["fit_boundaries"]:
        raise ValueError("Saved native sample contract differs")
    sample = study.new_sample(name)
    study.require_sample(sample, contract["sample"])
    scores = folder / "scores.npz"
    result = study.read(folder / "result.json")
    if sha256(scores) != result["score_sha256"]:
        raise ValueError("Saved Isolation Graph scores changed")
    with np.load(scores, allow_pickle=False) as arrays:
        for arm in ("selected", "default"):
            values = arrays[arm]
            if (values.shape != (sample.end - sample.test,) or not np.isfinite(values).all()
                    or metrics(sample, values) != result[arm]):
                raise ValueError(f"{name} {arm} metrics did not replay")
    print(f"{name}: reproduced selected and default aggregate results")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--use-r", action=argparse.BooleanOptionalAction, default=True,
                        help="Train with cross-relation questions (default: enabled)")
    parser.add_argument("dataset", choices=("cert", "spedia", "theia", "atlas"))
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--output", type=Path, help="Fit into a fresh ignored run directory")
    destination.add_argument("--replay", type=Path, help="Verify aggregates from existing frozen scores")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(1):
        if args.replay:
            replay(args.dataset, args.replay)
        else:
            require_run_path(args.output)
            run(args.dataset, args.output, args.use_r)

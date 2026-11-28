"""Score an event by its strongest calibrated neural or predictive change evidence."""
from argparse import ArgumentParser
import json
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import logit
import torch

from src.data.loaders import load_events
from src.data.pipeline import membership_sha256, sha256
from src.eval.study_splits import load_study_frames
from src.models.relation_forecast import empirical_tail
from tools.calibrate_joint_forecast import neural_reference
from tools.compare_partner_allocation import block_labels, budget_results
from tools.overnight_relation_forecast import Postings, SCOPES, previous_counts, proportions, upper_surprise
from tools.overnight_relation_forecast import run as forecast
from tools.overnight_review import read
from tools.overnight_study import OUT, PREPARED, RECORD
from tools.preservation_review import ranks


def fit_window_change(origin, size, training):
    record = read(RECORD / f"forecast_f{origin}_{size}.json")
    stream = load_events(PREPARED, "train")
    _, stop, end = read(RECORD / "split_lock.json")[f"overnight_{origin}_{size}k"]["offsets"]
    history = pd.concat([load_events(PREPARED, "warmup"), stream.iloc[:end]], ignore_index=True)
    vocab, frequencies = np.unique(training.relation_id, return_counts=True)
    population = (np.r_[frequencies, 0] + .5) / (len(training) + (len(vocab)+1)*.5)
    postings = Postings(history, vocab)
    # Include the validation prefix as a reproducibility check on the restored count model.
    validation = stream.iloc[stop:end]
    both = pd.concat([training, validation], ignore_index=True)
    pairs = {}
    reference = pd.read_parquet(OUT / f"forecast_f{origin}_{size}.parquet")
    for name, keys in (("actor", SCOPES[0]), ("pair", SCOPES[2])):
        values = restored_tail(postings, both, name, keys, record, population, vocab)
        expected = reference[f"{name}_tail_10"].to_numpy()
        np.testing.assert_allclose(values[len(training):], expected, rtol=1e-8, atol=1e-8)
        pairs[name] = values[:len(training)], expected
    return pairs


def restored_tail(postings, observations, name, keys, record, population, vocab):
    fitted = record["models"][name]
    params = [np.log(fitted["endpoint_prior_weight"]), np.log(fitted["kappa"])]
    if name == "pair":
        params.extend((np.log(fitted["pair_prior_weight"]), logit(fitted["actor_weight"])))
    old = previous_counts(postings, observations, keys)
    recent = postings.counts(observations, keys, 7, 0)
    category = pd.Index(vocab).get_indexer(observations.relation_id)
    loc = np.arange(len(observations)), np.where(category >= 0, category, len(vocab))
    q = proportions(params, old, population)[loc]
    return upper_surprise(q, fitted["kappa"], recent[loc], recent.sum(axis=1))


def calibration_scores(folder, fit, job, frames):
    checkpoint = folder / fit["attempt"] / fit["checkpoints"][str(job["step"])]
    assert sha256(checkpoint) == job["checkpoint_sha256"]
    return neural_reference(checkpoint,frames,1000)


def permutation_check(table, neural_tail, change_tail):
    rng = np.random.default_rng(42)
    groups = list(table.groupby(["day", "relation_id"], observed=True).indices.values())
    result = []
    for _ in range(24):
        swapped = change_tail.copy()
        for ids in groups:
            if len(ids) > 1:
                swapped[ids] = np.roll(change_tail[ids], rng.integers(1,len(ids)))
        rank = ranks(table, -np.log(np.minimum(neural_tail, swapped)))
        result.append([int((table.label.eq(1) & rank.le(k)).sum()) for k in (50,100)])
    return result


def run(origin, size, seed, arm, *, matched_exposure=False):
    t0 = perf_counter()
    if not (RECORD / f"forecast_f{origin}_{size}.json").exists():
        forecast(origin, size)
    folder = OUT / "runs" / f"f{origin}_{size}_{arm}_s{seed}"
    summary = read(folder / "summary.json")
    assert summary["complete"]
    fit, = [j for j in summary["jobs"].values() if j["stage"] == "fit"]
    split = f"overnight_{origin}_{size}k"
    frames = load_study_frames(PREPARED, "full", split, include_validation=False)
    table = pd.read_parquet(OUT / f"forecast_f{origin}_{size}.parquet")[["timestamp", "relation_id","action_id","day"]]
    record = read(RECORD / "split_lock.json")[split]
    assert membership_sha256(frames["train"].event_idx) == record["fit_sha"]
    assert membership_sha256(table.index) == record["val_sha"]
    changes = fit_window_change(origin, size, frames["train"])
    cal_shift, change = changes["pair"]
    actor_cal, actor_change = changes["actor"]
    actor_p = np.exp(-actor_change)
    actor_tail = np.maximum(actor_p, empirical_tail(actor_cal, actor_change, actor_p))
    model_tail = np.exp(-change)
    shift_tail = np.maximum(model_tail, empirical_tail(cal_shift, change, model_tail))
    table = table.join(block_labels(PREPARED, table.index))
    report = {}
    steps = ({200: (10,), 350: (6,), 500: (4,)}[size] if matched_exposure else (5, 10))
    for step in steps:
        job, = [j for j in summary["jobs"].values() if j["stage"] == "score" and j["step"] == step]
        path = folder / job["attempt"] / "predictions.parquet"
        assert sha256(path) == job["artifacts"][path.name]
        predictions = pd.read_parquet(path).set_index("event_idx").score
        assert table.index.equals(predictions.index)
        start = perf_counter()
        cache = OUT / f"calibration_f{origin}_{size}_{arm}_s{seed}_{step}.npz"
        if cache.is_file():
            with np.load(cache) as saved:
                assert saved["fit_sha"].item() == record["fit_sha"]
                assert saved["checkpoint"].item() == job["checkpoint_sha256"]
                cal_neural = saved["neural"]
        else:
            cal_neural = calibration_scores(folder, fit, job, frames)
        np.savez_compressed(OUT / f"calibration_f{origin}_{size}_{arm}_s{seed}_{step}.npz",
                            neural=cal_neural, change=cal_shift, actor=actor_cal, fit_sha=record["fit_sha"],
                            checkpoint=job["checkpoint_sha256"])
        neural = empirical_tail(cal_neural, predictions.to_numpy(), 1 - predictions.to_numpy())
        table[f"base_{step}"] = predictions
        table[f"change_{step}"] = change
        table[f"joint_{step}"] = -np.log(np.minimum(neural, shift_tail))
        table[f"actor_joint_{step}"] = -np.log(np.minimum(neural, actor_tail))
        table[f"shift_dominated_{step}"] = shift_tail < neural
        elapsed = perf_counter()-start
        result = {method:budget_results(table, method, "base", step) for method in ("base","change","joint","actor_joint")}
        result["checkpoint_sha256"] = job["checkpoint_sha256"]
        result["fit_calibration_seconds"] = elapsed
        result["shuffled_hits_50_100"] = permutation_check(table, neural, shift_tail)
        for k in (50,100):
            top = ranks(table, table[f"joint_{step}"]).le(k)
            result["joint"][str(k)]["change_dominated_alerts"] = int((top & table[f"shift_dominated_{step}"]).sum())
        report[str(step)] = result
    prefix = "equal_exposure" if matched_exposure else "joint"
    table[[c for c in table if c.startswith(("base_","change_","joint_","actor_joint_","shift_dominated_"))]].to_parquet(
        OUT / f"{prefix}_f{origin}_{size}_{arm}_s{seed}.parquet")
    report["total_seconds"] = perf_counter()-t0
    (RECORD / f"{prefix}_f{origin}_{size}_{arm}_s{seed}.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("origin", type=int)
    p.add_argument("size", type=int)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--arm", default="base")
    p.add_argument("--matched-exposure", action="store_true")
    args = p.parse_args()
    if args.origin == 4:
        assert (RECORD / "confirmation_lock.json").exists() and (RECORD / "forecast_lock.json").exists()
    torch.set_num_threads(4)
    run(args.origin, args.size, args.seed, args.arm, matched_exposure=args.matched_exposure)

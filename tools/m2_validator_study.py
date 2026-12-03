"""Score fixed CERT folds using the M2.1 evidence cache and pinned M2.3 validators."""

import argparse
import json
import sys
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import torch

from file_context import sha256, DAY
from file_context_baselines import dump
from prepare_m1_splits import PAIRS, DAILY_BUDGET
from run_m1_baselines import read_export, score_metrics
from run_m2_preprocessing import ROOT, read_manifest, require_run_path

PIN = "7c8cd30df9524963f46d52ec61de1ef503397544"
REF_FILES = ("validator_contract.py", "validator_calibration.py", "validator_models.py")


def load_reference(folder):
    import subprocess
    for name in REF_FILES:
        expected = subprocess.check_output(["git", "show", f"{PIN}:tools/{name}"], cwd=ROOT)
        if (folder / name).read_bytes() != expected:
            raise ValueError(f"Use the pinned validator source for {name}")
    sys.path.insert(0, str(folder.resolve()))


def load_cache(folder, pair):
    base = folder / pair
    meta = json.loads((base / "metadata.json").read_text())
    path = base / "evidence.npz"
    if meta["sha256"] != sha256(path) or meta["pair"] != pair:
        raise ValueError("Evidence cache or fold identity changed")
    with np.load(path, allow_pickle=False) as cache:
        return {key: cache[key] for key in cache.files}, meta


def make_bundle(data):
    from validator_contract import EvidenceBundle, EvidenceNodeSpec
    x = data["X"]
    positions = {name: i for i, name in enumerate(data["names"])}
    rel, names = data["relation"], data["relations"]

    def field(template):
        if "{}" not in template:
            return x[:, positions[template]]
        out = np.full(len(rel), np.nan, dtype=np.float32)
        for i, name in enumerate(names):
            mask = rel == i
            out[mask] = x[mask, positions[template.format(name)]]
        return out

    columns, support, nodes = [], [], []
    def add(name, scope, reference, value, count=None):
        nodes.append(EvidenceNodeSpec(name, scope, reference))
        columns.append(value)
        support.append(np.full(len(rel), np.nan) if count is None else count)

    history = np.expm1(field("structural:{}/source/cumulative").astype(float))
    add("tgn", "event", "self_history", data["tgn"])
    add("pair_share", "pair", "self_history", -field("structural:{}/pair/cumulative_share_of_source"), history)
    add("pooled_pair_share", "pair", "self_history", -field("structural:pooled/pair/cumulative_share_of_source"),
        np.expm1(field("structural:pooled/source/cumulative").astype(float)))
    add("source_burst", "src", "self_history", field("structural:{}/source/3600/relative"),
        4 * field("structural:3600/reference_windows"))
    add("unusual_hour", "src", "self_history", -field("temporal:{}/source/current_hour_probability"), history)
    add("pair_gap", "pair", "self_history", np.abs(field("temporal:{}/pair/log_age_minus_gap_median")),
        32 * field("temporal:{}/pair/gap_support"))
    add("action", "pair", "self_history", field("context:{}/activity/pair/surprisal"),
        np.expm1(field("context:{}/activity/pair/reference_support").astype(float)))
    add("group_affinity", "pair", "peer_group", -field("graph:pair_log_affinity"),
        np.expm1(field("graph:pair_log_expected").astype(float)))
    add("component", "pair", "peer_group", 1-field("graph:same_component"))
    add("peer_burst", "src", "peer_group", field("graph:source_peer_rate_delta"),
        np.expm1(field("graph:source_peer_log_count").astype(float)))
    raw = np.column_stack(columns)
    split = int(data["split"])
    def part(region):
        time = data["time"][region]
        vals = raw[region]
        return EvidenceBundle(tuple(nodes), np.arange(len(raw))[region], time, rel[region], vals,
                              np.isfinite(vals), np.column_stack(support)[region],
                              np.broadcast_to(time[:,None], vals.shape))
    return part(slice(None, split)), part(slice(split, None))


def prior_peak(values, times, sources, relations, width=3600):
    """Strongest strictly earlier score at the same source in any other relation."""
    from collections import defaultdict, deque
    queues = defaultdict(deque)
    result = np.zeros(len(times))
    bounds = np.r_[0, np.flatnonzero(np.diff(times)) + 1, len(times)]
    categories = np.unique(relations)
    for start, stop in zip(bounds[:-1], bounds[1:], strict=True):
        t = times[start]
        for i in range(start, stop):
            for other in categories:
                if other == relations[i]:
                    continue
                q = queues[sources[i], other]
                while q and q[0][0] < t-width:
                    q.popleft()
                if q:
                    result[i] = max(result[i], q[0][1])
        for i in range(start, stop):
            q = queues[sources[i], relations[i]]
            while q and q[-1][1] <= values[i]:
                q.pop()
            q.append((t, values[i]))
    return result


def fit_models(data, seed):
    from validator_calibration import EvidenceCalibrator
    from validator_models import VALIDATOR_REGISTRY
    ref, val = make_bundle(data)
    scaler = EvidenceCalibrator(m0=5).fit(ref)
    train, test = scaler.transform(ref), scaler.transform(val)
    scores, costs = {}, {}
    def save(name, values, start):
        scores[name] = values
        costs[name] = perf_counter()-start
    for i, name in enumerate(val.evidence_ids):
        start = perf_counter()
        values = test.u[:,i]
        save("clue-"+name, np.where(np.isfinite(values), values, 0), start)
    scores["tgn"] = val.raw_value[:,0]
    for name in ("calibrated_mean", "fisher", "fisher_brown", "cauchy_cct", "chow_liu_sym_per_rel", "masked_autoencoder"):
        start = perf_counter()
        config = {"mi_threshold": 0.02} if name == "chow_liu_sym_per_rel" else {}
        if name == "masked_autoencoder":
            config = {"hidden_dim": 6, "mask_prob": .25}
        model = VALIDATOR_REGISTRY[name](**config).fit(train, seed=seed)
        save(name, model.score(test), start)
    start = perf_counter()
    forest = IsolationForest(n_estimators=256, max_samples=1024, random_state=seed, n_jobs=1)
    def design(evidence):
        return np.column_stack((np.nan_to_num(evidence.z), evidence.availability))
    forest.fit(design(train))
    save("clue_forest", -forest.score_samples(design(test)), start)
    # An independent vote from each evidence family. Graph clues share one vote.
    start = perf_counter()
    families = ((0,), (1,2,3), (4,5), (6,), (7,8,9))
    values = np.stack([np.max(np.where(test.availability[:,ix], test.u[:,ix], -np.inf), axis=1)
                       for ix in families], axis=1)
    available = np.isfinite(values)
    family_score = np.where(available, values, 0).sum(axis=1)/available.sum(axis=1)
    save("family_mean", family_score, start)
    start = perf_counter()
    anchor = np.r_[train.u[:,0], test.u[:,0]]
    earlier = prior_peak(anchor, data["time"], data["source"], data["relation"])[len(train.u):]
    save("tgn_review_prior_hour", test.u[:,0] + 0.5 * earlier, start)
    return scores, costs


def freeze(output, pair, metadata, scores, costs):
    if (output/pair).exists():
        raise FileExistsError(output/pair)
    with TemporaryDirectory(dir=output) as temp:
        stage = Path(temp)/pair
        stage.mkdir()
        for name, arr in scores.items():
            if arr.shape != (metadata["validation_rows"],) or not np.isfinite(arr).all():
                raise ValueError(f"Invalid scores for {name}")
        path = stage/"scores.npz"
        np.savez_compressed(path, **scores)
        dump(stage/"freeze.json", {"score_sha256": sha256(path), "evidence_sha256": metadata["sha256"],
             "manifest_sha256": metadata["manifest_sha256"], "seconds": costs, "arms": sorted(scores)})
        stage.rename(output/pair)


def evaluate(output):
    data = ROOT/"local_data/m1-development-v1"
    records, manifest_hash = read_manifest(data)
    scores = {}
    for pair in PAIRS:
        folder = output/pair
        meta = json.loads((folder/"freeze.json").read_text())
        path = folder/"scores.npz"
        if sha256(path) != meta["score_sha256"] or meta["manifest_sha256"] != manifest_hash:
            raise ValueError("Frozen ranking or population changed")
        with np.load(path) as arrays:
            if sorted(arrays.files) != meta["arms"]:
                raise ValueError("Score manifest differs from saved arms")
            scores[pair] = {name: arrays[name] for name in arrays.files}
    output_metrics = {}
    for pair, methods in scores.items():
        rec = records[pair]
        info = rec["validation"]
        obs = read_export(data, info["observations"], usecols=["relation","id"], dtype=str)
        annotations = read_export(data, info["labels"], usecols=["relation","id"], dtype=str)
        y = obs.set_index(["relation","id"]).index.isin(annotations.set_index(["relation","id"]).index)
        for name, values in methods.items():
            metrics, _ = score_metrics(data, rec, values, DAILY_BUDGET)
            output_metrics.setdefault(name,{})[pair] = {**metrics, "auroc": float(roc_auc_score(y, values))}
    dump(output/"results.json", output_metrics)
    for name, folds in output_metrics.items():
        print(name, [f["overall"]["case_hits"] for f in folds.values()],
              round(mean(f["overall"]["average_precision"] for f in folds.values()),5),
              sum(f["overall"]["event_hits"] for f in folds.values()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare","evaluate"])
    parser.add_argument("--cache", type=Path, default=ROOT/"runs/m2-validator-evidence-v1")
    parser.add_argument("--reference", type=Path, default=ROOT/"runs/m2-validator-reference-v1/tools")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    require_run_path(args.output)
    if args.action == "prepare":
        load_reference(args.reference)
        args.output.mkdir(parents=True, exist_ok=False)
        dump(args.output/"contract.json", {"reference_commit": PIN, "seed": args.seed, "pairs": list(PAIRS),
             "code_sha256": sha256(Path(__file__)), "daily_budget": DAILY_BUDGET})
        torch.set_num_threads(1)
        with threadpool_limits(limits=1):
            for pair in PAIRS:
                cache, metadata = load_cache(args.cache, pair)
                scores, costs = fit_models(cache, args.seed)
                freeze(args.output, pair, metadata, scores, costs)
                print(pair, "frozen", flush=True)
    else:
        evaluate(args.output)

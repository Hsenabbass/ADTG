"""Follow four weekly validator refreshes after restarting the observer with frozen weights."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import matched_r_training as tgn
import three_relation_study as upstream
from file_context import DAY, sha256
from file_context_baselines import dump
from file_context_order import ACTIONS
from m2_preprocessing import FAMILIES, Settings, TypedPreprocessing
from m2_validator_earlier_period import evaluate, reuse_checkpoints
from m2_validator_finalists import local_distance
from m2_validator_longitudinal import DATA as CERT
from m2_validator_review import calibrated
from prepare_m1_splits import PAIRS, read_observations
from run_m1_tgn import prepare_adtg_observations
from run_m2_preprocessing import FEATURE_BATCH, ROOT, cert_marks, focal_marks, require_run_path


def cold_scores(index, events, query, fields, order, parent):
    examples = upstream.examples(index, query, fields)
    shape = (index.users+index.hosts, len(index.names), tgn.HIDDEN)
    count = len(order)
    blocks, = tgn.tape(events, (0, count), *shape[:2], len(ACTIONS), 0, None)
    model = tgn.RelationTGN(examples, len(ACTIONS)).requires_grad_(False).eval()
    result = {}
    for name in ("r_tgn", "plain_tgn"):
        source = parent / name
        fit = json.loads((source/"fit.json").read_text())
        if sha256(source/"checkpoint.pt") != fit["checkpoint_sha256"]:
            raise ValueError("Trained weights changed")
        model.load_state_dict(torch.load(source/"checkpoint.pt", weights_only=True, map_location="cpu")["model"])
        values = tgn.replay_path(model, torch.zeros(shape), blocks, examples, 0, count)
        result[name] = values[np.argsort(order)]
    return result


def trajectory(spec, mode):
    origin, train, fit_end, start, end = spec["bounds"]
    reference = start-7*DAY
    capture = reference if mode=="cold" else origin
    parent = ROOT/spec["checkpoint_parent"]
    obs = read_observations(CERT/"r5.2", capture, end)
    time = obs.timestamp.to_numpy()
    first, previous_ref, ref = np.searchsorted(time, (train, fit_end, reference))
    if mode == "warm":
        replay = reuse_checkpoints(obs, time, first, previous_ref, parent, additional_cuts=(ref,))
        logits = {k:v[ref-previous_ref:] for k,v in replay.items()}
    index, events, query, fields, order = prepare_adtg_observations(obs, time)
    if mode == "cold":
        logits = cold_scores(index, events, query, fields, order, parent)
    prep = TypedPreprocessing(index, events, Settings(capture), cert_marks(index, events, fields))
    relation = events[1][np.argsort(order)]
    np.testing.assert_array_equal(np.asarray(index.names)[relation], obs.relation.to_numpy())

    def evidence(lo, hi):
        parts = []
        for cursor in range(lo, hi, FEATURE_BATCH):
            selected = slice(cursor, min(cursor+FEATURE_BATCH, hi))
            _, values = prep.summarize(query.take(selected), events[1][selected], focal_marks(fields[selected]))
            parts.append(np.column_stack([v for k,v in zip(FAMILIES, values, strict=True) if k in ("temporal","context")]))
        aligned = np.argsort(order[lo:hi])
        np.testing.assert_array_equal(order[lo:hi][aligned], np.arange(lo, hi))
        return np.concatenate(parts)[aligned]

    prior = evidence(ref, np.searchsorted(time, start))
    scores = {}
    for week in range(spec["weeks"]):
        today = start+7*week*DAY
        lo, cut, split, stop = np.searchsorted(time, [today-7*DAY, today-3*DAY, today, today+7*DAY])
        future = evidence(split, stop)
        distance = local_distance(np.concatenate((prior, future)), relation[lo:stop], cut-lo, 0, 42)
        cr, vr = relation[cut:split], relation[split:stop]
        neighbor = calibrated(distance[:split-cut], distance[split-cut:], cr, vr)
        current = {"neighbor":neighbor}
        for key, values in logits.items():
            current[key] = values[split-ref:stop-ref]
            current[key+"-calibrated"] = calibrated(values[cut-ref:split-ref], current[key], cr, vr)
        blend = (neighbor+current["r_tgn-calibrated"])/2
        current["blend"] = blend
        current["one-week-backoff"] = blend if mode=="cold" and week==0 else neighbor
        for name, value in current.items():
            scores.setdefault(f"{mode}-{name}", []).append(value)
        prior = future
    selected = obs.timestamp>=start
    keys = (obs.loc[selected,"relation"]+":"+obs.loc[selected,"id"]).to_numpy(dtype=str)
    row_hash = hashlib.sha256(keys.tobytes()+time[selected].tobytes()).hexdigest()
    return {k:np.concatenate(v) for k,v in scores.items()}, row_hash


def freeze(out):
    prior = ROOT/"runs/m2-validator-reserve-confirmation-v1/suite.json"
    spec = json.loads(prior.read_text())
    for pair in spec:
        start = spec[pair]["bounds"][-2]+7*DAY
        spec[pair]["bounds"][-2:] = [start, start+28*DAY]
        spec[pair].update(weeks=4, selection="Four refreshes beginning one week after the reserve comparison starts",
                          backoff="Mean calibrated R-on and neighbor in the first cold scoring week, then neighbor")
        spec[pair].pop("reservations")
    dump(out/"suite.json", {"periods":spec, "source_suite_sha256":sha256(prior), "code_sha256":sha256(Path(__file__))})
    for pair, cfg in spec.items():
        if (out/pair).exists():
            raise FileExistsError(out/pair)
        with TemporaryDirectory(dir=out) as scratch:
            stage = Path(scratch)/"frozen"
            stage.mkdir()
            begin = perf_counter()
            warm, warm_hash = trajectory(cfg, "warm")
            cold, cold_hash = trajectory(cfg, "cold")
            if cold_hash != warm_hash:
                raise ValueError("Cold and warm scores used different source events")
            scores = {**warm, **cold}
            count = len(scores["warm-neighbor"])
            if any(v.shape != (count,) or not np.isfinite(v).all() for v in scores.values()):
                raise ValueError("Incomplete observer trajectory")
            dump(stage/"contract.json", cfg)
            np.savez_compressed(stage/"scores.npz", **scores)
            dump(stage/"freeze.json", {"rows":count, "row_sha256":warm_hash, "scores_sha256":sha256(stage/"scores.npz"),
                 "contract_sha256":sha256(stage/"contract.json"), "seconds":perf_counter()-begin})
            stage.rename(out/pair)
            print(pair, count, "warm and restarted observers frozen", flush=True)
    dump(out/"freeze.json", {"suite_sha256":sha256(out/"suite.json"), "folds":{p:sha256(out/p/"freeze.json") for p in PAIRS}})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze","evaluate"))
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    require_run_path(args.output)
    if args.action == "freeze":
        args.output.mkdir(parents=True, exist_ok=False)
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        with threadpool_limits(1):
            freeze(args.output)
    else:
        registered = json.loads((args.output/"freeze.json").read_text())
        if sha256(args.output/"suite.json")!=registered["suite_sha256"] or any(
                sha256(args.output/p/"freeze.json")!=registered["folds"][p] for p in PAIRS):
            raise ValueError("A frozen comparison changed")
        for pair in PAIRS:
            evaluate(args.output/pair)

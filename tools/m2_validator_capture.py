"""Change only the start of observed CERT history while keeping validator reference and review rows fixed."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from file_context import DAY, sha256
from file_context_baselines import dump
from m2_preprocessing import FAMILIES, Settings, TypedPreprocessing
from m2_validator_directory import DIRECTORY, department
from m2_validator_finalists import score as finalists
from m2_validator_graph_review import review
from m2_validator_longitudinal import DATA as CERT
from m2_validator_replication import DATA
from m2_validator_study import evaluate, freeze, load_cache
from m2_validator_transitions import study as transitions
from prepare_m1_splits import PAIRS, read_observations, timestamp
from run_m1_baselines import load_fold, read_export
from run_m1_tgn import prepare_adtg_observations
from run_m2_preprocessing import FEATURE_BATCH, ROOT, cert_marks, focal_marks, read_manifest, require_run_path


def study(pair, record, digest, history, directory, output, support_ablation=False):
    cached, meta = load_cache(ROOT / "runs/m2-validator-evidence-v1", pair)
    if digest != meta["manifest_sha256"]:
        raise ValueError("Fixed scoring rows changed")
    start = meta["reference_start"]
    origin = timestamp(record["warmup"]["start_inclusive"]) if history == "original" else start-int(history)*DAY
    end = int(cached["time"][-1])+1
    begin = perf_counter()
    obs = read_observations(CERT / "r5.2", origin, end)
    t = obs.timestamp.to_numpy()
    ref = int(np.searchsorted(t, start))
    s = int(cached["split"])
    np.testing.assert_array_equal(t[ref:], cached["time"])
    fixed = read_export(DATA, record["validation"]["observations"], usecols=["relation", "id"], dtype={"id": str})
    key = (obs.relation + ":" + obs.id).to_numpy()
    np.testing.assert_array_equal(key[ref+s:], (fixed.relation + ":" + fixed.id).to_numpy())
    index, events, q, fields, order = prepare_adtg_observations(obs, t)
    prep = TypedPreprocessing(index, events, Settings(origin), cert_marks(index, events, fields))
    projected = []
    for pos in range(ref, len(t), FEATURE_BATCH):
        part = slice(pos, min(pos+FEATURE_BATCH, len(t)))
        schema, values = prep.summarize(q.take(part), events[1][part], focal_marks(fields[part]))
        projected.append(np.column_stack([v for f, v in zip(FAMILIES, values, strict=True) if f in ("temporal", "context")]))
    names = [f"{f}:{c}" for f, cols in zip(FAMILIES, schema, strict=True) if f in ("temporal", "context") for c in cols]
    idx = np.argsort(order[ref:])
    x = np.concatenate(projected)[idx]
    cols = [i for i, n in enumerate(cached["names"]) if n.partition(":")[0] in ("temporal", "context")]
    np.testing.assert_array_equal(np.asarray(cached["names"])[cols], names)
    before = cached["X"][:, cols]
    changed = (x != before) & ~(np.isnan(x) & np.isnan(before))
    if history == "original" and changed.any():
        raise ValueError("Original observation origin failed to reproduce M2.1")
    block = {"X": x, "time": t[ref:], "relation": events[1][ref:][idx], "source": q.user[ref:][idx],
             "target": q.computer[ref:][idx], "relations": index.names, "names": names, "tgn": cached["tgn"],
             "cut": int(np.searchsorted(t[ref:], t[ref+s]-3*DAY)), "split": s, "tie": key[ref+s:]}
    np.testing.assert_array_equal(block["relation"], cached["relation"])
    prep_seconds = perf_counter()-begin
    if support_ablation:
        from m2_validator_support import study as measure_support
        scored, diagnostics = measure_support(block)
        cost = {}
        dump(output / f"{pair}-support.json", diagnostics)
    else:
        scores, cost = finalists(block)
        graph, _ = transitions(block, 8, 42)
        np.testing.assert_array_equal(scores["neighbor"], graph["neighbor"])
        dept = department(obs, directory)[ref+s:]
        ranked, _ = review(scores["neighbor"], {"graph": (graph["source"]+graph["target"])/2,
                "frequency": graph["profile_frequency"], "department": dept}, t[ref+s:], key[ref+s:])
        scored = {k: scores[k] for k in ("neighbor", "context", "temporal", "context_temporal", "relation_tgn")}
        scored.update({k: ranked[k] for k in ("original", "graph-10", "frequency-10", "department-10")})
        scored["department"] = dept
    freeze(output, pair, meta, scored, {**cost, "preparation": prep_seconds, "total": perf_counter()-begin})
    dump(output/pair/"capture.json", {"origin": origin, "original_origin": timestamp(record["warmup"]["start_inclusive"]),
         "reference_start": start, "extra_or_fewer_observation_rows": len(obs)-sum(record[k]["events"] for k in ("warmup","train","validation")),
         "validation_rows_with_changes": int(changed[s:].any(axis=1).sum()),
         "changed_cells": {f: int(changed[s:, [i for i, n in enumerate(names) if n.startswith(f+":")]].sum())
                           for f in ("context", "temporal")},
         "changed_availability": int((np.isfinite(x[s:]) != np.isfinite(before[s:])).sum())})
    print(pair, history, "frozen", round(perf_counter()-begin, 1), flush=True)


def restarted_readouts(pair, record, digest, history, output):
    """Replay held-out checkpoints with the TGN and all input histories starting at the same capture origin."""
    import matched_r_training as tgn
    import three_relation_study as study_tgn
    import torch
    from file_context_order import ACTIONS
    from m2_validator_replicates import load_upstream
    from m2_validator_review import calibrated

    began = perf_counter()
    observed, times, first, validation = load_fold(DATA, record)
    metadata = json.loads((ROOT / "runs/m2-validator-evidence-v1" / pair / "metadata.json").read_text())
    ref = int(np.searchsorted(times, metadata["reference_start"]))
    if metadata["manifest_sha256"] != digest or validation - ref != metadata["reference_rows"]:
        raise ValueError("Checkpoint reference population changed")
    origin = 0 if history == "original" else int(np.searchsorted(times, metadata["reference_start"] - int(history)*DAY))
    if history != "original" and (metadata["reference_start"] - int(history)*DAY) < timestamp(record["warmup"]["start_inclusive"]):
        raise ValueError("Requested history precedes the fixed observation export")
    captured = observed.iloc[origin:].reset_index(drop=True)
    index, events, query, fields, order = prepare_adtg_observations(captured, times[origin:])
    genuine = study_tgn.examples(index, query, fields)
    shape = (index.users + index.hosts, len(index.names), tgn.HIDDEN)
    targets = np.where(events[-1] >= ref-origin, events[-1], -1)
    boundaries = [0, first, ref, len(captured)] if history == "original" else sorted({0, ref-origin, len(captured)})
    blocks = tgn.tape((*events[:-1], targets), boundaries, *shape[:2], len(ACTIONS), 0, None)
    export = np.argsort(order[ref-origin:])
    np.testing.assert_array_equal(order[ref-origin:][export] + origin, np.arange(ref, len(times)))
    relation = events[1][ref-origin:][export]
    np.testing.assert_array_equal(np.asarray(index.names)[relation], observed.relation.iloc[ref:].to_numpy())
    split = validation-ref
    cut = int(np.searchsorted(times[ref:], times[validation] - 3*DAY))
    parent = ROOT / f"runs/m2-validator-capture-{history}-v1" / pair
    cap = json.loads((parent / "capture.json").read_text())
    frozen = json.loads((parent / "freeze.json").read_text())
    expected_origin = timestamp(record["warmup"]["start_inclusive"]) if history=="original" else metadata["reference_start"]-int(history)*DAY
    if (cap["origin"] != expected_origin or frozen["manifest_sha256"] != digest
            or frozen["score_sha256"] != sha256(parent / "scores.npz")):
        raise ValueError("Matched neighbor capture changed")
    with np.load(parent / "scores.npz") as prior:
        scores = {"neighbor": prior["neighbor"]}
    diagnostics = {"capture_origin": expected_origin, "pre_reference_events": ref-origin, "checkpoints": {}}
    network = tgn.RelationTGN(genuine, len(ACTIONS)).requires_grad_(False).eval()
    for recipe in ("r_tgn", "plain_tgn"):
        for seed in (42, 43, 44):
            name = f"{recipe}-{seed}"
            path = ROOT / "runs/m2-validator-backbones-v1" / name
            archived, fit = load_upstream(path, pair, metadata, split)
            network.load_state_dict(torch.load(path / pair / "checkpoint.pt", weights_only=True, map_location="cpu")["model"])
            state = torch.zeros(shape)
            for warmup in blocks[:-1]:
                tgn.replay_path(network, state, warmup)
            replay = tgn.replay_path(network, state, blocks[-1], genuine, ref-origin, len(captured))[export]
            if history == "original":
                np.testing.assert_array_equal(replay, archived)
            anchor = calibrated(replay[cut:split], replay[split:], relation[cut:split], relation[split:])
            if history == "original":
                control = ROOT/f"runs/m2-validator-refit-{name}-v2"/pair
                fixed = json.loads((control/"freeze.json").read_text())
                if sha256(control/"scores.npz") != fixed["score_sha256"]:
                    raise ValueError("Original calibrated control changed")
                with np.load(control/"scores.npz") as original:
                    np.testing.assert_array_equal(anchor, original["relation_tgn"])
            scores[name] = replay[split:]
            scores[f"{name}-calibrated"] = anchor
            scores[f"{name}-blend"] = (anchor+scores["neighbor"])/2
            diagnostics["checkpoints"][name] = {"sha256": fit["checkpoint_sha256"],
                "mean_abs_logit_change": float(np.mean(np.abs(replay[split:]-archived[split:]))),
                "reference_rows_excluded_from_fit": split}
    freeze(output, pair, metadata, scores, {"total": perf_counter()-began})
    diagnostics["calibration_rows"] = split-cut
    dump(output / pair / "restart.json", diagnostics)
    print(pair, history, "restart frozen", round(perf_counter()-began, 1), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--history", choices=("original", "0", "14", "90"), required=True,
                     help="Days of prehistory before the first validator fitting event, or the original M1 origin")
    cli.add_argument("--support-ablation", action="store_true", help="Run the support-coordinate controls on this observation origin")
    cli.add_argument("--restart", action="store_true", help="Restart TGN memory and input histories on the same observation origin")
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.restart and (args.history == "90" or args.support_ablation):
        cli.error("Restart uses original, zero or 14 days with the matching frozen neighbor")
    require_run_path(args.output)
    args.output.mkdir(parents=True, exist_ok=False)
    manifest, digest = read_manifest(DATA)
    directory = pd.read_csv(DIRECTORY, usecols=["user_id", "department"], dtype=str).set_index("user_id").department
    dump(args.output/"contract.json", {"capture_days_before_reference": args.history, "support_ablation": args.support_ablation, "restart": args.restart,
         "unchanged_logits_manifest": digest, "directory_sha256": sha256(DIRECTORY), "code_sha256": sha256(Path(__file__))})
    with threadpool_limits(1):
        if args.restart:
            import torch
            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)
        for pair in PAIRS:
            if args.restart:
                restarted_readouts(pair, manifest[pair], digest, args.history, args.output)
            else:
                study(pair, manifest[pair], digest, args.history, directory, args.output, args.support_ablation)
    evaluate(args.output)

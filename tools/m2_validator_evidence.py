"""Materialize arrival evidence and frozen TGN scores on the fixed CERT folds."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
import torch

import matched_r_training as tgn
import three_relation_study as study
from file_context import DAY, sha256
from file_context_baselines import dump
from file_context_order import ACTIONS
from m2_preprocessing import FAMILIES, Settings, TypedPreprocessing
from prepare_m1_splits import PAIRS, timestamp
from run_m1_baselines import frozen, load_fold
from run_m1_tgn import prepare_adtg_observations
from run_m2_preprocessing import FEATURE_BATCH, ROOT, R_ON_FOLDER, cert_marks, focal_marks, read_manifest, require_run_path


def prepare_fold(data, baseline, folder, pair, record, manifest_sha, reference_days=7, families=FAMILIES):
    start = perf_counter()
    observed, times, first, stop = load_fold(data, record)
    cutoff = timestamp(record["validation"]["start_inclusive"]) - reference_days * DAY
    ref = int(np.searchsorted(times, cutoff))
    if not first < ref < stop:
        raise ValueError("Requested reference period must be inside training")
    source = baseline / R_ON_FOLDER / pair
    contract = baseline / "contract.json"
    if json.loads(contract.read_text())["partition_manifest_sha256"] != manifest_sha:
        raise ValueError("TGN checkpoint belongs to another manifest")
    fit = frozen(source, sha256(contract), len(times) - stop)
    index, events, query, fields, order = prepare_adtg_observations(observed, times)
    genuine = study.examples(index, query, fields)
    shape = index.users + index.hosts, len(index.names), tgn.HIDDEN
    network = tgn.RelationTGN(genuine, len(ACTIONS))
    checkpoint = torch.load(source / "checkpoint.pt", weights_only=True, map_location="cpu")
    network.load_state_dict(checkpoint["model"])
    network.requires_grad_(False).eval()
    targets = np.where(events[-1] >= ref, events[-1], -1)
    blocks = tgn.tape((*events[:-1], targets), (0, first, stop, len(times)), *shape[:2], len(ACTIONS), first, None)
    state = torch.zeros(shape)
    tgn.replay_path(network, state, blocks[0])
    training = tgn.replay_path(network, state, blocks[1], genuine, ref, stop)
    validation = tgn.replay_path(network, state, blocks[2], genuine, stop, len(times))
    positions = np.argsort(order[ref:])
    logits = np.concatenate((training, validation))[positions]
    np.testing.assert_array_equal(logits[stop-ref:], np.load(source / "scores.npy"))
    del network, state, blocks, genuine, checkpoint
    replay_seconds = perf_counter() - start
    settings = Settings(timestamp(record["warmup"]["start_inclusive"]))
    pipeline = TypedPreprocessing(index, events, settings, cert_marks(index, events, fields))
    parts = []
    for batch in range(ref, len(times), FEATURE_BATCH):
        section = slice(batch, batch + FEATURE_BATCH)
        schema, values = pipeline.summarize(query.take(section), events[1][section], focal_marks(fields[section]))
        parts.append(np.column_stack([v for f,v in zip(FAMILIES,values,strict=True) if f in families]))
    features = np.concatenate(parts)[positions]
    names = [f"{family}:{col}" for family, columns in zip(FAMILIES, schema, strict=True) if family in families for col in columns]
    relation = events[1][ref:][positions]
    np.testing.assert_array_equal(np.asarray(index.names)[relation], observed.relation.to_numpy()[ref:])
    dest = folder / pair
    if dest.exists():
        raise FileExistsError(dest)
    with TemporaryDirectory(dir=folder) as temp:
        stage = Path(temp) / pair
        stage.mkdir()
        path = stage / "evidence.npz"
        np.savez_compressed(path, X=features, names=np.array(names), tgn=logits, relation=relation,
                            relations=np.array(index.names), time=times[ref:], source=query.user[ref:][positions],
                            target=query.computer[ref:][positions], split=stop-ref)
        dump(stage / "metadata.json", {"pair": pair, "manifest_sha256": manifest_sha, "sha256": sha256(path),
             "checkpoint_sha256": fit["checkpoint_sha256"], "baseline_score_sha256": fit["score_sha256"],
             "families": list(families), "reference_days": reference_days, "reference_start": cutoff, "reference_rows": stop-ref, "validation_rows": len(times)-stop,
             "reference_uses_upstream_training_rows": True, "replay_seconds": replay_seconds,
             "total_seconds": perf_counter()-start, "columns": len(names),
             "code_sha256": {name: sha256(Path(__file__).with_name(name)) for name in
                             ("m2_preprocessing.py", "m2_preprocessing_groups.py", Path(__file__).name)}})
        stage.rename(dest)
    print(pair, features.shape, round(perf_counter()-start, 1), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--pair", choices=tuple(PAIRS), action="append")
    cli.add_argument("--reference-days", type=int, default=7)
    cli.add_argument("--families", choices=FAMILIES, nargs="+", default=FAMILIES)
    args = cli.parse_args()
    require_run_path(args.output)
    args.output.mkdir(exist_ok=True, parents=True)
    data = ROOT / "local_data/m1-development-v1"
    records, manifest_sha = read_manifest(data)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1):
        for pair in args.pair or PAIRS:
            prepare_fold(data, ROOT / "runs/m1-tgn-v1", args.output, pair, records[pair], manifest_sha, args.reference_days, args.families)

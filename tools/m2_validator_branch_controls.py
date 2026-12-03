"""Replay Husein's frozen-branch controls on the original CERT validation population."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from file_context import sha256
from file_context_baselines import dump
from m2_validator_longitudinal import DATA, STUDY, evaluate_long
from m2_validator_study import PIN, REF_FILES, load_reference
from run_m2_preprocessing import ROOT, require_run_path


def reproduce(stage, workspace):
    tools = workspace / "tools"
    tools.mkdir()
    for name in (*REF_FILES, "extract_validator_evidence.py"):
        (tools / name).write_bytes(subprocess.check_output(["git", "show", f"{PIN}:tools/{name}"], cwd=ROOT))
    load_reference(tools)
    from extract_validator_evidence import (
        EVIDENCE_NODES, extract_all_clues, load_stream_until_val, verify_against_brute_force_oracle,
    )
    from validator_calibration import EvidenceCalibrator
    from validator_contract import EvidenceBundle
    from validator_models import VALIDATOR_REGISTRY

    started = perf_counter()
    data = workspace / "observations"
    data.mkdir()
    manifest = json.loads((STUDY / "manifest.json").read_text())
    for name in manifest["relations"]:
        (data / f"{name}.csv").symlink_to(DATA / "r5.2" / f"{name}.csv")
    (data / "2009-12.csv").symlink_to(DATA / "r5.2/LDAP/2009-12.csv")
    stream, cutoffs, (warm, stop, end), _, sources = load_stream_until_val(data)
    if list(cutoffs) != manifest["cutoffs"] or any(sources[k] != manifest["source_sha256"][k]
                                                    for k in manifest["relations"]):
        raise ValueError("Branch and archive observation contracts differ")
    with np.load(STUDY / "validation-targets.npz") as expected:
        for name, field in (("raw_id", "raw_id"), ("time", "time"), ("relation_id", "relation")):
            np.testing.assert_array_equal(stream[name][stop:], expected[field])
    raw, avail, support = extract_all_clues(stream)
    oracle = verify_against_brute_force_oracle(stream, raw, avail, support)
    time, relation = stream["time"], stream["relation_id"]
    del stream

    def bundle(part):
        ts = time[part]
        # The pinned extractor stores raw values and support in float32 before calibration.
        return EvidenceBundle.create(
            EVIDENCE_NODES, np.arange(len(ts)), ts, relation[part], raw[part].astype(np.float32).astype(float),
            avail[part], np.broadcast_to(ts[:, None], (len(ts), len(EVIDENCE_NODES))),
            support[part].astype(np.float32).astype(float),
        )

    train, test = bundle(slice(warm, stop)), bundle(slice(stop, end))
    del raw, avail, support
    durations = {"extraction": perf_counter() - started}
    hashes = {}

    def save(name, values):
        if len(values) != end - stop or not np.isfinite(values).all():
            raise ValueError("Incomplete branch score array")
        path = stage / f"{name}.npy"
        np.save(path, values)
        hashes[name] = sha256(path)

    for j, name in ((0, "pair_novelty"), (1, "dept_dst_crossing"), (5, "action_role_rarity")):
        observed = train.raw_value[train.availability[:, j], j]
        missing = observed.min() - 1 if len(observed) else -1
        save(name, np.where(test.availability[:, j], test.raw_value[:, j], missing))
    began = perf_counter()
    calibrator = EvidenceCalibrator(m0=5).fit(train)
    a, b = calibrator.transform(train), calibrator.transform(test)
    del train, test
    durations["calibration"] = perf_counter() - began
    for name in ("fisher", "fisher_brown", "cauchy_cct", "chow_liu_sym_per_rel"):
        began = perf_counter()
        cfg = {"mi_threshold": .02} if name == "chow_liu_sym_per_rel" else {}
        model = VALIDATOR_REGISTRY[name](**cfg).fit(a, seed=42)
        save(name, model.score(b))
        durations[name] = perf_counter() - began
    cache = ROOT / "runs/m2-validator-long-cache-v1"
    dump(stage / "freeze.json", {"start": 0, "scores": hashes, "cache_sha256": sha256(cache / "cache.json"),
                                "source_sha256": sources, "branch": PIN, "seconds": durations, "oracle": oracle})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    require_run_path(args.output)
    if args.output.exists():
        raise FileExistsError(args.output)
    with TemporaryDirectory(dir=args.output.parent) as scratch, threadpool_limits(1):
        temp = Path(scratch)
        stage = temp / "frozen"
        stage.mkdir()
        reproduce(stage, temp)
        stage.rename(args.output)
    evaluate_long(ROOT / "runs/m2-validator-long-cache-v1", args.output)

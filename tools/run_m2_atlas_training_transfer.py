"""Compare anchored R with the two recorded ATLASv2 TGN controls."""

import argparse
from dataclasses import asdict
from pathlib import Path
from shutil import copyfile

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from file_context import sha256
from file_context_baselines import dump
from file_context_matched_r import digest
from m1_theia_evidence import BATCH, query_at, relation_history
from m1_theia_tgn import GenuineExamples, fit_tgn, replay
from matched_r_training import HIDDEN, RelationTGN
from m2_training_objectives import OBJECTIVES, ObjectiveTGN, anchored_penalty
from run_m1_atlas import DATA, RUN, atlas_metrics, atomic_dump, read_export
from run_m2_preprocessing import ROOT, require_run_path
from run_m2_training_objectives import read
from typed_evidence import RelationEvidence


ARMS = {"ordinary": "adtg-tgn-off", "standard-r": "adtg-tgn-on", "anchored-r-interaction": "adtg-tgn-on"}
REFERENCE_ROWS = 50_000


def observations(*, annotations):
    data, split, labels, _, hashes = read_export(ROOT / DATA, annotations=annotations)
    reference = read(ROOT / RUN / "contract.json")
    expected = reference["dataset_sha256"]
    visible = {name: sha for name, sha in expected.items() if not name.startswith("ground_truth/")}
    actual_split = dict(asdict(split), boundaries=list(split.boundaries), checkpoints=list(split.checkpoints))
    if hashes != (expected if annotations else visible) or actual_split != reference["split"]:
        raise ValueError("ATLAS input or split differs from the frozen M1 reference")
    return data, split, labels, visible


def warmup_reference(data, first):
    if first < REFERENCE_ROWS:
        raise ValueError("Expected enough ATLAS observations before fitting")
    start = int(np.searchsorted(data.time, data.time[first - REFERENCE_ROWS]))
    means = []
    supported = np.bincount(data.relation[:first], minlength=len(data.relation_names))
    for relation in range(len(data.relation_names)):
        if not supported[relation]:
            fields = RelationEvidence.describe_fields(data.relation_names[relation], (relation,))
            means.append(torch.zeros(len(fields)))
            continue
        layer = relation_history(data, relation, first)
        totals = np.zeros(len(layer.fields), dtype=np.float64)
        for lo in range(start, first, BATCH):
            values = layer.summarize(query_at(data, lo, min(first, lo + BATCH))).values
            totals += values.sum(axis=0, dtype=np.float64)
        means.append(torch.from_numpy((totals / (first - start)).astype(np.float32)))
    return start, tuple(means), supported.tolist()


def replay_control(data, split, evidence, original, output):
    first, validation, test, end = split.boundaries
    reference = read(original / "result.json")
    if reference["selected_epoch"] != split.epochs:
        raise ValueError("ATLAS control used a different checkpoint epoch")
    n = len(data.relation_names)
    genuine = GenuineExamples(data, evidence, first)
    model = RelationTGN(genuine, n).eval()
    checkpoint = f"epoch-{split.epochs}.pt"
    copyfile(original / checkpoint, output / checkpoint)
    model.load_state_dict(torch.load(output / checkpoint, weights_only=True))
    state = torch.zeros((data.nodes, n, HIDDEN))
    last = np.full(data.nodes * n, -1, dtype=np.int64)
    replay(model, data, state, last, 0, validation)
    for period, lo, hi in (("validation", validation, test), ("test", test, end)):
        name = f"{period}-scores.npy"
        if sha256(original / name) != reference[f"{period}_sha256"]:
            raise ValueError("The recorded ATLAS control score has changed")
        np.testing.assert_array_equal(replay(model, data, state, last, lo, hi, genuine),
                                      np.load(original / name, allow_pickle=False))
        copyfile(original / name, output / name)
    return {**{key: reference[key] for key in ("initialization_sha256", "selected_epoch", "trace",
                    "r_swaps", "r_weight", "swap_by_relation")}, "recorded_m1_scores_reproduced": True,
            "recorded_m1_checkpoint_reused": True, "recorded_m1_fit_sha256": sha256(original / "result.json")}


def fit(output, *, reuse_m1_controls=False):
    require_run_path(output)
    data, split, _, hashes = observations(annotations=False)
    original = ROOT / RUN
    first, _, _, end = split.boundaries
    evidence = original / "evidence"
    cache = read(evidence / "manifest.json")
    if (cache["input_contract"] != sha256(original / "contract.json")
            or (cache["first"], cache["stop"]) != (first, end)
            or any(sha256(Path(__file__).with_name(name)) != value for name, value in cache["code"].items())):
        raise ValueError("ATLAS evidence cache differs from the frozen M1 source and feature contract")
    start, means, support = warmup_reference(data, first)
    output.mkdir(parents=True, exist_ok=False)
    contract = dict(dataset_sha256=hashes, split=asdict(split), arms=list(ARMS), initialization_seed=42,
                    contrast_seed=42, evidence_manifest_sha256=sha256(evidence / "manifest.json"),
                    warmup_reference_rows=[start, first], warmup_relation_counts=dict(zip(data.relation_names, support, strict=True)),
                    warmup_mean_sha256=digest(*(m.numpy() for m in means)),
                    control_source="recorded M1 checkpoints and exact score replay" if reuse_m1_controls else "fresh refits",
                    r_binary_fraction=.75, source_sha256={name: sha256(Path(__file__).with_name(name)) for name in
                        ("run_m2_atlas_training_transfer.py", "m2_training_objectives.py", "m1_theia_tgn.py",
                         "matched_r_training.py", "run_m1_atlas.py")})
    dump(output / "contract.json", contract)
    frozen, fits = {}, {}
    order = ("anchored-r-interaction", "ordinary", "standard-r") if reuse_m1_controls else ARMS
    for arm in order:
        method = ARMS[arm]
        cfg = OBJECTIVES[arm]
        stage = output / arm
        stage.mkdir()
        reference = original / method
        if reuse_m1_controls and arm != "anchored-r-interaction":
            info = replay_control(data, split, evidence, reference, stage)
            print(f"{arm}: recorded ATLAS checkpoint replayed exactly", flush=True)
        else:
            info = fit_arm(data, split, evidence, reference, stage, means, arm, method, cfg)
        dump(stage / "fit.json", info)
        fits[arm] = info
        frozen[arm] = {name: sha256(stage / name) for name in
                       (f"epoch-{split.epochs}.pt", "validation-scores.npy", "test-scores.npy", "fit.json")}
    if any(len({f[key] for f in fits.values()}) != 1 for key in ("initialization_sha256", "selected_epoch")):
        raise ValueError("Unmatched ATLAS initialization or selected epoch")
    if reuse_m1_controls:
        if fits["anchored-r-interaction"]["swap_by_relation"] != fits["standard-r"]["swap_by_relation"]:
            raise ValueError("ATLAS R proposals or acceptance differ from the recorded M1 fit")
    elif len({f["plan_sha256"] for f in fits.values()}) != 1:
        raise ValueError("Unmatched ATLAS contrast plans")
    schedules = {tuple((t["targets"], t["ordinary"], t["optimizer_steps"]) for t in f["trace"])
                 for f in fits.values()}
    if len(schedules) != 1 or any(a["r_swaps"] != b["r_swaps"] for a, b in
            zip(fits["standard-r"]["trace"], fits["anchored-r-interaction"]["trace"], strict=True)):
        raise ValueError("Unmatched ATLAS fitting coverage")
    atomic_dump(output / "freeze.json", dict(contract_sha256=sha256(output / "contract.json"), arms=frozen))


def fit_arm(data, split, evidence, reference, stage, means, arm, method, cfg):
    fit_options = {"cross_penalty": anchored_penalty} if arm == "anchored-r-interaction" else {}
    def network(genuine, actions):
        return ObjectiveTGN(genuine, actions, cfg, 0, warmup_means=means)
    validation, test, info = fit_tgn(data, None, method, stage, split=split, evidence=evidence,
                                    network_factory=network, **fit_options)
    provenance = read(reference / "result.json")
    if arm != "anchored-r-interaction" and info["initialization_sha256"] != provenance["initialization_sha256"]:
        raise ValueError("ATLAS control initialization differs from M1")
    for period, scores in (("validation", validation), ("test", test)):
        name = f"{period}-scores.npy"
        if arm != "anchored-r-interaction":
            if sha256(reference / name) != provenance[f"{period}_sha256"]:
                raise ValueError("The recorded ATLAS control score has changed")
            np.testing.assert_array_equal(scores, np.load(reference / name, allow_pickle=False))
        np.save(stage / name, scores, allow_pickle=False)
    info["recorded_m1_scores_reproduced"] = arm != "anchored-r-interaction"
    return info


def evaluate(output):
    require_run_path(output)
    freeze_path = output / "freeze.json"
    frozen = read(freeze_path)
    contract = read(output / "contract.json")
    checkpoint = f"epoch-{contract['split']['epochs']}.pt"
    if frozen["contract_sha256"] != sha256(output / "contract.json") or set(frozen["arms"]) != set(ARMS):
        raise ValueError("Incomplete ATLAS freeze")
    for arm, hashes in frozen["arms"].items():
        if (set(hashes) != {checkpoint, "validation-scores.npy", "test-scores.npy", "fit.json"}
                or any(sha256(output / arm / name) != value for name, value in hashes.items())):
            raise ValueError("Changed ATLAS frozen artifacts")
    data, split, labels, visible = observations(annotations=True)
    if visible != contract["dataset_sha256"]:
        raise ValueError("ATLAS evaluation sources differ from fitting")
    test = split.boundaries[2]
    result = {arm: atlas_metrics(data, test, labels, np.load(output / arm / "test-scores.npy", allow_pickle=False))
              for arm in ARMS}
    atomic_dump(output / "results.json", dict(freeze_sha256=sha256(freeze_path), models=result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fit", "evaluate"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reuse-m1-controls", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(1):
        if args.command == "fit":
            fit(args.output, reuse_m1_controls=args.reuse_m1_controls)
        else:
            evaluate(args.output)

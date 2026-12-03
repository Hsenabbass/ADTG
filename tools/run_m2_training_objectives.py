"""Fit matched training objectives on CERT observations, then evaluate frozen score bundles."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from file_context import DAY, sha256
from file_context_baselines import dump
from file_context_matched_r import digest
from file_context_order import ACTIONS
import matched_r_training as tgn
from m2_tgn_forest_head import prepare_observations
from m2_relation_examples import previous_clock_plan, previous_relation_plan
from m2_preprocessing_sampler import GuidedRun
from m2_training_objectives import OBJECTIVES, ObjectiveTGN, anchored_penalty
from m2_training_confidence import weighted_penalty, within_relation_penalty
from prepare_m1_splits import timestamp
from run_m2_adaptive_sampler import cert_metrics, cert_observations
from probe_m2_training_confidence import measure, measure_joint
from run_m1_baselines import load_fold
from run_m2_forest_hybrids import evaluate as evaluate_scores, freeze_scores
from run_m2_preprocessing import ROOT, read_manifest, require_run_path
from run_m2_score_fusion import calibration_start
import three_relation_study as study

DATA = ROOT / "local_data/m1-development-v1"
SOURCE = Path(__file__).resolve().parent
MARCH_CONTRACT = ROOT / "runs/m2-adaptive-sampler-v1/cert/contract.json"
CODE = ("m2_training_objectives.py", "matched_r_training.py", "three_relation_study.py",
        "typed_evidence.py", "typed_history_counts.py", "file_context_tgn.py", "m2_tgn_forest_head.py",
        "run_m2_training_objectives.py", "run_m1_baselines.py", "evaluate_three_relation.py",
        "m2_training_confidence.py", "m2_preprocessing.py", "probe_m2_training_confidence.py",
        "audit_m2_sampler_preprocessing.py", "m2_relation_examples.py", "m2_preprocessing_sampler.py",
        "m2_forest_sampler.py", "m2_preprocessing_groups.py", "run_m2_score_fusion.py",
        "run_m2_forest_hybrids.py", "run_m2_adaptive_sampler.py")


def read(path):
    return json.loads(path.read_text())


def population(fold):
    if fold == "march":
        return read(MARCH_CONTRACT), sha256(MARCH_CONTRACT)
    records, manifest = read_manifest(DATA)
    return records[fold], manifest


def observations(fold, record):
    if fold != "march":
        observed, times, first, stop = load_fold(DATA, record)
        return observed, times, first, stop, timestamp(record["warmup"]["start_inclusive"])
    observed, first, stop = cert_observations(ROOT / "Data/CERT", False)
    times = observed["timestamp"].to_numpy()
    if [0, first, stop, len(times)] != record["cuts"] or (
        int(times[0]), int(times[-1])) != (record["dataset"]["first_observation"], record["dataset"]["last_observation"]):
        raise ValueError("March observations differ from the recorded development interval")
    return observed, times, first, stop, int(times[0])


@contextmanager
def epoch_budget(epochs):
    previous = study.EPOCHS
    try:
        study.EPOCHS = epochs
        yield
    finally:
        study.EPOCHS = previous


def audit_plan(index, events, genuine, plan, first, stop):
    true = genuine.endpoints[first:stop]
    ordinary = true != plan.ordinary.endpoints
    donor = true != plan.r_endpoints
    result = {}
    for r, name in enumerate(index.names):
        focal = events[1][first:stop] == r
        result[name] = {"targets": int(focal.sum()), "ordinary": {
            "unavailable": int((focal & ~plan.ordinary_valid).sum()),
            "replace_source": int((focal & ordinary[:, 0]).sum()),
            "replace_target": int((focal & ordinary[:, 1]).sum()),
            "replace_mark": int((focal & plan.ordinary_valid & ~ordinary.any(axis=1)).sum())}, "r": {}}
        for j, rel in enumerate(index.names):
            if j == r:
                continue
            selected = focal & (plan.r_relation == j)
            roles = np.bincount(donor[selected, 0].astype(int) + 2 * donor[selected, 1], minlength=4)
            if roles[0] or np.any(ordinary[focal].all(axis=1)):
                raise ValueError("An admitted contrast fails its role contract")
            result[name]["r"][rel] = {
                "requested": plan.audit[name]["r_assigned"][rel], "accepted": int(selected.sum()),
                **dict(zip(("source_only", "target_only", "both"), map(int, roles[1:]), strict=True))}
    return result


def sampler_schedule(training):
    """Fingerprint the real event grouping and order, excluding which alternate a wave reads."""
    for period in training:
        yield np.array([len(period)], dtype=np.int64)
        for block in period:
            yield block.nodes.numpy()
            yield np.array([len(block.waves)], dtype=np.int64)
            for wave in block.waves:
                yield wave.virtual.numpy()
                yield wave.targets.numpy()
                yield wave.age.numpy()
                yield wave.action.numpy()


def fit(output, fold, seed, arms, smoke, confidence_cache=None, contrast_seed=42, sampler_run=None, sampler_component="joint", reserve_reference=False):
    require_run_path(output)
    output.mkdir(parents=True, exist_ok=False)
    code_hashes = {name: sha256(SOURCE / name) for name in CODE}
    record, manifest = population(fold)
    start = perf_counter()
    observed, times, first, stop, origin = observations(fold, record)
    if smoke:
        stop = int(np.searchsorted(times, times[first + 12000 - 1], side="right"))
        end = int(np.searchsorted(times, times[stop + 3000 - 1], side="right"))
        observed, times = observed.iloc[:end], times[:end]
    end = len(times)
    validation = stop
    if reserve_reference:
        if fold=="march" or smoke or sampler_run:
            raise ValueError("The held-out reference contract is defined on the full standard CERT folds")
        stop = calibration_start(times,first,validation,timestamp(record["validation"]["start_inclusive"]))
    index, events, query, fields, shape, order = prepare_observations(observed, times, first, stop)
    genuine = study.examples(index, query, fields)
    history_scopes = tuple(tuple(f.scope for f in layer.fields) for layer in index.relations.values())
    training = None
    guided = None
    guided_source = None
    if sampler_run:
        guided = GuidedRun.read(sampler_run, manifest)
        if guided.pair != fold or contrast_seed != 42:
            raise ValueError("Restore the recorded sampler on its original fold and contrast seed")
        guided_source, saved_sampler_fit = guided.frozen_fit(first, stop, end)
        plan, training = guided.training(index, events, query, fields, genuine, shape, first, stop, saved_sampler_fit,
                                         component=sampler_component)
        if sampler_component == "standard":
            guided_source = sampler_run / "tgn-first-admitted"
        elif sampler_component != "joint":
            guided_source = None
    else:
        if sampler_component != "joint":
            raise ValueError("A sampler component requires its recorded joint sampler run")
        recorded_seed = study.SEED
        try:
            study.SEED = contrast_seed
            plan = study.make_plan(index, events, query, fields, first, stop)
        finally:
            study.SEED = recorded_seed
    plan_hash = digest(plan.ordinary_valid, plan.ordinary.endpoints, plan.ordinary.clock_marks.numpy(),
                       plan.r_relation, plan.r_endpoints, *(b.numpy() for b in plan.r_fields))
    weights, weight_hash = None, None
    if any(OBJECTIVES[arm].confidence for arm in arms):
        if confidence_cache:
            cached = read(confidence_cache / "audit.json")
            if (cached["fold"], cached["manifest_sha256"], cached["plan_sha256"], cached["first"], cached["stop"]) != (
                fold, manifest, plan_hash, first, stop
            ):
                raise ValueError("The confidence cache belongs to a different ordered training plan")
            with np.load(confidence_cache / "weights.npz", allow_pickle=False) as values:
                ordinary, cross = values["ordinary"], values["cross"]
            if digest(ordinary, cross) != cached["weight_sha256"]:
                raise ValueError("Cached confidence arrays changed")
        else:
            confidence = measure(index, events, fields, query, genuine, plan, first, stop,
                                 origin)
            ordinary, cross = confidence.ordinary, confidence.cross
            dump(output / "confidence-audit.json", confidence.audit)
        weight_hash = digest(ordinary, cross)
        weights = {"ordinary": torch.from_numpy(ordinary), "cross": torch.from_numpy(cross),
                   "relation": torch.from_numpy(events[1][first:stop])}
    joint_hash = None
    if any(OBJECTIVES[arm].joint_marks for arm in arms):
        joint, audit = measure_joint(index, events, fields, query, genuine, plan, first, stop, origin, ordinary)
        weights["joint"] = torch.from_numpy(joint)
        joint_hash = digest(joint)
        dump(output / "joint-mark-audit.json", audit)
    coverage = audit_plan(index, events, genuine, plan, first, stop)
    dump(output / "coverage.json", coverage)
    signature_plan = None
    if any(OBJECTIVES[arm].prior_relation for arm in arms):
        signature_plan, example_audit = previous_relation_plan(genuine, plan, times, events[1], first, stop,
                                                                index.names, 4)
        dump(output / "relation-example-audit.json", example_audit)
    clock_plan = None
    if any(OBJECTIVES[arm].prior_clock for arm in arms):
        clock_plan, clock_audit = previous_clock_plan(genuine, plan, times, events[1], first, stop, index.names, DAY)
        dump(output / "clock-example-audit.json", clock_audit)
    rows = events[-1]
    args = *shape[:2], len(ACTIONS), first
    if training is None:
        training = tgn.tape((*events[:-1], np.where(rows < first, -1, rows)), (0, first, stop), *args, plan)
    scoring = tgn.tape((*events[:-1], np.where(rows < stop, -1, rows)), (0, first, stop, end), *args, None)
    epochs = 2 if smoke else 10
    contract = dict(fold=fold, initialization_seed=seed, contrast_seed=contrast_seed, epochs=epochs,
        observed_rows=[first, stop-first, end-validation], reserved_reference_rows=validation-stop,
        reserved_reference_days=7 if reserve_reference else 0, arms=arms, smoke=smoke, checkpoint="final epoch",
        contrast_plan_sha256=plan_hash, confidence_sha256=weight_hash, joint_confidence_sha256=joint_hash,
        sampler_contract_sha256=guided.contract_sha256 if guided else None,
        sampler_component=sampler_component if guided else None,
        sampler_ordinary_sha256=digest(plan.ordinary_valid, plan.ordinary.endpoints, plan.ordinary.clock_marks.numpy(),
                                       *(x.numpy() for x in plan.ordinary.histories)) if guided else None,
        sampler_r_sha256=digest(plan.r_relation, plan.r_endpoints, *(x.numpy() for x in plan.r_fields)) if guided else None,
        sampler_wave_sha256=digest(*sampler_schedule(training)) if guided else None,
        clock_plan_field_sha256=digest(clock_plan.ordinary.clock_marks.numpy()) if clock_plan else None,
        signature_plan_field_sha256=digest(signature_plan.ordinary.clock_marks.numpy()) if signature_plan else None,
        manifest_sha256=manifest, coverage_sha256=sha256(output / "coverage.json"), learning_rate=0.003,
        r_weight=0.5, threads=1, preparation_seconds=perf_counter()-start,
        code_sha256=code_hashes,
        scoring="negative unchanged genuine logit in observation export order")
    dump(output / "contract.json", contract)
    contract_hash = sha256(output / "contract.json")
    del observed, query, index
    fits = {}
    with epoch_budget(epochs):
        for arm in arms:
            cfg = OBJECTIVES[arm]
            applied = signature_plan if cfg.prior_relation else plan
            if cfg.prior_clock:
                applied = clock_plan
            work = genuine, applied, training, scoring, shape, (first, stop, end)
            torch.manual_seed(seed)
            model = ObjectiveTGN(genuine, len(ACTIONS), cfg, first, weights, history_scopes)
            with TemporaryDirectory(dir=output) as tmp:
                stage = Path(tmp) / arm
                stage.mkdir()
                ordinary_loss = within_relation_penalty if cfg.preserve_relation_mass else weighted_penalty
                r_loss = tgn.penalty
                if cfg.confidence == "cross":
                    r_loss = weighted_penalty
                elif cfg.r_mode in ("anchored-interaction","anchored-rank"):
                    r_loss = anchored_penalty
                scores, fit = study.fit_tgn("r_tgn" if cfg.r_on else "plain_tgn", stage, work, network=model,
                    ordinary_penalty=ordinary_loss if cfg.confidence == "ordinary" else tgn.penalty,
                    cross_penalty=r_loss)
                aligned = np.empty_like(scores)
                aligned[order[stop:] - stop] = scores
                if reserve_reference:
                    reference = aligned[:validation-stop]
                    if not np.isfinite(reference).all():
                        raise ValueError("Incomplete held-out calibration reference")
                    np.save(stage / "reference.npy",reference,allow_pickle=False)
                    fit["reference_sha256"] = sha256(stage / "reference.npy")
                    if arm=="standard-r" and contrast_seed==42:
                        original = ROOT/"runs/m2-validator-backbones-v1"/f"r_tgn-{seed}"/fold
                        if original.exists():
                            source_fit = read(original/"fit.json")
                            if source_fit["manifest_sha256"]!=manifest or sha256(original/"scores.npy")!=source_fit["scores_sha256"]:
                                raise ValueError("Invalid previously recorded held-out-reference backbone")
                            np.testing.assert_array_equal(aligned,np.load(original/"scores.npy",allow_pickle=False))
                            fit["reserved_reference_control_reproduced"] = True
                    aligned = aligned[validation-stop:]
                fit.update(contract_sha256=contract_hash, checkpoint_sha256=sha256(stage / "checkpoint.pt"),
                           score_sha256=freeze_scores(Path(tmp), arm, aligned, end-validation))
                if guided_source is not None and arm == "standard-r" and seed == 42:
                    np.testing.assert_array_equal(np.load(guided_source/"scores.npy", allow_pickle=False), aligned)
                    fit["guided_score_reproduced"] = True
                if not guided and not reserve_reference and fold != "march" and not smoke and seed == contrast_seed == 42 and arm in ("standard-r", "ordinary"):
                    original = ROOT / "runs/m1-tgn-v1" / ("adtg-tgn-on" if cfg.r_on else "adtg-tgn-off") / fold
                    np.testing.assert_array_equal(np.load(original / "scores.npy", allow_pickle=False), aligned)
                    fit["m1_score_reproduced"] = True
                dump(stage / "fit.json", fit)
                stage.rename(output / arm)
                fits[arm] = {k: fit[k] for k in ("score_sha256", "checkpoint_sha256", "initialization_sha256")}
                if reserve_reference:
                    fits[arm]["reference_sha256"] = fit["reference_sha256"]
            print(f"{fold} seed {seed} {arm} frozen", flush=True)
    if len({x["initialization_sha256"] for x in fits.values()}) != 1:
        raise ValueError("Initialization differs across arms")
    pending = output / ".freeze.json"
    dump(pending, dict(contract_sha256=contract_hash, arms=fits))
    pending.replace(output / "freeze.json")


def frozen_group(output):
    require_run_path(output)
    contract = read(output / "contract.json")
    frozen = read(output / "freeze.json")
    record, manifest = population(contract["fold"])
    if (contract["smoke"] or contract["manifest_sha256"] != manifest or
            frozen["contract_sha256"] != sha256(output / "contract.json") or
            contract["coverage_sha256"] != sha256(output / "coverage.json") or
            set(contract["arms"]) != set(frozen["arms"])):
        raise ValueError(f"Invalid frozen development bundle at {output}")
    traces = []
    r_traces = []
    for arm, info in frozen["arms"].items():
        directory = output / arm
        fit = read(directory / "fit.json")
        if (fit["contract_sha256"] != frozen["contract_sha256"] or
                fit["initialization_sha256"] != info["initialization_sha256"] or
                any(info[k] != fit[k] or info[k] != sha256(directory / path) for k, path in
                    (("checkpoint_sha256", "checkpoint.pt"), ("score_sha256", "scores.npy"))) or
                fit["selected_epoch"] != contract["epochs"]):
            raise ValueError(f"Frozen artifacts changed at {directory}")
        if contract.get("reserved_reference_rows", 0):
            reference = directory/"reference.npy"
            if info.get("reference_sha256")!=sha256(reference) or fit["reference_sha256"]!=info["reference_sha256"]:
                raise ValueError(f"Unverified held-out reference at {directory}")
            if np.load(reference,mmap_mode="r",allow_pickle=False).shape != (contract["reserved_reference_rows"],):
                raise ValueError("Held-out reference does not align with the split")
        if len(fit["trace"]) != contract["epochs"]:
            raise ValueError(f"Incomplete epoch record at {directory}")
        traces.append([(t["targets"], t["ordinary"], t["optimizer_steps"]) for t in fit["trace"]])
        counts = [t["cross"] for t in fit["trace"]]
        if OBJECTIVES[arm].r_on:
            r_traces.append(counts)
        elif any(counts):
            raise ValueError(f"Unexpected R examples in R-off training at {directory}")
    if any(trace != traces[0] for trace in traces):
        raise ValueError("Changed optimizer or ordinary target coverage")
    if any(counts != r_traces[0] for counts in r_traces):
        raise ValueError("Changed R target coverage")
    return record, frozen


def evaluate(outputs):
    verified = [(output, *frozen_group(output)) for output in outputs]
    march = None
    for output, record, frozen in verified:
        if "validation" in record:
            metrics = evaluate_scores(DATA, record, output, frozen["arms"])
        else:
            if march is None:
                observed, _, _, first_test, _ = observations("march", record)
                march = observed, first_test
            arrays = {arm: np.load(output / arm / "scores.npy", allow_pickle=False) for arm in frozen["arms"]}
            metrics = cert_metrics(ROOT / "Data/CERT", march[0], arrays, march[1])
            for values in metrics.values():
                values["auroc"] = values["overall"].pop("auroc")
        dump(output / "results.json", dict(freeze_sha256=sha256(output / "freeze.json"), models=metrics))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("fit")
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--fold", choices=("august", "october", "december", "march"), required=True)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--contrast-seed", type=int, default=42)
    train.add_argument("--arms", choices=OBJECTIVES, nargs="+", required=True)
    train.add_argument("--smoke", action="store_true")
    train.add_argument("--reserve-reference", action="store_true", help="Exclude the seven pre-validation days from fitting")
    train.add_argument("--confidence-cache", type=Path)
    train.add_argument("--sampler-run", type=Path)
    train.add_argument("--sampler-component", choices=("joint","standard","ordinary","r"), default="joint")
    score = sub.add_parser("evaluate")
    score.add_argument("outputs", nargs="+", type=Path)
    args = vars(parser.parse_args())
    command = args.pop("command")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(1):
        (fit if command == "fit" else evaluate)(**args)

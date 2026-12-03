#!/usr/bin/env python3
"""Compare optional typed preprocessing against the frozen M1 CERT R-on TGN."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F

from file_context import sha256
from file_context_baselines import dump
from file_context_order import ACTIONS
from m2_preprocessing import FAMILIES, PRIOR_STRENGTH, RECENT, Mark, Settings, TypedPreprocessing
import matched_r_training as tgn
from prepare_m1_splits import DAILY_BUDGET, MARKS, PAIRS, VERSION, timestamp
from run_m1_baselines import frozen, load_fold, score_metrics
from run_m1_tgn import FOLD_MODELS, prepare_adtg_observations
import three_relation_study as study
from typed_evidence import Query
from typed_history_counts import REFERENCE_WINDOWS


ROOT = Path(__file__).resolve().parents[1]
R_ON_MODEL = "ADTG TGN (R-on)"
R_ON_FOLDER = FOLD_MODELS[R_ON_MODEL]
SEED = study.SEED
FEATURE_BATCH = 4096
FIT_BATCH = 2048
EPOCHS = 5
HIDDEN = 24
FAMILY_WIDTH = 8
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.001
FAMILY_DROPOUT = 0.15
CORRECTION_LIMIT = 1.0
MIN_FEATURE_SCALE = 0.1
FEATURE_CLIP = 6.0
ARMS = ("baseline", "all", *(f"without-{name}" for name in FAMILIES))
CODE_FILES = (
    "run_m2_preprocessing.py", "m2_preprocessing.py", "m2_preprocessing_groups.py",
    "run_m1_tgn.py", "run_m1_baselines.py", "matched_r_training.py", "three_relation_study.py",
    "typed_evidence.py", "typed_history_counts.py", "typed_history_groups.py", "file_context.py",
    "file_context_tgn.py", "file_context_order.py", "file_context_baselines.py", "prepare_m1_splits.py",
    "evaluate_three_relation.py",
)


class Correction(nn.Module):
    def __init__(self, widths, relations):
        super().__init__()
        self.widths = widths
        self.register_buffer("centers", torch.zeros(sum(widths)))
        self.register_buffer("scales", torch.ones(sum(widths)))
        self.projections = nn.ModuleList(nn.Linear(2 * n, FAMILY_WIDTH) for n in widths)
        self.combiner = nn.Sequential(nn.Linear(1 + relations + FAMILY_WIDTH * len(widths), HIDDEN),
                                      nn.Tanh(), nn.Linear(HIDDEN, 1, bias=False))
        nn.init.zeros_(self.combiner[-1].weight)

    def forward(self, base, relation, blocks, enabled):
        projected = []
        families = zip(self.projections, blocks, self.centers.split(self.widths),
                       self.scales.split(self.widths), strict=True)
        for i, (projection, block, center, scale) in enumerate(families):
            present = torch.isfinite(block)
            values = torch.where(present, (block - center) / scale, 0.0).clamp(-FEATURE_CLIP, FEATURE_CLIP)
            embedding = projection(torch.cat((values, present.to(values.dtype)), dim=1)).tanh()
            use = present.any(dim=1) & enabled[:, i]
            projected.append(torch.where(use[:, None], embedding, 0.0))
        original = torch.column_stack((base, relation))
        neutral = torch.cat((original, *(torch.zeros_like(x) for x in projected)), dim=1)
        with_evidence = torch.cat((original, *projected), dim=1)
        delta = (self.combiner(with_evidence) - self.combiner(neutral)).squeeze(1)
        return base + CORRECTION_LIMIT * torch.tanh(delta)


def cert_marks(index, events, fields):
    definitions = []
    for i, name in enumerate(index.names):
        rows = events[1] == i
        categories = tuple(j for j, (source, _) in enumerate(ACTIONS) if source == name)
        definitions.append(Mark("activity", name, events[2][rows], categories))
        if name == "file":
            for j, mark in enumerate(MARKS):
                definitions.append(Mark(mark, name, fields[rows, 4 + len(ACTIONS) + j], (0, 1)))
    return tuple(definitions)


def focal_marks(fields):
    return {"activity": fields[:, 4:4 + len(ACTIONS)].argmax(axis=1),
            **{name: fields[:, 4 + len(ACTIONS) + j] for j, name in enumerate(MARKS)}}


@torch.no_grad()
def ordinary_logits(model, state, blocks, genuine, plan, first, stop):
    scores = np.full((2, stop - first), np.nan, dtype=np.float32)
    seen = np.zeros(stop - first, dtype=bool)
    for block in blocks:
        updated, logits, ordinary, _ = model.process(block, state, genuine, first, plan)
        pairs = iter(ordinary)
        for targets, values in logits:
            positions = targets.numpy() - first
            if (np.any((positions < 0) | (positions >= len(seen))) or seen[positions].any()):
                raise ValueError("Frozen training replay gave an unexpected or duplicate target")
            seen[positions] = True
            use = plan.ordinary_valid[positions]
            if use.any():
                positive, negative = next(pairs)
                if not torch.equal(positive, values[use]):
                    raise ValueError("Frozen training replay changed the positive from its matched pair")
                scores[:, positions[use]] = torch.stack((-positive, -negative)).numpy()
        if next(pairs, None) is not None:
            raise ValueError("Ordinary replay returned an extra contrast batch")
        state.index_copy_(0, block.nodes, updated)
    if not seen.all() or not np.isfinite(scores[:, plan.ordinary_valid]).all():
        raise ValueError("Incomplete scores for the matched ordinary training pairs")
    return scores


def frozen_replay(network, study_input, baseline, order, first, stop):
    genuine, plan, training, scoring, shape = study_input
    state = torch.zeros(shape)
    tgn.replay_path(network, state, training[0])
    fit = ordinary_logits(network, state, training[1], genuine, plan, first, stop)
    state = torch.zeros(shape)
    for prefix in scoring[:2]:
        tgn.replay_path(network, state, prefix)
    validation = tgn.replay_path(network, state, scoring[2], genuine, stop, len(order))
    export = np.empty_like(validation)
    export[order[stop:] - stop] = validation
    if not np.array_equal(export, baseline):
        raise ValueError("The restored frozen TGN did not reproduce its saved ranking scores")
    return fit, validation


def materialize(index, relation, targets, folder, *, encode_marks=focal_marks):
    matrices = {}
    schema = ()
    for start in range(0, len(relation), FEATURE_BATCH):
        rows = slice(start, start + FEATURE_BATCH)
        for name, (query, fields) in targets.items():
            names, blocks = index.summarize(query.take(rows), relation[rows], encode_marks(fields[rows]))
            if not schema:
                schema = names
            if names != schema:
                raise ValueError("Feature schema changed within a fold")
            if name not in matrices:
                matrices[name] = tuple(np.lib.format.open_memmap(folder / f"{name}-{family}.npy", mode="w+",
                                       dtype=np.float32, shape=(len(relation), len(columns)))
                                       for family, columns in zip(FAMILIES, schema, strict=True))
            for matrix, block in zip(matrices[name], blocks, strict=True):
                if np.isinf(block).any():
                    raise ValueError("Preprocessing emitted an infinite measurement")
                matrix[rows] = block
    if not matrices:
        raise ValueError("Feature materialization requires at least one target")
    for group in matrices.values():
        for matrix in group:
            matrix.flush()
    return schema, matrices


def coverage(matrices, schema, relation, names):
    result = {}
    for i, name in enumerate(names):
        subset = relation == i
        rows = int(subset.sum())
        avail = {family: np.zeros(len(columns), dtype=np.int64)
                 for family, columns in zip(FAMILIES, schema, strict=True)}
        for start in range(0, len(relation), FEATURE_BATCH):
            section = slice(start, start + FEATURE_BATCH)
            for family, matrix in zip(FAMILIES, matrices, strict=True):
                avail[family] += np.isfinite(matrix[section][subset[section]]).sum(axis=0)
        result[name] = {"rows": rows, "available_by_feature": {
            family: dict(zip(columns, map(int, avail[family]), strict=True))
            for family, columns in zip(FAMILIES, schema, strict=True)
        }}
    return result


def training_scale(matrices):
    centers, scales = [], []
    for matrix in matrices:
        count = np.zeros(matrix.shape[1], dtype=np.int64)
        total, squared = np.zeros((2, matrix.shape[1]), dtype=np.float64)
        for start in range(0, len(matrix), FEATURE_BATCH):
            rows = matrix[start:start + FEATURE_BATCH]
            present = np.isfinite(rows)
            values = np.where(present, rows, 0).astype(np.float64)
            count += present.sum(axis=0)
            total += values.sum(axis=0)
            squared += (values * values).sum(axis=0)
        n = np.maximum(count, 1)
        center = total / n
        variance = squared / n - center ** 2
        centers.append(center)
        scales.append(np.sqrt(np.maximum(variance, MIN_FEATURE_SCALE ** 2)))
    return tuple(torch.tensor(np.concatenate(values), dtype=torch.float32) for values in (centers, scales))


def fit_correction(schema, genuine, contrast, relation, base):
    widths = tuple(map(len, schema))
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    head = Correction(widths, relation.shape[1])
    centers, scales = training_scale(genuine)
    head.centers.copy_(centers)
    head.scales.copy_(scales)
    optimizer = torch.optim.AdamW(head.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    trace = []
    for epoch in range(1, EPOCHS + 1):
        total = 0.0
        order = rng.permutation(len(relation))
        for start in range(0, len(order), FIT_BATCH):
            rows = order[start:start + FIT_BATCH]
            enable = torch.from_numpy(rng.random((len(rows), len(FAMILIES))) >= FAMILY_DROPOUT)
            roles = relation[rows]
            positive = head(base[0, rows], roles, tuple(torch.from_numpy(block[rows]) for block in genuine), enable)
            negative = head(base[1, rows], roles, tuple(torch.from_numpy(block[rows]) for block in contrast), enable)
            loss = (F.softplus(positive) + F.softplus(-negative)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach()) * len(rows)
        trace.append({"epoch": epoch, "pairs": len(relation), "mean_ordinary_loss": total / len(relation)})
    return head.eval(), trace


@torch.no_grad()
def corrected_scores(head, blocks, relation, base, enabled):
    scores = np.empty(len(base), dtype=np.float64)
    for start in range(0, len(base), FIT_BATCH):
        rows = slice(start, start + FIT_BATCH)
        batch = tuple(torch.from_numpy(block[rows]) for block in blocks)
        enable = enabled.expand(len(relation[rows]), -1)
        scores[rows] = head(base[rows], relation[rows], batch, enable).numpy()
    return scores


def load_correction(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    head = Correction(tuple(map(len, saved["schema"])), len(saved["relations"]))
    head.load_state_dict(saved["model"])
    return head.requires_grad_(False).eval()


def fit_fold(data, record, source, baseline_contract_digest, folder, pair, guided=None):
    overall = perf_counter()
    begin = perf_counter()
    observed, times, first, stop = load_fold(data, record)
    if guided is None:
        fit = frozen(source, baseline_contract_digest, record["validation"]["events"])
        if (fit["model"] != R_ON_MODEL or fit["pair"] != pair or fit["training_rows"] != stop - first
                or fit["r_weight"] != tgn.R_WEIGHT):
            raise ValueError("Use the standard R-on baseline for this observation fold")
    else:
        source, fit = guided.frozen_fit(first, stop, len(times))
    baseline = np.load(source / "scores.npy", allow_pickle=False)
    if baseline.shape != (len(times) - stop,) or not np.isfinite(baseline).all():
        raise ValueError("The baseline scores do not match the observed validation population")
    index, events, query, fields, order = prepare_adtg_observations(observed, times)
    del observed
    genuine = study.examples(index, query, fields)
    shape = index.users + index.hosts, len(index.names), tgn.HIDDEN
    args = (shape[0], shape[1], len(ACTIONS), first)
    if guided is None:
        plan = study.make_plan(index, events, query, fields, first, stop)
        if plan.audit != fit["contrast_counts"]:
            raise ValueError("Regenerated contrast coverage differs from the saved M1 plan")
        training = tgn.tape((*events[:-1], np.where(events[-1] < first, -1, events[-1])),
                            (0, first, stop), *args, plan)
    else:
        plan, training = guided.training(index, events, query, fields, genuine, shape, first, stop, fit)
    scoring = tgn.tape((*events[:-1], np.where(events[-1] < stop, -1, events[-1])),
                       (0, first, stop, len(times)), *args, None)
    baseline_preparation_seconds = perf_counter() - begin

    begin = perf_counter()
    saved = torch.load(source / "checkpoint.pt", map_location="cpu", weights_only=True)
    if saved["epoch"] != study.EPOCHS or saved["trace"] != fit["training_trace" if guided is None else "trace"]:
        raise ValueError("Unexpected training trace in the frozen R-on checkpoint")
    network = tgn.RelationTGN(genuine, len(ACTIONS))
    network.load_state_dict(saved["model"])
    network.requires_grad_(False).eval()
    fit_logits, validation_logits = frozen_replay(network, (genuine, plan, training, scoring, shape),
                                                   baseline, order, first, stop)
    baseline_replay_seconds = perf_counter() - begin

    positions = np.flatnonzero(plan.ordinary_valid)
    fit_rows = first + positions
    alternative = plan.ordinary.endpoints[positions]
    alternate_query = Query(query.time[fit_rows], alternative[:, 0], alternative[:, 1] - index.users)
    alternate_fields = plan.ordinary.clock_marks[positions].numpy()
    del network, saved, training, scoring, genuine, plan
    settings = Settings(timestamp(record["warmup"]["start_inclusive"]))
    fit_relation = events[1][fit_rows]
    val_relation = events[1][stop:]
    relation = F.one_hot(torch.from_numpy(events[1]), num_classes=len(index.names)).float()
    fit_base = torch.from_numpy(fit_logits[:, positions])
    validation_base = torch.from_numpy(validation_logits.astype(np.float32))
    folder.mkdir()

    print(f"{pair}: frozen baseline reproduced, preparing four evidence families", flush=True)
    with TemporaryDirectory(prefix=".evidence-", dir=folder) as scratch:
        scratch = Path(scratch)
        begin = perf_counter()
        preprocessing = TypedPreprocessing(index, events, settings, cert_marks(index, events, fields))
        schema, fit_matrices = materialize(preprocessing, fit_relation, {
            "fit": (query.take(fit_rows), fields[fit_rows]), "ordinary": (alternate_query, alternate_fields),
        }, scratch)
        val_schema, val_matrices = materialize(preprocessing, val_relation, {
            "validation": (query.take(slice(stop, None)), fields[stop:]),
        }, scratch)
        if schema != val_schema:
            raise ValueError("Training, contrast, and validation evidence must share a schema")
        fit_features, contrast = fit_matrices["fit"], fit_matrices["ordinary"]
        validation = val_matrices["validation"]
        evidence_seconds = perf_counter() - begin
        del preprocessing

        begin = perf_counter()
        head, trace = fit_correction(schema, fit_features, contrast, relation[fit_rows], fit_base)
        correction_fit_seconds = perf_counter() - begin
        checkpoint = folder / "correction.pt"
        torch.save({"model": head.state_dict(), "schema": schema, "relations": index.names,
                    "families": FAMILIES, "settings": asdict(settings)}, checkpoint)
        head = load_correction(checkpoint)

        begin = perf_counter()
        scores = {"baseline": baseline}
        enabled = torch.ones(len(FAMILIES), dtype=torch.bool)
        scores["all"] = corrected_scores(head, validation, relation[stop:], validation_base, enabled)
        correction_scoring_seconds = perf_counter() - begin
        fallback = corrected_scores(head, validation, relation[stop:], validation_base, torch.zeros_like(enabled))
        if not np.array_equal(fallback, validation_logits):
            raise ValueError("Masking all optional evidence must recover the frozen baseline")
        for i, name in enumerate(FAMILIES):
            mask = enabled.clone()
            mask[i] = False
            scores[f"without-{name}"] = corrected_scores(head, validation, relation[stop:], validation_base, mask)

        diagnostics = coverage(validation, schema, val_relation, index.names)
        for name, values in scores.items():
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite scores in {name}")
            if name != "baseline":
                export = np.empty_like(values)
                export[order[stop:] - stop] = values
                scores[name] = export
        del fit_features, contrast, validation, fit_matrices, val_matrices

    digests = {}
    for name, values in scores.items():
        path = folder / f"{name}.npy"
        np.save(path, values, allow_pickle=False)
        digests[name] = sha256(path)
    dump(folder / "fit.json", {
        "pair": pair, "settings": asdict(settings), "validation_rows": len(baseline),
        "ordinary_pairs": len(fit_rows), "baseline_checkpoint_sha256": fit["checkpoint_sha256"],
        "baseline_score_sha256": fit["score_sha256"], "correction_checkpoint_sha256": sha256(checkpoint),
        "score_sha256": digests, "feature_columns": dict(zip(FAMILIES, map(len, schema), strict=True)),
        "validation_coverage": diagnostics, "training_trace": trace,
        "baseline_preparation_seconds": baseline_preparation_seconds, "baseline_replay_seconds": baseline_replay_seconds,
        "evidence_preparation_and_materialization_seconds": evidence_seconds,
        "correction_fit_seconds": correction_fit_seconds, "correction_scoring_seconds": correction_scoring_seconds,
        "total_through_score_freeze_seconds": perf_counter() - overall,
    })
    print(f"{pair}: all comparison scores frozen", flush=True)


def read_manifest(data):
    path = data / "manifest.json"
    manifest = json.loads(path.read_text())
    if (manifest["version"] != VERSION or tuple(manifest["pairs"]) != tuple(PAIRS)
            or manifest["source_day_alert_budget"] != DAILY_BUDGET):
        raise ValueError("Expected the fixed M1 CERT development split and daily budget")
    return manifest["pairs"], sha256(path)


def require_run_path(output):
    if not output.resolve().is_relative_to((ROOT / "runs").resolve()):
        raise ValueError("Save CERT predictions under the ignored runs directory")


def prepare(data, baseline, output, pairs, sampler_run=None):
    require_run_path(output)
    records, manifest_digest = read_manifest(data)
    guided = None
    code = CODE_FILES
    if sampler_run is not None:
        from m2_preprocessing_sampler import GuidedRun

        guided = GuidedRun.read(sampler_run, manifest_digest)
        if pairs and tuple(pairs) != (guided.pair,):
            raise ValueError("The requested fold differs from the saved forest sampler run")
        pairs = (guided.pair,)
        baseline_digest, baseline_model = guided.contract_sha256, f"tgn-{guided.arm}"
        code += ("m2_preprocessing_sampler.py", "m2_forest_sampler.py")
    else:
        pairs = pairs or tuple(PAIRS)
        baseline_path = baseline / "contract.json"
        baseline_contract = json.loads(baseline_path.read_text())
        baseline_digest, baseline_model = sha256(baseline_path), R_ON_FOLDER
        if (baseline_contract["partition_manifest_sha256"] != manifest_digest
                or baseline_contract["daily_budget"] != DAILY_BUDGET
                or baseline_contract["adtg_r_weight"] != tgn.R_WEIGHT or baseline_contract["seed"] != SEED
                or baseline_contract["epochs"] != study.EPOCHS):
            raise ValueError("Frozen baseline uses a different M1 contract")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".m2-preprocessing-", dir=output.parent) as temporary:
        stage = Path(temporary) / "run"
        stage.mkdir()
        contract = {
            "pairs": list(pairs), "manifest_sha256": manifest_digest, "baseline_contract_sha256": baseline_digest,
            "baseline_model": baseline_model, "daily_budget": DAILY_BUDGET, "seed": SEED,
            "correction_epochs": EPOCHS, "batch_size": FIT_BATCH, "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY, "family_width": FAMILY_WIDTH, "hidden_width": HIDDEN,
            "family_dropout": FAMILY_DROPOUT, "correction_limit_logit": CORRECTION_LIMIT,
            "minimum_feature_scale": MIN_FEATURE_SCALE, "normalized_feature_clip": FEATURE_CLIP,
            "recent_samples": RECENT, "reference_windows": REFERENCE_WINDOWS, "reference_prior_strength": PRIOR_STRENGTH,
            "annotations": "separate evaluation after all scores freeze",
            "code_sha256": {name: sha256(Path(__file__).resolve().parent / name) for name in code},
        }
        if guided is not None:
            contract["sampler"] = asdict(guided.config)
        dump(stage / "contract.json", contract)
        for pair in pairs:
            fit_fold(data, records[pair], baseline / R_ON_FOLDER / pair, baseline_digest, stage / pair, pair, guided)
        dump(stage / "scores.json", {
            "contract_sha256": sha256(stage / "contract.json"),
            "fit_sha256": {pair: sha256(stage / pair / "fit.json") for pair in pairs},
        })
        stage.rename(output)


def evaluate(data, output):
    require_run_path(output)
    records, manifest_digest = read_manifest(data)
    contract_path = output / "contract.json"
    contract = json.loads(contract_path.read_text())
    score_manifest_path = output / "scores.json"
    score_manifest = json.loads(score_manifest_path.read_text())
    if (contract["manifest_sha256"] != manifest_digest or contract["daily_budget"] != DAILY_BUDGET
            or score_manifest["contract_sha256"] != sha256(contract_path)
            or set(score_manifest["fit_sha256"]) != set(contract["pairs"])):
        raise ValueError("The evaluation manifest differs from the frozen score contract")
    # Verify every included score file before opening any annotations.
    frozen_scores = {}
    for pair in contract["pairs"]:
        folder = output / pair
        fit_path = folder / "fit.json"
        if sha256(fit_path) != score_manifest["fit_sha256"][pair]:
            raise ValueError(f"Frozen fit metadata changed for {pair}")
        fit = json.loads(fit_path.read_text())
        if (fit["pair"] != pair or set(fit["score_sha256"]) != set(ARMS)
                or sha256(folder / "correction.pt") != fit["correction_checkpoint_sha256"]):
            raise ValueError(f"Incomplete frozen outputs for {pair}")
        frozen_scores[pair] = {}
        for name in ARMS:
            path = folder / f"{name}.npy"
            if sha256(path) != fit["score_sha256"][name]:
                raise ValueError(f"Frozen scores changed for {pair}/{name}")
            values = np.load(path, allow_pickle=False)
            if values.shape != (records[pair]["validation"]["events"],) or not np.isfinite(values).all():
                raise ValueError(f"Invalid frozen scores for {pair}/{name}")
            frozen_scores[pair][name] = values

    models = {}
    for name in ARMS:
        folds = {}
        for pair, methods in frozen_scores.items():
            metrics, seconds = score_metrics(data, records[pair], methods[name], DAILY_BUDGET)
            folds[pair] = {**metrics, "evaluation_seconds": seconds}
        models[name] = {"folds": folds, "fold_mean_case_recall": mean(x["overall"]["case_recall"] for x in folds.values()),
                        "fold_mean_pooled_average_precision": mean(x["overall"]["average_precision"]
                                                                  for x in folds.values())}
    with TemporaryDirectory(prefix=".evaluation-", dir=output) as temporary:
        staging = Path(temporary) / "results.json"
        dump(staging, {"scores_manifest_sha256": sha256(score_manifest_path), "models": models})
        staging.replace(output / "results.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "evaluate"))
    parser.add_argument("--pair", choices=tuple(PAIRS), help="prepare one fold; defaults to all three")
    parser.add_argument("--data", type=Path, default=ROOT / "local_data/m1-development-v1")
    parser.add_argument("--baseline", type=Path, default=ROOT / "runs/m1-tgn-v1")
    parser.add_argument("--sampler-run", type=Path, help="directory of one frozen forest-guided CERT fold")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1):
        if args.action == "prepare":
            prepare(args.data, args.baseline, args.output, (args.pair,) if args.pair else (), args.sampler_run)
        else:
            if args.pair is not None or args.sampler_run is not None:
                parser.error("evaluation uses the baseline and folds already frozen in the output directory")
            evaluate(args.data, args.output)


if __name__ == "__main__":
    main()

"""Shared input, output and frozen-replay contracts for M2 and M3 studies."""

import json
from pathlib import Path

import numpy as np
import torch

from file_context import sha256
from file_context_order import ACTIONS
from m2_preprocessing import Mark
import matched_r_training as tgn
from prepare_m1_splits import DAILY_BUDGET, MARKS, PAIRS, VERSION
from run_m1_tgn import FOLD_MODELS


ROOT = Path(__file__).resolve().parents[1]
FEATURE_BATCH = 4096
R_ON_FOLDER = FOLD_MODELS["ADTG TGN (R-on)"]


def action_marks(fields):
    return {"activity": fields[:, 4:].argmax(axis=1)}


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

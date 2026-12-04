"""Shared input, output and frozen-replay contracts for M2 and M3 studies."""

import json
from pathlib import Path


from file_context import sha256
from file_context import ACTIONS
from m2_preprocessing import Mark
from prepare_m1_splits import DAILY_BUDGET, MARKS, PAIRS, VERSION


ROOT = Path(__file__).resolve().parents[1]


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

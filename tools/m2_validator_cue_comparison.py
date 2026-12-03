"""Compare calibrated timing and action cues with and without cross-relation history."""

import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from file_context import sha256
from file_context_baselines import dump
from m2_preprocessing import RECENT
from m2_validator_periods import experiment
from m2_validator_review import calibrated
from m2_validator_study import PIN, load_reference
from run_m2_preprocessing import ROOT, require_run_path


def score(block):
    from validator_calibration import EvidenceCalibrator
    from validator_contract import EvidenceBundle, EvidenceNodeSpec
    from validator_models import VALIDATOR_REGISTRY

    time, relation = block["time"], block["relation"]
    names = list(block["names"])
    cut, split = block["cut"], int(block["split"])
    if not time[cut - 1] < time[cut] <= time[split - 1] < time[split]:
        raise ValueError("Fitting, calibration and scoring must respect timestamp groups")

    def field(pattern):
        if "{}" not in pattern:
            return block["X"][:, names.index(pattern)].astype(float)
        values = np.full(len(time), np.nan)
        for group, label in enumerate(block["relations"]):
            rows = relation == group
            values[rows] = block["X"][rows, names.index(pattern.format(label))]
        return values

    cues = [
        ("unusual_hour", "src", -field("temporal:{}/source/current_hour_probability"),
         np.expm1(field("temporal:{}/source/hour_support"))),
        ("pair_gap", "pair", abs(field("temporal:{}/pair/log_age_minus_gap_median")),
         RECENT * field("temporal:{}/pair/gap_support")),
        ("pair_action", "pair", field("context:{}/activity/pair/surprisal"),
         np.expm1(field("context:{}/activity/pair/reference_support"))),
    ]
    for label in block["relations"]:
        prefix = f"temporal:previous/{label}/pair/"
        cues.append((f"gap_since_{label}", "cross_relation", abs(field(prefix + "age_minus_lag_median")),
                     RECENT * field(prefix + "lag_support")))

    scores, diagnostics = {}, {}
    for panel, selected in (("base", cues[:3]), ("expanded", cues)):
        nodes = tuple(EvidenceNodeSpec(name, scope, "other_relation" if scope == "cross_relation" else "self_history")
                      for name, scope, _, _ in selected)
        values = np.column_stack([cue[2] for cue in selected])
        support = np.column_stack([cue[3] for cue in selected])
        bundle = EvidenceBundle(nodes, np.arange(len(time)), time, relation, values, np.isfinite(values),
                                support, np.broadcast_to(time[:, None], values.shape))

        def subset(rows):
            return EvidenceBundle(nodes, bundle.event_idx[rows], time[rows], relation[rows], values[rows],
                                  bundle.availability[rows], support[rows], bundle.earliest_usable_time[rows])

        fit, later = subset(slice(None, cut)), subset(slice(cut, None))
        scaler = EvidenceCalibrator(m0=5).fit(fit)
        train, observed = scaler.transform(fit), scaler.transform(later)

        def priority(raw):
            return calibrated(raw[:split-cut], raw[split-cut:], relation[cut:split], relation[split:])

        if panel == "expanded":
            for j, node in enumerate(nodes):
                scores[node.evidence_id] = priority(np.where(observed.availability[:, j], observed.u[:, j], 0.))
        for name in ("fisher", "chow_liu_sym_per_rel"):
            config = {"mi_threshold": .02} if name == "chow_liu_sym_per_rel" else {}
            model = VALIDATOR_REGISTRY[name](**config).fit(train, seed=42)
            scores[f"{panel}_{name}"] = priority(model.score(observed))
            if name == "chow_liu_sym_per_rel":
                diagnostics[panel] = model.inspect_graph()
    return scores, diagnostics


def neighborhood_score(block):
    """Fit each distance bank before learning its relation to the other distance."""
    from m2_validator_finalists import local_distance
    from validator_calibration import EvidenceCalibrator
    from validator_contract import EvidenceBundle, EvidenceNodeSpec
    from validator_models import VALIDATOR_REGISTRY

    cut, split = block["cut"], int(block["split"])
    rel, time = block["relation"], block["time"]
    assert time[cut - 1] < time[cut] and time[split - 1] < time[split]
    families = ("temporal", "context")
    distances = []
    for family in families:
        cols = [i for i, name in enumerate(block["names"]) if name.partition(":")[0] == family]
        distances.append(local_distance(block["X"][:, cols], rel, cut, cap=0, seed=42))
    nodes = tuple(EvidenceNodeSpec(name, "event", "relation_global") for name in families)
    values = np.column_stack(distances)

    def bundle(rows):
        timestamps = time[cut:][rows]
        matrix = values[rows]
        return EvidenceBundle.create(nodes, np.arange(len(timestamps)), timestamps, rel[cut:][rows], matrix,
                                     np.ones_like(matrix, dtype=bool), np.broadcast_to(timestamps[:, None], matrix.shape))

    reference, scoring = bundle(slice(None, split-cut)), bundle(slice(split-cut, None))
    scaler = EvidenceCalibrator(m0=0).fit(reference)
    train, test = scaler.transform(reference), scaler.transform(scoring)
    scores = {name: test.u[:, i] for i, name in enumerate(families)}
    diagnostics = {}
    for name in ("fisher", "chow_liu_sym_per_rel"):
        config = {"mi_threshold": .02} if name == "chow_liu_sym_per_rel" else {}
        model = VALIDATOR_REGISTRY[name](**config).fit(train)
        scores[name] = model.score(test)
        if config:
            diagnostics["tree"] = model.inspect_graph()
    return scores, diagnostics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--neighborhoods", action="store_true", help="Use separate timing and context distances")
    args = parser.parse_args()
    require_run_path(args.output)
    load_reference(ROOT / "runs/m2-validator-reference-v1/tools")
    args.output.mkdir(parents=True, exist_ok=False)
    dump(args.output / "contract.json", {"reference_commit": PIN, "code_sha256": sha256(Path(__file__)),
         "fit_days": 4, "calibration_days": 3, "daily_budget": 50, "panel": "neighborhoods" if args.neighborhoods else "explicit", "support_prior": 0 if args.neighborhoods else 5, "mi_threshold": .02})
    with threadpool_limits(1):
        experiment("short", args.output, neighborhood_score if args.neighborhoods else score)

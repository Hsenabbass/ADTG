"""Compare raw and relative history counts with the verified plain TGN."""

import argparse
import json
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn

import file_context as replay
import file_context_baselines as frozen
import file_context_order as earlier
import file_context_tgn as tgn
import file_context_typing as evaluation
import typed_event_tgn as temporal
import typed_history_counts as counts


class CountReadout(nn.Module):
    def __init__(self, base, width, extra):
        super().__init__()
        self.base = base
        self.width = width
        self.context = nn.Linear(extra, base[0].out_features, bias=False)
        nn.init.zeros_(self.context.weight)

    def forward(self, inputs):
        hidden = self.base[0](inputs[:, :self.width]) + self.context(inputs[:, self.width:])
        return self.base[2](self.base[1](hidden))


def same_initial_decoder(model, focal_size, extra):
    width = 2 * tgn.MEMORY_SIZE + focal_size
    base = model.decoder
    added = CountReadout(base, width, extra)
    with torch.no_grad():
        test = torch.linspace(-1, 1, width).reshape(1, -1)
        observed = added(torch.cat((test, torch.ones(1, extra)), dim=1))
        torch.testing.assert_close(observed, base(test), rtol=0, atol=0)
    model.decoder = added


def replay_prefix(model, shape, warm, training):
    state = torch.zeros(shape)
    tgn.carry(model, state, warm)
    tgn.carry(model, state, training)
    return state


def train_arm(name, focal, history, periods, labels, shape, schedule, epochs):
    train, tune, validation, stop = periods
    true_fit, true_tune = labels
    warm, training, selecting, evaluating = schedule
    matrix = np.column_stack(list(history.values())).astype(np.float32, copy=False)
    extra = matrix.shape[1]
    scaler = StandardScaler(copy=False).fit(matrix[train:tune])
    matrix = scaler.transform(matrix)
    model_inputs = torch.cat((focal, torch.from_numpy(matrix)), dim=1)
    del matrix
    torch.manual_seed(tgn.SEED)
    model = temporal.TGNIdentity(tgn.MEMORY_SIZE, tgn.TIME_SIZE, len(earlier.ACTIONS), focal.shape[1])
    same_initial_decoder(model, focal.shape[1], extra)
    optimizer = torch.optim.Adam(model.parameters(), lr=tgn.LEARNING_RATE)
    full_labels = torch.zeros(stop)
    full_labels[train:tune] = torch.from_numpy(true_fit.astype(np.float32))
    best_ap, trace = -np.inf, []
    for epoch in range(1, epochs + 1):
        started = perf_counter()
        model.train()
        state = torch.zeros(shape)
        tgn.carry(model, state, warm)
        loss, n = tgn.fit_epoch(model, optimizer, state, training, model_inputs, full_labels)
        if n != len(true_fit):
            raise ValueError(f"Fitting population changed for {name}")
        model.eval()
        state = replay_prefix(model, shape, warm, training)
        score = tgn.score(model, state, selecting, model_inputs, tune, validation)
        ap = float(average_precision_score(true_tune, score))
        trace.append({"epoch": epoch, "log_loss": loss, "tuning_ap": ap,
                      "elapsed_seconds": perf_counter() - started})
        print(f"{name}: epoch {epoch}/{epochs}, tuning AP {ap:.4f}", flush=True)
        if ap > best_ap:
            best_ap = ap
            selected = epoch
            weights = {key: value.detach().clone() for key, value in model.state_dict().items()}
            selection_memory = state.clone()
    model.load_state_dict(weights)
    validation_scores = tgn.score(model, selection_memory, evaluating, model_inputs, validation, stop)
    artifact = {key: value.numpy() for key, value in weights.items()}
    artifact["feature_mean"] = scaler.mean_
    artifact["feature_scale"] = scaler.scale_
    return validation_scores, {
        "selected_epoch": selected, "trace": trace,
        "parameters": sum(p.numel() for p in model.parameters()),
    }, artifact


def read_plain_run(plain, manifest_path, periods, data_sha256):
    original = json.loads((plain / "results.json").read_text())
    expected = {
        "periods": periods, "seed": tgn.SEED, "final_epoch": 10,
        "selected_epoch": 10, "daily_budget": replay.BUDGET,
        "baseline_manifest_sha256": replay.sha256(manifest_path), "data_sha256": data_sha256,
    }
    for name, value in expected.items():
        if original[name] != value:
            raise ValueError(f"Plain TGN differs on {name}")
    setup = original["settings"]
    if (setup["memory_size"], setup["time_size"], setup["block_edges"], setup["learning_rate"]) != (
        tgn.MEMORY_SIZE, tgn.TIME_SIZE, tgn.BLOCK_EDGES, tgn.LEARNING_RATE
    ):
        raise ValueError("Plain TGN model or training configuration changed")
    return original


def run(data, reference_run, baselines, plain, output):
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(1)
    tgn.check_timestamp_causality()
    counts.check_counts()
    evidence, manifest = earlier.read_reference(data, reference_run, baselines)
    manifest_path = baselines / "manifest.json"
    periods = evidence["periods"]
    original = read_plain_run(plain, manifest_path, periods, evidence["data_sha256"])
    started = perf_counter()
    logs = replay.load_sources(data / "r5.2")
    targets = logs["file"]
    days, splits = replay.chronology(targets["time"].to_numpy())
    fit, validation, stop = map(int, splits)
    tune = fit + periods["fit"]["rows"]
    tgn.check_periods(targets, periods, fit, tune, validation, stop)
    boundaries = days[[fit, tune, validation, stop]] * replay.DAY
    logs = {name: frame[frame["time"] < boundaries[-1]] for name, frame in logs.items()}
    graph = temporal.event_graph(logs, earlier.ACTIONS)
    np.testing.assert_array_equal(graph.file_index[graph.file_index >= 0], np.arange(stop))
    graph_splits = np.r_[0, np.searchsorted(graph.time, boundaries)]
    if np.diff(graph_splits).tolist() != original["graph"]["events_by_period"]:
        raise ValueError("The TGN graph observations changed")
    schedule = temporal.build_schedule(graph, graph_splits, tgn.BLOCK_EDGES, len(earlier.ACTIONS))
    warm, training, selecting, evaluating = schedule
    features = replay.make_features(logs)["additive_context"]
    reference = {name: col[validation:stop] for name, col in features.items()}
    focal = np.column_stack([features[field] for field in evaluation.FOCAL_FIELDS])
    focal = torch.from_numpy(StandardScaler().fit(focal[fit:tune]).transform(focal).astype(np.float32))
    shape = (graph.node_count, tgn.MEMORY_SIZE)

    model = temporal.TGNIdentity(tgn.MEMORY_SIZE, tgn.TIME_SIZE, len(earlier.ACTIONS), focal.shape[1])
    with np.load(plain / "tgn-weights.npz") as saved:
        model.load_state_dict({name: torch.from_numpy(saved[name]) for name in saved.files})
    model.eval()
    state = replay_prefix(model, shape, warm, training)
    tgn.carry(model, state, selecting)
    scores = {"plain_tgn": tgn.score(model, state, evaluating, focal, validation, stop)}
    logistic = json.loads((baselines / manifest["logistic_model"]).read_text())
    rule = json.loads((baselines / "file-context-rule.json").read_text())
    with threadpool_limits(limits=2):
        scores["saved_logistic"] = frozen.score_logistic(logistic, reference)
        scores["fixed_rule"] = frozen.score_rule(rule, reference)
    with np.load(plain / "validation-scores.npz") as saved:
        np.testing.assert_array_equal(scores["plain_tgn"], saved["score_tgn"])
        np.testing.assert_array_equal(scores["saved_logistic"], saved["score_saved_logistic"])
        np.testing.assert_array_equal(scores["fixed_rule"], saved["score_fixed_rule"])
    print("Reproduced both saved models and the fixed rule on the same validation stream", flush=True)

    raw, relative, common = counts.context_columns(logs, earlier.ACTIONS, replay.SCOPES)
    if list(raw) != list(relative):
        raise ValueError("Count arms must have identically ordered features")
    for name in common:
        np.testing.assert_array_equal(raw[name], relative[name])
    print(f"Prepared {len(raw)} count and coverage features per arm ({len(common)} shared)", flush=True)
    fit_labels = replay.label_period(data / "answers", targets, fit, tune)[0]
    tune_labels = replay.label_period(data / "answers", targets, tune, validation)[0]
    schedule_periods = (fit, tune, validation, stop)
    history = {"raw_counts": raw, "relative_counts": relative}
    fits, artifacts = {}, {}
    for name, fields in history.items():
        scores[name], fits[name], artifacts[name] = train_arm(
            name, focal, fields, schedule_periods, (fit_labels, tune_labels), shape, schedule, original["final_epoch"]
        )
    labels, memberships = replay.label_period(data / "answers", targets, validation, stop)
    if int(labels.sum()) != periods["validation"]["positives"]:
        raise ValueError("Validation annotations changed")
    results = evaluation.evaluate(
        scores, targets.iloc[validation:stop], days[validation:stop], labels, memberships, replay.BUDGET
    )
    comparisons = (("saved_logistic", "plain_tgn"), ("plain_tgn", "raw_counts"),
                   ("plain_tgn", "relative_counts"), ("saved_logistic", "raw_counts"),
                   ("saved_logistic", "relative_counts"), ("raw_counts", "relative_counts"))
    report = {
        "periods": periods, "daily_budget": replay.BUDGET, "seed": tgn.SEED,
        "graph": original["graph"], "fit": fits, "epochs_per_candidate": original["final_epoch"],
        "count_features": list(raw), "shared_count_features": common,
        "recent_windows_seconds": counts.WINDOWS, "reference_windows": counts.REFERENCE_WINDOWS,
        "validation_full_reference_share": {
            name: float(np.mean(raw[name][validation:stop] == 1.0))
            for name in common if name.endswith("_reference_windows")
        },
        "validation": results,
        "paired_changes": {
            f"{first}_to_{second}": earlier.paired_changes(results, first, second) for first, second in comparisons
        },
        "elapsed_seconds": perf_counter() - started, "data_sha256": evidence["data_sha256"],
        "plain_run_sha256": {name: replay.sha256(plain / name)
                             for name in ("results.json", "validation-scores.npz", "tgn-weights.npz")},
        "baseline_manifest_sha256": replay.sha256(manifest_path),
        "code_sha256": {
            Path(module.__file__).name: replay.sha256(Path(module.__file__))
            for module in (replay, frozen, earlier, evaluation, tgn, temporal, counts)
        } | {Path(__file__).name: replay.sha256(Path(__file__))},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".file-context-tgn-counts-") as staging:
        bundle = Path(staging) / "bundle"
        bundle.mkdir()
        frozen.dump(bundle / "results.json", report)
        np.savez_compressed(bundle / "validation-scores.npz", **{f"score_{name}": score for name, score in scores.items()})
        for name, artifact in artifacts.items():
            np.savez_compressed(bundle / f"{name}-weights.npz", **artifact)
        bundle.rename(output)
    print("Saved verified count-feature comparison", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--reference-run", type=Path, required=True)
    parser.add_argument("--baselines", type=Path, required=True)
    parser.add_argument("--plain-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.reference_run, args.baselines, args.plain_run, args.output)


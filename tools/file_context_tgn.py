"""Train the typed TGN-id and compare it with the saved r5.2 logistic model."""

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
import file_context_order as previous
import file_context_typing as evaluation
import typed_event_tgn as temporal


MEMORY_SIZE = 16
TIME_SIZE = 8
BLOCK_EDGES = 4096
EPOCHS = 4
SEED = 42
LEARNING_RATE = 0.003


@torch.no_grad()
def carry(model, state, blocks):
    for block in blocks:
        next_memory, _, _ = model.process(block, state)
        state.index_copy_(0, block.nodes, next_memory)


@torch.no_grad()
def score(model, state, blocks, focal, first, stop):
    result = np.full(stop - first, np.nan, dtype=np.float64)
    for block in blocks:
        next_memory, logits, indices = model.process(block, state, focal)
        if logits:
            rows = torch.cat(indices).numpy() - first
            if rows.min() < 0 or rows.max() >= len(result) or np.any(np.isfinite(result[rows])):
                raise ValueError("TGN score does not align to one expected target")
            result[rows] = torch.cat(logits).numpy()
        state.index_copy_(0, block.nodes, next_memory)
    if not np.isfinite(result).all():
        raise ValueError("TGN failed to score every target with a finite value")
    return result


def fit_epoch(model, optimizer, state, blocks, focal, labels):
    total_loss = 0.0
    target_count = 0
    for index, block in enumerate(blocks, 1):
        next_memory, logits, indices = model.process(block, state, focal)
        if logits:
            prediction, rows = torch.cat(logits), torch.cat(indices)
            loss = nn.functional.binary_cross_entropy_with_logits(prediction, labels[rows])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total_loss += loss.item() * rows.numel()
            target_count += rows.numel()
        with torch.no_grad():
            state.index_copy_(0, block.nodes, next_memory)
        if index % 100 == 0:
            print(f"Fitted {index}/{len(blocks)} chronological blocks", flush=True)
    return total_loss / target_count, target_count


def check_timestamp_causality():
    graph = temporal.EventGraph(
        np.array([1, 2, 2, 3, 5, 7, 7, 9]),
        np.array([0, 0, 1, 2, 1, 2, 0, 1]),
        np.array([3, 4, 3, 5, 5, 3, 4, 4]),
        np.array([0, 1, 2, 3, 4, 5, 1, 2]), np.arange(8), 6,
    )
    with torch.random.fork_rng():
        torch.manual_seed(123)
        model = temporal.TGNIdentity(4, 3, 6, 1)
        focal = torch.ones(8, 1)
        grouped = temporal.build_schedule(graph, [0, 8], 8, 6)[0]
        chronological = temporal.build_schedule(graph, [0, 8], 1, 6)[0]
        a, b = torch.zeros(6, 4), torch.zeros(6, 4)
        ordered = score(model, a, chronological, focal, 0, 8)
        combined = score(model, b, grouped, focal, 0, 8)
        np.testing.assert_allclose(combined, ordered, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(a, b)
        altered = temporal.EventGraph(graph.time, graph.source, graph.destination,
                                      np.r_[graph.action[:1], 5, graph.action[2:]], graph.file_index, 6)
        changed = score(model, torch.zeros(6, 4), temporal.build_schedule(altered, [0, 8], 8, 6)[0],
                        focal, 0, 8)
        np.testing.assert_array_equal(combined[:3], changed[:3])
        assert np.any(np.abs(ordered[3:] - changed[3:]) > 1e-6)
        _, logits, _ = model.process(grouped[0], torch.zeros(6, 4), focal)
        torch.cat(logits).sum().backward()
        for parameter in (model.clock.weight, model.update.weight_ih, model.update.weight_hh):
            if parameter.grad is None or parameter.grad.abs().sum() == 0:
                raise ValueError("Loss failed to reach the TGN memory or time encoder")


def check_periods(targets, periods, fit, tune, validation, stop):
    for name, first, end in (("fit", fit, tune), ("tuning", tune, validation),
                             ("validation", validation, stop)):
        expected = periods[name]
        if (end - first, targets["date"].iloc[first], targets["date"].iloc[end - 1]) != (
            expected["rows"], expected["first_source_time"], expected["last_source_time"]
        ):
            raise ValueError(f"Different {name} population")


def verify_prefix_epoch(prefix_run, prefix, trial, model):
    expected = prefix["epochs"][trial["epoch"] - 1]
    for metric in ("fitting_log_loss", "tuning_ap"):
        np.testing.assert_allclose(trial[metric], expected[metric], atol=1e-12, rtol=1e-12)
    if trial["epoch"] == prefix["selected_epoch"]:
        with np.load(prefix_run / "tgn-weights.npz") as weights:
            for name, value in model.state_dict().items():
                np.testing.assert_array_equal(value.numpy(), weights[name])
        print(f"Verified exact weights at epoch {trial['epoch']} against the earlier run", flush=True)


def run(data, reference_run, baselines, output, epochs=EPOCHS, prefix_run=None):
    if output.exists():
        raise FileExistsError(output)
    if epochs < 1:
        raise ValueError("The epoch budget must be positive")
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    check_timestamp_causality()
    evidence, manifest = previous.read_reference(data, reference_run, baselines)
    started = perf_counter()
    logs = replay.load_sources(data / "r5.2")
    targets = logs["file"]
    days, bounds = replay.chronology(targets["time"].to_numpy())
    fit, validation, stop = map(int, bounds)
    periods = evidence["periods"]
    prefix = None
    if prefix_run is not None:
        prefix = json.loads((prefix_run / "results.json").read_text())
        if (prefix["periods"] != periods or prefix["seed"] != SEED
                or prefix["data_sha256"] != evidence["data_sha256"] or len(prefix["epochs"]) >= epochs):
            raise ValueError("Use a shorter prefix run with the same seed and input populations")
    tune = fit + periods["fit"]["rows"]
    check_periods(targets, periods, fit, tune, validation, stop)
    boundaries = days[[fit, tune, validation, stop]] * replay.DAY
    logs = {name: frame[frame["time"] < boundaries[-1]] for name, frame in logs.items()}
    graph = temporal.event_graph(logs, previous.ACTIONS)
    splits = np.r_[0, np.searchsorted(graph.time, boundaries)]
    observed_files = graph.file_index[graph.file_index >= 0]
    np.testing.assert_array_equal(observed_files, np.arange(stop))
    warm, training, selecting, evaluating = temporal.build_schedule(
        graph, splits, BLOCK_EDGES, len(previous.ACTIONS)
    )
    print(f"Prepared {len(graph.time):,} temporal edges in {sum(len(x) for x in (warm, training, selecting, evaluating))} blocks",
          flush=True)
    features = replay.make_features(logs)["additive_context"]
    reference = {field: values[validation:stop] for field, values in features.items()}
    focal = np.column_stack([features[field] for field in evaluation.FOCAL_FIELDS])
    focal = StandardScaler().fit(focal[fit:tune]).transform(focal)
    focal = torch.from_numpy(focal.astype(np.float32))
    train_labels = replay.label_period(data / "answers", targets, fit, tune)[0]
    tune_labels = replay.label_period(data / "answers", targets, tune, validation)[0]
    if not (train_labels.any() and tune_labels.any()):
        raise ValueError("Fitting and model selection need annotated file events")
    target_labels = torch.zeros(stop)
    target_labels[fit:tune] = torch.from_numpy(train_labels.astype(np.float32))
    model = temporal.TGNIdentity(MEMORY_SIZE, TIME_SIZE, len(previous.ACTIONS), focal.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    best_ap = -np.inf
    trials = []
    for epoch in range(1, epochs + 1):
        tick = perf_counter()
        model.train()
        state = torch.zeros(graph.node_count, MEMORY_SIZE)
        carry(model, state, warm)
        loss, count = fit_epoch(model, optimizer, state, training, focal, target_labels)
        if count != len(train_labels):
            raise ValueError("Training did not use each fitting target exactly once")
        model.eval()
        state.zero_()
        carry(model, state, warm)
        carry(model, state, training)
        tuning_scores = score(model, state, selecting, focal, tune, validation)
        ap = float(average_precision_score(tune_labels, tuning_scores))
        trials.append({"epoch": epoch, "fitting_log_loss": loss, "tuning_ap": ap,
                       "seconds": perf_counter() - tick})
        print(f"Completed epoch {epoch}/{epochs} in {trials[-1]['seconds']:.1f}s (tuning AP {ap:.4f})",
              flush=True)
        if prefix is not None and epoch <= len(prefix["epochs"]):
            verify_prefix_epoch(prefix_run, prefix, trials[-1], model)
        if ap > best_ap:
            best_ap = ap
            selected = epoch
            weights = {key: value.detach().clone() for key, value in model.state_dict().items()}
            validation_memory = state.clone()

    final_weights = {key: value.detach().clone() for key, value in model.state_dict().items()}
    final_prediction = None
    if selected != epochs:
        final_prediction = score(model, state, evaluating, focal, validation, stop)
    model.load_state_dict(weights)
    model.eval()
    tgn_seconds = perf_counter()
    prediction = score(model, validation_memory, evaluating, focal, validation, stop)
    tgn_seconds = perf_counter() - tgn_seconds
    saved_rule = json.loads((baselines / "file-context-rule.json").read_text())
    saved_model = json.loads((baselines / manifest["logistic_model"]).read_text())
    with threadpool_limits(limits=2):
        scores = {"tgn": prediction, "fixed_rule": frozen.score_rule(saved_rule, reference),
                  "saved_logistic": frozen.score_logistic(saved_model, reference)}
        if final_prediction is not None:
            scores["tgn_final"] = final_prediction
    with np.load(reference_run / "validation-scores.npz") as saved:
        np.testing.assert_array_equal(scores["fixed_rule"], saved["score_rule"])
        np.testing.assert_array_equal(scores["saved_logistic"], saved["score_both"])
    labels, membership = replay.label_period(data / "answers", targets, validation, stop)
    if int(labels.sum()) != periods["validation"]["positives"]:
        raise ValueError("Different validation annotation population")
    reports = evaluation.evaluate(
        scores, targets.iloc[validation:stop], days[validation:stop], labels, membership, replay.BUDGET
    )
    results = {
        "periods": periods, "daily_budget": replay.BUDGET, "seed": SEED, "epochs": trials,
        "selected_epoch": selected, "final_epoch": epochs, "tgn_validation_seconds": tgn_seconds,
        "elapsed_seconds": perf_counter() - started,
        "graph": {"nodes": graph.node_count, "events_by_period": np.diff(splits).tolist(),
                  "distinct_timestamps": int(1 + np.count_nonzero(np.diff(graph.time)))},
        "settings": {"memory_size": MEMORY_SIZE, "time_size": TIME_SIZE, "block_edges": BLOCK_EDGES,
                     "learning_rate": LEARNING_RATE, "actions": previous.ACTIONS, "torch": torch.__version__,
                     "parameters": sum(p.numel() for p in model.parameters())},
        "validation": reports, "paired_changes": previous.paired_changes(reports, "saved_logistic", "tgn"),
        "data_sha256": evidence["data_sha256"],
        "baseline_manifest_sha256": replay.sha256(baselines / "manifest.json"),
        "code_sha256": {Path(module.__file__).name: replay.sha256(Path(module.__file__))
                        for module in (replay, frozen, previous, evaluation, temporal)}
        | {Path(__file__).name: replay.sha256(Path(__file__))},
    }
    if final_prediction is not None:
        results["final_epoch_paired_changes"] = previous.paired_changes(reports, "saved_logistic", "tgn_final")
    if prefix is not None:
        results["verified_prefix"] = {
            "epochs": len(prefix["epochs"]), "selected_epoch": prefix["selected_epoch"],
            "results_sha256": replay.sha256(prefix_run / "results.json"),
            "weights_sha256": replay.sha256(prefix_run / "tgn-weights.npz"),
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".file-context-tgn-") as staging:
        bundle = Path(staging) / "bundle"
        bundle.mkdir()
        frozen.dump(bundle / "results.json", results)
        np.savez_compressed(bundle / "validation-scores.npz", **{f"score_{name}": values for name, values in scores.items()})
        np.savez_compressed(bundle / "tgn-weights.npz", **{key: value.numpy() for key, value in weights.items()})
        torch.save({"epoch": epochs, "weights": final_weights, "optimizer": optimizer.state_dict(),
                    "rng_state": torch.get_rng_state()}, bundle / "tgn-training-state.pt")
        bundle.rename(output)
    print("Saved verified TGN and logistic comparison", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--reference-run", type=Path, required=True)
    parser.add_argument("--baselines", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--verify-prefix", type=Path)
    arguments = parser.parse_args()
    run(arguments.data, arguments.reference_run, arguments.baselines, arguments.output,
        arguments.epochs, arguments.verify_prefix)


"""Run five scoring-only group designs concurrently against the saved relative-count TGN."""

import argparse
import contextlib
import hashlib
import json
import multiprocessing
import platform
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter, time

import numpy as np
import scipy
import sklearn
import torch
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import file_context as replay
import file_context_baselines as frozen
import file_context_order as earlier
import file_context_tgn as tgn
import file_context_tgn_counts as count_run
import file_context_typing as evaluation
import typed_event_tgn as temporal
import typed_history_counts as counts
import typed_history_groups as groups

WORK = None
CONTROL = "relative_counts"
REFERENCES = (CONTROL, "saved_logistic", "fixed_rule", "plain_tgn")
EPOCHS = 10


def worker(name, output):
    focal, relative, periods, labels, shape, schedule, preprocessed = WORK
    with (output / f"{name}.log").open("w", buffering=1) as log, contextlib.redirect_stdout(log):
        print(f"{name} started", flush=True)
        started = perf_counter()
        launched_at = time()
        fields, snapshots = groups.transform(name, preprocessed, earlier.ACTIONS)
        preprocessed_in = perf_counter() - started
        print(f"{name} prepared group features in {preprocessed_in:.1f} s", flush=True)
        score = tgn.score
        validation_seconds = None

        def timed_score(model, state, blocks, values, first, stop):
            nonlocal validation_seconds
            start = perf_counter()
            prediction = score(model, state, blocks, values, first, stop)
            if first == periods[2] and stop == periods[3]:
                validation_seconds = perf_counter() - start
            return prediction

        tgn.score = timed_score
        try:
            fit_start = perf_counter()
            prediction, report, weights = count_run.train_arm(
                name, focal, relative | fields, periods, labels, shape, schedule, EPOCHS
            )
            elapsed = perf_counter() - fit_start
        finally:
            tgn.score = score
        if validation_seconds is None:
            raise RuntimeError("Expected validation timing")
        report.update(
            started_at_unix_seconds=launched_at,
            grouping_seconds=preprocessed_in,
            fit_and_tuning_seconds=sum(item["elapsed_seconds"] for item in report["trace"]),
            input_and_fit_setup_seconds=elapsed - validation_seconds - sum(
                item["elapsed_seconds"] for item in report["trace"]
            ),
            validation_scoring_seconds=validation_seconds,
            wall_seconds=perf_counter() - started,
            snapshots=snapshots,
            group_feature_sha256={column: hashlib.sha256(vector.tobytes()).hexdigest()
                                  for column, vector in fields.items()},
        )
        # Each worker owns its own output files and reports success after both are closed.
        np.savez_compressed(output / f"{name}-weights.npz", **weights)
        np.save(output / f"{name}-scores.npy", prediction)
        frozen.dump(output / f"{name}-trace.json", report)
        print(f"{name} completed, selected epoch {report['selected_epoch']}", flush=True)
        return name, report


def restore_scores(weight_path, fields, work):
    focal, _, periods, _, shape, schedule, _ = work
    model = temporal.TGNIdentity(tgn.MEMORY_SIZE, tgn.TIME_SIZE, len(earlier.ACTIONS), focal.shape[1])
    count_run.same_initial_decoder(model, focal.shape[1], len(fields))
    with np.load(weight_path) as saved:
        model.load_state_dict({name: torch.from_numpy(saved[name]) for name in model.state_dict()})
        matrix = np.column_stack(list(fields.values())).astype(np.float32, copy=False)
        scaler = StandardScaler(copy=False).fit(matrix[periods[0]:periods[1]])
        np.testing.assert_array_equal(scaler.mean_, saved["feature_mean"])
        np.testing.assert_array_equal(scaler.scale_, saved["feature_scale"])
        inputs = torch.cat((focal, torch.from_numpy(scaler.transform(matrix))), dim=1)
    model.eval()
    state = count_run.replay_prefix(model, shape, *schedule[:2])
    tgn.carry(model, state, schedule[2])
    started = perf_counter()
    scores = tgn.score(model, state, schedule[3], inputs, *periods[2:])
    return scores, perf_counter() - started


def restore_worker(name, output):
    _, relative, _, _, _, _, prepared = WORK
    trace = json.loads((output / f"{name}-trace.json").read_text())
    if len(trace["trace"]) != EPOCHS:
        raise ValueError(f"Incomplete fitting trace for {name}")
    fields, _ = groups.transform(name, prepared, earlier.ACTIONS)
    hashes = {key: hashlib.sha256(value.tobytes()).hexdigest() for key, value in fields.items()}
    if hashes != trace["group_feature_sha256"]:
        raise ValueError(f"Group inputs changed for {name}")
    restored, _ = restore_scores(output / f"{name}-weights.npz", relative | fields, WORK)
    np.testing.assert_array_equal(restored, np.load(output / f"{name}-scores.npy"))
    return name, trace


def validate_control(relative_path, evidence, manifest_path):
    original = json.loads((relative_path / "results.json").read_text())
    if any(original[name] != evidence[name] for name in ("data_sha256", "periods")):
        raise ValueError("The saved relative-count control uses a different input or split")
    if (original["daily_budget"], original["seed"], original["epochs_per_candidate"],
            original["baseline_manifest_sha256"]) != (
            replay.BUDGET, tgn.SEED, EPOCHS, replay.sha256(manifest_path)):
        raise ValueError("The saved relative-count control uses a different protocol")
    for name, digest in original["code_sha256"].items():
        if replay.sha256(Path(replay.__file__).with_name(name)) != digest:
            raise ValueError(f"The control protocol code changed: {name}")
    return original


def run(data, reference_run, baselines, relative_path, output, finish_existing):
    global WORK
    started = perf_counter()
    if finish_existing:
        if (output / "results.json").exists():
            raise FileExistsError(output / "results.json")
    else:
        output.mkdir(parents=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    tgn.check_timestamp_causality()
    counts.check_counts()
    groups.check_group_features()
    evidence, _ = earlier.read_reference(data, reference_run, baselines)
    original = validate_control(relative_path, evidence, baselines / "manifest.json")
    print("Verified source hashes, control protocol, and group feature checks", flush=True)

    logs = replay.load_sources(data / "r5.2")
    targets = logs["file"]
    days, splits = replay.chronology(targets["time"].to_numpy())
    fit, val, stop = map(int, splits)
    periods = original["periods"]
    tune = fit + periods["fit"]["rows"]
    tgn.check_periods(targets, periods, fit, tune, val, stop)
    boundaries = days[[fit, tune, val, stop]] * replay.DAY
    logs = {name: frame[frame["time"] < boundaries[-1]] for name, frame in logs.items()}
    targets = logs["file"]

    graph = temporal.event_graph(logs, earlier.ACTIONS)
    shape = (graph.node_count, tgn.MEMORY_SIZE)
    indices = np.r_[0, np.searchsorted(graph.time, boundaries)]
    if graph.node_count != original["graph"]["nodes"] or (
            np.diff(indices).tolist() != original["graph"]["events_by_period"]):
        raise ValueError("TGN graph differs from control")
    np.testing.assert_array_equal(graph.file_index[graph.file_index >= 0], np.arange(stop))
    schedule = temporal.build_schedule(graph, indices, tgn.BLOCK_EDGES, len(earlier.ACTIONS))
    del graph
    core = replay.make_features(logs)["additive_context"]
    focal = np.column_stack([core[name] for name in evaluation.FOCAL_FIELDS])
    focal = torch.from_numpy(StandardScaler().fit(focal[fit:tune]).transform(focal).astype(np.float32))
    del core
    _, relative, common = counts.context_columns(logs, earlier.ACTIONS, replay.SCOPES)
    if list(relative) != original["count_features"] or list(common) != original["shared_count_features"]:
        raise ValueError("The relative-count columns are different from the saved control")
    prep_start = perf_counter()
    prepared = groups.prepare(logs, earlier.ACTIONS, fit)
    shared_group_seconds = perf_counter() - prep_start
    labels = tuple(replay.label_period(data / "answers", targets, lo, hi)[0]
                   for lo, hi in ((fit, tune), (tune, val)))
    if [int(a.sum()) for a in labels] != [periods[name]["positives"] for name in ("fit", "tuning")]:
        raise ValueError("Training and tuning annotations differ from control")

    # Share the immutable schedule and inputs across the five workers.
    WORK = (focal, relative, (fit, tune, val, stop), labels, shape, schedule, prepared)
    shared_preparation = perf_counter() - started
    operation = "restoring" if finish_existing else "fitting"
    print(f"Prepared {len(prepared[0])} weekly snapshots; {operation} five arms concurrently", flush=True)
    worker_start = perf_counter()
    scores, traces = {}, {}
    with np.load(relative_path / "validation-scores.npz") as saved:
        scores.update({name: saved[f"score_{name}"] for name in REFERENCES})
    with ProcessPoolExecutor(max_workers=len(groups.ARMS),
                             mp_context=multiprocessing.get_context("fork")) as pool:
        task = restore_worker if finish_existing else worker
        futures = [pool.submit(task, name, output) for name in groups.ARMS]
        control_start = perf_counter()
        control, control_score_seconds = restore_scores(relative_path / f"{CONTROL}-weights.npz", relative, WORK)
        np.testing.assert_array_equal(control, scores[CONTROL])
        control_replay_seconds = perf_counter() - control_start
        print(f"Saved control reproduced across all {len(control):,} rows", flush=True)
        for future in as_completed(futures):
            name, trace = future.result()
            traces[name] = trace
            scores[name] = np.load(output / f"{name}-scores.npy")
            print(f"{name} finished {operation}", flush=True)
    concurrent_wall_seconds = perf_counter() - worker_start
    fit_wall_seconds = concurrent_wall_seconds
    if finish_existing:
        starts = [trace["started_at_unix_seconds"] if "started_at_unix_seconds" in trace
                  else (output / f"{name}.log").stat().st_birthtime
                  for name, trace in traces.items()]
        last = max((output / f"{name}-trace.json").stat().st_mtime for name in groups.ARMS)
        fit_wall_seconds = last - min(starts)
    WORK = None

    labels, cases = replay.label_period(data / "answers", targets, val, stop)
    if int(labels.sum()) != periods["validation"]["positives"]:
        raise ValueError("Validation annotations differ from control")
    validation = evaluation.evaluate(scores, targets.iloc[val:stop], days[val:stop],
                                     labels, cases, replay.BUDGET)
    for name in REFERENCES:
        if validation[name] != original["validation"][name]:
            raise ValueError(f"Reconstructed queues differ from archived results for {name}")
    pairs = {name: earlier.paired_changes(validation, CONTROL, name) for name in groups.ARMS}
    by_event = {str(targets["id"].iloc[val + i]): sorted(cases[i]) for i in cases}
    exchange_context = {event: by_event[event] for delta in pairs.values() for key, ids in delta.items()
                        if key.endswith("events") for event in ids}
    report = {
        "seed": tgn.SEED, "epoch_limit": EPOCHS, "daily_budget": replay.BUDGET,
        "periods": periods, "graph": original["graph"],
        "grouping": {
            "snapshot_count": len(prepared[0]), "refresh_days": groups.WEEK // groups.DAY,
            "history_days": groups.LAYERS * groups.WEEK // groups.DAY,
            "groups_per_role": groups.GROUPS, "block_steps": groups.BLOCK_STEPS,
            "mixture_steps": groups.MIXTURE_STEPS, "columns": groups.feature_names(earlier.ACTIONS),
        },
        "control_selected_epoch": original["fit"][CONTROL]["selected_epoch"],
        "validation": validation, "paired_changes_vs_relative_counts": pairs,
        "event_to_cases_in_exchanges": exchange_context,
        "runtimes": {
            "workers": len(groups.ARMS), "torch_threads": torch.get_num_threads(),
            "shared_preparation_seconds": shared_preparation,
            "shared_group_inputs_seconds": shared_group_seconds,
            "concurrent_workers_wall_seconds": fit_wall_seconds,
            "resumed_from_completed_fits": finish_existing,
            "concurrent_checkpoint_verification_seconds": concurrent_wall_seconds if finish_existing else None,
            "control_saved_fit_and_tuning_seconds": sum(
                entry["elapsed_seconds"] for entry in original["fit"][CONTROL]["trace"]
            ),
            "control_replay_seconds": control_replay_seconds,
            "control_validation_scoring_seconds": control_score_seconds,
            "total_seconds": perf_counter() - started,
        },
        "fit": {name: traces[name] for name in groups.ARMS},
        "versions": {"python": platform.python_version(), "platform": platform.platform(),
                     "numpy": np.__version__, "torch": torch.__version__, "scipy": scipy.__version__,
                     "scikit_learn": sklearn.__version__},
        "data_sha256": evidence["data_sha256"],
        "control_sha256": {name: replay.sha256(relative_path / name) for name in (
            "results.json", "validation-scores.npz", f"{CONTROL}-weights.npz")},
        "code_sha256": original["code_sha256"] | {
            Path(path).name: replay.sha256(Path(path)) for path in (__file__, groups.__file__)
        },
    }
    np.savez_compressed(output / "validation-scores.npz",
                        **{f"score_{name}": vector for name, vector in scores.items()})
    frozen.dump(output / "results.json", report)
    print("Verified and saved grouping comparison", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "reference-run", "baselines", "relative-run", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--finish-existing", action="store_true",
                        help="Verify all five completed checkpoints and regenerate the final report")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.data, args.reference_run, args.baselines, args.relative_run, args.output, args.finish_existing)

"""Compare five guided incident-history lookups with a shared recent-history control."""

import argparse
import contextlib
import hashlib
import json
import multiprocessing
import platform
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import file_context as replay
import file_context_baselines as frozen
import file_context_order as earlier
import file_context_tgn as tgn
import file_context_tgn_counts as count_run
import file_context_tgn_groups as group_run
import file_context_typing as evaluation
import typed_event_tgn as temporal
import typed_history_counts as counts
import typed_history_groups as groups
import typed_history_retrieval as lookup

WORK = None
ARMS = (*groups.ARMS, lookup.UNGUIDED)


def feature_digest(values):
    return {name: hashlib.sha256(column.tobytes()).hexdigest() for name, column in values.items()}


def replay_lookup(weights, prediction, variants, work):
    focal, _, periods, _, shape, schedule, _ = work
    width = len(next(iter(variants.values())))
    model = temporal.TGNIdentity(tgn.MEMORY_SIZE, tgn.TIME_SIZE, len(earlier.ACTIONS), focal.shape[1])
    count_run.same_initial_decoder(model, focal.shape[1], width)
    model.load_state_dict({name: torch.from_numpy(weights[name]) for name in model.state_dict()})
    model.eval()
    state = count_run.replay_prefix(model, shape, *schedule[:2])
    tgn.carry(model, state, schedule[2])
    results, seconds = {}, {}
    for label, columns in variants.items():
        matrix = np.column_stack(list(columns.values())).astype(np.float32, copy=False)
        # StandardScaler transforms float32 inputs using float32 means and scales.
        if label == "trained_lookup":
            scaler = StandardScaler(copy=False).fit(matrix[periods[0]:periods[1]])
            np.testing.assert_array_equal(scaler.mean_, weights["feature_mean"])
            np.testing.assert_array_equal(scaler.scale_, weights["feature_scale"])
            scaler.transform(matrix)
        else:
            matrix -= weights["feature_mean"].astype(matrix.dtype)
            matrix /= weights["feature_scale"].astype(matrix.dtype)
        design = torch.cat((focal, torch.from_numpy(matrix)), dim=1)
        del matrix
        started = perf_counter()
        restored = tgn.score(model, state.clone(), schedule[3], design, *periods[2:])
        seconds[label] = perf_counter() - started
        if label == "trained_lookup":
            np.testing.assert_array_equal(restored, prediction)
        else:
            results[label] = restored
    return results, seconds


def worker(arm, output, reference_group_hashes):
    work, incident, recent = WORK
    focal, relative, periods, labels, shape, schedule, prepared = work
    with (output / f"{arm}.log").open("w", buffering=1) as log, contextlib.redirect_stdout(log):
        started = perf_counter()
        print(f"{arm} started", flush=True)
        group_fields, group_seconds = {}, 0.0
        if arm != lookup.UNGUIDED:
            begin = perf_counter()
            group_fields, _ = groups.transform(arm, prepared, earlier.ACTIONS)
            if feature_digest(group_fields) != reference_group_hashes[arm]:
                raise ValueError(f"{arm} changed its scoring-only features")
            group_seconds = perf_counter() - begin
            begin = perf_counter()
            fields, selection = lookup.transform(arm, prepared, incident, earlier.ACTIONS, periods[2])
            lookup_seconds = perf_counter() - begin
        else:
            fields, selection, lookup_seconds = recent

        inputs = relative | group_fields | fields
        print(f"{arm}: group scoring {group_seconds:.2f} s, lookup preprocessing {lookup_seconds:.2f} s",
              flush=True)
        score = tgn.score
        scoring_seconds = None

        def timed_score(model, state, blocks, focal_inputs, first, stop):
            nonlocal scoring_seconds
            begin = perf_counter()
            scores = score(model, state, blocks, focal_inputs, first, stop)
            if (first, stop) == periods[2:]:
                scoring_seconds = perf_counter() - begin
            return scores

        tgn.score = timed_score
        try:
            fit_started = perf_counter()
            primary, trace, weights = count_run.train_arm(
                arm, focal, inputs, periods, labels, shape, schedule, group_run.EPOCHS
            )
            fit_seconds = perf_counter() - fit_started
        finally:
            tgn.score = score
        if scoring_seconds is None:
            raise RuntimeError(f"{arm} did not score validation")
        key = lookup.UNGUIDED if arm == lookup.UNGUIDED else f"guided_{arm}"
        np.save(output / f"{key}-scores.npy", primary)
        np.savez_compressed(output / f"{key}-weights.npz", **weights)
        fit_and_tuning = sum(epoch["elapsed_seconds"] for epoch in trace["trace"])
        trace.update(
            grouping_scoring_seconds=group_seconds,
            lookup_seconds=lookup_seconds,
            fit_and_tuning_seconds=fit_and_tuning,
            fit_setup_seconds=fit_seconds - fit_and_tuning - scoring_seconds,
            validation_scoring_seconds=scoring_seconds,
            worker_through_fit_seconds=perf_counter() - started,
            validation_lookup=selection,
            lookup_feature_sha256=feature_digest(fields),
        )
        begin = perf_counter()
        variants = {"trained_lookup": inputs}
        if arm != lookup.UNGUIDED:
            variants["recency_swap"] = relative | group_fields | recent[0]
        swapped, restored_timing = replay_lookup(weights, primary, variants, work)
        if swapped:
            np.save(output / f"swap_{arm}-scores.npy", swapped["recency_swap"])
        trace.update(replay_and_swap_seconds=perf_counter() - begin,
                     replay_scoring_seconds=restored_timing, exact_replay=True,
                     worker_seconds=perf_counter() - started)
        frozen.dump(output / f"{key}-trace.json", trace)
        print(f"{arm}: checkpoint {trace['selected_epoch']}, exact replay", flush=True)
        return key, trace


def run(data, reference_run, baselines, relative_path, grouping_path, output):
    global WORK
    started = perf_counter()
    output.mkdir(parents=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    tgn.check_timestamp_causality()
    counts.check_counts()
    groups.check_group_features()
    lookup.check_retrieval()
    evidence, _ = earlier.read_reference(data, reference_run, baselines)
    original = group_run.validate_control(relative_path, evidence, baselines / "manifest.json")
    grouping = json.loads((grouping_path / "results.json").read_text())
    for name in ("data_sha256", "periods", "graph", "seed", "daily_budget"):
        if grouping[name] != original[name]:
            raise ValueError(f"Scoring-only arms use different {name}")
    for name, digest in grouping["code_sha256"].items():
        if replay.sha256(Path(groups.__file__).with_name(name)) != digest:
            raise ValueError(f"Scoring-only protocol changed: {name}")
    for name, digest in grouping["control_sha256"].items():
        if replay.sha256(relative_path / name) != digest:
            raise ValueError(f"Saved control changed: {name}")
    print("Verified saved protocols, input hashes, and retrieval checks", flush=True)

    logs = replay.load_sources(data / "r5.2")
    all_targets = logs["file"]
    days, splits = replay.chronology(all_targets["time"].to_numpy())
    fit, val, stop = map(int, splits)
    periods = original["periods"]
    tune = fit + periods["fit"]["rows"]
    tgn.check_periods(all_targets, periods, fit, tune, val, stop)
    boundaries = days[[fit, tune, val, stop]] * replay.DAY
    logs = {name: frame[frame["time"] < boundaries[-1]] for name, frame in logs.items()}
    targets = logs["file"]
    graph = temporal.event_graph(logs, earlier.ACTIONS)
    shape = (graph.node_count, tgn.MEMORY_SIZE)
    indices = np.r_[0, np.searchsorted(graph.time, boundaries)]
    if (graph.node_count != original["graph"]["nodes"]
            or np.diff(indices).tolist() != original["graph"]["events_by_period"]):
        raise ValueError("TGN graph differs from control")
    np.testing.assert_array_equal(graph.file_index[graph.file_index >= 0], np.arange(stop))
    schedule = temporal.build_schedule(graph, indices, tgn.BLOCK_EDGES, len(earlier.ACTIONS))
    del graph, all_targets
    core = replay.make_features(logs)["additive_context"]
    focal = np.column_stack([core[name] for name in evaluation.FOCAL_FIELDS])
    focal = torch.from_numpy(StandardScaler().fit(focal[fit:tune]).transform(focal).astype(np.float32))
    del core
    _, relative, common = counts.context_columns(logs, earlier.ACTIONS, replay.SCOPES)
    if list(relative) != original["count_features"] or list(common) != original["shared_count_features"]:
        raise ValueError("The relative-count inputs differ from control")
    del _
    labels = tuple(replay.label_period(data / "answers", targets, lo, hi)[0]
                   for lo, hi in ((fit, tune), (tune, val)))
    if [int(a.sum()) for a in labels] != [periods[name]["positives"] for name in ("fit", "tuning")]:
        raise ValueError("Training or tuning labels differ from control")

    begin = perf_counter()
    prepared = groups.prepare(logs, earlier.ACTIONS, fit)
    group_snapshot_seconds = perf_counter() - begin
    begin = perf_counter()
    incident = lookup.index_histories(logs, earlier.ACTIONS)
    retrieval_index_seconds = perf_counter() - begin
    del logs
    begin = perf_counter()
    fields, selection = lookup.transform(lookup.UNGUIDED, prepared, incident, earlier.ACTIONS, val)
    recent = (fields, selection, perf_counter() - begin)
    work = (focal, relative, (fit, tune, val, stop), labels, shape, schedule, prepared)

    scores = {}
    group_hashes = {arm: grouping["fit"][arm]["group_feature_sha256"] for arm in groups.ARMS}
    with np.load(grouping_path / "validation-scores.npz") as saved:
        scores.update({name: saved[f"score_{name}"] for name in (
            "fixed_rule", "relative_counts", "saved_logistic", *groups.ARMS
        )})
    with np.load(relative_path / "validation-scores.npz") as saved:
        for name in ("fixed_rule", "relative_counts", "saved_logistic"):
            np.testing.assert_array_equal(scores[name], saved[f"score_{name}"])
    WORK = (work, incident, recent)
    shared_seconds = perf_counter() - started
    print(f"Prepared shared lookups and {len(prepared[0])} snapshots; launching six fits", flush=True)
    parallel_start = perf_counter()
    traces = {}
    with ProcessPoolExecutor(max_workers=len(ARMS),
                             mp_context=multiprocessing.get_context("fork")) as pool:
        futures = [pool.submit(worker, arm, output, group_hashes) for arm in ARMS]
        control, _ = group_run.restore_scores(relative_path / "relative_counts-weights.npz", relative, work)
        np.testing.assert_array_equal(control, scores["relative_counts"])
        print("Exactly reproduced all saved relative-count control scores", flush=True)
        for future in as_completed(futures):
            key, trace = future.result()
            traces[key] = trace
            scores[key] = np.load(output / f"{key}-scores.npy")
            if key.startswith("guided_"):
                swap = key.replace("guided_", "swap_", 1)
                scores[swap] = np.load(output / f"{swap}-scores.npy")
            print(f"{key} finished in {trace['worker_seconds']:.1f} s", flush=True)
    parallel_seconds = perf_counter() - parallel_start
    WORK = None
    for trace in traces.values():
        for expected, observed in zip(selection, trace["validation_lookup"], strict=True):
            for field in ("queries", "pool_events", "selected_events"):
                if expected[field] != observed[field]:
                    raise ValueError("Retrieval budgets differ")
    truths, cases = replay.label_period(data / "answers", targets, val, stop)
    if int(truths.sum()) != periods["validation"]["positives"]:
        raise ValueError("Validation labels differ")
    validation = evaluation.evaluate(scores, targets.iloc[val:stop], days[val:stop], truths, cases, replay.BUDGET)
    for name in ("fixed_rule", "relative_counts", "saved_logistic", *groups.ARMS):
        if validation[name] != grouping["validation"][name]:
            raise ValueError(f"Archived queue differs for {name}")
    versus_scoring = {arm: earlier.paired_changes(validation, arm, f"guided_{arm}") for arm in groups.ARMS}
    versus_scoring[lookup.UNGUIDED] = earlier.paired_changes(validation, "relative_counts", lookup.UNGUIDED)
    versus_recent = {arm: earlier.paired_changes(validation, lookup.UNGUIDED, f"guided_{arm}")
                     for arm in groups.ARMS}
    versus_swap = {arm: earlier.paired_changes(validation, f"swap_{arm}", f"guided_{arm}")
                   for arm in groups.ARMS}
    event_cases = {str(targets["id"].iloc[val + row]): sorted(cases[row]) for row in cases}
    exchanged = {event: event_cases[event] for comparison in (versus_scoring, versus_recent, versus_swap)
                 for delta in comparison.values() for name, events in delta.items() if name.endswith("events")
                 for event in events}

    np.savez_compressed(output / "validation-scores.npz", **{f"score_{key}": s for key, s in scores.items()})
    report = {
        "seed": tgn.SEED, "epoch_limit": group_run.EPOCHS, "daily_budget": replay.BUDGET,
        "periods": periods, "graph": original["graph"],
        "lookup": {
            "lookback_seconds": lookup.LOOKBACK, "pool_per_role": lookup.POOL,
            "slots_per_role": lookup.SLOTS, "columns": lookup.feature_names(earlier.ACTIONS),
            "form": "incident, strict prefix, partner membership overlap then recency",
            "grouping_settings": grouping["grouping"],
        },
        "validation": validation, "paired_changes_vs_scoring_only": versus_scoring,
        "paired_changes_vs_unguided": versus_recent, "paired_changes_vs_frozen_recency_swap": versus_swap,
        "event_to_cases_in_exchanges": exchanged,
        "fit": {lookup.UNGUIDED: traces[lookup.UNGUIDED]} | {
            f"guided_{name}": traces[f"guided_{name}"] for name in groups.ARMS
        },
        "runtimes": {
            "workers": len(ARMS), "torch_threads": torch.get_num_threads(),
            "group_snapshot_seconds": group_snapshot_seconds,
            "common_retrieval_index_seconds": retrieval_index_seconds,
            "common_recent_features_seconds": recent[2], "shared_preparation_seconds": shared_seconds,
            "concurrent_workers_wall_seconds": parallel_seconds, "total_seconds": perf_counter() - started,
        },
        "platform": platform.platform(), "torch_version": torch.__version__, "numpy_version": np.__version__,
        "data_sha256": evidence["data_sha256"],
        "scoring_only_sha256": {name: replay.sha256(grouping_path / name)
                                for name in ("results.json", "validation-scores.npz")},
        "code_sha256": grouping["code_sha256"] | {
            Path(path).name: replay.sha256(Path(path)) for path in (__file__, lookup.__file__)
        },
    }
    frozen.dump(output / "results.json", report)
    print("Verified all archived queues, retrieval budgets, saved scores, and exchange tables", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "reference-run", "baselines", "relative-run", "grouping-run", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.data, args.reference_run, args.baselines, args.relative_run, args.grouping_run, args.output)

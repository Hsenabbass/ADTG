"""Extend the matched guided-versus-recency two-hop experiment to four saved groups."""

import argparse
import json
import multiprocessing
import platform
import tempfile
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
import file_context_tgn_retrieval as retrieval_run
import file_context_tgn_two_hop as base
import file_context_typing as evaluation
import typed_event_tgn as temporal
import typed_group_two_hop as lookup
import typed_history_counts as counts
import typed_history_groups as groups
import typed_two_hop_history as paths

WORK = None


def read_matrix(path):
    return torch.from_numpy(np.load(path, mmap_mode="c"))


def fit_job(method, arm, cache, output):
    shape, periods, labels, schedule, focal_width, context_width = WORK
    scoring = read_matrix(cache / f"{method}-scoring.npy")
    recent = np.load(cache / "unguided-paths.npy", mmap_mode="c")
    inputs = {"unguided": recent}
    if arm == "guided":
        inputs[arm] = np.load(cache / f"{method}-paths.npy", mmap_mode="c")
    base.WORK = (scoring, inputs, shape, periods, labels, schedule, focal_width, context_width)
    try:
        _, trace = base.worker(arm, output / method)
    finally:
        base.WORK = None
    return method, arm, trace


def verify_scoring_only(method, cache, path, expected):
    shape, periods, _, schedule, focal_width, context_width = WORK
    focal = read_matrix(cache / f"{method}-scoring.npy")
    model = temporal.TGNIdentity(tgn.MEMORY_SIZE, tgn.TIME_SIZE, len(earlier.ACTIONS), focal_width)
    count_run.same_initial_decoder(model, focal_width, context_width)
    with np.load(path / f"{method}-weights.npz") as weights:
        model.load_state_dict({name: torch.from_numpy(weights[name]) for name in model.state_dict()})
    model.eval()
    state = count_run.replay_prefix(model, shape, *schedule[:2])
    tgn.carry(model, state, schedule[2])
    restored = tgn.score(model, state, schedule[3], focal, *periods[2:])
    np.testing.assert_array_equal(restored, expected)


def save_scoring_inputs(focal, relative, prepared, fit, tune, grouping_path, grouping, cache, output):
    elapsed = {}
    for method in lookup.METHODS:
        begin = perf_counter()
        fields, _ = groups.transform(method, prepared, earlier.ACTIONS)
        expected = grouping["fit"][method]["group_feature_sha256"]
        if retrieval_run.feature_digest(fields) != expected:
            raise ValueError(f"{method} scoring features differ from the saved run")
        matrix = np.column_stack(list((relative | fields).values())).astype(np.float32, copy=False)
        scaler = StandardScaler(copy=False).fit(matrix[fit:tune])
        with np.load(grouping_path / f"{method}-weights.npz") as saved:
            np.testing.assert_array_equal(scaler.mean_, saved["feature_mean"])
            np.testing.assert_array_equal(scaler.scale_, saved["feature_scale"])
        matrix = scaler.transform(matrix)
        destination = cache / f"{method}-scoring.npy"
        design = np.lib.format.open_memmap(destination, mode="w+", dtype=np.float32,
                                           shape=(len(focal), focal.shape[1] + matrix.shape[1]))
        design[:, :focal.shape[1]] = focal.numpy()
        design[:, focal.shape[1]:] = matrix
        design.flush()
        del design, matrix, fields
        folder = output / method
        folder.mkdir()
        np.savez_compressed(folder / "scoring-scaler.npz", mean=scaler.mean_, scale=scaler.scale_)
        elapsed[method] = perf_counter() - begin
    return elapsed


def read_archives(data, sources, baselines, count_path, grouping_path, role_path):
    evidence, _ = earlier.read_reference(data, sources, baselines)
    original = group_run.validate_control(count_path, evidence, baselines / "manifest.json")
    grouping = json.loads((grouping_path / "results.json").read_text())
    old_role = json.loads((role_path / "results.json").read_text())
    for key in ("periods", "data_sha256", "graph", "seed", "daily_budget"):
        if grouping[key] != original[key] or old_role[key] != original[key]:
            raise ValueError(f"Previous comparisons differ on {key}")
    for name, digest in old_role["code_sha256"].items():
        if replay.sha256(Path(paths.__file__).with_name(name)) != digest:
            raise ValueError(f"Historical two-hop protocol changed: {name}")
    for name, digest in grouping["control_sha256"].items():
        if replay.sha256(count_path / name) != digest:
            raise ValueError(f"Count checkpoint changed: {name}")
    for name, digest in old_role["group_run_sha256"].items():
        if replay.sha256(grouping_path / name) != digest:
            raise ValueError(f"Scoring-only evidence changed: {name}")
    settings = old_role["retrieval"]
    expected = {"lookback_seconds": paths.WINDOW, "slots_per_endpoint": paths.SLOTS,
                "bridge_scan_limit": paths.INCIDENT_LIMIT, "max_bridges": paths.BRIDGES,
                "max_paths_per_bridge": paths.PER_BRIDGE, "relation_embedding_width": base.PAIR_EMBED,
                "memory_width": tgn.MEMORY_SIZE}
    if any(settings[key] != value for key, value in expected.items()) or old_role["epochs"] != group_run.EPOCHS:
        raise ValueError("The role-peer two-hop settings changed")
    return original, grouping, old_role, expected


def run(data, sources, baselines, count_path, grouping_path, role_path, output, workers, cache):
    global WORK
    started = perf_counter()
    output.mkdir()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    tgn.check_timestamp_causality()
    paths.check_two_hop()
    lookup.check_soft_selection()
    original, grouping, old_role, settings = read_archives(data, sources, baselines, count_path,
                                                          grouping_path, role_path)
    print("Verified the archived split, grouping inputs, and two-hop settings", flush=True)

    logs = replay.load_sources(data / "r5.2")
    full_target = logs["file"]
    days, split = replay.chronology(full_target["time"].to_numpy())
    fit, val, stop = map(int, split)
    tune = fit + original["periods"]["fit"]["rows"]
    periods = (fit, tune, val, stop)
    tgn.check_periods(full_target, original["periods"], *periods)
    boundaries = days[list(periods)] * replay.DAY
    logs = {source: frame.loc[frame["time"] < boundaries[-1]] for source, frame in logs.items()}
    target = logs["file"]
    del full_target
    graph = temporal.event_graph(logs, earlier.ACTIONS)
    shape = (graph.node_count, tgn.MEMORY_SIZE)
    cuts = np.r_[0, np.searchsorted(graph.time, boundaries)]
    np.testing.assert_array_equal(graph.file_index[graph.file_index >= 0], np.arange(stop))
    if graph.node_count != original["graph"]["nodes"] or np.diff(cuts).tolist() != original["graph"]["events_by_period"]:
        raise ValueError("Graph differs from the archived run")
    schedule = temporal.build_schedule(graph, cuts, tgn.BLOCK_EDGES, len(earlier.ACTIONS))
    del graph
    labels = [replay.label_period(data / "answers", target, lo, hi)
              for lo, hi in ((fit, tune), (tune, val), (val, stop))]
    if [int(y.sum()) for y, _ in labels] != [p["positives"] for p in original["periods"].values()]:
        raise ValueError("Label populations differ from the archived split")
    base_fields = replay.make_features(logs)["additive_context"]
    numeric = np.column_stack([base_fields[name] for name in evaluation.FOCAL_FIELDS])
    focal = torch.from_numpy(StandardScaler().fit(numeric[fit:tune]).transform(numeric).astype(np.float32))
    del numeric, base_fields
    raw, relative, common = counts.context_columns(logs, earlier.ACTIONS, replay.SCOPES)
    del raw
    if list(relative) != original["count_features"] or list(common) != original["shared_count_features"]:
        raise ValueError("Base relative-count columns changed")

    with np.load(grouping_path / "validation-scores.npz") as archived:
        scores = {name: archived[f"score_{name}"] for name in ("fixed_rule", "relative_counts", *groups.ARMS)}
    with np.load(role_path / "validation-scores.npz") as archived:
        for arm in base.ARMS:
            scores[f"{arm}_{paths.ROLE_COHORT}"] = archived[f"score_{arm}"]
    begin = perf_counter()
    prepared = groups.prepare(logs, earlier.ACTIONS, fit)
    snapshot_time = perf_counter() - begin
    begin = perf_counter()
    index = paths.build_histories(logs, earlier.ACTIONS)
    index_time = perf_counter() - begin
    del logs
    begin = perf_counter()
    annotated = labels[2][0].astype(bool)
    selection_populations = (annotated, annotated & (scores["fixed_rule"] == 0))
    coverage, guidance = lookup.transform(prepared, index, earlier.ACTIONS, val, selection_populations, cache)
    lookup_time = perf_counter() - begin
    del index
    for population in ("all", "annotated"):
        for got, prior in zip(coverage[population], old_role["retrieval"]["coverage"][population], strict=True):
            if any(value != prior[key] for key, value in got.items()):
                raise ValueError("Candidate pools differ from the role-peer two-hop experiment")
    prep_times = save_scoring_inputs(focal, relative, prepared, fit, tune, grouping_path, grouping, cache, output)
    focal_width = focal.shape[1]
    context_width = len(relative) + len(grouping["grouping"]["columns"])
    del focal, relative, prepared
    WORK = (shape, periods, tuple(y for y, _ in labels[:2]), schedule, focal_width, context_width)
    setup_time = perf_counter() - started
    print(f"Built the common pools in {lookup_time:.1f} s; launching eight fits with up to {workers} concurrent workers",
          flush=True)

    fits = {method: {} for method in lookup.METHODS}
    begin = perf_counter()
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("fork")) as pool:
        tasks = [pool.submit(fit_job, method, arm, cache, output)
                 for method in lookup.METHODS for arm in base.ARMS]
        for method in lookup.METHODS:
            verify_scoring_only(method, cache, grouping_path, scores[method])
        print("Exactly reproduced all four scoring-only checkpoints", flush=True)
        for task in as_completed(tasks):
            method, arm, trace = task.result()
            fits[method][arm] = trace
            scores[f"{arm}_{method}"] = np.load(output / method / f"{arm}-scores.npy")
            print(f"{method} {arm} completed in {trace['worker_seconds']:.1f} s", flush=True)
    parallel_time = perf_counter() - begin
    WORK = None

    for method in lookup.METHODS:
        scores[f"swap_{method}"] = np.load(output / method / "guided_recency_swap-scores.npy")
    validation = evaluation.evaluate(scores, target.iloc[val:stop], days[val:stop],
                                     *labels[-1], replay.BUDGET)
    for name in ("fixed_rule", "relative_counts", *groups.ARMS):
        if validation[name] != grouping["validation"][name]:
            raise ValueError(f"Archived queue changed: {name}")
    for arm in base.ARMS:
        if validation[f"{arm}_{paths.ROLE_COHORT}"] != old_role["validation"][arm]:
            raise ValueError(f"Prior role-peer two-hop queue changed: {arm}")
    pairs = {}
    for method in lookup.METHODS:
        guided, recent, swapped = (f"{prefix}_{method}" for prefix in ("guided", "unguided", "swap"))
        checks = {"scoring_to_unguided": (method, recent), "scoring_to_guided": (method, guided),
                  "unguided_to_guided": (recent, guided), "recency_swap_to_guided": (swapped, guided)}
        pairs[method] = {name: earlier.paired_changes(validation, before, after)
                         for name, (before, after) in checks.items()}
    memberships = labels[-1][1]
    event_cases = {str(target["id"].iloc[val + i]): sorted(value) for i, value in memberships.items()}
    exchanged = {event: event_cases[event] for tests in pairs.values() for change in tests.values()
                 for key, events in change.items() if key.endswith("events") for event in events}
    np.savez_compressed(output / "validation-scores.npz", **{f"score_{name}": array for name, array in scores.items()})
    result = {
        "seed": tgn.SEED, "epochs": group_run.EPOCHS, "daily_budget": replay.BUDGET,
        "periods": original["periods"], "graph": original["graph"],
        "retrieval": settings | {"coverage": coverage, "guidance": guidance, "grouping": grouping["grouping"]},
        "validation": validation, "paired_changes": pairs, "event_cases_in_exchanges": exchanged,
        "fit": fits,
        "runtime": {
            "workers": workers, "threads_per_worker": torch.get_num_threads(),
            "snapshot_seconds": snapshot_time, "path_index_seconds": index_time,
            "shared_lookup_seconds": lookup_time, "scoring_input_seconds": prep_times,
            "shared_preparation_seconds": setup_time, "concurrent_wall_seconds": parallel_time,
            "comparison_seconds": perf_counter() - started,
        },
        "versions": {"platform": platform.platform(), "torch": torch.__version__, "numpy": np.__version__},
        "data_sha256": original["data_sha256"],
        "scoring_only_sha256": {name: replay.sha256(grouping_path / name)
                                for name in ("results.json", "validation-scores.npz",
                                             *(f"{method}-weights.npz" for method in lookup.METHODS))},
        "role_peer_two_hop_sha256": {name: replay.sha256(role_path / name)
                                    for name in ("results.json", "validation-scores.npz")},
        "code_sha256": old_role["code_sha256"] | {
            Path(path).name: replay.sha256(Path(path)) for path in (__file__, lookup.__file__)
        },
    }
    frozen.dump(output / "results.json", result)
    print("Verified the eight new fits, diagnostic replays, and all paired case exchanges", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "reference-run", "baselines", "count-run", "grouping-run", "role-peer-run", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=(2, 4), default=4)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1), tempfile.TemporaryDirectory(
            prefix=".two-hop-cache-", dir=args.output.parent) as temporary:
        run(args.data, args.reference_run, args.baselines, args.count_run, args.grouping_run,
            args.role_peer_run, args.output, args.workers, Path(temporary))

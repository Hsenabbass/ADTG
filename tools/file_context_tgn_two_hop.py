"""Compare guided and unguided temporal two-hop lookups with saved role-peer scores."""

import argparse
import contextlib
import json
import multiprocessing
import platform
from concurrent.futures import ProcessPoolExecutor, as_completed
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
import file_context_tgn_counts as count_run
import file_context_tgn_groups as group_run
import file_context_tgn_retrieval as retrieval_run
import file_context_typing as evaluation
import typed_event_tgn as temporal
import typed_history_counts as counts
import typed_history_groups as groups
import typed_two_hop_history as two_hop

ARMS = ("unguided", "guided")
PAIR_EMBED = 4
WORK = None


class PathReadout(nn.Module):
    """Add the ordered path tokens to the original role-peer score decoder."""

    def __init__(self, original, context_size, action_count):
        super().__init__()
        self.scoring = original
        self.width = original.width
        self.path_start = self.width + context_size
        self.kind = nn.Embedding(1 + action_count**2, PAIR_EMBED, padding_idx=0)
        self.paths = nn.Linear(2 * two_hop.SLOTS * (PAIR_EMBED + 2),
                               original.base[0].out_features, bias=False)
        nn.init.zeros_(self.paths.weight)

    def forward(self, values):
        scoring = self.scoring
        hidden = scoring.base[0](values[:, :self.width]) + scoring.context(values[:, self.width:self.path_start])
        tokens = values[:, self.path_start:].reshape(-1, 2 * two_hop.SLOTS, 3)
        paths = torch.cat((self.kind(tokens[:, :, 0].long()), tokens[:, :, 1:]), dim=-1)
        return scoring.base[2](scoring.base[1](hidden + self.paths(paths.flatten(start_dim=1))))


def model_for(focal_width, scoring_width):
    torch.manual_seed(tgn.SEED)
    model = temporal.TGNIdentity(tgn.MEMORY_SIZE, tgn.TIME_SIZE, len(earlier.ACTIONS), focal_width)
    count_run.same_initial_decoder(model, focal_width, scoring_width)
    scoring = model.decoder
    model.decoder = PathReadout(scoring, scoring_width, len(earlier.ACTIONS))
    with torch.no_grad():
        values = torch.linspace(-1, 1, model.decoder.path_start).unsqueeze(0)
        tokens = torch.zeros((1, 6 * two_hop.SLOTS))
        tokens[0, :3] = torch.tensor([1.0, 0.5, 0.1])
        torch.testing.assert_close(model.decoder(torch.cat((values, tokens), dim=1)),
                                   scoring(values), rtol=0, atol=0)
    return model


def make_input(scoring_values, paths):
    return torch.cat((scoring_values, torch.from_numpy(paths.reshape(len(paths), -1))), dim=1)


def worker(arm, output):
    scoring, path_inputs, shape, periods, labels, schedule, focal_width, scoring_width = WORK
    fit, tune, validation, stop = periods
    warm, training, selecting, evaluating = schedule
    with (output / f"{arm}.log").open("w", buffering=1) as log, contextlib.redirect_stdout(log):
        started = perf_counter()
        model = model_for(focal_width, scoring_width)
        optimizer = torch.optim.Adam(model.parameters(), lr=tgn.LEARNING_RATE)
        train_y = torch.zeros(stop)
        train_y[fit:tune] = torch.from_numpy(labels[0].astype(np.float32))
        inputs = make_input(scoring, path_inputs[arm])
        setup_time = perf_counter() - started
        best, trace = -np.inf, []
        for epoch in range(1, group_run.EPOCHS + 1):
            begin = perf_counter()
            model.train()
            state = torch.zeros(shape)
            tgn.carry(model, state, warm)
            loss, fitted = tgn.fit_epoch(model, optimizer, state, training, inputs, train_y)
            if fitted != len(labels[0]):
                raise ValueError("Fitting population changed")
            model.eval()
            state = count_run.replay_prefix(model, shape, warm, training)
            score = tgn.score(model, state, selecting, inputs, tune, validation)
            ap = float(average_precision_score(labels[1], score))
            trace.append({"epoch": epoch, "loss": loss, "tuning_ap": ap,
                          "elapsed_seconds": perf_counter() - begin})
            print(f"{arm} epoch {epoch}/{group_run.EPOCHS}, tuning AP {ap:.4f}", flush=True)
            if ap > best:
                best, selected = ap, epoch
                checkpoint = {name: value.detach().clone() for name, value in model.state_dict().items()}
                selection_memory = state.clone()
        model.load_state_dict(checkpoint)
        begin = perf_counter()
        primary = tgn.score(model, selection_memory, evaluating, inputs, validation, stop)
        scoring_seconds = perf_counter() - begin
        np.savez_compressed(output / f"{arm}-weights.npz", **{k: v.numpy() for k, v in checkpoint.items()})
        np.save(output / f"{arm}-scores.npy", primary)
        begin = perf_counter()
        with np.load(output / f"{arm}-weights.npz") as saved:
            model.load_state_dict({name: torch.from_numpy(saved[name]) for name in saved.files})
        restored = count_run.replay_prefix(model, shape, warm, training)
        tgn.carry(model, restored, selecting)
        rescored = tgn.score(model, restored.clone(), evaluating, inputs, validation, stop)
        np.testing.assert_array_equal(primary, rescored)
        del inputs
        if arm == "guided":
            recency = make_input(scoring[validation:stop], path_inputs["unguided"][validation:stop])
            # Score expects the global file row index. The compact swap replaces only validation rows.
            local = torch.zeros((stop, recency.shape[1]))
            local[validation:stop] = recency
            del recency
            swapped = tgn.score(model, restored, evaluating, local, validation, stop)
            np.save(output / "guided_recency_swap-scores.npy", swapped)
        record = {
            "trace": trace, "selected_epoch": selected, "setup_seconds": setup_time,
            "fit_and_tuning_seconds": sum(item["elapsed_seconds"] for item in trace),
            "validation_score_seconds": scoring_seconds,
            "verification_and_swap_seconds": perf_counter() - begin,
            "worker_seconds": perf_counter() - started, "exact_replay": True,
            "parameters": sum(p.numel() for p in model.parameters()),
        }
        frozen.dump(output / f"{arm}-trace.json", record)
        print(f"{arm} finished at selected epoch {selected}", flush=True)
        return arm, record


def run(data, source_path, baselines, count_path, grouping_path, output):
    global WORK
    started = perf_counter()
    output.mkdir(parents=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    tgn.check_timestamp_causality()
    groups.check_group_features()
    two_hop.check_two_hop()
    evidence, _ = earlier.read_reference(data, source_path, baselines)
    original = group_run.validate_control(count_path, evidence, baselines / "manifest.json")
    previous = json.loads((grouping_path / "results.json").read_text())
    for key in ("data_sha256", "periods", "graph", "daily_budget", "seed"):
        if previous[key] != original[key]:
            raise ValueError(f"Scoring-only protocol differs on {key}")
    for name, digest in previous["code_sha256"].items():
        if replay.sha256(Path(groups.__file__).with_name(name)) != digest:
            raise ValueError(f"Scoring-only code changed: {name}")
    for name, digest in previous["control_sha256"].items():
        if replay.sha256(count_path / name) != digest:
            raise ValueError(f"Count-run control changed: {name}")
    print("Verified the saved role-peer protocol and two-hop checks", flush=True)

    all_logs = replay.load_sources(data / "r5.2")
    all_file = all_logs["file"]
    days, split = replay.chronology(all_file["time"].to_numpy())
    fit, validation, stop = map(int, split)
    tune = fit + original["periods"]["fit"]["rows"]
    periods = (fit, tune, validation, stop)
    tgn.check_periods(all_file, original["periods"], *periods)
    boundaries = days[list(periods)] * replay.DAY
    logs = {key: frame.loc[frame["time"] < boundaries[-1]] for key, frame in all_logs.items()}
    targets = logs["file"]
    del all_file, all_logs

    graph = temporal.event_graph(logs, earlier.ACTIONS)
    shape = (graph.node_count, tgn.MEMORY_SIZE)
    cuts = np.r_[0, np.searchsorted(graph.time, boundaries)]
    np.testing.assert_array_equal(graph.file_index[graph.file_index >= 0], np.arange(stop))
    if (graph.node_count != original["graph"]["nodes"]
            or np.diff(cuts).tolist() != original["graph"]["events_by_period"]):
        raise ValueError("The graph differs from the saved scoring-only run")
    schedule = temporal.build_schedule(graph, cuts, tgn.BLOCK_EDGES, len(earlier.ACTIONS))
    del graph
    features = replay.make_features(logs)["additive_context"]
    focal = np.column_stack([features[key] for key in evaluation.FOCAL_FIELDS])
    focal = torch.from_numpy(StandardScaler().fit(focal[fit:tune]).transform(focal).astype(np.float32))
    del features
    raw, relative, common = counts.context_columns(logs, earlier.ACTIONS, replay.SCOPES)
    del raw
    if list(relative) != original["count_features"] or list(common) != original["shared_count_features"]:
        raise ValueError("Relative-count input changed")
    prep_start = perf_counter()
    prepared = groups.prepare(logs, earlier.ACTIONS, fit)
    fields, _ = groups.transform(two_hop.ROLE_COHORT, prepared, earlier.ACTIONS)
    if retrieval_run.feature_digest(fields) != previous["fit"][two_hop.ROLE_COHORT]["group_feature_sha256"]:
        raise ValueError("Role-peer scoring feature changed")
    reference = relative | fields
    base_group_seconds = perf_counter() - prep_start
    stage_labels = [replay.label_period(data / "answers", targets, lo, hi)
                    for lo, hi in ((fit, tune), (tune, validation), (validation, stop))]
    labels = tuple(value[0] for value in stage_labels)
    if [int(a.sum()) for a in labels] != [original["periods"][key]["positives"]
                                        for key in ("fit", "tuning", "validation")]:
        raise ValueError("Target annotations differ from the saved run")
    prep_start = perf_counter()
    index = two_hop.build_histories(logs, earlier.ACTIONS)
    index_seconds = perf_counter() - prep_start
    prep_start = perf_counter()
    path_inputs, coverage = two_hop.transform(prepared, index, earlier.ACTIONS, validation, labels[2])
    lookup_seconds = perf_counter() - prep_start
    del index, logs

    with np.load(grouping_path / "validation-scores.npz") as saved:
        scores = {key: saved[f"score_{key}"] for key in (two_hop.ROLE_COHORT, "fixed_rule", "relative_counts")}
    weight_path = grouping_path / f"{two_hop.ROLE_COHORT}-weights.npz"
    design = np.column_stack(list(reference.values())).astype(np.float32, copy=False)
    scaling = StandardScaler(copy=False).fit(design[fit:tune])
    with np.load(weight_path) as weights:
        np.testing.assert_array_equal(weights["feature_mean"], scaling.mean_)
        np.testing.assert_array_equal(weights["feature_scale"], scaling.scale_)
    scoring = torch.cat((focal, torch.from_numpy(scaling.transform(design))), dim=1)
    del design
    np.savez_compressed(output / "scoring-scaler.npz", mean=scaling.mean_, scale=scaling.scale_)
    classical_work = (focal, relative, periods, labels[:2], shape, schedule, prepared)
    WORK = (scoring, path_inputs, shape, periods, labels[:2], schedule, focal.shape[1], len(reference))
    shared_seconds = perf_counter() - started
    print(f"Built two-hop pools and matching slots in {lookup_seconds:.1f} s; launching both fits", flush=True)

    parallel_start = perf_counter()
    traces = {}
    with ProcessPoolExecutor(max_workers=len(ARMS), mp_context=multiprocessing.get_context("fork")) as pool:
        jobs = [pool.submit(worker, arm, output) for arm in ARMS]
        restored, _ = group_run.restore_scores(weight_path, reference, classical_work)
        np.testing.assert_array_equal(restored, scores[two_hop.ROLE_COHORT])
        print("Reproduced the saved role-peer scoring-only checkpoint exactly", flush=True)
        for job in as_completed(jobs):
            arm, record = job.result()
            traces[arm] = record
            scores[arm] = np.load(output / f"{arm}-scores.npy")
            print(f"{arm} completed in {record['worker_seconds']:.1f} s", flush=True)
    parallel_seconds = perf_counter() - parallel_start
    WORK = None
    scores["guided_recency_swap"] = np.load(output / "guided_recency_swap-scores.npy")
    labels, membership = stage_labels[2]
    result = evaluation.evaluate(scores, targets.iloc[validation:stop], days[validation:stop],
                                 labels, membership, replay.BUDGET)
    for key in (two_hop.ROLE_COHORT, "fixed_rule", "relative_counts"):
        if result[key] != previous["validation"][key]:
            raise ValueError(f"Saved validation queue differs for {key}")
    comparisons = ((two_hop.ROLE_COHORT, "unguided"), (two_hop.ROLE_COHORT, "guided"),
                   ("unguided", "guided"), ("guided_recency_swap", "guided"))
    paired = {f"{before}_to_{after}": earlier.paired_changes(result, before, after)
              for before, after in comparisons}
    event_cases = {str(targets["id"].iloc[validation + i]): sorted(cases) for i, cases in membership.items()}
    exchanged = {event: event_cases[event] for delta in paired.values()
                 for name, events in delta.items() if name.endswith("events") for event in events}
    np.savez_compressed(output / "validation-scores.npz", **{f"score_{arm}": value for arm, value in scores.items()})
    report = {
        "seed": tgn.SEED, "epochs": group_run.EPOCHS, "daily_budget": replay.BUDGET,
        "periods": original["periods"], "graph": original["graph"],
        "retrieval": {
            "lookback_seconds": two_hop.WINDOW, "slots_per_endpoint": two_hop.SLOTS,
            "bridge_scan_limit": two_hop.INCIDENT_LIMIT, "max_bridges": two_hop.BRIDGES,
            "max_paths_per_bridge": two_hop.PER_BRIDGE, "relation_embedding_width": PAIR_EMBED,
            "memory_width": tgn.MEMORY_SIZE, "coverage": coverage,
            "grouping": previous["grouping"],
        },
        "fit": {arm: traces[arm] for arm in ARMS}, "validation": result, "paired_changes": paired,
        "event_cases_in_exchanges": exchanged,
        "runtime": {
            "workers": len(ARMS), "threads_per_worker": torch.get_num_threads(),
            "base_group_preparation_seconds": base_group_seconds, "two_hop_index_seconds": index_seconds,
            "shared_lookup_seconds": lookup_seconds, "shared_preparation_seconds": shared_seconds,
            "concurrent_wall_seconds": parallel_seconds, "comparison_seconds": perf_counter() - started,
        },
        "platform": platform.platform(), "torch_version": torch.__version__,
        "numpy_version": np.__version__, "data_sha256": evidence["data_sha256"],
        "group_run_sha256": {name: replay.sha256(grouping_path / name)
                             for name in ("results.json", "validation-scores.npz", weight_path.name)},
        "code_sha256": previous["code_sha256"] | {
            Path(path).name: replay.sha256(Path(path))
            for path in (__file__, two_hop.__file__, retrieval_run.__file__)
        },
    }
    frozen.dump(output / "results.json", report)
    print("Verified both fitted checkpoints, archived queues, and paired case exchanges", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "reference-run", "baselines", "count-run", "grouping-run", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.data, args.reference_run, args.baselines, args.count_run, args.grouping_run, args.output)

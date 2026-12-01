"""Prepare the common evidence, fit the matched R pair, and verify genuine replay."""

import argparse
import hashlib
import json
import platform
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import file_context as replay
import file_context_baselines as frozen
import file_context_order as earlier
import file_context_tgn as tgn
import file_context_tgn_groups as archive
import matched_r_training as train
import typed_evidence as evidence
import typed_history_counts as counts

PREFLIGHT_FIT = 4096
PREFLIGHT_SCORE = 1024


def digest(*arrays):
    sha = hashlib.sha256()
    for array in arrays:
        a = np.ascontiguousarray(array)
        sha.update(str(a.shape).encode())
        sha.update(str(a.dtype).encode())
        sha.update(a.tobytes())
    return sha.hexdigest()


def verify_evidence(index, original, genuine):
    # A whole materialized replay must reproduce the established relative-count implementation.
    raw, expected, _ = counts.context_columns(original, earlier.ACTIONS, replay.SCOPES)
    del raw
    found = {}
    for rel, (name, layer) in enumerate(index.relations.items()):
        for column, field in enumerate(layer.fields):
            if field.name in expected:
                values = genuine.histories[rel][:, column].numpy()
                np.testing.assert_array_equal(values, expected[field.name])
                found[field.name] = values
    if found.keys() != expected.keys():
        raise ValueError("The existing relative-count feature set changed")
    return len(found), digest(*(found[key] for key in expected))


def check_plan(index, query, genuine, fit, tune, train_plan):
    genuine_endpoints = genuine.endpoints[fit:tune]
    altered = train_plan.r_relation >= 0
    if np.any(altered & ~train_plan.ordinary_valid):
        raise ValueError("R changed optimizer-step eligibility")
    if np.any(altered & np.all(train_plan.r_endpoints == genuine_endpoints, axis=1)):
        raise ValueError("R donor repeated the genuine exact pair")
    if np.any(train_plan.r_relation == index.names.index("file")):
        raise ValueError("R changed the focal relation")
    for rel, (name, relation) in enumerate(index.relations.items()):
        base = genuine.histories[rel][fit:tune].numpy()
        candidate = train_plan.r_fields[rel].numpy()
        changed = train_plan.r_relation == rel
        np.testing.assert_array_equal(candidate[~changed], base[~changed])
        if np.any(np.all(base[changed] == candidate[changed], axis=1)):
            raise ValueError("Accepted R replacement has identical visible evidence")
        if changed.any():
            q = query.take(np.flatnonzero(changed) + fit)
            donors = train_plan.r_endpoints[changed]
            alternate = evidence.Query(q.time, donors[:, 0], donors[:, 1] - index.users)
            np.testing.assert_array_equal(candidate[changed], relation.summarize(alternate).values)
            np.testing.assert_array_equal(
                np.floor(np.log2(1 + relation.activity(q))),
                np.floor(np.log2(1 + relation.activity(alternate))),
            )
    # Focal marks and time prefix remain shared. Verify both declared score-input plans.
    return {
        "ordinary": digest(train_plan.ordinary_valid, train_plan.ordinary.endpoints,
                           train_plan.ordinary.clock_marks.numpy(),
                           *(b.numpy() for b in train_plan.ordinary.histories)),
        "cross": digest(train_plan.r_relation, train_plan.r_endpoints,
                        *(b.numpy() for b in train_plan.r_fields)),
    }


def extended(cutoff, times, n):
    start = cutoff + n
    return int(np.searchsorted(times, times[start - 1], side="right"))


def prepare_data(data, reference, baselines, count_path, prefix):
    source, _ = earlier.read_reference(data, reference, baselines)
    pilot = archive.validate_control(count_path, source, baselines / "manifest.json")
    original = replay.load_sources(data / "r5.2")
    target = original["file"]
    times = target["time"].to_numpy(dtype=np.int64)
    days, split = replay.chronology(times)
    fit, val, stop = map(int, split)
    tune = fit + pilot["periods"]["fit"]["rows"]
    tgn.check_periods(target, pilot["periods"], fit, tune, val, stop)
    baseline = (fit, tune, val, stop)
    if prefix:
        tune = extended(fit, times, PREFLIGHT_FIT)
        val = extended(tune, times, PREFLIGHT_SCORE)
        stop = extended(val, times, PREFLIGHT_SCORE)
        if stop >= baseline[1]:
            raise ValueError("Preflight goes outside the historical fitting period")
        clock = (int(days[fit] * replay.DAY), int(times[tune]), int(times[val]), int(times[stop]))
    else:
        clock = tuple(int(days[i] * replay.DAY) for i in baseline)
    logs = {name: frame.loc[frame["time"] < clock[-1]] for name, frame in original.items()}
    return logs, (fit, tune, val, stop), clock, baseline, pilot


def run(args, output):
    started = perf_counter()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    counts.check_counts()
    logs, periods, cutoffs, original_periods, pilot = prepare_data(
        args.data, args.reference_run, args.baselines, args.count_run, args.preflight
    )
    fit, tune, val, stop = periods
    index = evidence.EvidenceIndex(logs, earlier.ACTIONS)
    focal = evidence.file_focal(index.logs["file"])
    query = focal.query
    if len(query.time) != stop:
        raise ValueError("Materialized file targets do not match the cutoff")
    genuine = train.materialize(index, query, focal.values)
    n_relative, relative_hash = verify_evidence(index, logs, genuine)
    print(f"Verified {n_relative} existing relative-count fields on {len(query.time):,} file rows", flush=True)
    rng = np.random.default_rng(train.SEED)
    plan = train.plan_training(index, query, genuine, fit, tune, rng)
    plan_hash = check_plan(index, query, genuine, fit, tune, plan)
    n_cross = int(np.count_nonzero(plan.r_relation >= 0))
    if not n_cross:
        raise ValueError("No eligible R contrast in the declared fit population")
    print(f"Prepared a common fit plan with {n_cross:,} isolated R contrasts", flush=True)
    events = train.observed_edges(index, earlier.ACTIONS, cutoffs[-1])
    cuts = np.r_[0, np.searchsorted(events[0], cutoffs)]
    if not args.preflight and np.diff(cuts).tolist() != pilot["graph"]["events_by_period"]:
        raise ValueError("The complete development run uses a different graph")
    size = index.users + index.hosts
    relation_names = index.names
    shape = (size, len(relation_names), train.HIDDEN)
    score_tape = train.tape(events, cuts, size, len(relation_names), len(earlier.ACTIONS), fit, None)
    # Only the fit portion requires added read dependencies. Keep the untouched score schedule.
    fit_tape = train.tape(tuple(e[:cuts[2]] for e in events), cuts[:3], size, len(index.names),
                          len(earlier.ACTIONS), fit, plan)
    for a, b in zip(fit_tape, score_tape[:2], strict=True):
        if [sum(len(w.virtual) for w in block.waves) for block in a] != [
                sum(len(w.virtual) for w in block.waves) for block in b]:
            raise ValueError("Contrast planning changed the genuine replay edges")
    evidence_hash = digest(genuine.clock_marks.numpy(), genuine.endpoints,
                           *(item.numpy() for item in genuine.histories))
    replay_hash = digest(*events)
    target_ids = focal.event_id
    del logs, index, events, focal
    print("Built identical causal replay inputs for both training arms", flush=True)
    initial = None
    scores = {}
    trace = {}
    epoch_count = args.epochs if args.epochs is not None else (2 if args.preflight else 10)
    measure = perf_counter()
    for mode, weight in (("r_off", 0.0), ("r_on", train.R_WEIGHT)):
        def status(epoch, metrics):
            print(f"{mode} epoch {epoch}/{epoch_count}, {metrics['targets']:,} targets and "
                  f"{metrics['cross']:,} R contrasts", flush=True)

        params, model, summary, selection, validation = train.fit_arm(
            weight, shape, fit_tape, score_tape, genuine, plan, *periods,
            epoch_count, len(earlier.ACTIONS), on_epoch=status
        )
        if initial is None:
            initial = params
        for name in initial:
            torch.testing.assert_close(params[name], initial[name], rtol=0, atol=0)
        checkpoint = output / f"{mode}-weights.npz"
        np.savez_compressed(checkpoint, **{name: value.detach().numpy() for name, value in model.state_dict().items()})
        recovered = train.RelationTGN(genuine, len(earlier.ACTIONS))
        with np.load(checkpoint) as saved:
            recovered.load_state_dict({name: torch.from_numpy(saved[name]) for name in saved.files})
        recovered.eval()
        state = torch.zeros(shape)
        for block in score_tape[:2]:
            train.replay_path(recovered, state, block)
        np.testing.assert_array_equal(selection, train.replay_path(
            recovered, state, score_tape[2], genuine, tune, val))
        np.testing.assert_array_equal(validation, train.replay_path(
            recovered, state, score_tape[3], genuine, val, stop))
        scores[f"{mode}_tuning"] = selection
        scores[f"{mode}_validation"] = validation
        trace[mode] = summary
    training_seconds = perf_counter() - measure
    for left, right in zip(trace["r_off"], trace["r_on"], strict=True):
        for key in ("targets", "ordinary", "optimizer_steps"):
            if left[key] != right[key]:
                raise ValueError(f"The arms diverged on {key}")
        if left["cross"] != 0 or right["cross"] != n_cross:
            raise ValueError("The R loss did not match the declared contrast plan")
    if np.array_equal(scores["r_off_validation"], scores["r_on_validation"]):
        raise ValueError("The extra training term did not change the fitted score")
    np.savez_compressed(
        output / "scores.npz", **scores,
        tuning_event_id=target_ids[tune:val].astype(str),
        validation_event_id=target_ids[val:stop].astype(str),
    )
    report = {
        "run_type": "preflight_inside_original_fit" if args.preflight else "matched_development",
        "rows": {"fit": tune - fit, "tuning": val - tune, "validation": stop - val},
        "target_indices": periods, "cutoffs_seconds": cutoffs, "original_split_indices": original_periods,
        "relation_names": relation_names, "graph_edges_by_period": np.diff(cuts).tolist(),
        "seed": train.SEED, "memory_per_node_per_relation": train.HIDDEN, "epochs": epoch_count,
        "initialization_sha256": digest(*(p.numpy() for p in initial.values())),
        "r_weight": train.R_WEIGHT, "relative_count_fields_verified": n_relative,
        "relative_counts_sha256": relative_hash,
        "genuine_tsc_sha256": evidence_hash, "genuine_replay_sha256": replay_hash,
        "contrast_plan_sha256": plan_hash, "contrast_coverage": plan.audit,
        "trace": trace, "exact_checkpoint_replay": True,
        "selects_checkpoint_by": "fixed final epoch shared by both arms",
        "fit_and_verification_seconds": training_seconds, "wall_seconds": perf_counter() - started,
        "data_sha256": pilot["data_sha256"],
        "code_sha256": pilot["code_sha256"] | {Path(module).name: replay.sha256(Path(module))
                        for module in (__file__, train.__file__, evidence.__file__, counts.__file__)},
        "environment": {"platform": platform.platform(), "torch": torch.__version__, "numpy": np.__version__},
    }
    frozen.dump(output / "results.json", report)
    print("Verified matched plans, exact checkpoint replay, and the incremental R training loss", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "reference-run", "baselines", "count-run", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true", help="Run a bounded check wholly inside archived fitting")
    parser.add_argument("--epochs", type=int)
    args = parser.parse_args()
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be positive")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    with threadpool_limits(limits=1), tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        stage = Path(tmp) / "run"
        stage.mkdir()
        run(args, stage)
        stage.rename(args.output)

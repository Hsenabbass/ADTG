"""Fit the self-supervised R pair and export predeclared checkpoints at epochs 1, 5, and 10."""

import argparse
import json
import multiprocessing
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import file_context as replay
import file_context_baselines as frozen
import file_context_matched_r as verified
import file_context_order as earlier
import file_context_tgn as tgn
import matched_r_training as train
import typed_evidence as evidence

CHECKPOINTS = (1, 5, 10)
ARMS = {"r_off": 0.0, "r_on": train.R_WEIGHT}
WORK = None


def verify_checkpoint(model, checkpoint, tape, shape, genuine, tune, validation, stop):
    base_state = torch.zeros(shape)
    for prefix in tape[:2]:
        train.replay_path(model, base_state, prefix)
    select = train.replay_path(model, base_state, tape[2], genuine, tune, validation)
    score = train.replay_path(model, base_state, tape[3], genuine, validation, stop)
    restored = train.RelationTGN(genuine, len(earlier.ACTIONS))
    with np.load(checkpoint) as saved:
        restored.load_state_dict({name: torch.from_numpy(saved[name]) for name in saved.files})
    restored.eval()
    state = torch.zeros(shape)
    for prefix in tape[:2]:
        train.replay_path(restored, state, prefix)
    np.testing.assert_array_equal(select, train.replay_path(restored, state, tape[2], genuine, tune, validation))
    np.testing.assert_array_equal(score, train.replay_path(restored, state, tape[3], genuine, validation, stop))
    return select, score


def fit(arm, destination, epoch_one):
    genuine, plan, fit_tape, score_tape, shape, periods, n_cross = WORK
    first, tune, validation, stop = periods
    weight = ARMS[arm]
    torch.manual_seed(train.SEED)
    model = train.RelationTGN(genuine, len(earlier.ACTIONS))
    initial = verified.digest(*(v.detach().numpy() for v in model.state_dict().values()))
    optimizer = torch.optim.Adam(model.parameters(), lr=tgn.LEARNING_RATE)
    measurement = []
    with (destination / "progress.log").open("w", buffering=1) as log:
        for epoch in range(1, CHECKPOINTS[-1] + 1):
            begin = perf_counter()
            model.train()
            state = torch.zeros(shape)
            train.replay_path(model, state, fit_tape[0])
            totals = dict(targets=0, ordinary=0, cross=0, ordinary_ordered=0, cross_ordered=0,
                          ordinary_loss_sum=0.0, cross_loss_sum=0.0, optimizer_steps=0)
            for block in fit_tape[1]:
                updated, logits, ordinary, cross = model.process(block, state, genuine, first, plan, weight)
                a, n, correct = train.penalty(ordinary)
                b, m, aligned = train.penalty(cross)
                if a is not None:
                    loss = a if b is None else a + weight * b
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                    optimizer.step()
                    totals["optimizer_steps"] += 1
                if b is not None and a is None:
                    raise ValueError("R altered optimizer-step eligibility")
                with torch.no_grad():
                    state.index_copy_(0, block.nodes, updated)
                totals["targets"] += sum(len(rows) for rows, _ in logits)
                totals["ordinary"] += n
                totals["cross"] += m
                totals["ordinary_ordered"] += correct
                totals["cross_ordered"] += aligned
                totals["ordinary_loss_sum"] += float(a.detach()) * n if n else 0.0
                totals["cross_loss_sum"] += float(b.detach()) * m if m else 0.0
            if (totals["targets"], totals["ordinary"], totals["cross"]) != (
                    tune - first, int(plan.ordinary_valid.sum()), n_cross if weight else 0):
                raise ValueError("Loss population differs from the common plan")
            totals["epoch"] = epoch
            totals["fit_seconds"] = perf_counter() - begin
            print(f"{arm} finished epoch {epoch} in {totals['fit_seconds']:.1f} s", file=log)
            if epoch in CHECKPOINTS:
                model.eval()
                begin = perf_counter()
                with tempfile.TemporaryDirectory(dir=destination) as temp:
                    staging = Path(temp) / "checkpoint"
                    staging.mkdir()
                    weights = staging / "weights.npz"
                    np.savez_compressed(weights, **{k: v.detach().numpy() for k, v in model.state_dict().items()})
                    select, score = verify_checkpoint(model, weights, score_tape, shape, genuine, tune,
                                                      validation, stop)
                    if epoch == 1:
                        with np.load(epoch_one) as expected:
                            np.testing.assert_array_equal(select, expected[f"{arm}_tuning"])
                            np.testing.assert_array_equal(score, expected[f"{arm}_validation"])
                    np.savez_compressed(staging / "scores.npz", tuning=select, validation=score)
                    totals["scoring_and_replay_seconds"] = perf_counter() - begin
                    totals["exact_reload"] = True
                    frozen.dump(staging / "checkpoint.json", {
                        "arm": arm, "epoch": epoch, "initialization_sha256": initial,
                        "exact_reload": True, "matches_prior_epoch_one": epoch == 1,
                        "weights_sha256": replay.sha256(weights),
                        "scores_sha256": replay.sha256(staging / "scores.npz"),
                    })
                    staging.rename(destination / f"epoch-{epoch}")
                print(f"{arm} checkpoint {epoch} verified and saved", file=log)
            measurement.append(totals)
            frozen.dump(destination / "trace.json", measurement)
    return arm, initial, measurement


def run(args):
    global WORK
    started = perf_counter()
    output = args.output
    output.mkdir()
    for arm in ARMS:
        (output / arm).mkdir()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    prior = json.loads((args.epoch_one / "results.json").read_text())
    if not prior["exact_checkpoint_replay"] or prior["epochs"] != 1 or prior["r_weight"] != train.R_WEIGHT:
        raise ValueError("Expected the frozen, verified one-epoch comparison")
    for name, digest in prior["code_sha256"].items():
        if replay.sha256(Path(train.__file__).with_name(name)) != digest:
            raise ValueError(f"The one-epoch reference pipeline changed: {name}")

    logs, periods, cutoffs, original, pilot = verified.prepare_data(
        args.data, args.reference_run, args.baselines, args.count_run, False)
    first, tune, val, stop = periods
    if list(periods) != prior["target_indices"] or list(cutoffs) != prior["cutoffs_seconds"]:
        raise ValueError("Development population differs from the verified run")
    index = evidence.EvidenceIndex(logs, earlier.ACTIONS)
    focal = evidence.file_focal(index.logs["file"])
    query = focal.query
    genuine = train.materialize(index, query, focal.values)
    evidence_hash = verified.digest(genuine.clock_marks.numpy(), genuine.endpoints,
                                    *(field.numpy() for field in genuine.histories))
    if evidence_hash != prior["genuine_tsc_sha256"]:
        raise ValueError("Genuine scoring evidence changed")
    print("Verified unchanged genuine T–S–C evidence", flush=True)
    plan = train.plan_training(index, query, genuine, first, tune, np.random.default_rng(train.SEED))
    plan_hashes = verified.check_plan(index, query, genuine, first, tune, plan)
    if plan_hashes != prior["contrast_plan_sha256"] or plan.audit != prior["contrast_coverage"]:
        raise ValueError("Contrast inputs or eligibility differ from the verified run")
    print("Verified unchanged ordinary and R contrast plans", flush=True)
    events = train.observed_edges(index, earlier.ACTIONS, cutoffs[-1])
    cuts = np.r_[0, np.searchsorted(events[0], cutoffs)]
    replay_hash = verified.digest(*events)
    if replay_hash != prior["genuine_replay_sha256"] or np.diff(cuts).tolist() != pilot["graph"]["events_by_period"]:
        raise ValueError("Genuine replay changed")
    n_nodes = index.users + index.hosts
    n_relations, n_actions = len(index.names), len(earlier.ACTIONS)
    score_tape = train.tape(events, cuts, n_nodes, n_relations, n_actions, first, None)
    fit_tape = train.tape(tuple(edge[:cuts[2]] for edge in events), cuts[:3], n_nodes, n_relations,
                          n_actions, first, plan)
    validation_ids = focal.event_id[val:stop].astype(str)
    tuning_ids = focal.event_id[tune:val].astype(str)
    with np.load(args.epoch_one / "scores.npz") as old:
        np.testing.assert_array_equal(validation_ids, old["validation_event_id"])
        np.testing.assert_array_equal(tuning_ids, old["tuning_event_id"])
    np.savez_compressed(output / "target-ids.npz", validation=validation_ids, tuning=tuning_ids)
    manifest = {
        "checkpoints": CHECKPOINTS, "r_weights": ARMS, "seed": train.SEED, "annotations_used": False,
        "periods": pilot["periods"], "target_indices": periods, "cutoffs_seconds": cutoffs,
        "data_sha256": prior["data_sha256"], "genuine_tsc_sha256": evidence_hash,
        "genuine_replay_sha256": replay_hash, "contrast_plan_sha256": plan_hashes,
        "contrast_coverage": plan.audit, "graph_edges_by_period": np.diff(cuts).tolist(),
        "reference_sha256": {name: replay.sha256(args.epoch_one / name)
                             for name in ("results.json", "scores.npz")},
        "code_sha256": prior["code_sha256"] | {Path(__file__).name: replay.sha256(Path(__file__))},
        "shared_preparation_seconds": perf_counter() - started,
    }
    frozen.dump(output / "manifest.json", manifest)
    del logs, index, events, focal, query
    shape = (n_nodes, n_relations, train.HIDDEN)
    WORK = (genuine, plan, fit_tape, score_tape, shape, periods, int((plan.r_relation >= 0).sum()))
    print("Launching matched R-off and R-on fits with fixed checkpoints", flush=True)
    results = {}
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("fork")) as pool:
        jobs = [pool.submit(fit, arm, output / arm, args.epoch_one / "scores.npz") for arm in ARMS]
        for job in as_completed(jobs):
            arm, initial, measures = job.result()
            if initial != prior["initialization_sha256"]:
                raise ValueError(f"{arm} initialization differs from the reference")
            results[arm] = measures
            print(f"{arm} completed all ten epochs", flush=True)
    for off, on in zip(results["r_off"], results["r_on"], strict=True):
        if any(off[key] != on[key] for key in ("targets", "ordinary", "optimizer_steps")):
            raise ValueError("Ordinary training schedule differs between arms")
    manifest["trace"] = results
    manifest["total_training_and_replay_wall_seconds"] = perf_counter() - started
    frozen.dump(output / "results.json", manifest)
    print("All three fixed checkpoint pairs verified without annotations", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "reference-run", "baselines", "count-run", "epoch-one", "output"):
        p.add_argument(f"--{name}", type=Path, required=True)
    args = p.parse_args()
    with threadpool_limits(limits=1):
        run(args)

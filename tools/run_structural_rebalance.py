"""Audit causal endpoint swaps and run the paired ten-epoch search and loss comparisons."""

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
from torch.nn import functional as F

import continue_r_on as state_io
import file_context as replay
import file_context_baselines as frozen
import file_context_matched_r as verified
import file_context_order as earlier
import file_context_tgn as tgn
import matched_r_training as base
import run_matched_r_checkpoints as checkpoints
import structural_negatives as negatives
import typed_evidence as evidence

EPOCHS = 10
SETTINGS = ("better_search", "balanced_loss")
ARMS = {"r_off": 0.0, "r_on": base.R_WEIGHT}
WORK = None


def weighted_ordinary(pairs, logits, fit, valid, weights):
    if not pairs:
        return None, 0, 0
    genuine, alternative = (torch.cat(x) for x in zip(*pairs, strict=True))
    rows = torch.cat([ids for ids, _ in logits]).numpy() - fit
    ordinary_rows = rows[valid[rows]]
    if len(ordinary_rows) != len(genuine):
        raise ValueError("Ordinary pair weights differ from the relation-local score order")
    losses = F.softplus(-genuine) + F.softplus(alternative)
    return (losses * weights[ordinary_rows]).mean(), len(genuine), int((genuine > alternative).sum())


def fit(setting, arm, output):
    genuine, plan, inputs, scoring, shape, periods, structure, reference = WORK
    first, tune, val, stop = periods
    torch.manual_seed(base.SEED)
    model = base.RelationTGN(genuine, len(earlier.ACTIONS))
    initial = verified.digest(*(value.detach().numpy() for value in model.state_dict().values()))
    optimizer = torch.optim.Adam(model.parameters(), lr=tgn.LEARNING_RATE)
    if initial != reference["initialization_sha256"]:
        raise ValueError("Initialization differs from the original ten-epoch pair")
    if setting == "balanced_loss":
        weights = negatives.kind_weights(structure, plan.ordinary_valid)
        per_row = torch.from_numpy(np.where(structure, *weights).astype(np.float32))
    else:
        per_row = None
    trace = []
    started = perf_counter()
    resume = output / "in-progress.pt"
    with (output / "progress.log").open("w", buffering=1) as log:
        for epoch in range(1, EPOCHS + 1):
            begin = perf_counter()
            model.train()
            state = torch.zeros(shape)
            base.replay_path(model, state, inputs[0])
            totals = dict(targets=0, ordinary=0, cross=0, ordinary_ordered=0, cross_ordered=0,
                          ordinary_loss_sum=0.0, cross_loss_sum=0.0, optimizer_steps=0)
            for block in inputs[1]:
                update, scores, ordinary, cross = model.process(
                    block, state, genuine, first, plan, ARMS[arm])
                if per_row is None:
                    a, n, ordered = base.penalty(ordinary)
                else:
                    a, n, ordered = weighted_ordinary(ordinary, scores, first, plan.ordinary_valid, per_row)
                b, m, aligned = base.penalty(cross)
                if a is not None:
                    loss = a if b is None else a + ARMS[arm] * b
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                    optimizer.step()
                    totals["optimizer_steps"] += 1
                if a is None and b is not None:
                    raise ValueError("R changed optimizer-step eligibility")
                with torch.no_grad():
                    state.index_copy_(0, block.nodes, update)
                totals["targets"] += sum(len(ids) for ids, _ in scores)
                totals["ordinary"] += n
                totals["cross"] += m
                totals["ordinary_ordered"] += ordered
                totals["cross_ordered"] += aligned
                totals["ordinary_loss_sum"] += float(a.detach()) * n if n else 0.0
                totals["cross_loss_sum"] += float(b.detach()) * m if m else 0.0
            for name in ("targets", "ordinary", "cross", "optimizer_steps"):
                if totals[name] != reference["counts"][arm][name]:
                    raise ValueError(f"Training population diverged at {setting}/{arm}/{name}")
            totals["epoch"] = epoch
            totals["fit_seconds"] = perf_counter() - begin
            trace.append(totals)
            state_io.save_training_state(resume, model, optimizer, epoch, trace)
            frozen.dump(output / "trace.json", trace)
            print(f"{setting}/{arm} completed epoch {epoch}/{EPOCHS} in {totals['fit_seconds']:.1f} s", file=log)
        model.eval()
        begin = perf_counter()
        with tempfile.TemporaryDirectory(dir=output) as temp:
            destination = Path(temp) / "epoch-10"
            destination.mkdir()
            file = destination / "weights.npz"
            np.savez_compressed(file, **{name: item.detach().numpy() for name, item in model.state_dict().items()})
            selection, validation = checkpoints.verify_checkpoint(model, file, scoring, shape, genuine,
                                                                   tune, val, stop)
            np.savez_compressed(destination / "scores.npz", tuning=selection, validation=validation)
            state_io.save_training_state(destination / "training-state.pt", model, optimizer, EPOCHS, trace)
            record = {
                "setting": setting, "arm": arm, "epoch": EPOCHS, "exact_reload": True,
                "initialization_sha256": initial, "training_seconds": perf_counter() - started,
                "checkpoint_replay_seconds": perf_counter() - begin,
                "artifacts": {name: replay.sha256(destination / name)
                              for name in ("weights.npz", "scores.npz", "training-state.pt")},
            }
            frozen.dump(destination / "checkpoint.json", record)
            destination.rename(output / "epoch-10")
        resume.unlink()
        print(f"{setting}/{arm} verified and saved the epoch-10 checkpoint", file=log)
    return setting, arm, trace, record


def run(args):
    global WORK
    began = perf_counter()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    prior = json.loads((args.previous_run / "results.json").read_text())
    check = json.loads((args.epoch_one / "results.json").read_text())
    if prior["checkpoints"] != [1, 5, 10] or prior["annotations_used"]:
        raise ValueError("Expected the original fixed ten-epoch comparison")
    for name, sha in prior["code_sha256"].items():
        if replay.sha256(Path(base.__file__).with_name(name)) != sha:
            raise ValueError(f"One of the shared experiment modules changed: {name}")
    args.output.mkdir()
    logs, periods, cutoffs, _, pilot = verified.prepare_data(
        args.data, args.reference_run, args.baselines, args.count_run, False)
    first, tune, val, stop = periods
    if list(periods) != prior["target_indices"] or list(cutoffs) != prior["cutoffs_seconds"]:
        raise ValueError("Training and validation targets changed")
    index = evidence.EvidenceIndex(logs, earlier.ACTIONS)
    focal = evidence.file_focal(index.logs["file"])
    genuine = base.materialize(index, focal.query, focal.values)
    evidence_hash = verified.digest(genuine.clock_marks.numpy(), genuine.endpoints,
                                    *(h.numpy() for h in genuine.histories))
    if evidence_hash != prior["genuine_tsc_sha256"]:
        raise ValueError("Genuine T–S–C evidence changed")
    old = base.plan_training(index, focal.query, genuine, first, tune, np.random.default_rng(base.SEED))
    old_hash = verified.check_plan(index, focal.query, genuine, first, tune, old)
    if old_hash != prior["contrast_plan_sha256"]:
        raise ValueError("Original ordinary or R samples changed")
    repair_start = perf_counter()
    improved, is_structure, audit = negatives.repair(index, focal.query, genuine, first, tune, old)
    updated = verified.check_plan(index, focal.query, genuine, first, tune, improved)
    if updated["cross"] != old_hash["cross"] or updated["ordinary"] == old_hash["ordinary"]:
        raise ValueError("Expected a change only to the ordinary endpoint search")
    weights = negatives.kind_weights(is_structure, improved.ordinary_valid)
    audit["per_example_loss_weights"] = {"structural": weights[0], "contextual": weights[1]}
    audit["total_structural_weight"] = negatives.STRUCTURE_WEIGHT
    audit["seconds"] = perf_counter() - repair_start
    frozen.dump(args.output / "audit.json", audit)
    print(f"Audit complete: bounded search {audit['bounded_alternative']:,}, full prefix {audit['full_alternative']:,}, "
          f"structural examples {audit['original']['structural_examples']:,} → {audit['repaired']['structural_examples']:,}",
          flush=True)
    del old

    events = base.observed_edges(index, earlier.ACTIONS, cutoffs[-1])
    graph_hash = verified.digest(*events)
    cuts = np.r_[0, np.searchsorted(events[0], cutoffs)]
    if graph_hash != prior["genuine_replay_sha256"] or np.diff(cuts).tolist() != pilot["graph"]["events_by_period"]:
        raise ValueError("Observed replay differs from the archived run")
    n_nodes, n_relations, n_actions = index.users + index.hosts, len(index.names), len(earlier.ACTIONS)
    shape = (n_nodes, n_relations, base.HIDDEN)
    score_tape = base.tape(events, cuts, n_nodes, n_relations, n_actions, first, None)
    fit_tape = base.tape(tuple(item[:cuts[2]] for item in events), cuts[:3], n_nodes, n_relations,
                         n_actions, first, improved)
    ids = focal.event_id.astype(str)
    with np.load(args.previous_run / "target-ids.npz") as stored:
        np.testing.assert_array_equal(stored["validation"], ids[val:stop])
        np.testing.assert_array_equal(stored["tuning"], ids[tune:val])
    np.savez_compressed(args.output / "target-ids.npz", tuning=ids[tune:val], validation=ids[val:stop])
    del logs, index, focal, events, ids

    manifest = {
        "epochs": EPOCHS, "seed": base.SEED, "settings": SETTINGS, "r_weights": ARMS,
        "annotations_used": False, "target_indices": periods, "cutoffs_seconds": cutoffs,
        "periods": pilot["periods"], "data_sha256": prior["data_sha256"],
        "genuine_tsc_sha256": evidence_hash, "genuine_replay_sha256": graph_hash,
        "original_contrast_sha256": old_hash, "contrast_sha256": updated,
        "original_run_sha256": replay.sha256(args.previous_run / "results.json"),
        "initialization_sha256": check["initialization_sha256"], "workers": args.workers,
        "code_sha256": prior["code_sha256"] | {
            Path(module).name: replay.sha256(Path(module))
            for module in (__file__, negatives.__file__, state_io.__file__)
        },
        "shared_preparation_seconds": perf_counter() - began,
    }
    frozen.dump(args.output / "manifest.json", manifest)
    for setting in SETTINGS:
        for arm in ARMS:
            (args.output / setting / arm).mkdir(parents=True)
    reference = {"initialization_sha256": manifest["initialization_sha256"],
                 "counts": {arm: prior["trace"][arm][-1] for arm in ARMS}}
    WORK = (genuine, improved, fit_tape, score_tape, shape, periods, is_structure, reference)
    print(f"Launching four fixed ten-epoch fits with up to {args.workers} concurrent workers", flush=True)
    fits = {setting: {} for setting in SETTINGS}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        futures = [pool.submit(fit, setting, arm, args.output / setting / arm)
                   for setting in SETTINGS for arm in ARMS]
        for task in as_completed(futures):
            setting, arm, trace, record = task.result()
            fits[setting][arm] = {"trace": trace, "checkpoint": record}
            print(f"{setting}/{arm} archived and replay-verified", flush=True)
    WORK = None
    manifest.update(fits=fits, total_seconds=perf_counter() - began)
    frozen.dump(args.output / "results.json", manifest)
    print("Verified the complete four-arm comparison without annotation feedback", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "reference-run", "baselines", "count-run", "epoch-one", "previous-run", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=(2, 4), default=4)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args)

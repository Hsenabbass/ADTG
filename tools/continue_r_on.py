"""Reconstruct the epoch-10 Adam state and extend the fixed R-on run to epoch 20."""

import argparse
import json
import tempfile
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
import run_matched_r_checkpoints as previous
import typed_evidence as evidence

ARM = "r_on"
LAST_EPOCH = 20
REFERENCES = (1, 5, 10)


def reference_checkpoint(path, epoch, model):
    directory = path / ARM / f"epoch-{epoch}"
    metadata = json.loads((directory / "checkpoint.json").read_text())
    weights = directory / "weights.npz"
    if replay.sha256(weights) != metadata["weights_sha256"]:
        raise ValueError(f"Reference epoch {epoch} checkpoint changed")
    with np.load(weights) as expected:
        actual = model.state_dict()
        if set(actual) != set(expected.files):
            raise ValueError(f"Reference epoch {epoch} parameter names changed")
        for name, value in actual.items():
            np.testing.assert_array_equal(value.detach().numpy(), expected[name], err_msg=name)
    return metadata["weights_sha256"]


def fit_epoch(model, optimizer, plan, tape, shape, genuine, first):
    begin = perf_counter()
    model.train()
    state = torch.zeros(shape)
    train.replay_path(model, state, tape[0])
    totals = dict(targets=0, ordinary=0, cross=0, ordinary_ordered=0, cross_ordered=0,
                  ordinary_loss_sum=0.0, cross_loss_sum=0.0, optimizer_steps=0)
    for block in tape[1]:
        updated, logits, ordinary, cross = model.process(block, state, genuine, first, plan, train.R_WEIGHT)
        ordinary_loss, n, correct = train.penalty(ordinary)
        cross_loss, m, aligned = train.penalty(cross)
        if ordinary_loss is not None:
            loss = ordinary_loss if cross_loss is None else ordinary_loss + train.R_WEIGHT * cross_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            totals["optimizer_steps"] += 1
        if cross_loss is not None and ordinary_loss is None:
            raise ValueError("R altered optimizer-step eligibility")
        with torch.no_grad():
            state.index_copy_(0, block.nodes, updated)
        totals["targets"] += sum(len(rows) for rows, _ in logits)
        totals["ordinary"] += n
        totals["cross"] += m
        totals["ordinary_ordered"] += correct
        totals["cross_ordered"] += aligned
        totals["ordinary_loss_sum"] += float(ordinary_loss.detach()) * n if n else 0.0
        totals["cross_loss_sum"] += float(cross_loss.detach()) * m if m else 0.0
    return totals | {"fit_seconds": perf_counter() - begin}


def save_training_state(file, model, optimizer, epoch, progress):
    staging = file.with_suffix(".tmp")
    torch.save({"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "trace": progress}, staging)
    staging.replace(file)


def restore_training_state(file, model, optimizer, expected_epoch):
    saved = torch.load(file, map_location="cpu", weights_only=True)
    if saved["epoch"] != expected_epoch or len(saved["trace"]) != expected_epoch:
        raise ValueError("Unexpected epoch in the saved optimizer state")
    model.load_state_dict(saved["model"])
    optimizer.load_state_dict(saved["optimizer"])
    return saved["trace"]


def run(args):
    started = perf_counter()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    reference = json.loads((args.previous_run / "results.json").read_text())
    expected_epochs = reference["checkpoints"]
    if expected_epochs != list(REFERENCES) or reference["annotations_used"]:
        raise ValueError("Expected the original fixed 1/5/10 checkpoint run")
    for name, sha in reference["code_sha256"].items():
        if replay.sha256(Path(train.__file__).with_name(name)) != sha:
            raise ValueError(f"Reference pipeline changed: {name}")
    args.output.mkdir()
    logs, periods, cutoffs, _, pilot = verified.prepare_data(
        args.data, args.reference_run, args.baselines, args.count_run, False)
    first, tune, val, stop = periods
    if list(periods) != reference["target_indices"] or list(cutoffs) != reference["cutoffs_seconds"]:
        raise ValueError("The development population changed")
    index = evidence.EvidenceIndex(logs, earlier.ACTIONS)
    focal = evidence.file_focal(index.logs["file"])
    genuine = train.materialize(index, focal.query, focal.values)
    evidence_hash = verified.digest(genuine.clock_marks.numpy(), genuine.endpoints,
                                    *(b.numpy() for b in genuine.histories))
    if evidence_hash != reference["genuine_tsc_sha256"]:
        raise ValueError("Genuine scoring features changed")
    plan = train.plan_training(index, focal.query, genuine, first, tune, np.random.default_rng(train.SEED))
    if verified.check_plan(index, focal.query, genuine, first, tune, plan) != reference["contrast_plan_sha256"]:
        raise ValueError("The ordinary and R plans changed")
    events = train.observed_edges(index, earlier.ACTIONS, cutoffs[-1])
    if verified.digest(*events) != reference["genuine_replay_sha256"]:
        raise ValueError("Observed edge replay changed")
    cuts = np.r_[0, np.searchsorted(events[0], cutoffs)]
    n_nodes = index.users + index.hosts
    n_relations, n_actions = len(index.names), len(earlier.ACTIONS)
    shape = (n_nodes, n_relations, train.HIDDEN)
    fit = train.tape(tuple(a[:cuts[2]] for a in events), cuts[:3], n_nodes, n_relations, n_actions, first, plan)
    ids = focal.event_id.astype(str)
    with np.load(args.previous_run / "target-ids.npz") as archived:
        np.testing.assert_array_equal(ids[tune:val], archived["tuning"])
        np.testing.assert_array_equal(ids[val:stop], archived["validation"])
    np.savez_compressed(args.output / "target-ids.npz", tuning=ids[tune:val], validation=ids[val:stop])
    del logs, index, focal
    preparing = perf_counter() - started
    torch.manual_seed(train.SEED)
    model = train.RelationTGN(genuine, n_actions)
    initial = verified.digest(*(b.detach().numpy() for b in model.state_dict().values()))
    optimizer = torch.optim.Adam(model.parameters(), lr=tgn.LEARNING_RATE)
    trace = []
    matched = {}
    latest = args.output / "in-progress-training-state.pt"
    print("Verified shared inputs; reconstructing the original optimizer trajectory", flush=True)
    for epoch in range(1, LAST_EPOCH + 1):
        row = fit_epoch(model, optimizer, plan, fit, shape, genuine, first) | {"epoch": epoch}
        baseline = reference["trace"][ARM][min(epoch, 10) - 1]
        for field in ("targets", "ordinary", "cross", "optimizer_steps"):
            if row[field] != baseline[field]:
                raise ValueError(f"Unexpected training count for {field}")
        if epoch in REFERENCES:
            matched[str(epoch)] = reference_checkpoint(args.previous_run, epoch, model)
            row["prior_weights_exact"] = True
        trace.append(row)
        save_training_state(latest, model, optimizer, epoch, trace)
        frozen.dump(args.output / "trace.json", trace)
        if epoch == 10:
            # Make the resume explicit and preserve its recovered Adam moments.
            reconstructed = args.output / "epoch-10-training-state.pt"
            save_training_state(reconstructed, model, optimizer, epoch, trace)
            trace = restore_training_state(reconstructed, model, optimizer, epoch)
            reference_checkpoint(args.previous_run, epoch, model)
        detail = ", original weights matched exactly" if epoch in REFERENCES else ""
        print(f"R-on epoch {epoch}/{LAST_EPOCH} finished in {row['fit_seconds']:.1f} s{detail}", flush=True)

    model.eval()
    begin = perf_counter()
    score_tape = train.tape(events, cuts, n_nodes, n_relations, n_actions, first, None)
    with tempfile.TemporaryDirectory(dir=args.output) as temp:
        stage = Path(temp) / "epoch-20"
        stage.mkdir()
        weights = stage / "weights.npz"
        scores = stage / "scores.npz"
        np.savez_compressed(weights, **{k: v.detach().numpy() for k, v in model.state_dict().items()})
        selection, validation = previous.verify_checkpoint(model, weights, score_tape, shape,
                                                            genuine, tune, val, stop)
        np.savez_compressed(scores, tuning=selection, validation=validation)
        state = stage / "training-state.pt"
        save_training_state(state, model, optimizer, LAST_EPOCH, trace)
        reloaded = train.RelationTGN(genuine, n_actions)
        reloaded_optimizer = torch.optim.Adam(reloaded.parameters(), lr=tgn.LEARNING_RATE)
        restore_training_state(state, reloaded, reloaded_optimizer, LAST_EPOCH)
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, reloaded.state_dict()[key], rtol=0, atol=0)
        saved = reloaded_optimizer.state_dict()
        live = optimizer.state_dict()
        if saved["param_groups"] != live["param_groups"] or set(saved["state"]) != set(live["state"]):
            raise ValueError("Reloaded optimizer groups changed")
        for parameter, original in live["state"].items():
            for key, value in original.items():
                torch.testing.assert_close(value, saved["state"][parameter][key], rtol=0, atol=0)
        metadata = {
            "arm": ARM, "epoch": LAST_EPOCH, "exact_reload": True, "optimizer_state_exact_reload": True,
            "weights_sha256": replay.sha256(weights), "scores_sha256": replay.sha256(scores),
            "training_state_sha256": replay.sha256(state),
        }
        frozen.dump(stage / "checkpoint.json", metadata)
        stage.rename(args.output / "epoch-20")
    latest.unlink()
    report = {
        "epoch": LAST_EPOCH, "arm": ARM, "seed": train.SEED, "r_weight": train.R_WEIGHT,
        "annotations_used": False, "checkpoint_selection": "fixed epoch 20",
        "training_method": "deterministic replay through epoch 10, then resume with recovered Adam state",
        "reconstructed_weights_exact": matched,
        "prior_epoch_ten_optimizer_state_sha256": replay.sha256(args.output / "epoch-10-training-state.pt"),
        "initialization_sha256": initial, "target_indices": periods, "cutoffs_seconds": cutoffs,
        "periods": pilot["periods"], "data_sha256": reference["data_sha256"],
        "genuine_tsc_sha256": evidence_hash, "genuine_replay_sha256": reference["genuine_replay_sha256"],
        "contrast_plan_sha256": reference["contrast_plan_sha256"],
        "parent_training_report_sha256": replay.sha256(args.previous_run / "results.json"),
        "code_sha256": reference["code_sha256"] | {Path(__file__).name: replay.sha256(Path(__file__))},
        "shared_preparation_seconds": preparing, "checkpoint_replay_seconds": perf_counter() - begin,
        "total_seconds": perf_counter() - started, "trace": trace, "checkpoint": metadata,
    }
    frozen.dump(args.output / "results.json", report)
    print("Epoch 20 scores and Adam state verified after reload", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "reference-run", "baselines", "count-run", "previous-run", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args)

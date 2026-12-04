"""Fit matched TGN arms on the four fixed-history development samples."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import torch
from torch import nn

from file_context import digest, sha256
from file_context_baselines import dump
from matched_r_training import LEARNING_RATE
from m1_fixed_preprocessing import fixed_features
from m1_native_samples import SPEDIA, columns_digest, export_scores, native_contract, new_sample, original_plan, read, require_sample, tapes
from m2_study_inputs import require_run_path
import matched_r_training as tgn
import run_m1_spedia as spedia
from three_relation_study import EPOCHS

ARMS = ("off", "on")


def fit(sample, plan, genuine, training, scoring, arm, stage):
    torch.manual_seed(tgn.SEED)
    model = tgn.RelationTGN(genuine, sample.actions)
    initial = digest(*(v.detach().numpy() for v in model.state_dict().values()))
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    trace = []
    weight = tgn.R_WEIGHT if arm == "on" else 0.0
    best, selected, val_auc = -np.inf, 0, None
    if sample.dataset == "spedia":
        obs, _, _ = spedia.load_observations(SPEDIA)
        val_y = spedia.labels_for(SPEDIA, obs.id.iloc[sample.stop:sample.test])
        val_y = val_y[sample.order[sample.stop:sample.test] - sample.stop]

    def score(network):
        network.eval()
        state = torch.zeros(sample.shape)
        for prefix in scoring[:2]:
            tgn.replay_path(network, state, prefix)
        val = tgn.replay_path(network, state, scoring[2], genuine, sample.stop, sample.test)
        return val, state

    for epoch in range(1, EPOCHS + 1):
        start = perf_counter()
        state = torch.zeros(sample.shape)
        model.train()
        tgn.replay_path(model, state, training[0])
        ordinary_count = cross_count = steps = trained = 0
        for block in training[1]:
            updated, logits, ordinary, cross = model.process(block, state, genuine, sample.first, plan, weight)
            loss, n, _ = tgn.penalty(ordinary)
            extra, m, _ = tgn.penalty(cross)
            if extra is not None:
                assert loss is not None
                loss = loss + weight * extra
            if loss is not None:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
                steps += 1
            with torch.no_grad():
                state.index_copy_(0, block.nodes, updated)
            trained += sum(len(rows) for rows, _ in logits)
            ordinary_count += n
            cross_count += m
        expected = (sample.stop - sample.first, int(plan.ordinary_valid.sum()),
                    int((plan.r_relation >= 0).sum()) if weight else 0)
        assert (trained, ordinary_count, cross_count) == expected
        if sample.dataset == "spedia":
            validation, _ = score(model)
            val_auc = float(roc_auc_score(val_y, validation))
            save = val_auc > best
            if save:
                best = val_auc
        else:
            save = epoch == EPOCHS
        if save:
            selected = epoch
            torch.save(model.state_dict(), stage / "checkpoint.pt")
        trace.append({"targets": trained, "ordinary": ordinary_count, "cross": cross_count,
                      "optimizer_steps": steps, "seconds": perf_counter()-start, "validation_auroc": val_auc})
        print(f"{sample.dataset} R-{arm} epoch {epoch} {trace[-1]['seconds']:.1f}s", flush=True)
    model.load_state_dict(torch.load(stage / "checkpoint.pt", weights_only=True))
    _, state = score(model)
    scores = tgn.replay_path(model, state, scoring[3], genuine, sample.test, sample.end)
    np.save(stage / "scores.npy", export_scores(sample, scores), allow_pickle=False)
    record = {"initialization": initial, "selected_epoch": selected, "trace": trace,
              "score_sha256": sha256(stage / "scores.npy"),
              "checkpoint_sha256": sha256(stage / "checkpoint.pt")}
    dump(stage / "fit.json", record)
    return record


def result(sample, output, arm, fit_record):
    path = output / arm / "scores.npy"
    if sha256(path) != fit_record["score_sha256"]:
        raise ValueError(f"Saved R-{arm} scores changed")
    scores = np.load(path, allow_pickle=False)
    if scores.shape != (sample.end - sample.test,) or not np.isfinite(scores).all():
        raise ValueError(f"Invalid R-{arm} score vector")
    return {"metrics": sample.gold(scores), "fit": fit_record}


def run(sample, contract, output):
    plan = original_plan(sample)
    plan_hash = digest(plan.ordinary_valid, plan.ordinary.endpoints, plan.ordinary.clock_marks.numpy(),
                       plan.r_endpoints, plan.r_relation)
    dump(output / "sample.json", contract["sample"])
    (output / "plan.txt").write_text(plan_hash)
    plan.ordinary.histories = ()
    plan.r_fields = ()
    sample.index.relations.clear()
    genuine, plan = fixed_features(sample, plan, output)
    if columns_digest(read(output / "features.json")["columns"]) != contract["columns_sha256"]:
        raise ValueError("Fixed preprocessing columns changed")
    training, scoring = tapes(sample, plan)
    fits = {}
    for arm in ARMS:
        folder = output / arm
        folder.mkdir()
        fits[arm] = fit(sample, plan, genuine, training, scoring, arm, folder)

    if fits["off"]["initialization"] != fits["on"]["initialization"]:
        raise ValueError("R arms started from different initial weights")
    for off, on in zip(fits["off"]["trace"], fits["on"]["trace"], strict=True):
        if off["cross"] or any(off[k] != on[k] for k in ("targets", "ordinary", "optimizer_steps")):
            raise ValueError("R arms used different ordinary training schedules")
    dump(output / "results.json", {arm: result(sample, output, arm, fits[arm]) for arm in ARMS})


def replay(sample, contract, output):
    if read(output / "sample.json") != contract["sample"]:
        raise ValueError("Saved fixed-history sample differs")
    reference = read(output / "results.json")
    for arm in ARMS:
        if result(sample, output, arm, reference[arm]["fit"]) != reference[arm]:
            raise ValueError(f"R-{arm} metrics differ from the frozen result")
    print(f"{sample.dataset}: reproduced both fixed-history TGN results")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("cert", "spedia", "theia", "atlas"))
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--output", type=Path)
    destination.add_argument("--replay", type=Path)
    args = parser.parse_args()
    contract = native_contract(args.dataset)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(1):
        sample = new_sample(args.dataset)
        require_sample(sample, contract["sample"])
        if args.replay:
            replay(sample, contract, args.replay)
        else:
            require_run_path(args.output)
            if args.output.exists():
                raise FileExistsError(args.output)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=args.output.parent) as temp:
                stage = Path(temp) / "fit"
                stage.mkdir()
                run(sample, contract, stage)
                stage.rename(args.output)

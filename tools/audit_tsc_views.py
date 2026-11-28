"""Probe the original one-hop scorer's T/S/C inputs, interactions and contrast behavior."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import product
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import torch
from torch.nn import functional as F

from src.data.pipeline import sha256
from src.eval.study_splits import load_study_frames, partition_facts
from src.models.history import NS
from src.models.one_hop import OneHopConfig, OneHopReplay, OneHopSampler
from src.models.one_hop_training import OneHopDetector, OneHopScorer, OneHopTraining
from tests.test_history_and_contrasts import partitions, row
from tools.compare_action_surprise import score_job
from tools.preservation_replay import SNAPSHOT

FACTORS = ("T", "S", "C", "TS", "TC", "SC", "TSC")
BITS = tuple(product((0, 1), repeat=3))
DAY = 86400


def panel(replica, config=OneHopConfig(latest=16)):
    """One independent canonical stream per cell, with exact nuisance balance."""
    items = []
    for t, s, c in BITS:
        actor, pc = 10 + 10*replica, 100 + 10*replica
        # Training examples span four dates. Evaluation shifts the dates, clocks and lags.
        target = (40 + replica)*DAY + (8 + 12*t)*3600 + 47*replica
        observations = [row(target-7200-13*replica, actor, pc, 0, split="warmup"),
                        row(target-3600-7*replica, actor, pc+1, 0, split="warmup"),
                        row(target-600-replica, actor, pc+1+s, 0, split="warmup"),
                        row(target, actor, pc, c)]
        warm, train, _ = partitions(observations)
        replay = OneHopReplay(warm, train, config=config)
        replay._seek(len(warm))
        items.append(replay.build(replay.next_group()[0]))
    return items, replay.categories


def historical_collision():
    """Daily windows and retention agree despite different actor activity in the older reference."""
    examples = []
    for spacing_days in (1, 3):
        cutoff = 120*DAY
        old = [row(d*DAY, 1, 2, 0, split="warmup") for d in range(10, 88, spacing_days)]
        recent = [row(cutoff - h*3600, 1, 2, 0, split="warmup") for h in range(20, 0, -1)]
        warm, train, _ = partitions([*old, *recent, row(cutoff, 1, 2, 0)])
        replay = OneHopReplay(warm, train, config=OneHopConfig(latest=16))
        replay._seek(len(warm))
        examples.append((len(old), replay.build(replay.next_group()[0]).visible()))
    assert examples[0][1] == examples[1][1]
    return dict(old_counts=[x[0] for x in examples], recent_count=20, identical_visible_inputs=True)


def temporal_panel(replica, config=OneHopConfig(latest=16), vocabulary=None):
    """Cross customary traffic with recent spacing at fixed clock, action, volume and last gap."""
    cutoff = (120 + replica)*DAY + 11*3600
    examples = []
    for usual_minutes, current_minutes in product((2, 60), repeat=2):
        # The older routine repeats on 28 dates, with identical daily volume in both routines.
        older = [row(cutoff - days*DAY - (1 + j*usual_minutes)*60, 1, 2, 0, split="warmup")
                 for days in range(35, 63) for j in range(16)]
        recent = [row(cutoff - (1 + j*current_minutes)*60 - replica, 1, 2, 0, split="warmup")
                  for j in range(16)]
        warm, train, _ = partitions([*older, *recent, row(cutoff, 1, 2, 0)])
        replay = OneHopReplay(warm, train, config=config)
        if vocabulary is not None:
            replay.categories = vocabulary
        replay._seek(len(warm))
        examples.append(replay.build(replay.next_group()[0]))
    visible = [e.visible() for e in examples]
    assert (visible[0] != visible[2]) == config.rhythm_history
    assert (visible[1] != visible[3]) == config.rhythm_history
    assert visible[0] != visible[1]
    return examples, replay.categories


def probe_logits(vocabulary, training, labels, evaluation, seed):
    scorer = OneHopScorer(vocabulary, ("session", "device"), OneHopTraining(), seed)
    optimizer = torch.optim.AdamW(scorer.parameters(), lr=.001, weight_decay=.0001)
    for _ in range(512):
        optimizer.zero_grad()
        F.binary_cross_entropy_with_logits(scorer(training), labels).backward()
        optimizer.step()
    with torch.inference_mode():
        return scorer(evaluation).numpy()


def temporal_spacing():
    training = [item for replica in range(4) for item in temporal_panel(replica)[0]]
    ev = [item for replica in range(7, 11) for item in temporal_panel(replica)[0]]
    _, vocabulary = temporal_panel(0)
    # Positive control: the task convention designates the fast recent pattern as unusual.
    y = torch.tensor([0.,1.,0.,1.]*4)
    relative = np.tile([1,0,0,1], 4)
    result = {}
    for seed in (42,43,44):
        logits = probe_logits(vocabulary, training, y, ev, seed)
        result[seed] = dict(absolute_spacing_auc=float(roc_auc_score(y, logits)),
                            relative_routine_auc=float(roc_auc_score(relative, logits)))
    return result


def synthetic():
    torch.set_num_threads(1)
    _, vocab = panel(0)
    results, projected, additive = {}, {}, {}
    all_views = OneHopConfig(latest=16)
    def dataset(config):
        train = [item for replica in range(4) for item in panel(replica, config)[0]]
        ev = [item for replica in range(7,11) for item in panel(replica, config)[0]]
        return train, ev
    full = dataset(all_views)
    for factors in FACTORS:
        genuine = [sum(b for name, b in zip("TSC", bits) if name in factors) % 2 == 0 for bits in BITS]
        # A missing factor must leave exactly equal visible multisets, including indirect retrieval cues.
        for omitted in factors:
            views = tuple(v for v in ("S", "T", "C") if v != omitted)
            for replica in (0, 7, 8, 9, 10):
                items, _ = panel(replica, OneHopConfig(latest=16, views=views))
                visible = [x.visible() for x in items]
                assert Counter(v for v, y in zip(visible, genuine) if y) == Counter(
                    v for v, y in zip(visible, genuine) if not y)
        y = torch.tensor(genuine*4, dtype=torch.float32)
        normal = np.asarray(genuine)
        # With binary factors, an intercept + three bits spans every sum of univariate effects.
        additive_model = LogisticRegression(C=1e6).fit(np.tile(BITS, (4, 1)), y.numpy())
        add_scores = additive_model.decision_function(BITS)
        additive[factors] = float(roc_auc_score(normal, add_scores))
        views = tuple(v for v in ("S", "T", "C") if v in factors)
        cases = [("all", full)]
        if len(factors) < 3:
            cases.append(("specified", dataset(OneHopConfig(latest=16, views=views))))
        for name, (train, ev) in cases:
            outcome = {}
            for seed in (42, 43, 44):
                logits = probe_logits(vocab, train, y, ev, seed)
                by_grid = logits.reshape(-1, 8)
                gaps = by_grid[:, normal].min(axis=1) - by_grid[:, ~normal].max(axis=1)
                outcome[seed] = dict(pooled_auc=float(roc_auc_score(y, logits)),
                                     separated_grids=int((gaps>0).sum()),
                                     weakest_within_grid_margin=float(gaps.min()))
            (results if name == "all" else projected)[factors] = outcome
    return dict(collision=historical_collision(), temporal_spacing=temporal_spacing(),
                fits=results, specified_view_fits=projected, additive_auc=additive,
                train_replicas=list(range(4)), eval_replicas=list(range(7, 11)),
                steps=512, seeds=[42,43,44])


def summarize(values):
    values = np.asarray(values)
    return dict(n=len(values), wins=int((values > 0).sum()), ties=int((values == 0).sum()),
                median_margin=float(np.median(values)) if len(values) else None)


@torch.inference_mode()
def frozen(root, month):
    frames = load_study_frames(root, "full", "train_200k_" + month, include_validation=True)
    archive = json.loads((SNAPSHOT / "manifest.json").read_text())
    models = {}
    for step in (5,10):
        path = SNAPSHOT / month / f"checkpoint_{step}.pt"
        assert sha256(path) == archive["checkpoints"][f"{month}/{path.name}"]
        detector = OneHopDetector.restore(torch.load(path, weights_only=True, map_location="cpu"))
        models[step] = detector.model
    facts = {key: partition_facts(frame) for key, frame in frames.items()}
    study = json.loads((SNAPSHOT/month/"study.json").read_text())
    assert facts == study["execution"]["partitions"]
    registry = json.loads(Path("verification/issue38_200k_results.json").read_text())["periods"][month]
    directory = Path(registry["studies"]["200000"]["directory"])
    scores = {}
    errors = {step: [] for step in models}
    for step in models:
        _, job, scores[step], _, _ = score_job(directory, step, frames["val"].set_index("event_idx"))
        assert job["checkpoint_sha256"] == archive["checkpoints"][f"{month}/checkpoint_{step}.pt"]
    replay = OneHopReplay(**frames, config=detector.history)
    assert replay.categories == detector.model.vocabularies
    sampler = OneHopSampler(replay, config=detector.sampling)
    ids = frames["val"].event_idx.to_numpy()
    selected = set(ids[np.linspace(0, len(ids)-1, 1024, dtype=int)].tolist())
    results = {step:defaultdict(list) for step in models}
    replay._seek(int(ids[0]))
    while replay.committed <= int(ids[-1]):
        group = replay.next_group()
        for event in group:
            if event.event_idx not in selected:
                continue
            original = replay.build(event)
            inputs = {"observed": original}
            events = {}
            for name in "TSC":
                alt = sampler._alter_event(event, original, name, 1)
                if alt.input is not None:
                    inputs[name] = alt.input
                    events[name] = alt.event
            if len(events) == 3:
                for name in FACTORS[3:]:
                    altered = replace(event, time=events["T"].time if "T" in name else event.time,
                                      computer=events["S"].computer if "S" in name else event.computer,
                                      action=events["C"].action if "C" in name else event.action)
                    if replay.endpoints_seen(altered):
                        inputs[name] = replay._build(altered)
            # Hard controls preserve clock phase or require an already-used alternative destination.
            earlier = replace(event, time=event.time-7*DAY*NS)
            if replay.endpoints_seen(earlier):
                inputs["T_same_weekly_phase"] = replay._build(earlier)
            _, choices = replay.candidates("familiar_destination", event, sampler._rng(event,1,"audit"),1)
            pc = next(choices, None)
            if pc is not None:
                inputs["S_familiar"] = replay._build(replace(event, computer=pc))
            for step, model in models.items():
                logits = dict(zip(inputs, model(list(inputs.values())).tolist(), strict=True))
                observed = torch.sigmoid(torch.tensor(-logits["observed"], dtype=torch.float32)).item()
                errors[step].append(abs(observed - scores[step].at[event.event_idx]))
                for name in inputs.keys() - {"observed"}:
                    results[step][name].append(logits["observed"] - logits[name])
                for name in "TSC":
                    if name in logits:
                        relation = ("session", "device")[event.relation]
                        results[step][f"{name}_{relation}"].append(logits["observed"] - logits[name])
                if "S_familiar" in logits and "S" in logits:
                    results[step]["S_on_familiar_eligible"].append(logits["observed"] - logits["S"])
                for name in FACTORS[3:]:
                    if name not in logits:
                        continue
                    direct = logits["observed"] - logits[name]
                    additive = sum(logits["observed"] - logits[s] for s in name)
                    results[step]["nonadditive_" + name].append(direct - additive)
        replay.commit()
    for differences in errors.values():
        assert len(differences) == 1024 and max(differences) < 0.00001
    return dict(membership=facts["val"], systematic_sample=len(selected),
                maximum_absolute_saved_score_error={s:max(v) for s,v in errors.items()},
                checkpoints={s:{k:summarize(v) for k,v in sorted(d.items())} for s,d in results.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", choices=["synthetic","july","october"])
    parser.add_argument("--prepared-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.probe != "synthetic" and args.prepared_root is None:
        parser.error("The frozen probe requires a prepared development root.")
    report = synthetic() if args.probe == "synthetic" else frozen(args.prepared_root, args.probe)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")

"""Reproduce the four temporal arms and verify their scores, inputs and exact alert changes."""

import argparse
from bisect import bisect_left
from collections import Counter
from copy import deepcopy
from functools import lru_cache
from itertools import accumulate, product
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from src.data.pipeline import sha256
from src.eval.study_splits import load_study_annotations, load_study_frames, partition_facts
from src.models.one_hop import OneHopConfig, OneHopReplay
from src.models.one_hop_training import OneHopDetector, OneHopScorer, OneHopTraining
from src.models.temporal_rhythm import DAY as DAY_NS, HOUR, WIDTH, matched_timing
from tests.test_history_and_contrasts import partitions, row
from tools.audit_tsc_views import DAY, temporal_panel
from tools.compare_action_surprise import ACTIONS, read, score_job
from tools.compare_learned_activity import verify_initial_state
from tools.preservation_replay import OUT, SNAPSHOT
from tools.preservation_review import BUDGETS, RECORD, ranks

ARMS = ("original", "history", "exercise", "both")
LOCAL = Path("local_outputs/temporal_factorial")
EPOCH_KEYS = ("event_plan_sha256", "training_targets_sha256", "auxiliary_targets_sha256",
              "optimizer_boundaries_sha256")


def settings(arm, base):
    result = deepcopy(base)
    if arm in ("history", "both"):
        result["history"]["rhythm_history"] = True
    if arm in ("exercise", "both"):
        result.setdefault("sampling", {})["matched_timing"] = True
    return result


def write_plans():
    LOCAL.mkdir(parents=True, exist_ok=True)
    for month, arm in product(("july", "october"), ARMS):
        plan = read(RECORD / f"{month}_activity_shares.json")
        candidate, = plan["candidates"]
        candidate["name"] = f"rhythm_{arm}"
        del candidate["settings"]["history"]["activity_shares"]
        candidate["settings"] = settings(arm, candidate["settings"])
        (LOCAL / f"{month}_{arm}.json").write_text(json.dumps(plan, indent=2) + "\n")


def balanced_panel(config, vocab, replica, pattern):
    """Balance older volume, phase moments, archive exposure and usable-gap support."""
    cutoff = (125+replica)*DAY + 11*3600 + replica
    data = []
    for usual, recent in product((2, 60), repeat=2):
        # Alternate two clock phases 12 hours apart, so the older circular means cancel.
        # Six arrivals per older day keep both schedules strictly within one day.
        old = [row((125+replica-days)*DAY + (6+12*(days%2))*3600 + j*usual*60,
                   1, 2, 0, split="warmup") for days in range(35, 63) for j in range(6)]
        if pattern == "cold":
            old = old[:2]
        if pattern == "logging_gap":
            old = old[12*6:]
        # Durations run backwards from the common last event. Partial transitions retain
        # a common preceding 15-minute spacing so either older reference sees the same suffix.
        gaps = [recent]*15
        if pattern == "early":
            gaps = [recent]*2 + [15]*13
        if pattern == "gradual":
            gaps = np.linspace(recent, 15, 15)
        if pattern == "temporary":
            gaps = [15]*3 + [recent]*6 + [15]*6
        if pattern == "phase_shift":
            cutoff_offset = 6*3600
        else:
            cutoff_offset = 0
        target = cutoff + cutoff_offset
        ages = [1, *(1+x for x in accumulate(gaps))]
        suffix = [row(target-round(a*60), 1, 2, 0, split="warmup") for a in ages]
        sentinel = row(target-110*DAY, 9, 8, 0, split="warmup")
        warm, train, _ = partitions([sentinel, *old, *suffix, row(target, 1, 2, 0)])
        replay = OneHopReplay(warm, train, config=config)
        replay.categories = vocab
        replay._seek(len(warm))
        data.append(replay.build(replay.next_group()[0]))
    if config.rhythm_history and pattern != "cold":
        for a, b in ((0, 2), (1, 3)):
            np.testing.assert_allclose(data[a].rhythm[2:], data[b].rhythm[2:], atol=1e-10)
            assert data[a].rhythm[0] < data[b].rhythm[0]
    return data


@lru_cache(maxsize=8)
def probe_inputs(config, vocab):
    patterns = ("original_grid", "phase_balanced", "early", "gradual", "temporary",
                "phase_shift", "logging_gap", "cold")
    return {pattern: [item for replica in range(4, 8) for item in
                      (temporal_panel(replica, config, vocab)[0] if pattern == "original_grid"
                       else balanced_panel(config, vocab, replica, pattern))]
            for pattern in patterns}


@torch.inference_mode()
def probe(checkpoint):
    detector = OneHopDetector.restore(checkpoint)
    vocab = tuple(tuple(v) for v in detector.model.vocabularies)
    examples = probe_inputs(detector.history, vocab)
    results = {}
    for pattern, inputs in examples.items():
        anomaly = -detector.model(inputs).numpy().astype(float).reshape(4, 4)
        # Batched matmul can produce rounding-scale row effects. Identical input pairs
        # should tie; tolerance is strictly smaller than any substantive effect reported.
        burst = anomaly[:, 2]-anomaly[:, 0]
        slow = anomaly[:, 1]-anomaly[:, 3]
        results[pattern] = {
            "changed_burst_logit_margins": burst.tolist(),
            "changed_slow_logit_margins": slow.tolist(),
            "burst_wins": int((burst > 1e-5).sum()), "slow_wins": int((slow > 1e-5).sum()),
            "burst_losses": int((burst < -1e-5).sum()), "slow_losses": int((slow < -1e-5).sum()),
            "mean_interaction_logit": float((burst+slow).mean()),
            "replicas": 4, "mean_within_grid_auc": float(np.mean([
                roc_auc_score([0, 1, 1, 0], values) for values in anomaly])),
        }
    return results


def synthetic_capacity():
    """Positive control: can the same head learn conditional rhythm if the exercise isolates it?"""
    history = OneHopConfig(latest=16, rhythm_history=True)
    vocab = ((0,), ())
    train = [x for replica in range(4) for x in balanced_panel(history, vocab, replica, "phase_balanced")]
    evaluation = [x for replica in range(4, 8) for x in balanced_panel(history, vocab, replica, "phase_balanced")]
    expected = torch.tensor([1., 0., 0., 1.]*4)
    report = {"seed": 42, "updates": 512, "train_grids": 4, "evaluation_grids": 4, "arms": {}}
    for enabled in (False, True):
        model = OneHopScorer(vocab, history.relations, OneHopTraining(), 42, rhythm_history=enabled)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
        for _ in range(512):
            optimizer.zero_grad()
            torch.nn.functional.binary_cross_entropy_with_logits(model(train), expected).backward()
            optimizer.step()
        with torch.inference_mode():
            scores = model(evaluation).numpy()
        report["arms"]["history" if enabled else "original"] = {
            "auc": float(roc_auc_score(expected.numpy(), scores)),
            "strict_separation": bool(scores[expected==1].min() > scores[expected==0].max())}
    (RECORD / "temporal_factorial_capacity.json").write_text(json.dumps(report, indent=2)+"\n")


def probe_real_examples(frames, detectors):
    """Compare frozen models on identical temporally altered validation prefixes, without annotations."""
    replay = OneHopReplay(**frames, config=OneHopConfig(latest=16, rhythm_history=True))
    first = len(frames["warmup"]) + len(frames["train"])
    replay._seek(first)
    sample = set(np.linspace(first, first+len(frames["val"])-1, 1024, dtype=int))
    # Check the summary against direct differences on the raw posting as an independent oracle.
    examples = []
    denominators = Counter()
    strength = {}
    while observed := replay.next_group():
        for event in observed:
            if event.event_idx not in sample:
                continue
            factual = replay.build(event)
            name = replay.config.relations[event.relation]
            denominators[name] += 1
            times = replay._users[event.relation, event.user].times
            begin = bisect_left(times, event.time-84*DAY_NS)
            end = bisect_left(times, event.time-7*DAY_NS)
            older = np.unique(times[begin:end])
            gap_values = np.log1p(np.diff(older)[np.diff(older//DAY_NS) == 0] / HOUR)
            expected = (gap_values.mean(), gap_values.std()) if len(gap_values) >= 8 else (0., 0.)
            np.testing.assert_allclose(factual.rhythm[:2], expected, atol=1e-6)
            np.testing.assert_allclose(factual.rhythm[4:6], np.log1p([len(older), len(gap_values)]))
            alternate = matched_timing(factual, event, event.relation, factual.rhythm)
            if alternate is not None:
                examples.append((name, factual, alternate))
                cutoff = np.log1p(event.time % DAY_NS / HOUR)
                def cadence_gap(example):
                    groups = example.relations[event.relation].groups[:2]
                    ages = np.unique(np.concatenate([g.rows[:, 3] for g in groups])).astype(float)
                    recent = np.expm1(ages[ages < cutoff])
                    return abs(np.log1p(np.diff(recent)).mean() - factual.rhythm[0])
                strength.setdefault(name, []).append(cadence_gap(alternate)-cadence_gap(factual))
        replay.commit()
    counts = Counter(name for name, _, _ in examples)
    report = {"attempted": dict(denominators), "eligible": dict(counts), "models": {}}
    report["median_increase_in_mean_log_gap_distance"] = {k: float(np.median(v)) for k,v in strength.items()}
    with torch.inference_mode():
        for key, model in detectors.items():
            margins = []
            for i in range(0, len(examples), 64):
                group = examples[i:i+64]
                margins.extend((model([x[1] for x in group])-model([x[2] for x in group])).tolist())
            cell = {}
            for relation in denominators:
                vals = np.array([m for (r, _, _), m in zip(examples, margins, strict=True) if r == relation])
                if len(vals):
                    cell[relation] = dict(paired_win_rate=float(((vals > 1e-5) + .5*(abs(vals) <= 1e-5)).mean()),
                                          mean_logit_margin=float(vals.mean()), n=len(vals))
            report["models"][key] = cell
    return report


def cell(table, rank, budget):
    selected = table[rank.le(budget)]
    incidents = set().union(*selected.incident_ids)
    return dict(hits=len(selected), recall=len(selected)/len(table),
                session=int(selected.relation_id.eq(0).sum()), device=int(selected.relation_id.eq(1).sum()),
                incidents=len(incidents), total_incidents=len(set().union(*table.incident_ids)))


def compare(root, month):
    frames = load_study_frames(root, "full", f"train_200k_{month}", include_validation=True)
    facts = {key: partition_facts(frame) for key, frame in frames.items()}
    events = frames["val"].set_index("event_idx")
    labels = load_study_annotations(root, "full", f"train_200k_{month}", frames["val"]).set_index("event_idx")
    assert events.index.equals(labels.index)
    table = events.loc[labels.label.eq(1), ["raw_id", "relation_id", "action_id", "timestamp"]].copy()
    table["action"] = table.action_id.map(dict(enumerate(ACTIONS)))
    table["incident_ids"] = labels.incident_ids
    assert len(table) == (24 if month == "july" else 21)
    days = events.assign(day=events.timestamp.dt.normalize())
    original = Path(read(Path("verification/issue38_200k_results.json"))["periods"][month]["studies"]["200000"]["directory"])
    five = pd.read_csv(OUT / f"{month}_activity_exchange_ranks.csv", index_col="event_idx")
    np.testing.assert_array_equal(five.loc[table.index].raw_id, table.raw_id)
    result = dict(month=month, labels=len(table), partitions=facts, arms={})
    local_changes = []
    detectors = {}
    for arm in ARMS:
        folder = LOCAL / f"{month}_{arm}"
        report = result["arms"][arm] = {"passes": {}}
        for step in (5, 10):
            _, orig_job, base, _, orig_fit = score_job(original, step, events)
            saved = SNAPSHOT / month / f"checkpoint_{step}.pt"
            saved_sha = read(SNAPSHOT / "manifest.json")["checkpoints"][f"{month}/checkpoint_{step}.pt"]
            assert sha256(saved) == saved_sha == orig_job["checkpoint_sha256"]
            study, job, scores, metrics, fit = score_job(folder, step, events)
            assert fit["config"] == settings(arm, orig_fit["config"])
            assert study["execution"]["partitions"] == facts
            epoch_match = {key: sum(a[key] == b[key] for a,b in zip(
                fit["epochs"], orig_fit["epochs"], strict=True)) for key in EPOCH_KEYS}
            assert min(epoch_match[key] for key in EPOCH_KEYS[1:]) == 10
            if arm in ("original", "history"):
                assert epoch_match["event_plan_sha256"] == 10
            path = folder / fit["attempt"] / fit["checkpoints"][str(step)]
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            if arm == "original":
                historical = torch.load(saved, map_location="cpu", weights_only=True)
                for key, weight in historical["weights"].items():
                    assert torch.equal(weight, checkpoint["weights"][key])
                np.testing.assert_array_equal(scores, base)
            if arm in ("both", "history"):
                verify_initial_state(checkpoint, orig_fit["initial_weights_sha256"], fit["initial_weights_sha256"], WIDTH)
            else:
                assert orig_fit["initial_weights_sha256"] == fit["initial_weights_sha256"]
            cadence = probe(checkpoint)
            detectors[f"{arm}_{step}"] = OneHopDetector.restore(checkpoint).model
            t_ranks = ranks(days, scores).loc[table.index]
            b_ranks = ranks(days, base).loc[table.index]
            f_ranks = five.loc[table.index, f"activity_exchange_{step}"]
            table[f"{arm}_{step}"] = t_ranks
            table[f"five_{step}"] = f_ranks
            ap = float(average_precision_score(labels.label, scores))
            np.testing.assert_allclose(ap, metrics["ap_overall"])
            point = report["passes"][step] = dict(ap=ap, score_seconds=job["elapsed_seconds"],
                checkpoint_sha256=job["checkpoint_sha256"], predictions_sha256=job["artifacts"]["predictions.parquet"],
                cadence=cadence, budgets={})
            for k in BUDGETS:
                bucket = point["budgets"][k] = cell(table, t_ranks, k)
                if k == 50:
                    assert bucket["hits"] == metrics["daily_triage"]["total_true_positives"]
                for name, ref in (("original",b_ranks), ("five",f_ranks)):
                    enters = t_ranks.le(k) & ref.gt(k)
                    leaves = t_ranks.gt(k) & ref.le(k)
                    bucket[f"vs_{name}"] = dict(gained=int(enters.sum()), lost=int(leaves.sum()))
                    for idx in table.index[enters | leaves]:
                        local_changes.append(dict(month=month, arm=arm, checkpoint=step, budget=k,
                            comparator=name, change="gain" if enters[idx] else "loss", event_idx=idx,
                            raw_id=table.at[idx, "raw_id"], timestamp=table.at[idx, "timestamp"],
                            action=table.at[idx, "action"], incidents=",".join(table.at[idx, "incident_ids"]),
                            previous_rank=ref[idx], new_rank=t_ranks[idx]))
        routes = Counter()
        for epoch in fit["epochs"]:
            for metric in epoch["sampling_audit"]:
                if metric["exercise"] == "T" and metric["metric"] in ("matched_timing", "original_fallback"):
                    routes[metric["relation"], metric["metric"]] += metric["count"]
        report.update(fit_seconds=fit["elapsed_seconds"], fit_peak_mb=fit["resources"]["sampled_peak_process_ram_mb"],
                      matching_epochs=epoch_match, routes={f"{r}_{m}":v for (r,m),v in routes.items()})
    result["observed_timing_probe"] = probe_real_examples(frames, detectors)
    table.assign(incident_ids=table.incident_ids.map(",".join)).to_csv(LOCAL / f"{month}_labeled_ranks.csv")
    pd.DataFrame(local_changes).to_csv(LOCAL / f"{month}_changes.csv", index=False)
    (RECORD / f"{month}_temporal_factorial_results.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plans", "capacity", "july", "october"])
    parser.add_argument("--prepared-root", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action == "plans":
        write_plans()
    elif args.action == "capacity":
        synthetic_capacity()
    else:
        compare(args.prepared_root, args.action)

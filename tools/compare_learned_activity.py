"""Verify learned-change scores and compare every labeled identity with both references."""

import argparse
import json
from copy import deepcopy
from hashlib import sha256 as sha256_digest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data.pipeline import sha256
from src.eval.activity_mix import activity_mix_evidence
from src.eval.study_splits import load_study_annotations, load_study_frames, partition_facts
from src.models.one_hop import OneHopReplay
from src.models.one_hop_training import OneHopDetector
from tools.compare_action_surprise import ACTIONS, read, score_job
from tools.preservation_replay import OUT, SNAPSHOT
from tools.preservation_review import BUDGETS, RECORD, ranks
from tools.probe_activity_shift import activity_shift


@torch.inference_mode()
def score_with_and_without_change(checkpoints, frames):
    """Traverse each timestamp group once and keep the fitted weights fixed."""
    detectors = {step: OneHopDetector.restore(torch.load(path, weights_only=True, map_location="cpu"))
                 for step, path in checkpoints.items()}
    first = next(iter(detectors.values()))
    replay = OneHopReplay(**frames, config=first.history)
    replay._seek(len(frames["warmup"]) + len(frames["train"]))
    output = {step: {"learned": [], "zero": []} for step in checkpoints}
    shares = getattr(first.history, "activity_shares", False)
    observed = []
    while group := replay.next_group():
        for start in range(0, len(group), first.training.chunk_targets):
            inputs = [replay.build(e) for e in group[start:start + first.training.chunk_targets]]
            observed.extend(e.shares if shares else e.change for e in inputs)
            for step, detector in detectors.items():
                model = detector.model
                x = model.features(inputs)
                for mode in ("learned", "zero"):
                    if mode == "zero":
                        if shares:
                            x[:, -4] = x[:, -3]
                        else:
                            x[:, -1] = 0
                    output[step][mode].extend(torch.sigmoid(-model.head(x).flatten()).tolist())
        replay.commit()
    return output, observed


def verify_initial_state(checkpoint, baseline_digest, candidate_digest, width):
    detector = OneHopDetector.restore(checkpoint)
    initial = detector._new_model(checkpoint["vocabularies"])
    common, full = sha256_digest(), sha256_digest()
    for name, tensor in initial.state_dict().items():
        weight = tensor.numpy()
        full.update(name.encode())
        full.update(weight.tobytes())
        if name == "head.0.weight":
            assert np.count_nonzero(weight[:, -width:]) == 0
            weight = weight[:, :-width]
        common.update(name.encode())
        common.update(weight.tobytes())
    assert common.hexdigest() == baseline_digest and full.hexdigest() == candidate_digest


def compare(root, month, arm):
    shares = arm == "activity_shares"
    width = 4 if shares else 1
    setting = "activity_shares" if shares else "activity_change"
    split = "train_200k_" + month
    frames = load_study_frames(root, "full", split, include_validation=True)
    partitions = {name: partition_facts(frame) for name, frame in frames.items()}
    events = frames["val"].set_index("event_idx")
    labels = load_study_annotations(root, "full", split, frames["val"]).set_index("event_idx")
    assert labels.index.equals(events.index)
    positive = labels.label.eq(1)
    table = events.loc[positive, ["raw_id", "timestamp", "action_id"]].copy()
    table["action"] = table.pop("action_id").map(dict(enumerate(ACTIONS)))
    table["incident"] = labels.incident_ids.map(",".join)
    days = events.assign(day=events.timestamp.dt.normalize())
    registered = read(Path("verification/issue38_200k_results.json"))["periods"][month]
    original = Path(registered["studies"]["200000"]["directory"])
    change = OUT / f"{month}_{arm}"
    saved = pd.read_csv(OUT / f"{month}_activity_exchange_ranks.csv", index_col="event_idx")
    saved = saved.loc[saved.label.eq(1)]
    assert saved.index.equals(table.index)
    np.testing.assert_array_equal(saved.raw_id, table.raw_id)
    policy = read(RECORD / f"{month}_activity_exchange.json")
    assert policy["membership_sha256"] == partitions["val"]["membership_sha256"]
    report = dict(partitions=partitions, labels=len(table), passes={})
    checkpoints, predictions = {}, {}
    for step in (5, 10):
        orig_study, orig_job, base, _, orig_fit = score_job(original, step, events)
        study, job, scores, metrics, fit = score_job(change, step, events)
        assert study["execution"]["partitions"] == orig_study["execution"]["partitions"] == partitions
        assert sha256(SNAPSHOT / month / f"checkpoint_{step}.pt") == orig_job["checkpoint_sha256"]
        ref, = (r for r in registered["checkpoints"] if r["training_size"] == 200000 and r["passes"] == step)
        assert ref["predictions_sha256"] == orig_job["artifacts"]["predictions.parquet"]
        config = deepcopy(orig_fit["config"])
        config["history"][setting] = True
        assert fit["config"] == config
        assert len(fit["epochs"]) == len(orig_fit["epochs"]) == 10
        report["matched_epochs"] = {k:sum(a[k] == b[k] for a,b in zip(fit["epochs"],orig_fit["epochs"],strict=True))
                                    for k in ("event_plan_sha256", "optimizer_boundaries_sha256",
                                              "training_targets_sha256", "auxiliary_targets_sha256")}
        checkpoints[step] = change / fit["attempt"] / fit["checkpoints"][str(step)]
        checkpoint = torch.load(checkpoints[step], weights_only=True, map_location="cpu")
        verify_initial_state(checkpoint, orig_fit["initial_weights_sha256"], fit["initial_weights_sha256"], width)
        predictions[step] = scores
        table[f"baseline_{step}"] = ranks(days, base)
        assert table[f"baseline_{step}"].equals(saved[f"baseline_{step}"])
        table[f"five_{step}"] = saved[f"activity_exchange_{step}"]
        table[f"learned_{step}"] = ranks(days, scores)
        report["passes"][step] = dict(baseline_ap=orig_job["ap"], learned_ap=metrics["ap_overall"],
                                      nonzero_change_weights=int(checkpoint["weights"]["head.0.weight"][:, -width:].count_nonzero()),
                                      baseline_score_seconds=orig_job["elapsed_seconds"],
                                      learned_score_seconds=job["elapsed_seconds"],
                                      checkpoint_sha256=job["checkpoint_sha256"],
                                      predictions_sha256=job["artifacts"]["predictions.parquet"], budgets={})
        assert table[f"learned_{step}"].le(50).sum() == metrics["daily_triage"]["total_true_positives"]
    report.update(baseline_fit_seconds=orig_fit["elapsed_seconds"], learned_fit_seconds=fit["elapsed_seconds"],
                  learned_fit_peak_mb=fit["resources"]["sampled_peak_process_ram_mb"])
    values, observed = score_with_and_without_change(checkpoints, frames)
    columns = ["timestamp","relation_id","src_id"]
    history = pd.concat([f[columns] for f in frames.values()], ignore_index=True)
    independent = activity_mix_evidence(history, events, actor="src_id", relation="relation_id")
    if shares:
        counts = activity_shift(history, events)
        recent = counts[["week_0", "week_1"]].to_numpy()
        old = counts[["reference_0", "reference_1"]].to_numpy()
        current = (np.arange(len(events)), events.relation_id.to_numpy())
        n, m = recent.sum(axis=1), old.sum(axis=1)
        expected = np.column_stack(((recent[current] + 1.5)/(n+2), (old[current] + .5)/(m+1),
                                    np.log1p(n), np.log1p(m)))
    else:
        expected = np.sqrt(independent)
    np.testing.assert_allclose(observed, expected, atol=1e-6, rtol=1e-6)
    table["activity_evidence"] = independent
    recurring_misses = (table.baseline_5.gt(100) & table.baseline_10.gt(100)
                        & table.five_5.le(50) & table.five_10.le(50))
    changes = []
    for step, modes in values.items():
        np.testing.assert_array_equal(modes["learned"], predictions[step])
        zero_scores = pd.Series(modes["zero"], index=events.index)
        table[f"zero_{step}"] = ranks(days, zero_scores)
        delta = predictions[step] - zero_scores
        table[f"direct_score_effect_{step}"] = delta
        point = report["passes"][step]
        strong = independent.ge(2*np.log(1000))
        point["recurring_rule_recoveries"] = int(recurring_misses.sum())
        point["recurring_rule_recoveries_found_at_50"] = int((table[f"learned_{step}"].le(50) & recurring_misses).sum())
        point["recurring_rule_recoveries_found_at_100"] = int((table[f"learned_{step}"].le(100) & recurring_misses).sum())
        point["strong_events"] = int(strong.sum())
        point["strong_labels"] = int((strong & positive).sum())
        point["strong_score_raised"] = int(delta[strong].gt(0).sum())
        point["strong_score_lowered"] = int(delta[strong].lt(0).sum())
        for k in BUDGETS:
            hits = {m:table[f"{m}_{step}"].le(k) for m in ("baseline","five","learned","zero")}
            cell = point["budgets"][k] = {}
            for m, h in hits.items():
                rel = events.loc[table.index[h], "relation_id"]
                cell[m] = dict(hits=int(h.sum()), recall=float(h.mean()), session=int(rel.eq(0).sum()),
                               device=int(rel.eq(1).sum()), incidents=len(set().union(*labels.loc[rel.index,"incident_ids"])))
            assert cell["five"]["hits"] == policy["methods"]["activity_exchange"][str(step)]["baseline"][str(k)]["hits"]
            for ref in ("baseline","five","zero"):
                new, old = hits["learned"], hits[ref]
                cell["vs_" + ref] = dict(gained=int((new & ~old).sum()), lost=int((old & ~new).sum()))
                for idx in table.index[new ^ old]:
                    changes.append(dict(month=month, passes=step, budget=k, reference=ref,
                                        change="gained" if new[idx] else "lost", event_idx=idx,
                                        raw_id=table.raw_id[idx], timestamp=table.timestamp[idx],
                                        action=table.action[idx], incident=table.incident[idx],
                                        reference_rank=table.at[idx,f"{ref}_{step}"],
                                        learned_rank=table.at[idx,f"learned_{step}"]))
    table.to_csv(change / "labeled_daily_ranks.csv")
    pd.DataFrame(changes).to_csv(change / "hit_changes.csv", index=False)
    (RECORD / f"{month}_{arm}_results.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(month, arm, {s:{k:v["learned"]["hits"] for k,v in p["budgets"].items()} for s,p in report["passes"].items()})


def collect_local_tables():
    combined, changes = [], []
    for month in ("july", "october"):
        labels = None
        for arm in ("learned_change", "activity_shares"):
            directory = OUT / f"{month}_{arm}"
            if not (directory / "hit_changes.csv").exists():
                return
            changed = pd.read_csv(directory / "hit_changes.csv")
            changes.append(changed[changed.reference.isin(["baseline", "five"])].assign(arm=arm))
            rows = pd.read_csv(directory / "labeled_daily_ranks.csv", index_col="event_idx")
            ranks_only = rows[["learned_5", "learned_10"]].rename(
                columns={f"learned_{p}": f"{arm}_{p}" for p in (5, 10)})
            if labels is None:
                labels = rows[["raw_id", "timestamp", "action", "incident", "baseline_5", "five_5",
                               "baseline_10", "five_10"]].copy()
            assert labels.index.equals(rows.index)
            labels = labels.join(ranks_only, validate="one_to_one")
        combined.append(labels.assign(month=month))
    pd.concat(combined).to_csv(OUT / "learned_activity_all_labels.csv")
    pd.concat(changes, ignore_index=True).to_csv(OUT / "learned_activity_hit_changes.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("months", nargs="+", choices=["july","october"])
    parser.add_argument("--arm", choices=["learned_change","activity_shares"], default="learned_change")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    for month in args.months:
        compare(args.root, month, args.arm)
    collect_local_tables()

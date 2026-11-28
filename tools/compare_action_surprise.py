"""Verify 200K action-surprise trials; keep exact hit and prior-support records local."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.data.pipeline import sha256
from src.eval.study import normalize_plan
from src.eval.study_splits import load_study_annotations, load_study_frames, partition_facts
from src.models.action_surprise import ActionSurpriseDetector
from src.models.base import validate_predictions_table

ACTIONS = ["Logon", "Logoff", "Connect", "Disconnect"]


def read(path):
    return json.loads(path.read_text())


def score_job(folder, step, events):
    study = read(folder / "study.json")
    summary = read(folder / "summary.json")
    assert summary["complete"] and study["study_id"] == summary["study_id"]
    jobs = summary["jobs"].values()
    fit, = (j for j in jobs if j["stage"] == "fit" and j["seed"] == 42)
    score, = (j for j in jobs if j["stage"] == "score" and j["step"] == step and j["seed"] == 42)
    for job in (fit, score):
        assert job["status"] == "complete"
        for filename, digest in job["artifacts"].items():
            assert sha256(folder / job["attempt"] / filename) == digest
    assert fit["artifacts"][fit["checkpoints"][str(step)]] == score["checkpoint_sha256"]
    assert score["evaluator_valid"] and score["scored_events"] == score["target_events"] == len(events)
    assert score["membership_sha256"] == study["execution"]["partitions"]["val"]["membership_sha256"]
    path = folder / score["attempt"]
    pred = pd.read_parquet(path / "predictions.parquet")
    validate_predictions_table(pred, expected_event_idx=events.index)
    return study, score, pred.set_index("event_idx").score, read(path / "evaluation.json")["metrics"], fit


def compare(month, root, local):
    split = "train_200k_" + month
    frames = load_study_frames(root, "full", split, include_validation=True)
    events = frames["val"].set_index("event_idx")
    annotations = load_study_annotations(root, "full", split, frames["val"]).set_index("event_idx")
    assert annotations.index.equals(events.index)
    membership = {key: partition_facts(frame) for key, frame in frames.items()}
    registry = read(Path("verification/issue38_200k_results.json"))["periods"][month]
    baseline = next(r for r in registry["checkpoints"] if r["training_size"] == 200000 and r["passes"] == 5)
    baseline_folder = Path(registry["studies"]["200000"]["directory"])
    candidate_folder = local / f"m6_62_surprise_{month}"
    audit = pd.DataFrame(index=events.index)
    positive = annotations.label.eq(1)
    audit["action"] = events.action_id.map(dict(enumerate(ACTIONS)))
    audit["timestamp"] = events.timestamp
    audit["incidents"] = annotations.incident_ids.map(lambda ids: ",".join(ids))
    report = {"partitions": membership, "positives": int(positive.sum()), "models": {}}
    for name, folder, step in (("baseline", baseline_folder, 5), ("surprise", candidate_folder, 1)):
        study, job, scores, metrics, fit = score_job(folder, step, events)
        assert study["execution"]["partitions"] == membership and study["execution"]["split"] == split
        assert study["execution"]["provenance"]["preparation"] == frames["val"].attrs["preparation"]
        if name == "baseline":
            historical_provenance = study["execution"]["provenance"]
            assert baseline["predictions_sha256"] == job["artifacts"]["predictions.parquet"]
            assert baseline["checkpoint_sha256"] == job["checkpoint_sha256"]
        else:
            provenance = study["execution"]["provenance"]
            for key in ("preprocessing_sha256", "protocol_version", "data_version"):
                assert provenance[key] == historical_provenance[key]
            plan = read(Path(f"verification/issue38_surprise_{month}_plan.json"))
            assert study["plan"] == normalize_plan(plan)
            # Reconstruct support without reading labels or changing the study artifacts.
            detector = ActionSurpriseDetector(**plan["candidates"][0]["settings"])
            for part in ("warmup", "train"):
                detector.update_state(frames[part])
            support = []
            np.testing.assert_array_equal(detector.score_and_update(frames["val"], audit=support), scores)
            audit[["new_user", "new_pair", "user_context_n", "pair_context_n"]] = pd.DataFrame(
                support, index=events.index)
        ordered = scores.to_frame().assign(day=events.timestamp.dt.normalize()).sort_values(
            ["score", "event_idx"], ascending=[False, True])
        rank = (ordered.groupby("day").cumcount() + 1).reindex(events.index)
        audit[name + "_rank"] = rank
        hits = (rank <= 50) & positive
        incidents = set().union(*annotations.loc[hits, "incident_ids"])
        all_incidents = set().union(*annotations.incident_ids)
        assert int(hits.sum()) == metrics["daily_triage"]["total_true_positives"]
        assert int((rank <= 50).sum()) == metrics["daily_triage"]["total_selected_alerts"]
        assert np.isclose(average_precision_score(annotations.label, scores), metrics["ap_overall"])
        assert np.isclose(len(incidents)/len(all_incidents), metrics["incident_recall_at_k"])
        report["models"][name] = dict(hits=int(hits.sum()), alerts=int((rank <= 50).sum()),
            incidents=len(incidents), available_incidents=len(all_incidents), ap=metrics["ap_overall"],
            study_id=study["study_id"], checkpoint_sha256=job["checkpoint_sha256"],
            predictions_sha256=job["artifacts"]["predictions.parquet"],
            fit_worker_seconds=fit["elapsed_seconds"], score_worker_seconds=job["elapsed_seconds"])
    old, new = audit.baseline_rank <= 50, audit.surprise_rank <= 50
    audit["outcome"] = np.select([old & new, new, old], ["retained", "gained", "lost"], default="missed")
    report["hits_by_action"] = pd.crosstab(audit.loc[positive,"outcome"], audit.loc[positive,"action"]).reindex(
        index=["retained", "gained", "lost", "missed"], columns=ACTIONS, fill_value=0).to_dict("index")
    report["support"] = {}
    for name, mask in {
        "new_user": audit.new_user, "known_user_new_pair": ~audit.new_user & audit.new_pair,
        "known_pair": ~audit.new_pair,
        "absent_from_200k_fit": ~events.src_id.isin(frames["train"].src_id.unique()),
        "unseen_user_context": audit.user_context_n == 0,
        "unseen_pair_context": audit.pair_context_n == 0,
        "pair_context_1_to_9": audit.pair_context_n.between(1, 9),
    }.items():
        report["support"][name] = dict(events=int(mask.sum()), users=int(events.loc[mask,"src_id"].nunique()),
            positives=int((mask & positive).sum()), baseline_alerts=int((mask & old).sum()),
            surprise_alerts=int((mask & new).sum()), baseline_hits=int((mask & positive & old).sum()),
            surprise_hits=int((mask & positive & new).sum()))
    audit.loc[positive].to_csv(local / f"m6_62_surprise_{month}_labeled_hits.csv")
    audit.drop(columns=["incidents"]).to_parquet(local / f"m6_62_surprise_{month}_prior_support.parquet")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-root", type=Path, required=True)
    parser.add_argument("--local", type=Path, default=Path("local_outputs"))
    args = parser.parse_args()
    results = {m: compare(m, args.prepared_root, args.local) for m in ("july", "october")}
    print(json.dumps(results, indent=2, allow_nan=False))

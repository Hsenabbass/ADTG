"""Compare fixed daily review queues and audit their exact labeled-event membership."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.data.pipeline import membership_sha256, sha256
from tools.compare_action_surprise import ACTIONS, read, score_job
from tools.preservation_replay import OUT, SNAPSHOT

RECORD = Path("verification/issue38_preservation")
BUDGETS = (50, 100)
PRIORITIES = ("opening", "routine", "outward", "ensemble")


def labeled(root, month):
    table = pd.read_parquet(OUT / f"{month}_unlabeled_evidence.parquet").set_index("event_idx")
    manifest = read(root / "manifests/split_manifest_v1.json")
    part = manifest["datasets"]["full"]["partitions"]["train"]
    path = root / part["annotations_file"]
    assert part["annotations_file"] == "development/full/annotations/train.parquet"
    assert sha256(path) == manifest["artifacts"][part["annotations_file"]]["sha256"]
    labels = pd.read_parquet(path, filters=[("event_idx", ">=", int(table.index[0])),
                                            ("event_idx", "<=", int(table.index[-1]))]).set_index("event_idx")
    assert table.index.equals(labels.index) and table.index.is_unique
    table = table.join(labels)
    table["day"] = table.timestamp.dt.normalize()
    return table


def ranks(table, scores):
    daily = table[["day"]].assign(value=scores).sort_values(["value", "event_idx"], ascending=[False, True])
    return (daily.groupby("day").cumcount()+1).reindex(table.index)


def review_order(base, secondary, rule):
    """Inputs are two permutations of the same day's events. Return a nested total order."""
    if rule == "alone":
        return secondary
    winners = []
    seen = set()
    for k in BUDGETS:
        if rule == "one":
            required = base[:k-1]
        elif rule == "five":
            required = [i for i in base if i not in seen][:45]
        else:
            raise ValueError(rule)
        for i in required:
            if i not in seen:
                winners.append(i)
                seen.add(i)
        if len(winners) < min(k, len(base)):
            for i in secondary:
                if i not in seen:
                    winners.append(i)
                    seen.add(i)
                    if len(winners) == min(k, len(base)):
                        break
    if rule == "one":
        # The selected sets are fixed. Keep common alerts in their original
        # positions inside each tier, so a promotion need not shift ranks 51–99.
        for start, stop in ((0, 50), (50, 100)):
            tier = winners[start:stop]
            original = base[start:stop]
            selected = set(tier)
            already_here = set(original)
            vacancies = iter(i for i in tier if i not in already_here)
            winners[start:stop] = [i if i in selected else next(vacancies) for i in original]
    return winners + [i for i in base if i not in seen]


def candidate_ranks(table, step, priority, rule):
    column = f"score{step}"
    if priority == "ensemble":
        values = (table.score5 + table.score10)/2
    elif priority == "routine":
        values = table.routine
    elif priority == "activity":
        values = table.activity_shift.where(table.activity_shift >= 2*np.log(1000), -1.)
    else:
        values = table[f"{priority}{step}"]
    order = pd.Series(index=table.index, dtype="int64")
    for _, day in table[[column]].assign(priority=values, day=table.day).groupby("day"):
        base = day.sort_values([column, "event_idx"], ascending=[False, True]).index.tolist()
        secondary = day.sort_values(["priority", column, "event_idx"], ascending=[False, False, True]).index.tolist()
        final = review_order(base, secondary, rule)
        assert len(set(final)) == len(base) == len(final)
        order.loc[final] = np.arange(1, len(final)+1)
        for k in BUDGETS:
            if rule != "alone":
                cap = 1 if rule == "one" else k//10
                assert set(base[:max(0, min(k-cap,len(base)))]) <= set(final[:k])
    return order.astype("int64"), values


def metric(table, original, candidate, k):
    positive = table.label.eq(1)
    old, new = original.le(k) & positive, candidate.le(k) & positive
    assert int(original.le(k).sum()) == int(candidate.le(k).sum())
    return dict(labels=int(positive.sum()), alerts=int(candidate.le(k).sum()), hits=int(new.sum()),
                recall=float(new.sum()/positive.sum()) if positive.any() else None,
                session=int((new & table.relation_id.eq(0)).sum()),
                device=int((new & table.relation_id.eq(1)).sum()),
                incidents=len(set().union(*table.loc[new,"incident_ids"])),
                available_incidents=len(set().union(*table.loc[positive,"incident_ids"])),
                gained=int((new & ~old).sum()), lost=int((old & ~new).sum()),
                improved=int((old & (candidate < original)).sum()),
                worsened=int((old & (candidate > original)).sum()),
                replaced=int((original.le(k) & candidate.gt(k)).sum()))


def audit_sources(root, table):
    """Check positive rows against the original incident files. Expose only scoped matches."""
    users = pd.read_parquet(root / "mappings/user_mapping.parquet").set_index("src_id").user
    pcs = pd.read_parquet(root / "mappings/pc_mapping.parquet").set_index("dst_id").pc
    targets = table[table.label.eq(1)]
    checked = {}
    for inc in set().union(*targets.incident_ids):
        rows = targets[targets.incident_ids.map(lambda ids: inc in ids)]
        raw = set(rows.raw_id)
        source = root.parent / "answers" / inc.rsplit("-", 1)[0] / (inc+".csv")
        with source.open(newline="", encoding="utf-8-sig") as f:
            for line, record in enumerate(csv.reader(f), 1):
                if len(record) < 6 or record[0] not in ("device","logon") or record[1] not in raw:
                    continue
                i, = rows.index[rows.raw_id.eq(record[1])]
                e = rows.loc[i]
                assert record[0] == ("device" if e.relation_id else "logon")
                assert pd.to_datetime(record[2]) == e.timestamp
                assert record[3:5] == [users[e.src_id], pcs[e.dst_id]] and record[-1] == ACTIONS[e.action_id]
                checked.setdefault(i, []).append(f"{source.name} line {line}")
    for i, e in targets.iterrows():
        assert len(checked[i]) == len(e.incident_ids)
    return pd.Series({i: " / ".join(v) for i,v in checked.items()})


def diagnose(root, table, month):
    table = table.copy()
    table["answer_key"] = audit_sources(root, table)
    table["action"] = table.action_id.map(dict(enumerate(ACTIONS)))
    output = {}
    for step in (5,10):
        rank = ranks(table, table[f"score{step}"])
        table[f"rank{step}"] = rank
        for k in BUDGETS:
            threshold = table.loc[rank.eq(k)].set_index("day")[f"score{step}"]
            table[f"gap{step}_at{k}"] = table[f"score{step}"] - table.day.map(threshold)
        cols = table.filter(regex=f"^effect{step}_").copy()
        cols.columns = [s.split("_",1)[1] for s in cols]
        up, down = cols.idxmax(axis=1), cols.idxmin(axis=1)
        table[f"raises{step}"], table[f"lowers{step}"] = up, down
        table[f"raise_amount{step}"], table[f"lower_amount{step}"] = cols.max(axis=1), cols.min(axis=1)
        sets = {"found50":rank.le(50)&table.label.eq(1), "missed50":rank.gt(50)&table.label.eq(1),
                "unlabeled50":rank.le(50)&table.label.eq(0), "background":table.label.eq(0)}
        output[step] = {}
        for name, mask in sets.items():
            t = table.loc[mask]
            output[step][name] = dict(n=len(t), action_counts=t.action.value_counts().to_dict(),
                zero_pair_action28=int(t.pair_action28.eq(0).sum()), zero_clock28=int(t.clock_action28.eq(0).sum()),
                median_pair_action28=float(t.pair_action28.median()),
                top_up=up[mask].value_counts().to_dict(), top_down=down[mask].value_counts().to_dict())
    ids = (table.label.eq(1) | table.rank5.le(100) | table.rank10.le(100))
    table.loc[ids].to_csv(OUT/f"{month}_event_audit.csv")
    return output


def run(root, month):
    t = labeled(root, month)
    base = {step:ranks(t,t[f"score{step}"]) for step in (5,10)}
    audit = t.loc[t.label.eq(1), ["raw_id","timestamp","action_id","incident_ids"]].copy()
    summary = dict(events=len(t), membership_sha256=membership_sha256(t.index), labels=len(audit),
                   daily_counts={str(k.date()):list(map(int,v)) for k,v in t.groupby("day").label.agg(["count","sum"]).iterrows()},
                   methods={})
    for step, rank in base.items():
        audit[f"baseline_{step}"] = rank
    def record(name, step, ranked, scores=None):
        points = {"ap":float(average_precision_score(t.label,scores)) if scores is not None and t.label.any() else None}
        for k in BUDGETS:
            points[k] = metric(t,base[step],ranked,k)
        audit[f"{name}_{step}"] = ranked
        summary["methods"].setdefault(name,{})[step] = points
    for step, rank in base.items():
        record("baseline",step,rank,t[f"score{step}"])
    methods = [(p,r) for r in ("alone","five","one") for p in PRIORITIES]
    for p,r in methods:
        for step in base:
            ranked, score = candidate_ranks(t,step,p,r)
            # The retrospective budgeted ordering has no pooled event score/AP of its own.
            record(f"{p}_{r}",step,ranked,score if r=="alone" else None)
    summary["diagnosis"] = diagnose(root,t,month)
    registry = read(Path("verification/issue38_200k_results.json"))["periods"][month]
    for name, directory, steps in (
        ("100k_pass10",Path(registry["studies"]["100000"]["directory"]),{5:10,10:10}),
        ("two_hop",Path(f"local_outputs/m6_62_200k_two_hop_{month}"),{5:5,10:10}),
        ("500k",OUT/f"{month}_500k",{5:2,10:4}),("r_off",OUT/f"{month}_r_off",{5:5,10:10}),
        ("half_lr",OUT/f"{month}_half_lr",{5:5,10:10}),("path_max",OUT/f"{month}_path_max",{5:5,10:10}),
    ):
        if not (directory/"summary.json").exists():
            continue
        for step, actual in steps.items():
            study,j,scores,metrics,fit = score_job(directory,actual,t)
            assert j["membership_sha256"] == summary["membership_sha256"]
            stored = read(SNAPSHOT/month/"study.json")
            original = stored["execution"]["provenance"]
            provenance = study["execution"]["provenance"]
            for field in ("protocol_version","data_version","preparation","preprocessing_sha256"):
                assert original[field] == provenance[field]
            if name not in ("100k_pass10", "500k"):
                assert study["execution"]["partitions"] == stored["execution"]["partitions"]
            if name == "500k":
                assert study["execution"]["partitions"]["train"]["events"] == 500000
            ranked = ranks(t,scores)
            record(name,step,ranked,scores)
            summary["methods"][name][step].update(checkpoint=j["checkpoint_sha256"],
                predictions=j["artifacts"]["predictions.parquet"], fit_seconds=fit["elapsed_seconds"],
                peak_process_mb=max(fit["resources"]["sampled_peak_process_ram_mb"],j["resources"]["sampled_peak_process_ram_mb"]),
                presentations=sum(e["targets"] for e in fit["epochs"][:actual]),
                score_seconds=j["elapsed_seconds"], pass_number=actual, updates=sum(e["optimizer_steps"] for e in fit["epochs"][:actual]))
            if step == 10 and name in ("r_off","half_lr","path_max"):
                original_fit, = (job for job in read(SNAPSHOT/month/"summary.json")["jobs"].values() if job["stage"]=="fit")
                cfg = read(SNAPSHOT/month/"study.json")["plan"]["candidates"][0]["settings"]
                changed = json.loads(json.dumps(study["plan"]["candidates"][0]["settings"]))
                if name == "r_off":
                    assert changed["training"].pop("cross_weight") == 0.
                    changed["training"]["cross_weight"] = .5
                elif name == "half_lr":
                    assert changed["training"].pop("learning_rate") == .0005
                    changed["training"]["learning_rate"] = .001
                else:
                    assert changed["history"].pop("path_max") is True
                assert cfg == changed
                if name != "path_max":
                    assert original_fit["initial_weights_sha256"] == fit["initial_weights_sha256"]
                fields = ("training_targets_sha256", "event_plan_sha256", "optimizer_boundaries_sha256")
                summary["methods"][name][step]["matched_epochs_of_ten"] = {
                    k:sum(a[k]==b[k] for a,b in zip(fit["epochs"],original_fit["epochs"],strict=True)) for k in fields}
    summary["fully_observed_days"] = {}
    full = ~t.day.isin([t.day.min(), t.day.max()])
    for step, rank in base.items():
        summary["fully_observed_days"][step] = {k:metric(t[full],rank[full],rank[full],k) for k in BUDGETS}
    audit.to_csv(OUT/f"{month}_rank_comparison.csv")
    (RECORD/f"{month}_review.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared_root",type=Path)
    parser.add_argument("month",choices=["july","october"])
    args=parser.parse_args()
    run(args.prepared_root,args.month)

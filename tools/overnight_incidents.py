"""Assess incident coverage and time to first labeled alert on the fixed streams."""
from ast import literal_eval

import pandas as pd

from tools.overnight_review import read
from src.data.loaders import load_events
from tools.overnight_study import OUT, PREPARED, RECORD
from tools.preservation_review import audit_sources, ranks


def ranked_labels():
    periods = []
    for origin in range(1, 5):
        raw = pd.read_csv(OUT / f"cases_f{origin}_200_s42.csv", parse_dates=["timestamp"])
        raw["incident_ids"] = raw.incident_ids.map(literal_eval)
        raw = raw.rename(columns={
            "original_rank_10": "base_rank", "joint_rank_10": "tail_joint_rank",
            "confidence_rank_10": "confidence_joint_rank", "five_rank_10": "five_rank",
        })
        context = pd.read_parquet(OUT/f"joint_f{origin}_200_peer_exercise_s42.parquet")
        days = pd.read_parquet(OUT/f"forecast_f{origin}_200.parquet",columns=["day","pair_tail_10"])
        assert context.index.equals(days.index)
        raw["rate_only_rank"] = raw.event_idx.map(ranks(days,days.pair_tail_10))
        for name, column in (("context_only","base_10"),("context_joint","joint_10")):
            raw[f"{name}_rank"] = raw.event_idx.map(ranks(days,context[column]))
            assert raw[f"{name}_rank"].notna().all()
        periods.append(raw.assign(period=f"fortnight_{origin}"))
        if origin < 4:
            gap = pd.read_parquet(OUT / f"forward_f{origin}_labeled.parquet")
            other = pd.read_parquet(OUT/f"forward_f{origin}_peer_exercise_labeled.parquet")
            assert gap.index.equals(other.index)
            gap["context_only_rank"] = other.base_rank
            gap["context_joint_rank"] = other.tail_joint_rank
            periods.append(gap.reset_index().assign(period=f"gap_{origin}"))
    all_rows = pd.concat(periods, ignore_index=True).sort_values(["timestamp", "event_idx"])
    assert all_rows.event_idx.is_unique and all_rows.label.eq(1).all()
    return all_rows


def summarize(rows):
    expanded = rows.explode("incident_ids")
    scope = {"fixed_dates": expanded.period.str.startswith("fortnight"),
             "intervening_weeks": expanded.period.str.startswith("gap"),
             "all_dates": expanded.period.notna()}
    results = []
    for name, mask in scope.items():
        for incident, part in expanded[mask].groupby("incident_ids"):
            onset = part.timestamp.min()
            for budget in (50, 100):
                for model in ("base", "five", "tail_joint", "confidence_joint", "context_only", "context_joint"):
                    found = part[part[f"{model}_rank"].le(budget)]
                    first = found.timestamp.min()
                    results.append(dict(scope=name, incident=incident, budget=budget, model=model,
                                        observed_labels=len(part), hits=len(found),
                                        first_observed_label=onset, first_found_label=first,
                                        hours_from_first_observed_label=(first-onset).total_seconds()/3600))
    return pd.DataFrame(results)


def main():
    assert (RECORD/"confirmation_lock.json").exists()
    rows = ranked_labels()
    rank_cols = ["base_rank","five_rank","tail_joint_rank","confidence_joint_rank","context_only_rank","context_joint_rank"]
    audit = rows.set_index("event_idx")[["period","incident_ids","label",*rank_cols,"rate_only_rank"]].join(
        load_events(PREPARED,"train").set_index("event_idx")[["timestamp","raw_id","relation_id","action_id","src_id","dst_id"]])
    assert audit[rank_cols].notna().all().all() and audit.raw_id.is_unique
    audit["answer_source"] = audit_sources(PREPARED,audit)
    audit["incident_ids"] = audit.incident_ids.map("|".join)
    audit.drop(columns=["label","src_id","dst_id"]).to_csv(RECORD/"primary_label_ranks.csv")
    result = summarize(rows)
    result.to_csv(RECORD/"incident_coverage.csv", index=False)
    changes = []
    for origin in range(1, 5):
        logged = read(RECORD/f"cases_f{origin}_200_s42.json")
        period = rows[rows.period.eq(f"fortnight_{origin}")]
        for budget in (50, 100):
            for candidate in ("tail_joint","context_joint"):
                references = ["base","five"] if candidate=="tail_joint" else ["base","five","tail_joint"]
                for comparator in references:
                    ref = period[f"{comparator}_rank"].le(budget)
                    selected = period[f"{candidate}_rank"].le(budget)
                    for kind, mask in (("gain",selected & ~ref),("loss",ref & ~selected)):
                        data = period.loc[mask, ["event_idx","raw_id","timestamp","action_id","answer_source",
                                                f"{comparator}_rank",f"{candidate}_rank"]].copy()
                        if candidate=="tail_joint":
                            key = "original" if comparator=="base" else "five"
                            saved = logged[f"10_{budget}"]["comparisons"][key]
                            assert set(data.event_idx) == set(saved["gained_ids" if kind=="gain" else "lost_ids"])
                        data = data.rename(columns={f"{comparator}_rank":"reference_rank",f"{candidate}_rank":"new_rank"})
                        changes.append(data.assign(origin=origin,budget=budget,model=candidate,reference=comparator,change=kind))
    pd.concat(changes,ignore_index=True).to_csv(RECORD/"primary_event_changes.csv",index=False)


if __name__=="__main__":
    main()

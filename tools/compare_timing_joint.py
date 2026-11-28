"""Compare all combinations of older timing, peer context and dyad change at matched budgets."""
import numpy as np
import pandas as pd

from src.models.relation_forecast import joint_forecast_score

from tools.overnight_review import read
from tools.overnight_study import OUT, RECORD
from tools.preservation_review import ranks


ARMS = {"base": ("original", "change"), "older_t": ("timing", "timing_change"),
        "peer_exercise": ("context", "context_change"),
        "peer_exercise_timing": ("timing_context", "all_three")}


def compare():
    labels = pd.read_csv(RECORD/"primary_label_ranks.csv").set_index("event_idx")
    records, metrics = [], []
    for origin in (1, 2, 3):
        days = pd.read_parquet(OUT/f"forecast_f{origin}_200.parquet", columns=["day","pair_tail_10"])
        cases = pd.read_csv(OUT/f"cases_f{origin}_200_s42.csv").set_index("event_idx")
        for split, steps in (("fortnight", (5, 10)), ("gap", (10,))):
            period = f"{split}_{origin}"
            members = labels[labels.period.eq(period)]
            for step in steps:
                table = members[["period", "raw_id", "timestamp", "relation_id",
                                 "action_id", "incident_ids", "answer_source"]].copy()
                table["pass"] = step
                ap = {}
                for arm, (name, combined) in ARMS.items():
                    if split == "fortnight":
                        stem = f"joint_f{origin}_200_{arm}_s42"
                        values = pd.read_parquet(OUT/(stem+".parquet"))
                        assert values.index.equals(days.index)
                        with np.load(OUT/f"calibration_f{origin}_200_{arm}_s42_{step}.npz") as calibration:
                            predicted = joint_forecast_score(values[f"base_{step}"], days.pair_tail_10,
                                                             calibration["neural"], calibration["change"])
                        np.testing.assert_array_equal(predicted,values[f"joint_{step}"])
                        for model, column in ((name, "base"), (combined, "joint")):
                            table[model] = ranks(days, values[f"{column}_{step}"]).loc[table.index]
                        table["five_slot"] = cases.loc[table.index, f"five_rank_{step}"]
                        result = read(RECORD/(stem+".json"))[str(step)]
                        ap[name], ap[combined] = result["base"]["ap"], result["joint"]["ap"]
                    else:
                        stem = f"forward_f{origin}" + ("" if arm=="base" else "_"+arm)
                        data = pd.read_parquet(OUT/(stem+"_labeled.parquet"))
                        assert set(data.index) == set(table.index)
                        table[name], table[combined] = data.base_rank, data.tail_joint_rank
                        if arm=="base":
                            table["five_slot"] = data.five_rank
                        result = read(RECORD/(stem+"_results.json"))["all"]
                        ap[name], ap[combined] = result["base"]["ap"], result["tail_joint"]["ap"]
                    for model, channel in ((name,"base"), (combined,"joint" if split=="fortnight" else "tail_joint")):
                        for k in (50,100):
                            assert table[model].le(k).sum() == result[channel][str(k)]["hits"]
                for col in ("original","context_change","change","five_slot"):
                    if step==10:
                        archived = {"original":"base_rank","context_change":"context_joint_rank",
                                    "change":"tail_joint_rank","five_slot":"five_rank"}[col]
                        assert table[col].equals(members[archived].astype(table[col].dtype))
                assert not table.isna().any().any()
                records.append(table)
                metrics.extend(summarize(table,period,step,ap))
    ledger = pd.concat(records)
    for step in (5,10):
        for split in ("fortnight","gap"):
            rows = ledger[ledger.period.str.startswith(split) & ledger["pass"].eq(step)]
            if len(rows):
                assert rows.index.is_unique
                metrics.extend(summarize(rows,split+"_total",step,{}))
    ledger.to_csv(RECORD/"timing_joint_label_ranks.csv")
    changes = []
    for reference in ("original","context_change","timing_change"):
        for k in (50,100):
            old, new = ledger[reference].le(k), ledger.all_three.le(k)
            moved = ledger.loc[old!=new, ["period","pass","raw_id","incident_ids","answer_source",reference,"all_three"]].copy()
            moved = moved.rename(columns={reference:"old_rank","all_three":"new_rank"})
            moved["reference"], moved["budget"] = reference, k
            moved["change"] = np.where(moved.new_rank.le(k),"gain","loss")
            changes.append(moved)
    pd.concat(changes).to_csv(RECORD/"timing_joint_hit_changes.csv")
    pd.DataFrame(metrics).to_csv(RECORD/"timing_joint_comparison.csv",index=False)


def summarize(table, period, step, ap):
    rows = []
    for name in [model for pair in ARMS.values() for model in pair]+["five_slot"]:
        for k in (50,100):
            hit = table[name].le(k)
            original, context = table.original.le(k), table.context_change.le(k)
            incidents = table.loc[hit,"incident_ids"].str.split("|",regex=False).explode().nunique()
            rows.append(dict(period=period,step=step,model=name,budget=k,labels=len(table),
                             hits=int(hit.sum()),recall=hit.mean(),session=int((hit & table.relation_id.eq(0)).sum()),
                             device=int((hit & table.relation_id.eq(1)).sum()),incidents=incidents,
                             available_incidents=table.incident_ids.str.split("|",regex=False).explode().nunique(),
                             gained_vs_original=int((hit & ~original).sum()),lost_vs_original=int((original & ~hit).sum()),
                             gained_vs_context_change=int((hit & ~context).sum()),lost_vs_context_change=int((context & ~hit).sum()),
                             average_precision=ap.get(name)))
    return rows


if __name__=="__main__":
    compare()

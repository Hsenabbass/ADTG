"""Reproduce all calendar choices and membership hashes without loading annotations."""
import json

import numpy as np
import pandas as pd

from src.data.loaders import load_events
from src.data.pipeline import membership_sha256
from src.eval.study_splits import DEVELOPMENT_WINDOWS
from tools.overnight_study import PREPARED, RECORD


def origins(times):
    fortnight = pd.Timedelta(days=14)
    last_complete = times.iloc[-1].normalize()
    mondays = pd.date_range(times.iloc[0].normalize(), last_complete, freq="W-MON")
    eligible = [day for day in mondays if times.searchsorted(day) >= 500001
                and day + fortnight <= last_complete]
    return [eligible[(2*i+1)*len(eligible)//8] for i in range(4)]


def first_offset(times, stop, requested):
    first = stop - requested
    if times.iloc[first-1] == times.iloc[first]:
        side = "left" if requested == 200000 else "right"
        first = int(times.searchsorted(times.iloc[first], side=side))
    return first


def main():
    stream = load_events(PREPARED, "train")
    times = stream.timestamp
    locked = json.loads((RECORD / "split_lock.json").read_text())
    profiles = {}
    for i, day in enumerate(origins(times), start=1):
        end = day + pd.Timedelta(days=14)
        stop, val_stop = map(int, times.searchsorted([day, end]))
        val = stream.iloc[stop:val_stop]
        assert val.timestamp.dt.normalize().nunique() == 14
        for size in (200, 350, 500):
            key = f"overnight_{i}_{size}k"
            first = first_offset(times, stop, size * 1000)
            fit = stream.iloc[first:stop]
            assert 200000 <= len(fit) <= 500000
            actual = dict(start=str(times.iloc[first]), val_start=str(day), val_end_exclusive=str(end),
                          offsets=[first, stop, val_stop], nfit=len(fit), nval=len(val),
                          fit_sha=membership_sha256(fit.event_idx), val_sha=membership_sha256(val.event_idx))
            assert actual == locked[key] and tuple(actual["offsets"]) == DEVELOPMENT_WINDOWS[key]
            daily = val.groupby(val.timestamp.dt.normalize()).size()
            profiles[key] = {
                "fit_calendar_days": int(fit.timestamp.dt.normalize().nunique()),
                "fit_actors": int(fit.src_id.nunique()), "fit_resources": int(fit.dst_id.nunique()),
                "val_actors": int(val.src_id.nunique()), "val_resources": int(val.dst_id.nunique()),
                "val_daily_events_min_median_max": [int(daily.min()), float(daily.median()), int(daily.max())],
                "val_session_events": int(val.relation_id.eq(0).sum()),
                "val_device_events": int(val.relation_id.eq(1).sum()),
                "val_missing_role_or_department": int((val.role_id.lt(0) | val.dept_id.lt(0)).sum()),
                "val_actor_absent_in_fit": int((~val.src_id.isin(fit.src_id.unique())).sum()),
                "val_resource_absent_in_fit": int((~val.dst_id.isin(fit.dst_id.unique())).sum()),
            }
    (RECORD / "population.json").write_text(json.dumps(profiles, indent=2) + "\n")


if __name__ == "__main__":
    main()

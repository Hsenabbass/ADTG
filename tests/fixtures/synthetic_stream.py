"""Deterministic synthetic event-stream generator matching the 03-3 canonical schema.

Provides a self-contained, reproducible synthetic stream with:
1. Canonical Observed-Event Table (``events_df``) and separate Evaluator-Only
   Annotations Table (``annotations_df``) per ``docs/protocol/03-3-Interface-Spec.md`` §2.
2. ~800 events spanning multiple calendar days across ``warmup``, ``train``, ``val``,
   and ``test`` partitions, with split boundaries respecting timestamp groups (``03-1`` §5).
3. All four actions (``0=Logon``, ``1=Logoff``, ``2=Connect``, ``3=Disconnect``) across
   both relation families (``0=SESSION_EVENT``, ``1=DEVICE_EVENT``).
4. Brand-new cold-start users, computers, and unseen ``role_id``/``dept_id`` categories
   appearing for the first time in ``val`` and ``test``.
5. Users with absent cross-relation history (``has_prior_user_device == False`` or
   ``has_prior_user_session == False``).
6. Multiple simultaneous timestamp groups (3 to 8 events sharing an exact timestamp $t$)
   testing deterministic tie-breaking ``(timestamp, relation_id, action_id, raw_id)``.
7. Exact causal computation of the 6 scoped ``elapsed_*`` columns and 6 ``has_prior_*``
   boolean availability masks.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.models.base import (
    ACTION_CONNECT,
    ACTION_DISCONNECT,
    ACTION_LOGOFF,
    ACTION_LOGON,
    AVAILABILITY_MASK_COLUMNS,
    ELAPSED_TIME_COLUMNS,
    RELATION_DEVICE_EVENT,
    RELATION_SESSION_EVENT,
    timestamp_group_boundaries,
    validate_observed_event_dataframe,
)


@dataclass(frozen=True)
class SyntheticStreamBundle:
    """Container holding the canonical observed-event table, splits, and evaluator table."""

    events: pd.DataFrame
    annotations: pd.DataFrame

    @property
    def warmup(self) -> pd.DataFrame:
        return self.events[self.events["split"] == "warmup"].reset_index(drop=True)

    @property
    def train(self) -> pd.DataFrame:
        return self.events[self.events["split"] == "train"].reset_index(drop=True)

    @property
    def val(self) -> pd.DataFrame:
        return self.events[self.events["split"] == "val"].reset_index(drop=True)

    @property
    def test(self) -> pd.DataFrame:
        return self.events[self.events["split"] == "test"].reset_index(drop=True)


def compute_causal_elapsed_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute exact causal 6 ``elapsed_*`` columns and 6 ``has_prior_*`` masks on ``df``.

    Follows ``03-1`` §2-3 and ``03-3`` §2:
    - An earlier event must have a timestamp **strictly less** than the current timestamp $t$.
    - Simultaneous events sharing timestamp $t$ never supply elapsed-time history for one another.
    - First events receive ``np.nan`` in ``elapsed_*`` and ``False`` in ``has_prior_*``.
    """
    out = df.copy()
    n = len(out)
    elapsed_mat = np.full((n, 6), np.nan, dtype=np.float64)
    mask_mat = np.zeros((n, 6), dtype=bool)

    if n > 0:
        last_user_ns: dict[int, dict[int, int]] = {
            RELATION_SESSION_EVENT: {},
            RELATION_DEVICE_EVENT: {},
        }
        last_comp_ns: dict[int, dict[int, int]] = {
            RELATION_SESSION_EVENT: {},
            RELATION_DEVICE_EVENT: {},
        }
        last_pair_ns: dict[int, dict[tuple[int, int], int]] = {
            RELATION_SESSION_EVENT: {},
            RELATION_DEVICE_EVENT: {},
        }

        ts_all_ns = out["timestamp"].to_numpy(dtype="datetime64[ns]").view(np.int64)
        u_all = out["src_id"].to_numpy(dtype=np.int64)
        v_all = out["dst_id"].to_numpy(dtype=np.int64)
        r_all = out["relation_id"].to_numpy(dtype=np.int64)

        boundaries = timestamp_group_boundaries(out)
        for g_start, g_end in zip(boundaries[:-1], boundaries[1:], strict=True):
            s_i = int(g_start)
            e_i = int(g_end)
            group_ts_ns = int(ts_all_ns[s_i])

            # 1. Read strictly earlier history (< group_ts_ns) for all rows in group
            for row_i in range(s_i, e_i):
                u = int(u_all[row_i])
                v = int(v_all[row_i])
                pair = (u, v)
                prev_candidates = (
                    last_user_ns[RELATION_SESSION_EVENT].get(u),
                    last_user_ns[RELATION_DEVICE_EVENT].get(u),
                    last_comp_ns[RELATION_SESSION_EVENT].get(v),
                    last_comp_ns[RELATION_DEVICE_EVENT].get(v),
                    last_pair_ns[RELATION_SESSION_EVENT].get(pair),
                    last_pair_ns[RELATION_DEVICE_EVENT].get(pair),
                )
                for c_idx, prev_ns in enumerate(prev_candidates):
                    if prev_ns is not None and prev_ns < group_ts_ns:
                        mask_mat[row_i, c_idx] = True
                        elapsed_mat[row_i, c_idx] = (group_ts_ns - prev_ns) / 1e9

            # 2. Commit group events only after all rows at group_ts_ns have been read
            for row_i in range(s_i, e_i):
                u = int(u_all[row_i])
                v = int(v_all[row_i])
                rel = int(r_all[row_i])
                pair = (u, v)
                last_user_ns[rel][u] = group_ts_ns
                last_comp_ns[rel][v] = group_ts_ns
                last_pair_ns[rel][pair] = group_ts_ns

    for c_idx, (el_col, mk_col) in enumerate(
        zip(ELAPSED_TIME_COLUMNS, AVAILABILITY_MASK_COLUMNS, strict=True)
    ):
        out[el_col] = pd.Series(elapsed_mat[:, c_idx], index=out.index, dtype="float64")
        out[mk_col] = pd.Series(mask_mat[:, c_idx], index=out.index, dtype="bool")

    return out


def generate_synthetic_stream(
    *,
    num_events: int = 800,
    seed: int = 2026,
) -> SyntheticStreamBundle:
    """Generate a deterministic canonical synthetic event stream and annotation table.

    Parameters
    ----------
    num_events : int, default=800
        Approximate total number of events across ``warmup``, ``train``, ``val``, ``test``
        (recommended 600-1000).
    seed : int, default=2026
        Random seed for deterministic generation.
    """
    if num_events < 200:
        raise ValueError(f"num_events must be >= 200, got {num_events}.")

    rng = np.random.default_rng(seed)

    # Core regular entities (seen in warmup & train)
    regular_users = np.arange(100, 120, dtype=np.int64)  # 20 users
    # Subset of regular users who ONLY ever have session events (never device events)
    session_only_users = frozenset(regular_users[:8].tolist())
    # Device-capable regular users
    device_capable_users = regular_users[8:]

    regular_computers = np.arange(1000, 1025, dtype=np.int64)  # 25 computers

    user_roles = {int(u): int((u - 100) % 5 + 1) for u in regular_users}
    user_depts = {int(u): int((u - 100) % 4 + 10) for u in regular_users}

    # Start at 2010-01-02 00:00:00 (matching 03-1 §5 warmup start)
    start_ts = pd.Timestamp("2010-01-02 08:00:00")
    warmup_cutoff = pd.Timestamp("2010-01-09 00:00:00")

    records: list[dict[str, object]] = []
    annot_meta: dict[tuple[int, str], tuple[int, list[str], list[str]]] = {}

    n_warmup_target = max(int(round(0.15 * num_events)), 80)
    n_post_warmup = num_events - n_warmup_target

    cur_ts = start_ts
    seq_counter = 0

    def _add_event(
        ts: pd.Timestamp,
        u: int,
        v: int,
        rel: int,
        act: int,
        role: int,
        dept: int,
        raw_suffix: str | None = None,
        label: int = 0,
        incidents: list[str] | None = None,
        scenarios: list[str] | None = None,
    ) -> None:
        nonlocal seq_counter
        seq_counter += 1
        prefix = "SESS" if rel == RELATION_SESSION_EVENT else "DEV"
        raw_id = (
            f"{prefix}_{seq_counter:06d}"
            if raw_suffix is None
            else f"{prefix}_{raw_suffix}"
        )
        records.append(
            {
                "raw_id": raw_id,
                "timestamp": ts,
                "src_id": int(u),
                "dst_id": int(v),
                "relation_id": int(rel),
                "action_id": int(act),
                "role_id": int(role),
                "dept_id": int(dept),
            }
        )
        annot_meta[(int(rel), raw_id)] = (
            int(label),
            list(incidents) if incidents else [],
            list(scenarios) if scenarios else [],
        )

    # 1. Generate warmup events across 7 calendar days [2010-01-02, 2010-01-09)
    warmup_step_sec = int((6.8 * 86400.0) / max(n_warmup_target, 1))
    for i in range(n_warmup_target):
        delta_s = int(rng.integers(max(warmup_step_sec // 2, 60), warmup_step_sec + 120))
        candidate_ts = cur_ts + pd.Timedelta(seconds=delta_s)
        if candidate_ts >= warmup_cutoff:
            candidate_ts = warmup_cutoff - pd.Timedelta(seconds=max(n_warmup_target - i, 1) * 2)
        cur_ts = candidate_ts

        if i % 3 == 0:
            # Device event from device-capable user
            u = int(rng.choice(device_capable_users))
            rel = RELATION_DEVICE_EVENT
            act = ACTION_CONNECT if (i % 6 == 0) else ACTION_DISCONNECT
        else:
            u = int(rng.choice(regular_users))
            rel = RELATION_SESSION_EVENT
            act = ACTION_LOGON if (i % 2 == 0) else ACTION_LOGOFF

        # Mostly paired home computers so normal edges repeat frequently
        home_v = int(regular_computers[(u - 100) % len(regular_computers)])
        v = home_v if rng.random() < 0.85 else int(rng.choice(regular_computers))
        _add_event(cur_ts, u, v, rel, act, user_roles[u], user_depts[u])

    # Move past warmup boundary to 2010-01-09 01:00:00
    cur_ts = pd.Timestamp("2010-01-09 01:00:00")

    # 2. Generate post-warmup events spanning another ~21 days
    # Reserve space for explicit simultaneous timestamp groups (4 groups of 4-6 events = 20 events)
    n_regular_post = n_post_warmup - 24
    for i in range(n_regular_post):
        delta_s = int(rng.integers(600, 3200))
        cur_ts = cur_ts + pd.Timedelta(seconds=delta_s)

        # Determine approximate progress in post-warmup stream
        progress = i / max(n_regular_post, 1)

        # Inject cold-start users/computers and unseen roles/depts in val (0.72..0.84) and test (0.86..1.0)
        if 0.73 <= progress <= 0.76 and i % 4 == 0:
            # Cold-start entities in validation
            u = 500 + (i % 5)
            v = 5000 + (i % 5)
            rel = RELATION_DEVICE_EVENT if (i % 8 == 0) else RELATION_SESSION_EVENT
            act = (
                ACTION_CONNECT
                if rel == RELATION_DEVICE_EVENT
                else ACTION_LOGON
            )
            _add_event(
                cur_ts,
                u,
                v,
                rel,
                act,
                role=99,  # unseen role_id in train
                dept=99,  # unseen dept_id in train
                label=1,
                incidents=["INC_VAL_01"],
                scenarios=["SCEN_1"],
            )
            continue

        if progress >= 0.88 and i % 5 == 0:
            # Cold-start entities and device-only cold-start user (no prior session!) in test
            u = 600 + (i % 6)
            v = 6000 + (i % 6)
            rel = RELATION_DEVICE_EVENT
            act = ACTION_CONNECT if (i % 10 == 0) else ACTION_DISCONNECT
            _add_event(
                cur_ts,
                u,
                v,
                rel,
                act,
                role=88,
                dept=88,
                label=1,
                incidents=["INC_TEST_01", "INC_TEST_02"] if i % 10 == 0 else ["INC_TEST_01"],
                scenarios=["SCEN_2"],
            )
            continue

        if i % 4 == 0:
            u = int(rng.choice(device_capable_users))
            rel = RELATION_DEVICE_EVENT
            act = ACTION_CONNECT if (i % 8 == 0) else ACTION_DISCONNECT
        else:
            u = int(rng.choice(regular_users))
            rel = RELATION_SESSION_EVENT
            act = ACTION_LOGON if (i % 2 == 0) else ACTION_LOGOFF

        home_v = int(regular_computers[(u - 100) % len(regular_computers)])
        v = home_v if rng.random() < 0.88 else int(rng.choice(regular_computers))
        _add_event(cur_ts, u, v, rel, act, user_roles[u], user_depts[u])

    # 3. Inject 4 explicit simultaneous timestamp groups (6 events each = 24 events)
    # placed in warmup, train, val, and test ranges to test tie-breaking & simultaneous scoring
    sim_timestamps = [
        pd.Timestamp("2010-01-05 12:00:00"),  # inside warmup
        pd.Timestamp("2010-01-14 15:30:00"),  # inside train
        pd.Timestamp("2010-01-23 09:45:00"),  # inside val
        pd.Timestamp("2010-01-27 18:15:00"),  # inside test
    ]
    for g_idx, sim_ts in enumerate(sim_timestamps):
        # Create 6 simultaneous events with varied (relation_id, action_id, raw_id)
        sim_specs = [
            (RELATION_DEVICE_EVENT, ACTION_DISCONNECT, f"SIM{g_idx}_Z"),
            (RELATION_SESSION_EVENT, ACTION_LOGOFF, f"SIM{g_idx}_B"),
            (RELATION_SESSION_EVENT, ACTION_LOGON, f"SIM{g_idx}_C"),
            (RELATION_SESSION_EVENT, ACTION_LOGON, f"SIM{g_idx}_A"),
            (RELATION_DEVICE_EVENT, ACTION_CONNECT, f"SIM{g_idx}_M"),
            (RELATION_DEVICE_EVENT, ACTION_CONNECT, f"SIM{g_idx}_D"),
        ]
        for s_idx, (rel, act, suffix) in enumerate(sim_specs):
            u = int(device_capable_users[s_idx % len(device_capable_users)])
            v = int(regular_computers[(s_idx + g_idx) % len(regular_computers)])
            _add_event(
                sim_ts,
                u,
                v,
                rel,
                act,
                user_roles[u],
                user_depts[u],
                raw_suffix=suffix,
            )

    # 4. Build DataFrame and apply canonical deterministic sort:
    # (timestamp, relation_id, action_id, raw_id)
    raw_df = pd.DataFrame(records)
    raw_df = raw_df.sort_values(
        by=["timestamp", "relation_id", "action_id", "raw_id"],
        ascending=[True, True, True, True],
        kind="mergesort",
    ).reset_index(drop=True)

    raw_df["event_idx"] = pd.Series(np.arange(len(raw_df), dtype=np.int64), dtype="int64")

    # 5. Assign global chronological splits per 03-1 §5:
    # Warmup = timestamp < 2010-01-09 00:00:00
    # Remaining N events split at ceil(0.70 * N) and ceil(0.85 * N), moved forward to
    # the end of their timestamp group so equal timestamps are never split!
    is_warmup = raw_df["timestamp"] < warmup_cutoff
    n_warm = int(is_warmup.sum())
    n_rem = len(raw_df) - n_warm

    boundaries = timestamp_group_boundaries(raw_df)
    target_train_end = n_warm + int(np.ceil(0.70 * n_rem))
    target_val_end = n_warm + int(np.ceil(0.85 * n_rem))

    # Snap boundaries forward to the end of their timestamp group
    train_end_pos = int(boundaries[np.searchsorted(boundaries, target_train_end, side="left")])
    val_end_pos = int(boundaries[np.searchsorted(boundaries, target_val_end, side="left")])

    splits = np.empty(len(raw_df), dtype=object)
    splits[:n_warm] = "warmup"
    splits[n_warm:train_end_pos] = "train"
    splits[train_end_pos:val_end_pos] = "val"
    splits[val_end_pos:] = "test"
    raw_df["split"] = pd.Series(splits, dtype="string")

    # Enforce exact canonical column order and dtypes from 03-3 §2
    events_df = pd.DataFrame(
        {
            "event_idx": raw_df["event_idx"].astype("int64"),
            "raw_id": raw_df["raw_id"].astype("string"),
            "timestamp": pd.to_datetime(raw_df["timestamp"]).astype("datetime64[ns]"),
            "src_id": raw_df["src_id"].astype("int64"),
            "dst_id": raw_df["dst_id"].astype("int64"),
            "relation_id": raw_df["relation_id"].astype("int8"),
            "action_id": raw_df["action_id"].astype("int8"),
            "split": raw_df["split"].astype("string"),
            "role_id": raw_df["role_id"].astype("int32"),
            "dept_id": raw_df["dept_id"].astype("int32"),
        }
    )

    # 6. Precompute exact causal 6 elapsed_* and 6 has_prior_* columns
    events_df = compute_causal_elapsed_features(events_df)

    # Validate full observed-event table
    validate_observed_event_dataframe(
        events_df,
        context="generate_synthetic_stream",
        require_full_schema=True,
        check_unique_keys=True,
    )

    # 7. Construct separate Evaluator-Only Annotations Table (03-3 §2)
    labels: list[int] = []
    inc_col: list[list[str]] = []
    scen_col: list[list[str]] = []
    for rel_val, raw_id_val in zip(
        events_df["relation_id"].to_numpy(),
        events_df["raw_id"].astype(str).to_numpy(),
        strict=True,
    ):
        lbl, incs, scens = annot_meta[(int(rel_val), str(raw_id_val))]
        labels.append(lbl)
        inc_col.append(incs)
        scen_col.append(scens)

    annotations_df = pd.DataFrame(
        {
            "event_idx": events_df["event_idx"].astype("int64"),
            "label": pd.Series(labels, dtype="int8"),
            "incident_ids": inc_col,
            "scenario_ids": scen_col,
        }
    )

    return SyntheticStreamBundle(events=events_df, annotations=annotations_df)


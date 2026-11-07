# 4.2 — Causal detector interface and three classical baselines

[Main M4 report](../milestones/04-Pipeline-and-Baselines.md) · [Issue #28](https://github.com/Hsenabbass/ADTG/issues/28)

**Status:** Repaired, verified and accepted; teammate approval reported by project owner, 7 November 2026. Individual reviewer names were not supplied. Original detector delivery and subsequent Codex repairs are distinguished below. **Updated:** 7 November 2026.

## Goal and route

Give every baseline the same **validated input → earlier-state scoring → observed-state update → complete output** lifecycle. Then define each method's own score. [M3 comparisons](../protocol/03-2-Evaluation-and-Comparisons.md) and [interface](../protocol/03-3-Interface-Spec.md) remain authoritative; this report describes implementation.

## Step 1 — Reject invalid inputs before they affect state

`src/models/base.py` validates observed tables for every fit/update/score call. Reject evaluator columns label/incident_ids/scenario_ids and excluded file_tree. Reject administrative event_idx/raw_id/split as predictive features. Enforce relation/action domains, finite valid timestamps, unique source keys per call and canonical `(timestamp,relation_id,action_id,raw_id)` ordering.

Guards remember the last committed time across both update_state and score_and_update. Calls beginning at or before it fail, including a simultaneous group split between calls. Empty calls do not advance state. Reset clears this guard/history but preserves fitted settings. Warmup must end before training. Full stream membership and prefix completeness remain preparation/runner responsibilities; local guards cannot detect every omitted earlier record.

## Step 2 — Score whole groups, then commit genuine observations

```python
fit(train, *, warmup=None, selection_hook=None) -> None
reset_state() -> None
update_state(timestamp_group) -> None
score_and_update(batch) -> np.ndarray
```

Fitting learns only from training targets, with warmup supplying history. For evaluation, reset/replay warmup+training with fitted parameters frozen. `score_and_update` visits chronological timestamp groups, calls `_score_timestamp_group` against unchanged prior state, commits via `_update_timestamp_group`, and returns a one-dimensional float64 score array aligned to input rows. Higher means more anomalous.

Example: two new identical pairs at 09:00 see the same earlier state; a 09:00:01 event sees both after commit. A batch target of 500 does not split an oversized group. Group boundaries are found in O(N) time; batch size is an execution setting, not permission to use stale state.

## Step 3 — EdgeBank: ask whether the pair was seen

A **key** defines what memory regards as the same interaction. Default directed_pair uses (user,computer), ignoring relation/action/role/department; optional typed_pair adds relation. Count earlier occurrences c. Default infinite memory retains all earlier records; optional windowed memory retains records with age ≤ W, default 604,800 seconds (seven days), or a declared window_span_fraction of training span when window_seconds=None.

The binary score is 1 if c=0 and 0 otherwise. Example: an unseen Alice→PC-7 scores 1; after a session there, a later device event on the same untyped pair scores 0. Optional inverse_count gives:

```math
 s_{\mathrm{inv}}=\frac1{1+c}.
```

With c=3 it gives 0.25. These scores measure pair novelty/frequency, not attack probability. Fixed full runs used infinite/directed/binary settings; optional modes are not additional measured experiments.

## Step 4 — MIDAS-R: ask whether activity is bursting

A **Count-Min Sketch** is a compact hashed table approximating counts; collisions can affect estimates. Six sketches hold cumulative S and decayed recent A counts for pair, user and computer. Defaults: two rows, 2,719 buckets, Carter–Wegman hashing modulo 2³¹−1. Both streams supply endpoints/time; there is no semantic relation modeling.

With first replay time t₀ and tick width Δt (default 60 seconds), map time t to tick:

```math
k(t) = \left\lfloor \frac{t - t_0}{\Delta t} \right\rfloor + 1 \ge 1

```

Floor rounds down. At t₀+125 seconds, k=3. Advancing Δk ticks multiplies recent sketches by α^Δk (α default 0.5, allowed [0,1]); cumulative sketches are not decayed.

**Causal adaptation:** the published reference increments on arrival. Here each group queries earlier sketches without mutation, applies pending decay virtually, then adds one hypothetical event to each queried scope: recent a=prior_recent+1, cumulative c=prior_total+1. Simultaneous events cannot see one another. For k>1 and positive excess over c/k:

```math
 B(a,c,k)=\frac{(a-c/k)^2k^2}{c(k-1)}.
```

Use zero unless a−c/k, c and c(k−1) exceed epsilon=1e-12 and k>1. Take the maximum of pair/user/computer statistics; optional use_log1p applies log(1+score). Example k=5, a=4, c=10 gives 2.5. This flags positive count excess, not proof of an attack or a guarantee against benign bursts. After all scores, commit actual decay and all genuine increments. It is an adaptation, not an exact published-execution claim.

## Step 5 — Isolation Forest: score a prepared feature row

The forest learns partitions of training feature space; easier isolation gives a higher anomaly score after reversing `score_samples`' sign. It uses the same permitted current fields and historical summary definitions as graph models, not their ordered neighborhoods or representation.

| Feature block | Exact construction |
|---|---|
| Categories | relation/action/role/department: training-only one-hot with unknown ignore (default), or empirical frequency with unseen=0 |
| Unknown indicators | Four is_unknown fields, true when category was absent from training (including missing/cold-start −1 when absent) |
| Calendar | Hour sine/cosine, weekday sine/cosine, weekend indicator; source calendar, no UTC assumption |
| History indicators | Six has_prior fields, user/computer/pair × session/device |
| Continuous summaries | Six log elapsed values plus six log counts per declared window; default 3600/86400 seconds; training-fitted StandardScaler |

Hour h=hour+minute/60+second/3600; weekday d=0…6. Sine/cosine use angles 2πh/24 and 2πd/7, weekend flag d≥5. This places midnight near 23:59 rather than treating clock numbers as a straight line.

Elapsed transform is log(1+max(seconds,0)); missing defaults to zero or optional training-median fill, with indicator retained. Counts include [t−W,t), exclude simultaneous events, then log1p. Frozen preprocessing never refits during evaluation. The sign conversion is:

```math
 s_{\mathrm{IF}}(x)=-\mathrm{score\_samples}(x).
```

Here x is the transformed event row; larger means more anomalous. Dynamic scoring constructs causal features live. Checked precomputed features can be reused for fitting only with the correct preparation/prefix; never double-scale 4.1's raw columns. Later 4.4 batching predicts a computational batch after causal feature construction; replay uses chronological arrays. This changes execution cost, not information or scores.

## Step 6 — Preserve predictions and their failures

`format_predictions_table`/`save_predictions_parquet` save event_idx int64, nullable float64 score, status ok/error and nullable error_reason. Successful rows require finite scores/null reason; failed rows require null score/nonempty reason. Infinity is invalid. Formatting/saving defaults to require_all_ok=False so errors survive; strict validation defaults true and rejects failed comparison runs. Complete run summaries belong to 4.4.

## Verification and use

Run `python -m pytest tests/test_baselines_causality.py -v`. Historical checks covered forbidden/schema/order inputs; future perturbations; simultaneous events; sequential/batch sizes 1/3/25/200/500 (including oversized groups); reset/frozen replay; and simple novelty/burst/context sanity fixtures. These are implementation checks, not universal correctness/detection proofs. The later suite checks cross-call boundaries, warmup/training separation, shared feature agreement and failed-artifact roundtrip.

<details>
<summary>Modules and original invocation example</summary>

| Module | Responsibility | Key Classes / Functions |
| :--- | :--- | :--- |
| [`src/models/base.py`](../../src/models/base.py) | Canonical schema constants, forbidden-column guards, sort/tie-break validators, chronological timestamp-group batching, abstract detector base class, and prediction Parquet I/O. | `StreamAnomalyDetector`, `iter_timestamp_group_batches`, `iter_consecutive_timestamp_groups`, `validate_observed_event_dataframe`, `format_predictions_table`, `save_predictions_parquet` |
| [`src/models/edgebank.py`](../../src/models/edgebank.py) | Tier 1 memory heuristic baseline (Poštuvan et al., TMLR 2024). | `EdgeBankDetector` |
| [`src/models/midas.py`](../../src/models/midas.py) | Tier 2 streaming Count-Min Sketch burst detector (Bhatia et al., AAAI 2020), adapted to strict timestamp-group causality. | `MidasRDetector`, `_CountMinSketch` |
| [`src/models/iforest.py`](../../src/models/iforest.py) | Tier 3 fair non-graph tabular baseline (`scikit-learn` Isolation Forest) with train-only preprocessing and causal cross-relation summaries. | `IsolationForestDetector`, `CausalHistoryFeatureTracker` |
| [`tests/fixtures/synthetic_stream.py`](../../tests/fixtures/synthetic_stream.py) | Deterministic synthetic stream generator producing canonical observed events, precomputed causal elapsed features, and separate evaluator annotations. | `generate_synthetic_stream`, `compute_causal_elapsed_features`, `SyntheticStreamBundle` |
| [`tests/test_baselines_causality.py`](../../tests/test_baselines_causality.py) | `pytest` verification suite covering schema guards, no-lookahead causality, simultaneous-timestamp independence, batch-size invariance, frozen-checkpoint prefix replay, and anomaly sanity checks. | 16 parameterized and unit tests |

---

```python
import numpy as np
from src.models import (
    EdgeBankDetector,
    IsolationForestDetector,
    MidasRDetector,
    build_predictions_filename,
    format_predictions_table,
    iter_timestamp_group_batches,
    save_predictions_parquet,
)

# 1. Initialize any detector behind the unified StreamAnomalyDetector contract
detector = IsolationForestDetector(n_estimators=150, seed=42)

# 2. Fit on train (with warmup supplying initial history context only)
detector.fit(train_df, warmup=warmup_df)

# 3. Validation protocol: reset dynamic state, replay warmup + train, score val in causal batches
detector.reset_state()
detector.update_state(warmup_df)
detector.update_state(train_df)

val_scores = np.concatenate([
    detector.score_and_update(batch)
    for batch in iter_timestamp_group_batches(val_df, batch_size=500)
])

# 4. Format, validate, and save canonical Parquet predictions
pred_table = format_predictions_table(val_df, val_scores)
save_predictions_parquet(
    pred_table,
    f"outputs/{build_predictions_filename('iforest', 'val', seed=42)}",
    expected_event_idx=val_df["event_idx"],
)
```

</details>


<a id="5-repair-and-verification-record--7-november-2026"></a>

<details>
<summary>Repair, mechanics and acceptance evidence — 7 November 2026</summary>

- Each detector remembers its last committed timestamp. Both `update_state` and `score_and_update` reject calls starting at or before it, before scoring/updating that call. Complete timestamp groups are required; a group split between calls is rejected. Empty calls do not advance state. Input validation rejects duplicate event keys within each call; preparation/runner checks still own complete stream identity and prefix membership.
- `reset_state` clears this guard and history while retaining fitted settings/parameters. Warmup must end strictly before training starts for all three methods. Isolation Forest also records the end-of-training state after its direct training feature pass, so scoring training again requires a reset/replay.
- Independent feature checks compare 4.1 elapsed times, masks and both count windows against Isolation Forest's dynamic tracker. Matched precomputed/dynamic runs produce identical scores. Stored features still require the correct preparation and full eligible replay prefix; runtime guards do not prove that no historical events were omitted. That complete-prefix check belongs to 4.4.
- Formatting/saving preserves nonfinite scores as null scores with `error` status and reasons. Strict eligibility validation rejects these artifacts. Successful rows require null reasons; error rows require null/NaN scores (infinity is rejected). The complete runner still needs failure-summary handling in 4.4.
- Replaced the deprecated pandas calendar accessor with its supported equivalent; calendar feature meaning is unchanged.

**Real-data mechanics check:** used all 39,008 warmup events and the first 1,024 training events to configure/fit small baseline instances, then scored the following 128 training events. This checks execution only, not detection quality or full training performance. All four runs (three methods, with both Isolation Forest feature modes) returned finite scores and identical scores after reset/replay. All elapsed/mask/count feature values agreed across 1,152 training events, and the two Isolation Forest modes returned identical scores. No validation labels or held-out events were read. Aggregate counts, settings and environment are in [verification/issue42_verification.json](../../verification/issue42_verification.json).

**Automated verification:** `python -B -m pytest -q -p no:cacheprovider --basetemp=<temporary directory>` completed with **84 passed**: 41 detector tests, 36 data tests and 7 evaluator tests. The detector checks include all four combinations of state/scoring calls, equal/future warmup rejection, distinct simultaneous events split between calls, reset/replay, 4.1 feature agreement and failure-artifact roundtrip/strict rejection. Documentation links and `git diff --check` also passed. Package versions and local mechanics settings are recorded in the aggregate verification JSON.

**Acceptance:** implementation verification is recorded here; teammate review approval was reported by the project owner on 7 November 2026. The subsequent 4.3/4.4 work and fixed-configuration full-data results are recorded in their reports. M4 is accepted under the owner's revised scope; fair tuning of all three baselines belongs to M6, and cross-machine reproduction belongs to M8.

**4.4 execution follow-up:** frozen Isolation Forest predictions are batched after causal feature construction, and prefix replay uses chronological arrays. Checked training features may be reused for fitting; public scoring constructs elapsed times/masks/counts from live history. The complete suite and actual checkpoint replay checks pass. See [04.4](04-4-Integration-and-Runs.md) for measured runs; no score/model definition changes or real held-out evaluation are claimed.

</details>


The recorded issue suite had 84 passes (41 detector, 36 data, seven evaluator). Mechanics used 39,008 warmup +1,024 training events then scored 128 more, with 1,152 feature comparisons and no held-out access. [4.4](04-4-Integration-and-Runs.md) records the later 116-test/full-run evidence. M4 remains accepted; fair tuning is M6 work and another-machine reproduction is M8 work. This rewrite changes no detector behavior.

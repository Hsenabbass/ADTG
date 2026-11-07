# 04.2 — Detector Base Contract, Causal Batching, and Classical Baselines

**Team overview:** [Main M4 report](../milestones/04-Pipeline-and-Baselines.md). This file retains the detailed issue evidence.

**Status:** Repaired, verified and accepted; teammate approval reported by project owner on 7 November 2026 | **Updated:** 7 November 2026 | **Milestone:** [04 — Shared pipeline and baselines](../../Plan/Milestones/04-Pipeline-and-Baselines.md)

**Review note (7 November 2026):** The repair record below separates current checks from the original synthetic verification. Shared guards now cover separate state/scoring calls and strict warmup/training boundaries. Prediction helpers preserve failure artifacts while strict validation rejects failed runs. Subsequent 4.3/4.4 repairs and full development baseline runs are recorded in their reports; teammate acceptance was reported by the project owner on 7 November 2026.

**Goal:** Implement the shared detector lifecycle contract (`StreamAnomalyDetector`), chronological timestamp-group batching utilities, standardized prediction artifact writer, and the three classical baseline tiers (`EdgeBankDetector`, `MidasRDetector`, and `IsolationForestDetector`) specified in [03-2 Evaluation and Comparisons](../protocol/03-2-Evaluation-and-Comparisons.md) and [03-3 Interface Spec](../protocol/03-3-Interface-Spec.md).

---

## 1. Software Architecture

| Module | Responsibility | Key Classes / Functions |
| :--- | :--- | :--- |
| [`src/models/base.py`](../../src/models/base.py) | Canonical schema constants, forbidden-column guards, sort/tie-break validators, chronological timestamp-group batching, abstract detector base class, and prediction Parquet I/O. | `StreamAnomalyDetector`, `iter_timestamp_group_batches`, `iter_consecutive_timestamp_groups`, `validate_observed_event_dataframe`, `format_predictions_table`, `save_predictions_parquet` |
| [`src/models/edgebank.py`](../../src/models/edgebank.py) | Tier 1 memory heuristic baseline (Poštuvan et al., TMLR 2024). | `EdgeBankDetector` |
| [`src/models/midas.py`](../../src/models/midas.py) | Tier 2 streaming Count-Min Sketch burst detector (Bhatia et al., AAAI 2020), adapted to strict timestamp-group causality. | `MidasRDetector`, `_CountMinSketch` |
| [`src/models/iforest.py`](../../src/models/iforest.py) | Tier 3 fair non-graph tabular baseline (`scikit-learn` Isolation Forest) with train-only preprocessing and causal cross-relation summaries. | `IsolationForestDetector`, `CausalHistoryFeatureTracker` |
| [`tests/fixtures/synthetic_stream.py`](../../tests/fixtures/synthetic_stream.py) | Deterministic synthetic stream generator producing canonical observed events, precomputed causal elapsed features, and separate evaluator annotations. | `generate_synthetic_stream`, `compute_causal_elapsed_features`, `SyntheticStreamBundle` |
| [`tests/test_baselines_causality.py`](../../tests/test_baselines_causality.py) | `pytest` verification suite covering schema guards, no-lookahead causality, simultaneous-timestamp independence, batch-size invariance, frozen-checkpoint prefix replay, and anomaly sanity checks. | 16 parameterized and unit tests |

---

## 2. Shared Detector Contract & Causal Batching (`src/models/base.py`)

### 2.1 Canonical Schema and Information-Boundary Guards

Every model-facing method (`fit`, `update_state`, `score_and_update`) validates its input DataFrame via `validate_observed_event_dataframe`:

1. **Forbidden Evaluator Columns Guard (`assert_no_forbidden_columns`):**
   Raises a `ValueError` if evaluator-only fields (`label`, `incident_ids`, `scenario_ids`) or excluded raw attributes (`file_tree`) appear in any DataFrame passed to a detector.
2. **Forbidden Predictive Features Guard (`assert_valid_feature_names`):**
   Raises a `ValueError` if join/partition identifiers (`event_idx`, `raw_id`, `split`) or evaluator columns are selected as predictive features.
3. **Relation–Action Domain Guard (`validate_relation_action_pairs`):**
   Enforces `relation_id == 0` (`SESSION_EVENT`) $`\implies`$ `action_id` $`\in \{0\text{ (Logon)}, 1\text{ (Logoff)}\}`$, and `relation_id == 1` (`DEVICE_EVENT`) $`\implies`$ `action_id` $`\in \{2\text{ (Connect)}, 3\text{ (Disconnect)}\}`$.
4. **Deterministic Ordering Guard (`validate_sort_and_tiebreak_order`):**
   Verifies non-decreasing chronological order under the canonical tie-breaking key from [03-1 Task and Splits](../protocol/03-1-Task-and-Splits.md):

   ```math
   \text{key}(e) = (\texttt{timestamp},\; \texttt{relation\_id},\; \texttt{action\_id},\; \texttt{raw\_id})
   ```

   and rejects duplicate $`(\texttt{relation\_id}, \texttt{raw\_id})`$ pairs or `NaT` timestamps.

### 2.2 Chronological Timestamp-Group Batching (`iter_timestamp_group_batches`)

Per [03-3 Interface Spec](../protocol/03-3-Interface-Spec.md) §3, computational mini-batches (target `batch_size` between 200 and 1,000 events, default `500`) are containers for complete equal-timestamp groups:

- `timestamp_group_boundaries(df)` locates contiguous slices $`G_{t_1}, G_{t_2}, \dots, G_{t_m}`$ sharing identical `datetime64[ns]` timestamps in vectorized $`O(N)`$ time.
- `iter_timestamp_group_batches(df, batch_size=500)` accumulates whole timestamp groups until adding the next group $`G_{t_j}`$ would exceed `batch_size`.
- **Oversized Timestamp Group Rule:** If a single timestamp group satisfies $`|G_{t_j}| > \texttt{batch\_size}`$, it is yielded as a single intact oversized batch so simultaneous events are never split across batches.

### 2.3 Intra-Batch Score-Before-Update Lifecycle (`StreamAnomalyDetector`)

All detectors inherit from `StreamAnomalyDetector` and expose the four protocol methods:

```python
detector.fit(train, *, warmup=None, selection_hook=None) -> None
detector.reset_state() -> None
detector.update_state(timestamp_group) -> None
detector.score_and_update(batch) -> np.ndarray
```

Inside `score_and_update(batch)`, the base class enforces strict timestamp-group causality regardless of the outer `batch_size`:

1. Partition `batch` into contiguous equal-timestamp groups $`G_{t_1}, G_{t_2}, \dots, G_{t_m}`$.
2. For each group $`G_t`$:
   - Call `group_scores = self._score_timestamp_group(G_t)`, which reads only historical state strictly prior to $`t`$ ($`\mathcal{H}^{\lt t}`$) without mutating persistent state. All simultaneous events in $`G_t`$ therefore observe the exact same pre-update state.
   - Call `self._update_timestamp_group(G_t)` to commit $`G_t`$'s events into persistent state in deterministic order $`(\texttt{relation\_id}, \texttt{action\_id}, \texttt{raw\_id})`$.
3. Concatenate and return a 1D `np.ndarray` (`dtype=float64`) aligned 1-to-1 with `batch` rows, where **higher values indicate greater anomaly**.

### 2.4 Prediction Artifact Formatting (`format_predictions_table`, `save_predictions_parquet`)

Produces and validates the exact schema required for `predictions_<model>_<split>_seed<S>.parquet`:

| Column | Type | Validation Rule |
| :--- | :--- | :--- |
| `event_idx` | `int64` | Non-null, unique, and aligned 1-to-1 with target split `event_idx`. |
| `score` | `float64` (nullable) | Must be finite (`np.isfinite`) whenever `status == "ok"`, and `NaN` when `status == "error"`. |
| `status` | `string` | Restricted to `"ok"` or `"error"`. |
| `error_reason` | `string` (nullable) | `NA` when `status == "ok"`; non-empty string when `status == "error"`. |

Formatting and saving default to `require_all_ok=False`, preserving failed targets and reasons. `validate_predictions_table` remains strict by default (`require_all_ok=True`); failed runs raise a `ValueError` when checked for comparison eligibility, in accordance with [03-3](../protocol/03-3-Interface-Spec.md) §4 (*"A run with failed or missing target scores is invalid for primary comparisons"*).

---

## 3. Mathematical Formulations & Baseline Adaptations

### 3.1 Tier 1: EdgeBank (`src/models/edgebank.py`)

`EdgeBankDetector` implements the non-parametric memory heuristic from Poštuvan et al. (TMLR 2024) and [03-2](../protocol/03-2-Evaluation-and-Comparisons.md) §4.

- **Key Representation (`key_mode`):**
  - `"directed_pair"` (protocol default): $`k(e) = (\texttt{src\_id}, \texttt{dst\_id})`$. Ignores `action_id`, `role_id`, `dept_id`, and `relation_id`.
  - `"typed_pair"` (optional diagnostic): $`k(e) = (\texttt{src\_id}, \texttt{dst\_id}, \texttt{relation\_id})`$.
- **Memory Retention (`mode`):**
  - `"infinite"` ($`\text{EdgeBank}_\infty`$): Active prior count $`c^{\lt t}(k)`$ is the total number of times key $`k`$ was observed at timestamps $`t' \lt  t`$:

    ```math
    c_{\infty}^{\lt t}(k) = \left|\left\{ e' \in \mathcal{H}^{\lt t} : k(e') = k \right\}\right|
    ```

  - `"windowed"` ($`\text{EdgeBank}_{\text{tw}}`$): Retains observations within configurable lookback window $`W > 0`$ seconds (`window_seconds`, default 7 days $`= 604{,}800\text{ s}`$, or derived as `window_span_fraction` of the `train` span when `window_seconds=None`):

    ```math
    c_{W}^{\lt t}(k) = \left|\left\{ e' \in \mathcal{H}^{\lt t} : k(e') = k \;\wedge\; t - t(e') \le W \right\}\right|
    ```

- **Anomaly Score (`scoring`, Higher = More Anomalous):**
  - `"binary"` (default):

    ```math
    s_{\text{binary}}(e, t) = \begin{cases} 0.0 & \text{if } c^{\lt t}(k(e)) > 0 \\ 1.0 & \text{if } c^{\lt t}(k(e)) = 0 \end{cases}
    ```

  - `"inverse_count"`:

    ```math
    s_{\text{inv}}(e, t) = \frac{1}{1 + c^{\lt t}(k(e))} \in (0, 1]
    ```


### 3.2 Tier 2: MIDAS-R Streaming Sketch (`src/models/midas.py`)

`MidasRDetector` implements the relational streaming burst detector of Bhatia et al. (AAAI 2020) in Python/NumPy using pairwise-independent Count-Min Sketches (CMS).

#### Discrete Time Ticks and Exponential Decay
Given anchor timestamp $`t_0`$ (the first observed timestamp in the stream after `reset_state()`) and configurable `tick_width_seconds` $`\Delta t > 0`$ (default $`60.0\text{ s}`$), each timestamp $`t \ge t_0`$ maps to a 1-based integer tick index:

```math
k(t) = \left\lfloor \frac{t - t_0}{\Delta t} \right\rfloor + 1 \ge 1
```


Six Count-Min Sketches of shape $`(d, b)`$ (`num_rows` $`d = 2`$, `num_buckets` $`b = 2719`$ by default) with Carter–Wegman universal hashing modulo $`P = 2^{31} - 1`$ track total counts $`S`$ and current-tick counts $`A`$ across three scopes:
1. Directed edge $`(u, v)`$: $`S_{uv}, A_{uv}`$
2. Source node $`u`$: $`S_u, A_u`$
3. Destination node $`v`$: $`S_v, A_v`$

Whenever the stream advances from tick $`k_{\text{prev}}`$ to tick $`k > k_{\text{prev}}`$, the **current-tick sketches ($`A`$)** are decayed by factor $`\alpha^{k - k_{\text{prev}}}`$ (`decay_factor` $`\alpha \in [0, 1]`$, default $`0.5`$) rather than being reset to zero (per Bhatia et al., AAAI 2020, Section "Incorporating Relations — Temporal Relations"), while the **total historical sketches ($`S`$)** accumulate un-decayed cumulative counts across all ticks $`1 \dots k`$ so that $`\tilde{s} / k`$ represents the historical mean per tick.

#### Explicit Protocol Adaptation: Causal Score-Before-Update for Timestamp Groups
Per [03-2](../protocol/03-2-Evaluation-and-Comparisons.md) §4 (*"Document adaptations of published methods, including MIDAS-R's count-update order under our strict prior-history policy"*):

- **Original C++ MIDAS-R Behavior:** In the reference C++ implementation (`RelationalCore.hpp`), each incoming edge immediately increments $`S`$ and $`A`$ in-place before evaluating the chi-squared statistic. If $`m > 1`$ simultaneous events share timestamp $`t`$, their scores depend on arbitrary row ordering within timestamp $`t`$, and the first event mutates state seen by the second simultaneous event.
- **Our Protocol-Compliant Adaptation:**
  1. During `_score_timestamp_group(G_t)` at tick $`k`$, let $`\Delta k = \max(k - k_{\text{current}}, 0)`$. For every event $`e = (u, v) \in G_t`$ and each scope $`\sigma \in \{\text{edge}(u,v), \text{src}(u), \text{dst}(v)\}`$, we query the un-decayed cumulative total prior count $`\hat{s}_\sigma = \min_r S_\sigma[r, h_r(\sigma)]`$ and the decayed current-tick prior count $`\hat{a}_\sigma = \alpha^{\Delta k} \min_r A_\sigma[r, h_r(\sigma)]`$ **without mutating any sketch**.
  2. To measure the burst anomaly of candidate event $`e`$ arriving at tick $`k`$ while keeping simultaneous events in $`G_t`$ mutually independent, we form the hypothetical post-arrival counts for that single event:

     ```math
     \tilde{a}_\sigma = \hat{a}_\sigma + 1, \qquad \tilde{s}_\sigma = \hat{s}_\sigma + 1
     ```

  3. For tick $`k > 1`$, the Bhatia et al. two-bucket chi-squared statistic is computed only when the current tick count strictly exceeds the expected per-tick rate—i.e., $`\tilde{a}_\sigma - \frac{\tilde{s}_\sigma}{k} > \epsilon`$ (along with $`\tilde{s}_\sigma > \epsilon`$ and denominator $`\tilde{s}_\sigma(k - 1) > \epsilon`$):

     ```math
     \chi^2(\tilde{a}_\sigma, \tilde{s}_\sigma, k) = \left(\tilde{a}_\sigma - \frac{\tilde{s}_\sigma}{k}\right)^2 \frac{k^2}{\tilde{s}_\sigma (k - 1)}
     ```

     Otherwise, if $`\tilde{a}_\sigma \le \frac{\tilde{s}_\sigma}{k}`$ or $`k \le 1`$, the score is $`0.0`$. This ensures the detector triggers exclusively on sudden positive bursts exceeding historical rates, rather than flagging normal background activity.
  4. The event score is the maximum across the three scopes:

     ```math
     \text{score}_{\text{MIDAS-R}}(u, v, t) = \max\left(\chi^2_{\text{edge}},\, \chi^2_{\text{src}},\, \chi^2_{\text{dst}}\right)
     ```

     (or $`\log(1 + \text{score}_{\text{MIDAS-R}})`$ when `use_log1p=True`).
  5. Only inside `_update_timestamp_group(G_t)`—after all events in $`G_t`$ have been scored—are state transitions committed:
     - If $`k > k_{\text{current}}`$, current-tick sketches ($`A_{uv}, A_u, A_v`$) are scaled in-place by factor $`\alpha^{\Delta k}`$ (while total sketches $`S_{uv}, S_u, S_v`$ remain un-decayed), and $`k_{\text{current}}`$ is updated to $`k`$.
     - For every event in $`G_t`$, both the total sketch ($`S`$) and current-tick sketch ($`A`$) are incremented by $`+1`$ across the edge, source, and destination scopes.

### 3.3 Tier 3: Fair Non-Graph ML — Isolation Forest (`src/models/iforest.py`)

`IsolationForestDetector` pairs `sklearn.ensemble.IsolationForest` with `CausalHistoryFeatureTracker` to evaluate a flat tabular detector provided with the exact same static, calendar, and cross-relation historical summary features as the graph models ([03-2](../protocol/03-2-Evaluation-and-Comparisons.md) §4, [03-3](../protocol/03-3-Interface-Spec.md) §2).

#### Engineered Feature Vector
For each event $`e = (u, v, r, a, t, \text{role}, \text{dept})`$ at timestamp $`t`$, the feature vector concatenates five leak-free blocks:

1. **Train-Fitted Categorical Encodings (`relation_id`, `action_id`, `role_id`, `dept_id`):**
   - When `categorical_encoding="one_hot"` (default): `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` fitted strictly on `train`.
   - When `categorical_encoding="frequency"`: empirical relative frequency in `train` ($`0.0`$ for unseen categories).
2. **Explicit Unknown-Category Flags (4 binary features):**
   - `is_unknown_{relation_id,action_id,role_id,dept_id}` $`\in \{0.0, 1.0\}`$, set to $`1.0`$ whenever a category value was not observed in `train` (including cold-start/missing $`-1`$).
3. **Cyclical Source-Calendar Features (5 features):**
   Let $`h = \text{hour} + \text{minute}/60 + \text{second}/3600 \in [0, 24)`$ and $`d = \text{dayofweek} \in \{0, \dots, 6\}`$:

   ```math
   \left[\sin\!\left(\frac{2\pi h}{24}\right),\; \cos\!\left(\frac{2\pi h}{24}\right),\; \sin\!\left(\frac{2\pi d}{7}\right),\; \cos\!\left(\frac{2\pi d}{7}\right),\; \mathbb{I}(d \ge 5)\right]
   ```

4. **6 Explicit Prior-History Availability Masks (`has_prior_*` $`\in \{0.0, 1.0\}`$):**
   - `has_prior_user_session`, `has_prior_user_device`
   - `has_prior_computer_session`, `has_prior_computer_device`
   - `has_prior_pair_session`, `has_prior_pair_device`
5. **Train-Scaled Continuous History Summaries (`StandardScaler` fitted strictly on `train`):**
   - **6 Log-Transformed Scoped Elapsed Times:** For each of the 6 `(scope, relation)` pairs, if `has_prior_*` is `True`, compute $`\log(1 + \max(\Delta t_{\text{sec}}, 0))`$; if `False`, impute with `0.0` (`missing_elapsed_strategy="zero"`, default) or the train-only median of observed log-elapsed times (`missing_elapsed_strategy="train_median"`). Because the 6 binary `has_prior_*` masks are always retained in Block 4, a `0.0` placeholder is never conflated with an observed $`\Delta t = 0`$.
   - **$`6 \times |\mathcal{W}|`$ Log-Transformed Causal Rolling Activity Counts:** For each window $`W \in \texttt{rolling\_windows\_seconds}`$ (default $`(3600\text{ s}, 86400\text{ s})`$ = 1h and 24h) and each of the 6 `(user, computer, pair)` $`\times`$ `(session, device)` scopes, `CausalHistoryFeatureTracker` counts events with timestamp $`t' \in [t - W, t)`$ (strictly $`\lt  t`$) and applies $`\log(1 + \text{count})`$.

#### Scoring Direction
`IsolationForestDetector._score_timestamp_group` returns:

```math
s_{\text{IF}}(x) = -\texttt{clf.score\_samples}(x) \in (0, 1]
```

inverting `scikit-learn`'s sign convention so larger values always indicate more anomalous events.

---

## 4. Verification & Usage Guide

### 4.1 Running the Causality & Contract Test Suite

Run the complete synthetic verification suite from the repository root:

```powershell
python -m pytest tests/test_baselines_causality.py -v
```

The test suite verifies:
1. **Schema & Forbidden-Column Guards:** Rejects `label`, `incident_ids`, `scenario_ids`, `file_tree`, illegal `(relation_id, action_id)` pairs, and tie-break order violations.
2. **No Lookahead (Score-Before-Update):** Heavy perturbations to future timestamp groups $`G_{t_m}, \dots, G_{t_k}`$ leave all scores at timestamps $`t \le t_{m-1}`$ bit-for-bit identical across all detectors.
3. **Simultaneous-Timestamp Independence:** Identical brand-new edges arriving at the same timestamp $`t`$ receive identical pre-update scores, while an event at $`t + 1\text{ s}`$ observes both prior events in state.
4. **Batch-Size Invariance:** Scoring 1 timestamp group at a time produces bit-for-bit identical scores (`atol=1e-12`) to batched scoring across `batch_size` $`\in \{1, 3, 25, 200, 500\}`$ (including oversized timestamp groups).
5. **Frozen-Checkpoint Prefix Replay:** Calling `reset_state()` followed by `update_state(warmup)` and `update_state(train)` after state pollution reproduces exact validation scores without mutating fitted scalers or parameters.
6. **Anomaly Sanity Checks:** Unseen pairs in `EdgeBankDetector`, 50-event single-tick bursts in `MidasRDetector`, and out-of-distribution context/burst outliers in `IsolationForestDetector` rank above normal background traffic.

### 4.2 Standard Pipeline Invocation Pattern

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



## 5. Repair and verification record — 7 November 2026

- Each detector remembers its last committed timestamp. Both `update_state` and `score_and_update` reject calls starting at or before it, before scoring/updating that call. Complete timestamp groups are required; a group split between calls is rejected. Empty calls do not advance state. Input validation rejects duplicate event keys within each call; preparation/runner checks still own complete stream identity and prefix membership.
- `reset_state` clears this guard and history while retaining fitted settings/parameters. Warmup must end strictly before training starts for all three methods. Isolation Forest also records the end-of-training state after its direct training feature pass, so scoring training again requires a reset/replay.
- Independent feature checks compare 4.1 elapsed times, masks and both count windows against Isolation Forest's dynamic tracker. Matched precomputed/dynamic runs produce identical scores. Stored features still require the correct preparation and full eligible replay prefix; runtime guards do not prove that no historical events were omitted. That complete-prefix check belongs to 4.4.
- Formatting/saving preserves nonfinite scores as null scores with `error` status and reasons. Strict eligibility validation rejects these artifacts. Successful rows require null reasons; error rows require null/NaN scores (infinity is rejected). The complete runner still needs failure-summary handling in 4.4.
- Replaced the deprecated pandas calendar accessor with its supported equivalent; calendar feature meaning is unchanged.

**Real-data mechanics check:** used all 39,008 warmup events and the first 1,024 training events to configure/fit small baseline instances, then scored the following 128 training events. This checks execution only, not detection quality or full training performance. All four runs (three methods, with both Isolation Forest feature modes) returned finite scores and identical scores after reset/replay. All elapsed/mask/count feature values agreed across 1,152 training events, and the two Isolation Forest modes returned identical scores. No validation labels or held-out events were read. Aggregate counts, settings and environment are in [verification/issue42_verification.json](../../verification/issue42_verification.json).

**Automated verification:** `python -B -m pytest -q -p no:cacheprovider --basetemp=<temporary directory>` completed with **84 passed**: 41 detector tests, 36 data tests and 7 evaluator tests. The detector checks include all four combinations of state/scoring calls, equal/future warmup rejection, distinct simultaneous events split between calls, reset/replay, 4.1 feature agreement and failure-artifact roundtrip/strict rejection. Documentation links and `git diff --check` also passed. Package versions and local mechanics settings are recorded in the aggregate verification JSON.

**Acceptance:** implementation verification is recorded here; teammate review approval was reported by the project owner on 7 November 2026. The subsequent 4.3/4.4 work and fixed-configuration full-data results are recorded in their reports. M4 is accepted under the owner's revised scope; fair tuning of all three baselines belongs to M6, and cross-machine reproduction belongs to M8.

**4.4 execution follow-up:** frozen Isolation Forest predictions are batched after causal feature construction, and prefix replay uses chronological arrays. Checked training features may be reused for fitting; public scoring constructs elapsed times/masks/counts from live history. The complete suite and actual checkpoint replay checks pass. See [04.4](04-4-Integration-and-Runs.md) for measured runs; no score/model definition changes or real held-out evaluation are claimed.

# Milestone 04 — Global Function & Class Dictionary

**Review note (7 November 2026):** This inventory describes existing code, not completed M4 acceptance. Follow the [current M4 plan](../../Plan/Milestones/04-Pipeline-and-Baselines.md) and agreed M3 rules where older descriptions differ. Expected random-tie calculations are supporting checks; deterministic selections must be primary. Bootstrap tooling belongs to M4, final comparison runs to M6. Optional score-component summaries were removed from the active evaluation path in 4.3, with historical references retained for M5 review.

This document serves as an accessible, high-level reference guide for all Python modules, classes, and functions implemented in **Milestone 04 (Issues 4.2 & 4.3)** across the following directories:
1. [`src/models/`](#1-model-contracts--classical-baselines-srcmodels) — Base contracts, schema validation guards, temporal batching, and baseline anomaly detectors (`EdgeBank`, `MIDAS-R`, `IsolationForest`).
2. [`src/eval/`](#2-evaluation-engine-bootstrap--provenance-srceval) — Ranking metrics, tie-aware daily triage evaluation, moving-block temporal bootstrap, and resource/provenance tracking.
3. [`tests/`](#3-test-fixtures--synthetic-verification-suites-tests) — Synthetic stream generator and causality verification test suites.

---

## Architecture & Data Flow Overview

```
Raw Observed Stream (events_df)
       │
       ▼
[src/models/base.py] ────────► Validates schema, sorts by (time, relation, action, raw_id)
       │                        Partitions stream into complete timestamp groups
       ▼
[Detectors: EdgeBank / MIDAS-R / IsolationForest]
       │
       ├─► Score-Before-Update: Scores simultaneous events using STRICTLY earlier state (H < t)
       └─► State Commit: Updates memory only AFTER all events at timestamp t are scored
       │
       ▼
Predictions Table (predictions_df: event_idx, score, status, error_reason)
       │
       ▼
[src/eval/runner.py] ────────► ResourceTracker measures exact wall-clock phases:
       │                        Training, Replay, Target Inference (ms/1k), and RAM/VRAM
       │                        Verifies 100% 1-to-1 event alignment and finite scores
       ▼
[src/eval/metrics.py] ───────► Ranking Metrics: AP and AUROC (tied scores stay at shared threshold)
       │                        Daily Triage Metrics: SOC review budget (K=50 alerts/day)
       │                        Deterministic primary selections; expected random-tie yield as a supporting check
       │                        Scenario / Incident Recall@K
       ▼
[src/eval/bootstrap.py] ─────► 2,000-Replicate Paired Moving-Block Temporal Bootstrap (7-day blocks)
       │                        Multi-seed aggregation (mean and sample standard deviation)
       ▼
Outputs: `predictions_<model>_<split>_seed<S>.parquet` & `evaluation_<model>_<split>_seed<S>.json`
```

---

## 1. Model Contracts & Classical Baselines (`src/models/`)

### 1.1 `src/models/base.py` — Contracts, Guards, Batching & Parquet I/O

4.2 repair: detector calls must advance strictly beyond the last committed timestamp; reset clears that guard. Formatting/saving retains failure rows by default, while `validate_predictions_table` remains strict for comparison eligibility. See the baseline report for current verification.

#### Functions

* **`assert_no_forbidden_columns(df, *, context="model input")`**
  * **What it does:** Safety guard that ensures labels or incident tags never leak into models. Throws an immediate error if evaluator-only columns (`label`, `incident_ids`, `scenario_ids`) or raw files (`file_tree`) are present.
  * **Inputs:** `df` (DataFrame being passed to a model), `context` (text description of where the check occurred).
  * **Outputs:** None. Raises `ValueError` if forbidden columns are detected.

* **`assert_valid_feature_names(feature_names, *, context="feature matrix")`**
  * **What it does:** Prevents database IDs, row indices, or split names from being accidentally used as predictive features.
  * **Inputs:** `feature_names` (list of column names used as model features), `context` (calling context description).
  * **Outputs:** None. Raises `ValueError` if forbidden features (`event_idx`, `raw_id`, `split`, etc.) are included.

* **`validate_relation_action_pairs(df)`**
  * **What it does:** Verifies that event actions match their relation type. Session events (`0`) only allow `Logon` (`0`) and `Logoff` (`1`); device events (`1`) only allow `Connect` (`2`) and `Disconnect` (`3`).
  * **Inputs:** `df` (DataFrame of events).
  * **Outputs:** None. Raises `ValueError` if an impossible action/relation pair is found.

* **`validate_sort_and_tiebreak_order(df, *, check_unique_keys=True)`**
  * **What it does:** Validates that the event stream is in strict chronological order using the canonical tie-breaker: `(timestamp, relation_id, action_id, raw_id)`. Also checks for duplicate event records.
  * **Inputs:** `df` (DataFrame of events), `check_unique_keys` (whether to check for duplicate relation/raw_id pairs).
  * **Outputs:** None. Raises `ValueError` if rows are out of order or duplicate.

* **`validate_observed_event_dataframe(df, *, context="model input", require_full_schema=False, check_unique_keys=True)`**
  * **What it does:** Master validator that runs all schema checks, forbidden-column checks, relation-action checks, and sort-order checks in one call.
  * **Inputs:** `df` (DataFrame), `context` (string), `require_full_schema` (whether all 10 canonical columns must be present), `check_unique_keys` (boolean).
  * **Outputs:** None. Raises `ValueError` or `TypeError` if any rule is broken.

* **`timestamp_group_boundaries(df)`**
  * **What it does:** Scans the stream and finds the exact start and end positions for groups of events that happened at the exact same second/nanosecond.
  * **Inputs:** `df` (chronologically sorted DataFrame).
  * **Outputs:** A 1D NumPy integer array of index boundary positions `[0, b_1, b_2, ..., N]`.

* **`iter_consecutive_timestamp_groups(df, *, validate=True)`**
  * **What it does:** Generator that yields one group of simultaneous events at a time.
  * **Inputs:** `df` (DataFrame of events), `validate` (whether to run checks first).
  * **Outputs:** Yields consecutive DataFrames, where every event in the yielded slice shares the exact same timestamp.

* **`iter_timestamp_group_batches(df, batch_size=500, *, validate=True)`**
  * **What it does:** Bundles events into computational mini-batches (e.g., ~500 events) for efficiency while **never splitting simultaneous events** across different batches. If a single second has 800 events, it yields an oversized batch of 800 so they stay together.
  * **Inputs:** `df` (DataFrame of events), `batch_size` (target size in events), `validate` (boolean).
  * **Outputs:** Yields mini-batch DataFrames containing whole timestamp groups.

* **`format_predictions_table(events_or_indices, scores, *, status=None, error_reason=None, validate=True, require_all_ok=False)`**
  * **What it does:** Creates the standard prediction table matching protocol specifications (`event_idx`, `score`, `status`, `error_reason`).
  * **Inputs:** `events_or_indices` (event DataFrame or index array), `scores` (array of anomaly scores), optional `status` and `error_reason` lists, `validate` and `require_all_ok` flags.
  * **Outputs:** Standardized Pandas DataFrame ready to be saved as Parquet.

* **`validate_predictions_table(pred_df, *, expected_event_idx=None, require_all_ok=True)`**
  * **What it does:** Verifies that a predictions table has exact columns, no duplicate/null indices, finite scores for successful runs, and matches the expected event count 1-to-1.
  * **Inputs:** `pred_df` (predictions DataFrame), `expected_event_idx` (optional expected index array), `require_all_ok` (whether failed rows trigger an error).
  * **Outputs:** None. Raises `ValueError` if validation fails.

* **`build_predictions_filename(model_name, split, seed)`**
  * **What it does:** Generates the canonical prediction filename string: `predictions_<model>_<split>_seed<S>.parquet`.
  * **Inputs:** `model_name` (e.g. `"iforest"`), `split` (e.g. `"val"`), `seed` (e.g. `42`).
  * **Outputs:** String filename.

* **`save_predictions_parquet(pred_df, output_path, *, expected_event_idx=None, require_all_ok=False)`**
  * **What it does:** Validates a predictions DataFrame and writes it to disk in Apache Parquet format.
  * **Inputs:** `pred_df` (DataFrame), `output_path` (file path), optional validation arguments.
  * **Outputs:** `Path` object pointing to the written file.

---

#### Classes

* **`StreamAnomalyDetector(ABC)`**
  * **What it does:** The abstract foundation for all anomaly detectors in the project. It enforces the **causal score-then-update loop**: when given a batch of events, it groups them by timestamp, computes scores using *strictly prior history*, and only updates internal memory *after* all simultaneous events are scored.
  * **Core Methods:**
    * `fit(train, *, warmup=None, selection_hook=None)`: Fits preprocessing/parameters on training data.
    * `reset_state()`: Clears dynamic streaming memory while keeping fitted parameters intact.
    * `_score_timestamp_group(timestamp_group)`: Internal method scoring simultaneous events without altering memory.
    * `_update_timestamp_group(timestamp_group)`: Internal method committing simultaneous events into memory.
    * `update_state(timestamp_group)`: Replays past history into memory without making predictions or tuning parameters.
    * `score_and_update(batch)`: Public entry point that scores a batch group-by-group and updates memory causally. Returns an array of anomaly scores.

---

### 1.2 `src/models/edgebank.py` — Tier 1 Memory Heuristic

#### Classes

* **`EdgeBankDetector(StreamAnomalyDetector)`**
  * **What it does:** A fast memory-based baseline (Poštuvan et al., 2024). It remembers user-computer pairs seen in the past. If a user connects to a computer they have never interacted with before, it flags it with an anomaly score of `1.0`; if they have interacted before, the score is `0.0`.
  * **Inputs:**
    * `mode`: Memory retention policy (`"infinite"` keeps everything forever; `"windowed"` forgets interactions older than `window_seconds`).
    * `window_seconds`: Memory window duration in seconds (default: 7 days = 604,800s).
    * `window_span_fraction`: Automatic window size as a fraction of training span (default: 0.10).
    * `scoring`: Score formula (`"binary"` gives `1.0`/`0.0`; `"inverse_count"` gives `1 / (1 + count)`).
    * `key_mode`: Edge representation (`"directed_pair"` tracks `(user, computer)`; `"typed_pair"` also tracks relation).
  * **Methods:**
    * `fit(train, *, warmup=None, selection_hook=None)`: Initializes window limits from training data timestamps.
    * `effective_window_seconds()`: Returns active memory window in seconds.
    * `reset_state()`: Wipes remembered edge history.
    * `_extract_keys(df)`: Converts DataFrame rows into hashable `(user, computer)` integer tuples.
    * `_active_prior_count(key, current_ts_ns)`: Returns how many times an edge occurred in the valid historical window strictly before `current_ts_ns`.
    * `_score_timestamp_group(timestamp_group)`: Scores events in a group using past edge memory.
    * `_update_timestamp_group(timestamp_group)`: Adds group events to remembered edge memory.

---

### 1.3 `src/models/iforest.py` — Tier 3 Tabular Baseline & Feature Tracker

#### Classes

* **`CausalHistoryFeatureTracker`**
  * **What it does:** Dynamically tracks strictly earlier activity counts and elapsed times without lookahead bias. Tracks user, computer, and user-computer pair activity across session and device relations.
  * **Inputs:** `rolling_windows_seconds` (time window lengths, e.g. 1 hour = 3,600s and 24 hours = 86,400s).
  * **Methods:**
    * `reset()`: Clears all historical timestamps and count deques.
    * `_count_in_window(win_idx, rel, scope, key, current_ts_ns)`: Counts how many events occurred in the past window $`[t - W, t)`$ strictly before current time $`t`$.
    * `_append_to_window(win_idx, rel, scope, key, current_ts_ns)`: Appends an observed event timestamp to rolling window deques.
    * `extract_group_history_features(group)`: Computes the 6 elapsed-time features, 6 availability masks, and rolling activity counts for a timestamp group using only strictly prior history.
    * `update_group(group)`: Commits the group's events into the historical tracking queues.

* **`IsolationForestDetector(StreamAnomalyDetector)`**
  * **What it does:** Non-graph tabular machine learning baseline. Combines categorical encodings, cyclical time-of-day/day-of-week angles, availability masks, and log-transformed history counts into a feature vector and trains an ensemble of isolation trees (`scikit-learn`). Inverts tree depth so higher scores mean more anomalous.
  * **Inputs:** `n_estimators` (number of trees), `max_samples`, `contamination`, `rolling_windows_seconds`, `categorical_encoding` (`"one_hot"` or `"frequency"`), `missing_elapsed_strategy`, `seed`.
  * **Methods:**
    * `fit(train, *, warmup=None, selection_hook=None)`: Precomputes features on warmup + train, fits categorical encoders and standard scalers on train only, and fits the Isolation Forest model.
    * `reset_state()`: Resets the dynamic history feature tracker for replay.
    * `_extract_calendar_features(timestamps)`: Converts timestamps into sine/cosine cyclical time features (hour of day, day of week, weekend indicator).
    * `_collect_causal_raw_blocks(df)`: Collects raw static, calendar, and causal history blocks.
    * `_transform_blocks(...)`: Applies train-fitted encoders and standard scalers to build the final numeric matrix.
    * `_score_timestamp_group(timestamp_group)`: Extracts causal features from prior history, scales them, and computes isolation anomaly scores.
    * `_update_timestamp_group(timestamp_group)`: Advances the history feature tracker.

---

### 1.4 `src/models/midas.py` — Tier 2 Streaming Sketch Burst Detector

#### Classes

* **`_CountMinSketch`**
  * **What it does:** A compact, probabilistic 2D array (Count-Min Sketch) that tracks frequency counts of users, computers, and edges using Carter-Wegman universal hashing.
  * **Inputs:** `num_rows` (number of hash functions), `num_buckets` (table width), `arity` (1 for single nodes, 2 for edges), `rng` (random number generator).
  * **Methods:**
    * `clear()`: Sets all sketch table cells to zero.
    * `scale(factor)`: Multiplies all sketch counters by a decay factor.
    * `_buckets_1d(keys)` / `_buckets_2d(u, v)`: Computes hash table bucket indices for node IDs or edge pairs.
    * `query_1d(keys)` / `query_2d(u, v)`: Returns the estimated historical count for nodes or edges.
    * `add_1d(keys, count)` / `add_2d(u, v, count)`: Increments bucket counts for nodes or edges.

* **`MidasRDetector(StreamAnomalyDetector)`**
  * **What it does:** Streaming graph burst detector adapted from Bhatia et al. (AAAI 2020). Divides time into discrete ticks (e.g., 60 seconds). It tracks both cumulative total counts and decayed current-tick counts using sketches. Sudden spikes in activity relative to historical rates produce large chi-squared anomaly scores.
  * **Inputs:** `tick_width_seconds` (time tick width, default 60s), `decay_factor` (exponential decay $`\alpha`$, default 0.5), `num_rows`, `num_buckets`, `use_log1p`, `seed`.
  * **Methods:**
    * `fit(train, *, warmup=None, selection_hook=None)`: Establishes stream start time and configures sketches.
    * `reset_state()`: Clears all sketches and resets time ticks.
    * `_compute_tick_and_decay(timestamp_ns)`: Calculates the current integer tick index and decay steps.
    * `_score_timestamp_group(timestamp_group)`: Computes chi-squared burst scores against prior tick history without modifying sketches. Simultaneous identical edges receive identical scores.
    * `_update_timestamp_group(timestamp_group)`: Applies exponential decay to current-tick sketches if advancing in time, and increments counts.

#### Functions

* **`_midas_chi_squared(a, s, t)`**
  * **What it does:** Calculates the two-bucket chi-squared statistic comparing current-tick count $`a`$ against expected rate $`s / t`$. Only triggers when $`a > s / t`$ (positive burst).
  * **Inputs:** `a` (current tick count array), `s` (total cumulative count array), `t` (integer tick index).
  * **Outputs:** 1D array of chi-squared scores.

---

## 2. Evaluation Engine, Bootstrap & Provenance (`src/eval/`)

### 2.1 `src/eval/metrics.py` — Ranking & Daily SOC Triage Metrics

#### Ranking & Parsing Functions

* **`resolve_score_series(df)`**
  * **What it does:** Extracts the anomaly score column, accepting either `score` or `score_total`.
  * **Inputs:** `df` (DataFrame).
  * **Outputs:** Pandas Series of float scores.

* **`derive_calendar_days(timestamps)`**
  * **What it does:** Converts timestamps (whether `datetime64`, timezone-aware, or UNIX integer epoch seconds) into clean UTC calendar date strings formatted as `YYYY-MM-DD`.
  * **Inputs:** `timestamps` (Series or array of timestamps).
  * **Outputs:** 1D NumPy array of string dates `["2010-01-02", ...]`.

* **`_parse_membership_cell(val)`**
  * **What it does:** Helper that safely parses scenario or incident ID cells, whether stored as integers (`1`), strings (`"SCEN_1"`), lists (`["A", "B"]`), or delimited text (`"A, B"`). Filters out background indicators (`-1`, `0`, `null`).
  * **Inputs:** Single cell value `val`.
  * **Outputs:** Clean list of active string IDs.

* **`extract_entity_memberships(df, preferred_columns=(...))`**
  * **What it does:** Extracts per-event scenario or incident memberships across the dataset.
  * **Inputs:** `df` (DataFrame), `preferred_columns` (priority list of column names).
  * **Outputs:** Tuple of `(list of ID lists per row, name of resolved column)`.

* **`_compute_binary_slice_ranking_metrics(labels, scores)`**
  * **What it does:** Internal helper calculating Average Precision (AP) and Area Under the ROC Curve (AUROC) for a single slice of data. Enforces undefined guards: returns `None` (JSON `null`) with an explicit reason if a slice has 0 events or 0 positive labels.
  * **Inputs:** `labels` (binary 0/1 array), `scores` (float score array).
  * **Outputs:** Dictionary containing AP, AUROC, counts, and status reasons.

* **`compute_ranking_metrics(df)`**
  * **What it does:** Computes threshold-free ranking metrics across the full evaluation set (`overall`) and separately for session events (`relation_id == 0`) and device events (`relation_id == 1`).
  * **Inputs:** `df` (DataFrame containing `label`, `score`, and optionally `relation_id`).
  * **Outputs:** Dictionary containing `ap_overall`, `ap_session`, `ap_device`, `auroc_overall`, `auroc_session`, `auroc_device`, and detailed status records.

---

#### Daily SOC Triage & Hypergeometric Tie-Breaking Functions

* **`_hypergeometric_miss_probability(n_equal, m_scenario_equal, r_slots)`**
  * **What it does:** Calculates the exact probability that an analyst selecting $`r`$ alerts at random from $`n_{=}`$ tied items completely misses a specific incident that has $`m`$ items in that tied pool. Uses hypergeometric sampling without replacement:

    ```math
    P(\text{miss}) = \frac{\binom{n_{=} - m}{r}}{\binom{n_{=}}{r}} = \prod_{j=0}^{r-1} \frac{n_{=} - m - j}{n_{=} - j}
    ```

  * **Inputs:** `n_equal` (total tied events), `m_scenario_equal` (incident events tied), `r_slots` (available slots).
  * **Outputs:** Float probability between 0.0 and 1.0.

* **`_evaluate_single_day_at_k(scores_d, labels_d, event_idx_d, relation_d, budget_k)`**
  * **What it does:** Evaluates a single calendar day under review budget $`k_d = \min(K, N_d)`$.
    * **Hypergeometric Tie-Breaking:** If multiple events tie exactly at the cutoff rank, instead of arbitrarily picking morning events over afternoon events, it calculates the **exact mathematical expected true positives**:

      ```math
      \mathbb{E}[\text{TP}] = p_{>} + r \cdot \frac{p_{=}}{n_{=}}
      ```

    * Also computes deterministic metrics sorted by `(-score, +event_idx)` for side-by-side comparison.
  * **Inputs:** Daily arrays of scores, labels, event indices, relation IDs, and integer budget `budget_k`.
  * **Outputs:** Dictionary of daily triage statistics (expected TP, expected FP, precision, recall, tied event counts, relation breakdown).

* **`_compute_entity_recall_from_day_results(day_order, day_row_indices, day_eval_results, labels_all, memberships)`**
  * **What it does:** Calculates **Scenario / Incident Recall@K**: the fraction of multi-event attacks that had at least one constituent event selected in daily triage.
  * **Inputs:** Timeline structure, daily triage results, labels, and entity membership lists.
  * **Outputs:** Dictionary containing average detection probability and per-incident probabilities.

* **`compute_daily_triage_metrics_for_k(df, budget_k=50, ...)`**
  * **What it does:** Computes full daily triage performance across the entire evaluation timeline for a specific daily budget $`K`$:
    1. `macro_precision_at_k_all_days`: Mean precision across all days with events (peaceful days contribute 0.0).
    2. `macro_precision_at_k_positive_days`: Mean precision strictly on days containing attacks (avoids dilution).
    3. `micro_precision_at_k`: Overall alert yield ($`\sum \text{TP} / \sum k_d`$).
    4. `macro_recall_at_k_positive_days` and `micro_recall_at_k`: Event-level detection rates.
    5. `mean_false_alarms_peaceful_days`: Average false alarms on days with zero attacks.
    6. `scenario_recall_at_k`: Fraction of attack scenarios detected.
  * **Inputs:** `df` (DataFrame), `budget_k` (integer, e.g. 50), optional calendar range parameters.
  * **Outputs:** Comprehensive triage summary dictionary.

* **`compute_daily_triage_metrics(df, *, budgets=(20, 50, 100), primary_k=50, ...)`**
  * **What it does:** Top-level triage evaluation evaluating multiple daily alert budgets ($`K \in \{20, 50, 100\}`$), setting $`K=50`$ as the primary headline figure.
  * **Inputs:** `df` (DataFrame), `budgets` (list of integers), `primary_k` (headline budget).
  * **Outputs:** Complete evaluation dictionary containing results for all budgets and top-level aliases for $`K=50`$.

The optional score-component helper and result field were removed in the 4.3 repair. Historical reference: `75e8485:src/eval/metrics.py` (`summarize_decomposed_scores`). M5 may reconsider diagnostics only with justification under M3.

---

4.4 adds `validate_replay` (whole-prefix preflight) and the `src/eval/experiments.py` development entry point. Loader frames carry manifest/dataset identity; production calls propagate the actual manifest, preserve runtime failures and save checkpoints/results. See [04.4](04-4-Integration-and-Runs.md) for the fixed plan and completion evidence.

### 2.2 `src/eval/bootstrap.py` — Temporal Block Bootstrap & Multi-Seed Summary

#### Functions

* **`_shared_threshold_ap_and_auroc(y_true, y_score)`**
  * **What it does:** Ultra-fast, vectorized calculation of exact shared-threshold AP and AUROC for bootstrap replicates.
  * **Inputs:** `y_true` (1D binary label array), `y_score` (1D float score array).
  * **Outputs:** Tuple of `(ap, auroc)`.

* **`_extract_scalar_metric(eval_dict, metric_name)`**
  * **What it does:** Navigates standard evaluation dictionaries to retrieve a specific metric value.
  * **Inputs:** `eval_dict` (evaluation dictionary), `metric_name` (string).
  * **Outputs:** Float value or `None`.

* **`summarize_multi_seed_runs(seed_evaluations, *, metric_names=None, is_deterministic_model=False)`**
  * **What it does:** Aggregates evaluation results across multiple random seeds (e.g. seeds 42, 43, 44). Computes per-seed values, the mean, and sample standard deviation (`ddof=1`). **Never averages raw event scores into an unplanned ensemble.**
  * **Inputs:** `seed_evaluations` (mapping of seed ID to evaluation dict), optional metric names, deterministic flag.
  * **Outputs:** Summary dictionary with means, standard deviations, and min/max per metric.

* **`_normalize_seed_predictions(preds, *, arg_name)`**
  * **What it does:** Normalizes single DataFrame or multi-seed prediction dictionaries into a consistent `seed -> DataFrame` structure.
  * **Inputs:** `preds` (DataFrame, dict, or list), `arg_name` (string name for errors).
  * **Outputs:** Dictionary mapping seed keys to DataFrames.

* **`_prepare_canonical_annotation_frame(annotations_df, events_df=None)`**
  * **What it does:** Merges event annotations and calendar dates into a clean reference frame sorted by `event_idx`.
  * **Inputs:** `annotations_df` (annotations table), optional `events_df` (event table).
  * **Outputs:** Clean aligned DataFrame.

* **`_precompute_seed_day_stats(...)`**
  * **What it does:** Precomputes per-day true positives, false positives, precision, recall, and score slices for a single model run. This optimization allows bootstrap resampling to run in milliseconds.
  * **Inputs:** Predictions, canonical annotations, ordered days, row index mappings, budget $`K`$, seed key.
  * **Outputs:** `_PrecomputedSeedDayStats` object.

* **`run_paired_block_bootstrap(predictions_model_a, predictions_model_b, annotations_df, ...)`**
  * **What it does:** Computes 95% confidence intervals for the performance difference between Model A and Model B ($`\Delta M = M_A - M_B`$) using **2,000 paired moving-block bootstrap replicates**:
    1. Partitions time into blocks of $`L`$ consecutive calendar days (default $`L=7`$).
    2. Resamples blocks with replacement to assemble a full synthetic timeline.
    3. Evaluates both models on the **exact same resampled day sequence**.
    4. Recomputes pooled AP over concatenated events and treats repeated days as separate triage days.
    5. **Strict No-Redraw Rule:** If a replicate has 0 attack events, it is flagged as undefined rather than redrawn. If fewer than 95% of replicates are valid, flags `interval_reliable = False`.
  * **Inputs:** Predictions for Model A and B, annotations, `n_replicates=2000`, `block_length_days=7`, `seed=42`, `budget_k=50`.
  * **Outputs:** Dictionary containing 95% confidence intervals `[lower, upper]`, bootstrap mean, standard error, observed difference, and reliability diagnostics.

* **`run_bootstrap_with_sensitivity(...)`**
  * **What it does:** Runs the primary 7-day moving-block bootstrap and 1-day and 14-day sensitivity checks to inspect dependence on block size; agreement is not guaranteed.
  * **Inputs:** Same as paired bootstrap, with `primary_block_days=7` and `sensitivity_block_days=(1, 14)`.
  * **Outputs:** Dictionary containing primary 7-day results and sensitivity comparisons.

#### Classes

* **`_PrecomputedSeedDayStats`**
  * **What it does:** Internal dataclass storing precomputed daily metric statistics and score arrays for a single seed run.

---

### 2.3 `src/eval/runner.py` — Provenance, Resource Tracking & Evaluator Harness

#### Provenance & Environment Helpers

* **`get_git_commit_hash(repo_dir=None)`**
  * **What it does:** Retrieves the current Git commit SHA-1 hash via `git rev-parse HEAD` for experiment provenance. Returns `"unknown"` if outside a git repository.
  * **Inputs:** Optional `repo_dir` path.
  * **Outputs:** String commit hash.

* **`compute_file_sha256(path)`**
  * **What it does:** Computes the SHA-256 cryptographic checksum of a file on disk.
  * **Inputs:** `path` (file path).
  * **Outputs:** Hex digest string.

* **`compute_dataframe_checksum(df)`**
  * **What it does:** Computes a deterministic SHA-256 checksum representing a DataFrame's columns, datatypes, and exact data content.
  * **Inputs:** `df` (DataFrame).
  * **Outputs:** Hex digest string.

* **`collect_environment_metadata(*, batch_size=500, precision_mode="float64", ...)`**
  * **What it does:** Gathers execution environment details: Python version, OS platform, CPU model/cores, NumPy/Pandas/Scikit-Learn/PyTorch versions, and GPU device name.
  * **Inputs:** Configuration parameters.
  * **Outputs:** Dictionary of environment metadata.

* **`_sync_accelerator_if_needed()`**
  * **What it does:** Calls `torch.cuda.synchronize()` before and after timing measurements if CUDA is active to ensure GPU benchmarks are exact.
  * **Inputs:** None.
  * **Outputs:** None.

* **`_current_process_rss_mb()`**
  * **What it does:** Measures the current resident memory (RAM) used by the Python process in decimal megabytes ($`10^6`$ bytes) using `psutil` or `tracemalloc`.
  * **Inputs:** None.
  * **Outputs:** Float memory in MB.

* **`_current_vram_mb()`**
  * **What it does:** Measures peak GPU memory allocated and reserved in decimal megabytes.
  * **Inputs:** None.
  * **Outputs:** Tuple of `(allocated_mb, reserved_mb)`.

---

#### Classes

* **`ResourceTracker`**
  * **What it does:** Comprehensive context manager and timing harness. It isolates and tracks wall-clock time and peak memory across 4 distinct phases:
    1. **Training Phase (`measure_training`):** Parameter optimization seconds per epoch.
    2. **Prefix Replay Phase (`measure_prefix_replay`):** Time taken to reconstruct historical state on warmup and train partitions under a frozen checkpoint.
    3. **Validation Phase (`measure_validation`):** Scoring time on validation data.
    4. **Target Inference Phase (`measure_target_inference`):** Measures pure causal inference time and computes **`infer_ms_per_1k`** (milliseconds per 1,000 events) **strictly excluding disk I/O, model loading, and metric calculation** (tracked separately in `measure_io_or_eval`).
  * **Inputs:** `train_applicable` (boolean), `batch_size`, `precision_mode`.
  * **Methods:**
    * `sample_memory(stage)`: Records peak RAM and VRAM usage.
    * `infer_ms_per_1k`: Property returning amortized inference speed per 1,000 events.
    * `measure_training(num_epochs, applicable)`: Context manager timing model fitting.
    * `measure_prefix_replay()`: Context manager timing prefix replay.
    * `measure_validation()`: Context manager timing validation scoring.
    * `measure_target_inference(num_events, ...)`: Context manager timing pure inference.
    * `measure_io_or_eval()`: Context manager timing excluded file I/O and metric computation.
    * `to_dict()`: Generates the standard `resources` dictionary matching protocol schema.

---

#### Evaluation Execution & JSON Serialization Functions

* **`compute_history_coverage(df)`**
  * **What it does:** Calculates historical context availability across the stream using the 6 `has_prior_*` masks (e.g. percentage of events with prior user session history, prior device history, or cross-relation history).
  * **Inputs:** `df` (DataFrame).
  * **Outputs:** Dictionary of coverage counts and percentages.

* **`sanitize_for_json(obj)`**
  * **What it does:** Recursively converts NumPy integers/floats/arrays to native Python types and turns `NaN` or `Inf` into `None` so data can be safely saved as JSON.
  * **Inputs:** Arbitrary Python object, dictionary, or list.
  * **Outputs:** Clean JSON-serializable Python structure.

* **`build_evaluation_filename(model_name, split, seed)`**
  * **What it does:** Generates the standard evaluation summary filename: `evaluation_<model>_<split>_seed<S>.json`.
  * **Inputs:** `model_name`, `split`, `seed`.
  * **Outputs:** Filename string.

* **`save_evaluation_json(evaluation_dict, output_path)`**
  * **What it does:** Writes the evaluation summary to disk enforcing strict RFC 8259 compliance (`allow_nan=False`).
  * **Inputs:** `evaluation_dict` (dictionary), `output_path` (file path).
  * **Outputs:** `Path` object to written JSON file.

* **`_build_undefined_metrics_skeleton(reason, budgets, primary_k)`**
  * **What it does:** Generates an evaluation dictionary filled with `None` values and an explicit error reason when a model run fails completeness checks.
  * **Inputs:** `reason` string, list of budgets, primary budget integer.
  * **Outputs:** Dictionary matching the standard metrics schema.

* **`evaluate_predictions(predictions_df, annotations_df, events_df=None, ...)`**
  * **What it does:** The primary evaluation engine. Joins model predictions with ground-truth labels and event context. Enforces strict completeness:
    * Verifies 100% 1-to-1 event index matching (no missing or extra rows).
    * Checks that every row has `status == "ok"` and a finite anomaly score.
    * Computes ranking metrics, daily SOC triage metrics, scenario recall, and history coverage.
    * If `strict=True`, raises an error on failure; if `strict=False`, marks the run as invalid without crashing.
  * **Inputs:** `predictions_df`, `annotations_df`, optional `events_df`, metadata parameters (`model_name`, `split`, `seed`), `strict` flag, and optional output JSON path.
  * **Outputs:** Full evaluation dictionary matching protocol specification.

* **`run_detector_evaluation(detector, *, train_df, target_df, annotations_df, warmup_df=None, ...)`**
  * **What it does:** End-to-end orchestration pipeline. Takes any detector and executes the complete causal lifecycle:
    1. Fits the detector on `train_df` (timing with `ResourceTracker`).
    2. Resets dynamic memory and replays `warmup_df` and `train_df` without parameter optimization.
    3. Scores `target_df` in causal timestamp-group batches, tracking pure inference time.
    4. Formats predictions, evaluates metrics, and saves both Parquet predictions and JSON summaries.
  * **Inputs:** Detector instance, dataset splits, annotations, metadata, batch size, and output directory.
  * **Outputs:** Tuple of `(predictions_df, evaluation_dict, tracker)`.

---

## 3. Test Fixtures & Synthetic Verification Suites (`tests/`)

### 3.1 `tests/fixtures/synthetic_stream.py` — Deterministic Event Generator

#### Classes

* **`SyntheticStreamBundle`**
  * **What it does:** A dataclass container holding the canonical observed-event table (`events`) and evaluator-only annotation table (`annotations`), providing convenient properties for `.warmup`, `.train`, `.val`, and `.test` partitions.

#### Functions

* **`compute_causal_elapsed_features(df)`**
  * **What it does:** Precomputes the 6 scoped elapsed-time features (`elapsed_user_session_seconds`, etc.) and 6 availability masks (`has_prior_user_session`, etc.) strictly using past events ($`t' \lt  t`$). Simultaneous events never provide elapsed-time history for one another.
  * **Inputs:** `df` (DataFrame sorted chronologically).
  * **Outputs:** DataFrame with all 12 elapsed and mask columns added.

* **`generate_synthetic_stream(*, num_events=800, seed=2026)`**
  * **What it does:** Generates a deterministic, fully compliant synthetic event stream covering all four actions (`Logon`, `Logoff`, `Connect`, `Disconnect`), both relation families, cold-start entities, simultaneous timestamp groups, and multi-event attack scenarios.
  * **Inputs:** `num_events` (approximate event count), `seed` (random seed).
  * **Outputs:** `SyntheticStreamBundle` containing canonical event and annotation tables.

---

### 3.2 `tests/test_baselines_causality.py` — Model Causality & Contract Tests

#### Test Functions & Fixtures

* **`synthetic_bundle()`**
  * **What it does:** Pytest fixture providing a fresh 600-event synthetic stream bundle.
* **`_make_all_detectors(train_df, warmup_df)`**
  * **What it does:** Helper that initializes and fits instances of `EdgeBankDetector`, `MidasRDetector`, and `IsolationForestDetector`.
* **`test_synthetic_stream_fixture_completeness(synthetic_bundle)`**
  * **What it does:** Verifies that the synthetic stream correctly partitions warmup, train, val, and test splits without splitting simultaneous events.
* **`test_forbidden_columns_guard_raises_across_all_detectors(synthetic_bundle, forbidden_col)`**
  * **What it does:** Parameterized test verifying that passing `label`, `incident_ids`, `scenario_ids`, or `file_tree` to any detector method raises a `ValueError`.
* **`test_schema_sort_and_relation_action_validation_guards(synthetic_bundle)`**
  * **What it does:** Verifies that invalid actions (e.g. Disconnect on a Session) or out-of-order timestamps trigger validation errors.
* **`test_predictions_artifact_formatting_and_parquet_io(synthetic_bundle, tmp_path)`**
  * **What it does:** Tests predictions table formatting, index validation, and Parquet serialization.
* **`test_strict_score_before_update_no_future_leakage(synthetic_bundle)`**
  * **What it does:** Core causality test. Perturbs future events and proves that past event scores remain bit-for-bit identical across all detectors.
* **`test_simultaneous_timestamp_independence_and_subsequent_visibility(synthetic_bundle)`**
  * **What it does:** Proves that simultaneous events at timestamp $`t`$ do not see each other in memory, while an event at $`t + 1\text{s}`$ sees both.
* **`test_batch_size_invariance_across_all_detectors(synthetic_bundle, batch_size)`**
  * **What it does:** Proves that scoring in batches of 1, 3, 25, 200, or 500 produces bit-for-bit identical anomaly scores to machine precision (`atol=1e-12`).
* **`test_frozen_checkpoint_prefix_replay_determinism(synthetic_bundle)`**
  * **What it does:** Proves that resetting state and replaying warmup + train reconstructs exact validation scores without parameter drift.
* **`test_sanity_edgebank_infinite_and_windowed_behavior(synthetic_bundle)`**
  * **What it does:** Sanity test verifying EdgeBank scores unseen pairs as `1.0` and seen pairs as `0.0`.
* **`test_sanity_midas_r_burst_detection(synthetic_bundle)`**
  * **What it does:** Sanity test verifying MIDAS-R flags sudden edge bursts with high anomaly scores.
* **`test_sanity_isolation_forest_outlier_ranking(synthetic_bundle)`**
  * **What it does:** Sanity test verifying Isolation Forest assigns higher anomaly scores to extreme outliers than normal background traffic.

---

### 3.3 `tests/test_evaluator_synthetic.py` — Evaluator Verification Suite

#### Test Functions

* **`test_ranking_metrics_exact_analytical_and_shared_threshold_ties()`**
  * **What it does:** Verifies pooled and per-relation AP and AUROC against exact hand-calculated fractions to machine precision (`atol=1e-12`). Verifies that permuting the row order of tied events changes scores by `0.0` (`atol=1e-15`).
* **`test_undefined_slices_handled_without_crash_or_nan()`**
  * **What it does:** Tests slices with 0 positive labels, 0 negative labels, and 0 events. Verifies that metrics return `None` (JSON `null`) with explicit reasons (`"no_positive_labels"`, etc.) and serialize cleanly under RFC 8259 rules.
* **`test_hypergeometric_tie_breaking_at_rank_k_vs_row_order_bias()`**
  * **What it does:** Checks deterministic primary selections against event order and separately checks expected random-tie sensitivity against analytical values, including partial boundary ties.
* **`test_peaceful_days_empty_days_and_small_days_triage()`**
  * **What it does:** Verifies daily triage metrics across days with attacks, peaceful days (0 attacks), small days (fewer events than budget $`K`$), and empty days (0 events) against hand-calculated values.
* **`test_scenario_incident_level_recall_at_k_exact_and_tied()`**
  * **What it does:** Tests Scenario Recall@K across scenarios strictly above the cutoff, strictly below the cutoff, and tied across the boundary.
* **`test_paired_moving_block_bootstrap_determinism_and_reliability_guard()`**
  * **What it does:** Tests 2,000-replicate paired moving-block bootstrap: proves exact reproducibility with fixed seed, self-comparison $`0.0`$ identity, and verifies that sparse attacks flag `interval_reliable = False` without redrawing undefined replicates.
* **`test_runner_validation_guards_and_end_to_end_synthetic_fixture(tmp_path)`**
  * **What it does:** Tests `ResourceTracker`, prediction validation, failure guards, and runs end-to-end evaluation across `EdgeBankDetector`, `MidasRDetector`, and `IsolationForestDetector`, verifying output Parquet and JSON files.

---

## 4. Quick Component Lookup Table

| Component Name | File | Primary Responsibility |
| :--- | :--- | :--- |
| `StreamAnomalyDetector` | `src/models/base.py` | Abstract base class enforcing causal score-then-update loop. |
| `iter_timestamp_group_batches` | `src/models/base.py` | Mini-batch generator preserving intact simultaneous timestamp groups. |
| `format_predictions_table` | `src/models/base.py` | Formats and validates standardized prediction Parquet schema. |
| `EdgeBankDetector` | `src/models/edgebank.py` | Tier 1 memory heuristic tracking previously observed user-computer edges. |
| `_CountMinSketch` | `src/models/midas.py` | Universal-hash Count-Min Sketch supporting node and edge frequency tracking. |
| `MidasRDetector` | `src/models/midas.py` | Tier 2 streaming relational sketch burst anomaly detector. |
| `CausalHistoryFeatureTracker` | `src/models/iforest.py` | Causal rolling-window and elapsed-time feature extractor. |
| `IsolationForestDetector` | `src/models/iforest.py` | Tier 3 tabular ML baseline combining history counts with isolation trees. |
| `compute_ranking_metrics` | `src/eval/metrics.py` | Threshold-free ranking metrics (overall and per-relation AP and AUROC). |
| `compute_daily_triage_metrics` | `src/eval/metrics.py` | Daily SOC triage metrics ($`K \in \{20, 50, 100\}`$) with hypergeometric expectation. |
| `_hypergeometric_miss_probability` | `src/eval/metrics.py` | Exact sampling-without-replacement miss probability for tied boundary events. |
| `summarize_multi_seed_runs` | `src/eval/bootstrap.py` | Multi-seed aggregator reporting mean and sample standard deviation (`ddof=1`). |
| `run_paired_block_bootstrap` | `src/eval/bootstrap.py` | 2,000-replicate paired moving-block bootstrap over calendar days (7d block length). |
| `ResourceTracker` | `src/eval/runner.py` | Timing context manager tracking training, replay, inference (`ms/1k`), and RAM/VRAM. |
| `evaluate_predictions` | `src/eval/runner.py` | Prediction validator, ground-truth joiner, and metric computation engine. |
| `run_detector_evaluation` | `src/eval/runner.py` | End-to-end execution pipeline (fit $`\to`$ replay $`\to`$ causal score $`\to`$ evaluate $`\to`$ save). |
| `generate_synthetic_stream` | `tests/fixtures/synthetic_stream.py` | Deterministic synthetic event stream generator for verification and testing. |


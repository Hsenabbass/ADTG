# 06.1A — Independent Comparison Preparation and Evaluation Readiness Specification

**Status:** Implemented & Verified on Synthetic Fixtures (M5 Dependencies Provisional) | **Milestone:** 06 — Controlled Evaluation  
**Task:** 6.1A (Independent Comparison Preparation) | **Date:** 2026-11-07  
**Protocol Baseline:** `03-Main-2026-11-04` ([`docs/milestones/03-Study-Design.md`](../milestones/03-Study-Design.md))  
**M4 Code & Data Provenance Baseline:** Commit `732740692d6310f911450e26c2eabe3142c7fc43` (`7327406`), Split Manifest SHA-256 `373220e61f7ca69fa6e4568638686e8278826d4890e3b02f48eea1c48ee5e592` ([`verification/issue41_verification.json`](../../verification/issue41_verification.json), [`verification/issue44_verification.json`](../../verification/issue44_verification.json))  
**Implementation Module:** [`src/eval/comparison_readiness.py`](../../src/eval/comparison_readiness.py) | **Unit Tests:** [`tests/test_comparison_readiness.py`](../../tests/test_comparison_readiness.py)

---

## Executive Summary & Scope Guardrails

Task **6.1A (Independent Comparison Preparation)** establishes the formal comparison framework, bounded classical baseline tuning spaces, cumulative trial-budget ledger, deterministic-to-stochastic statistical alignment rules, and pre-test freeze/reproduction schemas for Milestone 06 (`Controlled Evaluation`) using our completed Milestone 03 study design and Milestone 04 canonical pipeline and baseline codebase—without waiting for Milestone 05 neural model training to finish.

### Strict Operational Guardrails Enforced in 6.1A

1. **Zero Real Held-Out Test Data Access:** Neither `holdout/full/events/test.parquet` nor `holdout/full/annotations/test.parquet` is loaded, inspected, or scored in 6.1A. All code and contract checks run strictly on small deterministic synthetic streams ([`tests/fixtures/synthetic_stream.py`](../../tests/fixtures/synthetic_stream.py)) and saved Milestone 04 development provenance records.
2. **Preservation of Milestone 04 Full-Dataset Baseline Evidence:** Milestone 04 recorded 11 development worker runs (3 zero-positive pilot checks + 7 full-validation baseline runs across seeds `42, 43, 44` + 1 deterministic EdgeBank repeat check) verified in [`verification/issue44_verification.json`](../../verification/issue44_verification.json). Task 6.1A audits and logs those fixed-setting runs as **Trial 0** in the cumulative trial ledger without re-running full CERT data.
3. **Backward Compatibility of `src/eval/experiments.py`:** Milestone 04's fixed classical development plan in [`src/eval/experiments.py`](../../src/eval/experiments.py) remains untouched and backward-compatible. All new configuration canonicalization, candidate grid expansion, trial ledger, seed-broadcast alignment, and freeze verification utilities are modularly implemented alongside it in [`src/eval/comparison_readiness.py`](../../src/eval/comparison_readiness.py).
4. **No Model Selection or Winner Claims in 6.1A:** No hyperparameter search on real data and no benchmark winner selection occurs in 6.1A. All Milestone 05 specifics—actual learned CTDG history lookback horizon $H_{\max}$, neural checkpoints, measured GPU/CPU neural training/inference caps, and learned hyperparameter grids—are explicitly marked **`PROVISIONAL_M5`** until Milestone 05 completes.

---

## 1. Baseline Configuration Inventory & Bounded Candidate Search Dimensions (Requirement 1)

Milestone 04 verified end-to-end execution, causality, and resource costs using a single fixed configuration per classical baseline (`Trial 0`). As mandated in [`Plan/Milestones/06-Controlled-Evaluation.md`](../../Plan/Milestones/06-Controlled-Evaluation.md), **EdgeBank, adapted MIDAS-R, and Isolation Forest must each receive a fair, bounded validation-tuning opportunity in Stage 6.2** alongside the learned temporal-graph comparisons so that a tuned proposed model is never compared only against untuned M4 defaults.

### 1.1 Code Audit of Supported Baseline Hyperparameters

| Baseline Family | Adapter Class & Source File | Supported Constructor / Configuration Parameters | M4 Fixed Setting (`Trial 0`) | Canonical `config_id` (SHA-256 of Trial 0) | Determinism & Required Seeds |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`edgebank`** | [`EdgeBankDetector`](../../src/models/edgebank.py) | `mode` $\in \{\text{"infinite"}, \text{"windowed"}\}$, `window_seconds` $\in \mathbb{R}_{>0} \cup \{\text{None}\}$, `window_span_fraction` $\in (0, 1] \cup \{\text{None}\}$, `scoring` $\in \{\text{"binary"}, \text{"inverse\_count"}\}$, `key_mode` $\in \{\text{"directed\_pair"}, \text{"typed\_pair"}\}$ | `mode="infinite"`, `window_seconds=None`, `window_span_fraction=None`, `scoring="binary"`, `key_mode="directed_pair"` | `c4f9749694923639ca45efeb667b261b1ff12cf77b85e08cb4db10de145e4665` | Deterministic (`is_deterministic=True`); single seed `(42)` |
| **`midas_r`** | [`MidasRDetector`](../../src/models/midas.py) | `num_rows` ($d \in \mathbb{Z}_{\ge 1}$), `num_buckets` ($b \in \mathbb{Z}_{\ge 2}$), `tick_width_seconds` ($\Delta\tau \in \mathbb{R}_{>0}$), `decay_factor` ($\alpha \in [0, 1]$), `seed` ($\in \mathbb{Z}$), `use_log1p` ($\in \{\text{False}, \text{True}\}$), `causal_adaptation` | `num_rows=2`, `num_buckets=2719`, `tick_width_seconds=60.0`, `decay_factor=0.5`, `use_log1p=False`, `causal_adaptation="score_before_update_hypothetical_plus_one"` | `48d6f1860ec5c61051363c8b7f5db1a8e416e11604a33a62fb5069ab7789d763` | Stochastic universal hashing (`is_deterministic=False`); seeds `(42, 43, 44)` |
| **`iforest`** | [`IsolationForestDetector`](../../src/models/iforest.py) | `n_estimators` ($\in \mathbb{Z}_{\ge 1}$), `max_samples` ($\in \{\text{"auto"}\} \cup \mathbb{Z}_{\ge 1} \cup (0, 1]$), `contamination` (`"auto"`), `rolling_windows_seconds` (tuple of $\mathbb{R}_{>0}$), `categorical_encoding` $\in \{\text{"one\_hot"}, \text{"frequency"}\}$, `missing_elapsed_strategy` $\in \{\text{"zero"}, \text{"train\_median"}\}$, `seed`, `n_jobs` | `n_estimators=150`, `max_samples="auto"`, `contamination="auto"`, `rolling_windows_seconds=[3600.0, 86400.0]`, `categorical_encoding="one_hot"`, `missing_elapsed_strategy="zero"` | `7323ef5cb044a756c73ef06cf894c51fa271b837352f45c3416841ec8691e270` | Stochastic tree sub-sampling & feature splits (`is_deterministic=False`); seeds `(42, 43, 44)` |

### 1.2 Declared Bounded Search Spaces for Stage 6.2 (`max_candidates = 8` per Family — Provisional Proposal)

To ensure equal validation-scored configuration trial allowances across all classical baselines (`max_validation_trials_per_family = 8` as Task 6.1A's bounded proposal, where **Trial 0** is the already-recorded Milestone 04 configuration and up to **7 additional configurations** may be evaluated in Stage 6.2), [`BASELINE_BOUNDED_SEARCH_AXES`](../../src/eval/comparison_readiness.py) and [`expand_classical_candidate_grid`](../../src/eval/comparison_readiness.py) define the following priority-ordered candidate spaces. **Note (`PROVISIONAL_M5`):** Both the 8-trial per-family cap and per-trial compute caps remain provisional until Milestone 05's cumulative development trial ledger and measured neural runtimes are reconciled in full Stage 6.1 sign-off.

#### A. EdgeBank (`edgebank`) — 8 Bounded Candidates
* **Search Dimensions:**
  * Memory retention policy (`mode`, `window_seconds`, `window_span_fraction`):
    * `"infinite"` (unbounded historical memory over all prior `< t` observations; `window_seconds=None, window_span_fraction=None`),
    * `"windowed"` with fixed calendar lookbacks $W \in \{86{,}400\text{ s (1d)}, 604{,}800\text{ s (7d)}, 2{,}592{,}000\text{ s (30d)}\}$ (`window_span_fraction=None`, since `window_seconds` governs the lookback window),
    * `"windowed"` with `window_seconds=None, window_span_fraction=0.10` (10% of the observed `warmup + train` span fitted on training).
  * Anomaly score variant (`scoring`):
    * `"binary"`: $s(e_i) = 1.0$ if directed pair $(u_i, v_i)$ is unseen in active `< t` memory, else $0.0$.
    * `"inverse_count"`: $s(e_i) = \frac{1}{1 + c_{<t}(u_i, v_i)}$, providing continuous frequency grading among previously seen pairs.
* **Disclosed Structural Restrictions (Strictly Enforced by [`canonicalize_model_config`](../../src/eval/comparison_readiness.py)):**
  * Primary EdgeBank comparisons **must** keep `key_mode="directed_pair"` (ignoring `relation_id` and `action_id`) per [`docs/protocol/03-2-Evaluation-and-Comparisons.md`](../protocol/03-2-Evaluation-and-Comparisons.md) §4 so the method's endpoint-only information limit is preserved and not silently redefined. (`key_mode="typed_pair"` is rejected when `strict_primary_baseline_rules=True` and reserved strictly for secondary diagnostics if requested.)
  * Exact-timestamp group causality (`timestamp_group_boundaries`) is invariant: all events at timestamp $t$ are scored before any event at timestamp $t$ updates the memory table.

#### B. Adapted MIDAS-R (`midas_r`) — 8 Priority-Ordered Candidates from Bounded Axes
* **Search Dimensions:**
  * Temporal tick width (`tick_width_seconds` $\Delta\tau$): $\{60.0\text{ s (1 min)}, 300.0\text{ s (5 min)}, 900.0\text{ s (15 min)}, 3600.0\text{ s (1 hr)}\}$.
  * Exponential decay factor (`decay_factor` $\alpha$): $\{0.3, 0.5, 0.8\}$ applied across tick transitions $\tau(t) > \tau_{\text{prev}}$.
  * Count-Min Sketch dimensions (`num_rows` $d$, `num_buckets` $b$): $\{(2, 2719), (3, 2719), (2, 4099)\}$.
* **Priority-Ordered 8-Candidate Schedule ([`expand_classical_candidate_grid("midas_r")`](../../src/eval/comparison_readiness.py)):**
  1. **Trial 0 (M4 Default):** $\Delta\tau = 60\text{ s}, \alpha = 0.5, (d, b) = (2, 2719)$.
  2. **Trial 1:** $\Delta\tau = 300\text{ s}, \alpha = 0.5, (d, b) = (2, 2719)$.
  3. **Trial 2:** $\Delta\tau = 900\text{ s}, \alpha = 0.5, (d, b) = (2, 2719)$.
  4. **Trial 3:** $\Delta\tau = 3600\text{ s}, \alpha = 0.5, (d, b) = (2, 2719)$.
  5. **Trial 4:** $\Delta\tau = 60\text{ s}, \alpha = 0.3, (d, b) = (2, 2719)$.
  6. **Trial 5:** $\Delta\tau = 60\text{ s}, \alpha = 0.8, (d, b) = (2, 2719)$.
  7. **Trial 6:** $\Delta\tau = 300\text{ s}, \alpha = 0.5, (d, b) = (3, 2719)$.
  8. **Trial 7:** $\Delta\tau = 300\text{ s}, \alpha = 0.8, (d, b) = (2, 4099)$.
* **Disclosed Structural Restrictions:**
  * Preserves the M3/M4 causal adaptation (`causal_adaptation="score_before_update_hypothetical_plus_one"`): within each exact-timestamp group $G_t$, each event is scored against hypothetical current-tick count $\hat{c}_{\text{cur}} = c_{\text{cur}} + 1$ and historical total $\hat{c}_{\text{tot}} = c_{\text{tot}} + 1$ before mutating the CMS tables.
  * Native $\chi^2$ score direction is preserved (`use_log1p=False` fixed across primary tuning because $\log(1+x)$ is strictly monotonic on $[0, \infty)$ and leaves AP, AUROC, and deterministic tie-broken top-$K$ rankings invariant).

#### C. Isolation Forest (`iforest`) — 8 Priority-Ordered Candidates & Provisional History Matching
* **Search Dimensions:**
  * Tree count (`n_estimators`): $\{100, 150, 300\}$.
  * Per-tree sample size (`max_samples`): $\{\text{"auto" (256)}, 512, 2048\}$.
  * Categorical context encoding (`categorical_encoding`): $\{\text{"one\_hot"}, \text{"frequency"}\}$ fitted strictly on `train`.
  * Cold-start elapsed-time imputation (`missing_elapsed_strategy`): $\{\text{"zero"}, \text{"train\_median"}\}$ fitted strictly on `train` over finite `has_prior_* == True` rows.
  * Causal rolling count windows (`rolling_windows_seconds`):
    * **Confirmed M4/M6 Window Set:** `[3600.0, 86400.0]` (1-hour and 24-hour strictly prior $[t - W, t)$ rolling counts across all 6 entity/relation scopes).
    * **Provisional Extended Window Set (`PROVISIONAL_M5`):** `[3600.0, 86400.0, 604800.0]` (adding a 7-day rolling window), which is **only eligible if Milestone 05's learned CTDG model uses a history horizon $H_{\max} \ge 604{,}800\text{ s}$** (or unbounded entity memory) and the canonical dataset is prepared with that window.
* **Disclosed History-Access Matching Rule (Mandatory M3/M6 Fairness Guard):**
  * Tabular rolling summaries (`count_{scope}_{window}s`) must **never** silently summarize a longer history window than the declared history horizon $H_{\max}$ available to the learned temporal-graph model. Until Milestone 05 locks $H_{\max}$, `allowed_rolling_windows` defaults strictly to `((3600.0, 86400.0),)` in [`expand_classical_candidate_grid`](../../src/eval/comparison_readiness.py).
  * `contamination="auto"` is fixed across all candidates because `IsolationForestDetector` uses `-clf.score_samples(X)` (raw isolation depth score), for which `contamination` only shifts the unused binary threshold offset `offset_` without altering event rankings.

---

## 2. Configurable Trial Execution & Cumulative Budget Ledger Design (Requirement 2)

### 2.1 Deterministic Identity Hashing & Canonical Serialization

All configuration and trial provenance records are serialized via RFC 8259 canonical JSON (`sort_keys=True, separators=(",", ":"), allow_nan=False` in [`canonical_json_dumps`](../../src/eval/comparison_readiness.py)) and hashed with SHA-256:

1. **`config_id` ([`compute_config_id`](../../src/eval/comparison_readiness.py)):**
   $$\text{config\_id} = \operatorname{SHA256}\!\left(\operatorname{CanonicalJSON}\!\left(\{\text{"model\_family"}: f,\; \text{"config"}: \operatorname{canonicalize}(f, \theta)\}\right)\right)$$
   Strips execution-only keys (`seed`, `n_jobs`, `use_precomputed_elapsed`, `num_engineered_features`, `manifest_verified`, `dataset`, `validation_trials`, `parameter_search`) so that identical mathematical hyperparameters share one `config_id` across seeds `42, 43, 44`.
2. **`trial_id` ([`compute_trial_id`](../../src/eval/comparison_readiness.py)):**
   $$\text{trial\_id} = \operatorname{SHA256}\!\left(\operatorname{CanonicalJSON}\!\left(\{\text{"stage"}, \text{"model\_family"}, \text{"config\_id"}, \text{"dataset"}, \text{"manifest\_sha256"}\}\right)\right)$$
   Uniquely identifies a configuration evaluation trial on a specific dataset (`"full"` vs. `"pilot"`) and data manifest.
3. **`checkpoint_id`:**
   SHA-256 digest of the serialized fitted model weights/state on `train` for a specific `(config_id, seed)` pair (or deterministic identifier `m4_{family}_{dataset}_seed{seed}` for M4 saved runs).
4. **`preprocessing_id`:**
   SHA-256 digest of `preprocessing/{dataset}_train.json` fitted strictly on the `train` partition ([`TrainOnlyPreprocessor`](../../src/data/features.py)).
5. **`split_manifest` SHA-256 & `code_commit`:**
   Verified SHA-256 digest of `manifests/split_manifest_v1.json` (`373220e61f7ca69fa6e4568638686e8278826d4890e3b02f48eea1c48ee5e592`) and the 40-character Git commit hash.

### 2.2 Seed Policy: Stochastic vs. Deterministic Models

Per [`docs/milestones/03-Study-Design.md`](../milestones/03-Study-Design.md) and [`Plan/Milestones/06-Controlled-Evaluation.md`](../../Plan/Milestones/06-Controlled-Evaluation.md):
* **Stochastic Models (`is_deterministic = False`):** Includes `midas_r` (universal hash row seeds), `iforest` (tree sub-sampling and feature splits), and all learned CTDG variants (`ctdg_reference_lambda0`, `ctdg_proposed_lambda_pos`, `ctdg_same_relation_control`, `ctdg_shuffled_training_control`). Every candidate trial must be evaluated across the fixed seed tuple:
  $$\mathcal{S}_{\text{stoch}} = (42, 43, 44)$$
* **Deterministic Models (`is_deterministic = True`):** Includes `edgebank`. Evaluated once with:
  $$\mathcal{S}_{\text{det}} = (42)$$
  Passing duplicate seeds (e.g., `43, 44`) for a deterministic model into [`CumulativeTrialLedger.register_trial_from_seed_evaluations`](../../src/eval/comparison_readiness.py) raises a `ValueError` so that trial budget is never wasted on identical artificial repeats and zero-variance repeats are never misrepresented as independent stochastic replicates.

### 2.3 Frozen Checkpoint Evaluation & Chronological Prefix Replay Protocol

Every validation trial and held-out evaluation must follow the two-phase chronological replay contract enforced by [`run_detector_evaluation`](../../src/eval/runner.py):

1. **Validation Trial Evaluation (Stage 6.2 — `split = "val"`):**
   * Load development partitions exclusively via `load_development(prepared_dir, dataset="full")` (which enforces `PermissionError` on any attempt to access `test`).
   * Fit model parameters and train-only preprocessing strictly on `train` (using `warmup` only as read-only initial dynamic context where applicable).
   * Freeze all fitted parameters and preprocessing statistics; serialize/record `checkpoint_id`.
   * Call `detector.reset_state()` to clear all mutable streaming memory $\mathcal{M}_t \leftarrow \mathcal{M}_0$.
   * Chronologically replay `detector.update_state(warmup)` followed by `detector.update_state(train)` **without parameter optimization** (`fit_detector=False` on frozen checkpoints).
   * Score and causally update across `val` via `detector.score_and_update(val)`, enforcing timestamp-group score-before-update semantics.
   * Pass the resulting prediction frame to [`evaluate_predictions`](../../src/eval/runner.py) together with evaluator-only `val` annotations to compute `ap_overall` and all secondary metrics.
2. **Held-Out Evaluation (Stage 6.4 — `split = "test"`, Only After Accepted Stage 6.3 Freeze):**
   * Restore the frozen Stage 6.3 checkpoint for each required seed **without refitting on `val`**.
   * Call `detector.reset_state()`.
   * Chronologically replay `warmup`, then `train`, then `val` (`detector.update_state(warmup)`, `detector.update_state(train)`, `detector.update_state(val)`) with `fit_detector=False` so that dynamic entity/graph memory reaches the exact start boundary of `test` (`2011-03-11 11:02:40`).
   * Score `test` once via `detector.score_and_update(test)`.

### 2.4 Resource Caps, Timeout/Failure Handling, and Strict Selection Exclusion

* **Per-Run Wall-Clock & Memory Caps:**
  * Classical CPU baseline cap established in M4: `M4_TIME_CAP_SECONDS_PER_RUN = 7200` seconds (2 hours) per single-seed worker run (`train_time_sec + prefix_replay_sec + target_inference_sec`).
  * Neural CTDG per-trial wall-clock and VRAM/RAM caps: marked `PROVISIONAL_M5_COMPUTE_CAP` until Milestone 05 measures single-epoch and full-replay costs on the target hardware.
* **Failure, Timeout, and Invalid-Score Handling:**
  * Every prediction table must preserve the exact target `event_idx` sequence (`require_exact_ids`) and include `status` and `error_reason` columns (`require_valid_scores` in [`src/eval/validation.py`](../../src/eval/validation.py)).
  * If a run times out, raises an exception, omits any target event, or emits `NaN`/`Inf` scores or `status != "ok"`, its artifacts are preserved on disk (`*.invalid.json` / `*.invalid.parquet`) and logged in [`CumulativeTrialLedger`](../../src/eval/comparison_readiness.py) with `status="timeout"` or `status="failed"` and `valid_for_selection=False`.
  * **Budget & Selection Rule:** Any full-validation trial attempt (`dataset="full"`, `split="val"`)—whether `ok`, `failed`, or `timeout`—**consumes 1 configuration trial** from that model family's validation budget (`consumes_selection_budget=True`), preventing unrecorded retries. However, failed, timed-out, and zero-positive pilot (`dataset="pilot"`) runs are **strictly excluded** from `select_best_trial`.

### 2.5 Cumulative Trial Budget Accounting & Deterministic Selection Tie-Breaking

[`CumulativeTrialLedger`](../../src/eval/comparison_readiness.py) tracks three distinct counters per model family across M4, M5, and M6:
1. **`consumed_validation_trials`:** Number of distinct hyperparameter configurations (`config_id`) evaluated on full validation (`max_validation_trials_per_family = 8` for classical baselines, including M4's `Trial 0`).
2. **`completed_seeds`:** Per-trial seed runs (`(42)` for deterministic models; `(42, 43, 44)` for stochastic models).
3. **`total_checkpoint_evaluations`:** Cumulative number of validation checkpoint scoring passes across all trials and epochs. In Milestone 05/06, if a neural training run evaluates $E_{\text{val}}$ intermediate epoch checkpoints on `val` for early stopping, `checkpoint_eval_count` records the exact number of validation passes so early-stopping checkpoint selection is transparently accounted for and never hidden as "free".

When [`CumulativeTrialLedger.select_best_trial(model_family)`](../../src/eval/comparison_readiness.py) selects the winning configuration for Stage 6.3 freeze, it ranks all eligible full-validation trials (`status == "ok"` and `valid_for_selection == True`) by the following deterministic lexicographic key:
1. **Highest `mean_ap_overall`** (pooled full-validation Average Precision averaged across required seeds),
2. **Lowest `mean_wall_time_sec`** (total fit + replay + inference seconds, favoring computational efficiency on exact AP ties),
3. **Lowest `std_ap_overall`** (cross-seed stability),
4. **Lexicographically smallest `config_id`** (deterministic SHA-256 tie-breaker).

---

## 3. Statistical and Comparison Specifications (Requirement 3)

All statistical comparisons in Stage 6.2 and Stage 6.4 reuse the verified evaluator ([`src/eval/metrics.py`](../../src/eval/metrics.py)) and paired moving-block bootstrap engine ([`src/eval/bootstrap.py`](../../src/eval/bootstrap.py)), extended by the deterministic-to-stochastic alignment wrapper in [`src/eval/comparison_readiness.py`](../../src/eval/comparison_readiness.py).

### 3.1 Target Populations & Metric Hierarchy

For a target evaluation split (`val` in Stage 6.2; `test` in Stage 6.4) with $N$ canonical events $\mathcal{E}_{\text{target}}$:
1. **Pooled Event Population ($\mathcal{E}_{\text{target}}$):** Primary evaluation population ($N_{\text{val}} = 391{,}196$ with $P_{\text{val}} = 814$ positives across 40 incidents; $N_{\text{test}} = 391{,}206$ with $P_{\text{test}} = 470$ positives across 26 incidents).
   * **Primary Selection & Hypothesis Metric:** Pooled Average Precision (`ap_overall`), computed via exact shared-threshold precision-recall integration over unique descending score levels $u_1 > u_2 > \dots > u_M$:
     $$\operatorname{AP} = \sum_{m=1}^{M} \left(R_m - R_{m-1}\right) P_m, \qquad P_m = \frac{\operatorname{TP}_m}{\operatorname{TP}_m + \operatorname{FP}_m}, \quad R_m = \frac{\operatorname{TP}_m}{P_{\text{total}}}$$
     Because all events sharing an identical score $u_m$ enter at the same threshold step $(R_m, P_m)$, `ap_overall` and `auroc_overall` are invariant to within-score ordering.
2. **Relation-Stratified Subpopulations:** `SESSION_EVENT` (`relation_id == 0`) and `DEVICE_EVENT` (`relation_id == 1`), reported via `by_relation["SESSION_EVENT"]` and `by_relation["DEVICE_EVENT"]`.
3. **Calendar-Day Triage Populations ($\mathcal{D}_{\text{target}}$):** Partitioned by naive source calendar date `timestamp.dt.strftime("%Y-%m-%d")` (`derive_calendar_days` in [`src/eval/metrics.py`](../../src/eval/metrics.py)). Splits into positive-containing days $\mathcal{D}_{\text{pos}} = \{d \in \mathcal{D}_{\text{target}} : P_d > 0\}$ and peaceful days $\mathcal{D}_{\text{peaceful}} = \{d \in \mathcal{D}_{\text{target}} : P_d = 0\}$.
4. **Incident Population ($\mathcal{I}_{\text{target}}$):** Distinct ground-truth insider incident identifiers (`incident_ids`) present in $\mathcal{E}_{\text{target}}$; an incident $c \in \mathcal{I}_{\text{target}}$ is hit at daily budget $K$ if at least one of its positive events in $\mathcal{E}_{\text{target}}$ falls within the top-$K$ alerts on its calendar day (`incident_recall_at_k`).

### 3.2 Paired Gain Definition & Multi-Seed Aggregation Without Score Ensembling

For any comparison between a proposed model $A$ (`proposed`) and a reference model $B$ (`reference`) on metric $M$:
* **Paired Gain Direction:**
  $$\Delta M = M_A - M_B$$
  Specifically, for the primary hypothesis test (`ctdg_proposed_lambda_pos` vs. `ctdg_reference_lambda0`):
  $$\Delta \operatorname{AP} = \operatorname{AP}_{\text{proposed}} - \operatorname{AP}_{\text{reference}}$$
* **Multi-Seed Aggregation ([`summarize_multi_seed_runs`](../../src/eval/bootstrap.py)):**
  * Raw anomaly scores from different seeds are **never** averaged or ensembled into a single hybrid detector. Each seed $s \in \mathcal{S}$ is evaluated independently from its own prediction table to produce scalar metric $M_{m, s}$.
  * Across $S = |\mathcal{S}|$ seeds, the reported point summary is the sample mean $\bar{M}_m = \frac{1}{S}\sum_{s=1}^S M_{m,s}$ and sample standard deviation with Bessel's correction (`ddof=1`) for $S \ge 2$:
    $$\operatorname{SD}(M_m) = \sqrt{\frac{1}{S - 1}\sum_{s=1}^{S}\left(M_{m,s} - \bar{M}_m\right)^2}$$
    For deterministic models ($S=1$), `stds[m] = 0.0` and `is_deterministic_model = True`.

### 3.3 Deterministic-to-Stochastic Alignment (The Broadcast Rule)

When computing a paired difference $\Delta M = M_A - M_B$ between a stochastic model ($S=3$ seeds: `42, 43, 44`) and a deterministic model ($S=1$ seed: `42`, such as `EdgeBankDetector`), [`align_predictions_for_paired_comparison`](../../src/eval/comparison_readiness.py) applies the **Deterministic Broadcast Rule**:
* The single deterministic prediction table $P_{\text{det}}$ is paired against each stochastic seed $s \in \{42, 43, 44\}$ on the exact same resampled calendar-day sequence $\tilde{D}_b$.
* On bootstrap replicate $b \in \{1, \dots, B\}$, the paired replicate difference is:
  $$\Delta_b = \frac{1}{|\mathcal{S}_{\text{stoch}}|}\sum_{s \in \{42, 43, 44\}} \left(M_{A, s}^{(b)} - M_{B, s}^{(b)}\right)$$
  where the deterministic side contributes $M_{\text{det}}^{(b)}$ identically across all $s \in \{42, 43, 44\}$. As proved in **Claim 6.1A-4** (§6.3), this algebraically equals $\bar{M}_{\text{stoch}}^{(b)} - M_{\text{det}}^{(b)}$ on every resampled day sequence while preserving exact day-level pairing inside [`run_paired_block_bootstrap`](../../src/eval/bootstrap.py) without fabricating artificial seed noise on the deterministic baseline.

### 3.4 Daily SOC Alert-Budget Triage ($K=50$) & Tie-Breaking Rules

For each calendar day $d \in \mathcal{D}_{\text{target}}$ with $n_d$ events and $P_d$ positive events, let $k_d = \min(K, n_d)$ where primary budget $K = 50$ (`PRIMARY_TRIAGE_BUDGET = 50`, sensitivity budgets $K \in \{20, 100\}$):
1. **Primary Deterministic Tie-Breaking (`tie_handling="deterministic"` in [`compute_daily_triage_metrics_for_k`](../../src/eval/metrics.py)):**
   Events on day $d$ are sorted by descending anomaly score and ascending canonical `event_idx`:
   $$\operatorname{rank\_key}(e_i) = (-s_i,\; +\text{event\_idx}_i)$$
   The top $k_d$ events form the selected alert set $A_d$, yielding integer true positives $a_d = \sum_{e_i \in A_d} y_i$.
2. **Supporting Tie-Aware Analytical Check (`tie_handling="expected_random_ties"`):**
   Let $\tau_d$ be the boundary score at rank $k_d$ when sorted by $-s_i$. Partition day $d$'s events into strictly above boundary $S_> = \{i : s_i > \tau_d\}$ (size $n_>$, positives $p_>$) and tied at boundary $S_= = \{i : s_i = \tau_d\}$ (size $n_=$, positives $p_=$). Under uniform random selection of the remaining $k_d - n_>$ slots from $S_=$, the exact hypergeometric expected true-positive count is:
   $$\mathbb{E}[a_d] = p_> + (k_d - n_>) \cdot \frac{p_=}{n_=}$$
   And for each incident $c$ present on day $d$ with $m_{c, >}$ positive events in $S_>$ and $m_{c, =}$ positive events in $S_=$, the analytical probability that incident $c$ is hit on day $d$ is:
   $$p_{\text{hit}}(c, d) = \begin{cases} 1.0, & \text{if } m_{c, >} > 0 \text{ or } k_d - n_> \ge n_= \\ 1 - \dfrac{\binom{n_= - m_{c,=}}{k_d - n_>}}{\binom{n_=}{k_d - n_>}}, & \text{otherwise.} \end{cases}$$

### 3.5 Moving-Block Bootstrap & Undefined-Metric Rules

Implemented in [`run_paired_block_bootstrap`](../../src/eval/bootstrap.py) and [`run_bootstrap_with_sensitivity`](../../src/eval/bootstrap.py):
* **Resampling Unit & Block Lengths:** Contiguous calendar-day blocks over the sorted active calendar days $(d_0, d_1, \dots, d_{D-1})$ of the target split.
  * **Primary Block Length:** $L = 7$ calendar days.
  * **Sensitivity Block Lengths:** $L \in \{1, 14\}$ calendar days.
* **Replicate Generation:** $B = 2{,}000$ replicates using `np.random.Generator(np.random.PCG64(42))`. For each replicate $b \in \{1, \dots, 2000\}$, draw $m = \lceil D / L \rceil$ block start indices $i_1, \dots, i_m \sim \operatorname{Uniform}(\{0, 1, \dots, D - L\})$ with replacement, concatenate the $m$ contiguous $L$-day blocks, and truncate to exactly $D$ day-slots $\tilde{D}_b = (d_{j_1}, \dots, d_{j_D})$. Both models and all aligned seeds are evaluated on the **exact same** resampled day sequence $\tilde{D}_b$.
* **Strict No-Redraw & Reliability Flag Rule:**
  * If a resampled day sequence $\tilde{D}_b$ contains zero positive events ($\tilde{P}^{(b)} = 0$), positive-dependent metrics (`ap_overall`, `auroc_overall`, `micro_recall_at_k`, `incident_recall_at_k`, `mean_recall_at_k_positive_days`, `mean_precision_at_k_positive_days`) are recorded as `NaN` for replicate $b$ and **never redrawn** (avoiding conditioning bias toward high-prevalence weeks).
  * Confidence intervals `[ci_95_lower, ci_95_upper]` are computed as the 2.5th and 97.5th percentiles (`np.percentile(valid_diffs, [2.5, 97.5])`) over the $B_{\text{valid}}$ finite replicates.
  * `interval_reliable` is `True` if and only if $B_{\text{valid}} / B \ge 0.95$ (at least $1{,}900 / 2{,}000$ finite replicates).
* **Peaceful-Day & Zero-Positive Split Handling:**
  * On peaceful days ($P_d = 0$), daily recall is undefined (`None`/`NaN`) and excluded from `mean_recall_at_k_positive_days`, while daily precision is well-defined and identically $0.0$, reported separately in `mean_precision_at_k_peaceful_days` and included in pooled `micro_precision_at_k` ($\sum_{d \in \mathcal{D}_{\text{target}}} a_d / \sum_{d \in \mathcal{D}_{\text{target}}} k_d$).
  * On the zero-positive `pilot` validation split ($P_{\text{pilot, val}} = 0$), `ap_overall`, `auroc_overall`, `micro_recall_at_k`, and `incident_recall_at_k` are `None` (`undefined_metric_reasons` populated), while `micro_precision_at_k = 0.0`. Pilot runs verify pipeline mechanics and resource tracking only and are never used for model selection.

### 3.6 Statistical Assumptions, Undefined Cases & Interpretation Limits

1. **Conditioning on Fitted Runs & Temporal Non-Stationarity:** The 2,000-replicate moving-block bootstrap resamples saved daily prediction slices (`_precompute_seed_day_stats` in [`src/eval/bootstrap.py`](../../src/eval/bootstrap.py)); it does **not** refit model parameters or re-run streaming memory across stitched block boundaries. Consequently, bootstrap intervals quantify conditional day-block sampling variability of the saved evaluation stream and provide **approximate** uncertainty intervals under temporal non-stationarity.
2. **Multi-Day Incidents Across Block Boundaries:** Because ground-truth insider incidents in CERT r5.2 can span multiple calendar days and cross 7-day block boundaries, `incident_recall_at_k` (`IncidentCoverage`) is reported as a **descriptive supporting metric** rather than a primary block-bootstrap inferential target (`ap_overall` and daily event-level alert metrics remain the primary paired targets).
3. **Across-Seed Standard Deviation vs. Confidence Intervals:** The 3-seed sample standard deviation (`ddof=1` across seeds `42, 43, 44`) measures sensitivity to stochastic model initialization, hash functions, or tree subsampling. It is **not** a confidence interval for population detection performance and must never be conflated with the 95% moving-block bootstrap interval.
4. **Post-Selection Optimism & Prior Validation Exposure:** Selecting the winning configuration on `val` in Stage 6.2 introduces post-selection optimism on validation metrics, and `val` has already been exposed during M4 baseline verification and M5 model development. Validation comparisons are used strictly for bounded selection and diagnostics; **only the single frozen held-out `test` evaluation in Stage 6.4 provides an unconditioned out-of-sample comparison.**
5. **Provisional Status of Trial & Compute Caps:** The `max_validation_trials_per_family = 8` allowance and classical `7200s` runtime cap are Task 6.1A's bounded baseline proposals; final equalized trial allowances and neural compute caps remain provisional until Milestone 05's development trial ledger is reconciled in Stage 6.1.

---

## 4. Draft Schemas & Traceability Checks for Selection, Freeze, and Held-Out Reproduction (Requirement 4)

To ensure a zero-leakage transition from Stage 6.1/6.2 (`Validation Selection`) to Stage 6.3 (`Freeze & Independent Review`) and Stage 6.4 (`Held-Out Evaluation`), [`src/eval/comparison_readiness.py`](../../src/eval/comparison_readiness.py) implements concrete schemas and programmatic validators. Items depending on Milestone 05 completion are explicitly tagged with `PROVISIONAL_M5_*`.

### 4.1 Schema A: Cumulative Validation Trial Ledger & Selection Record (Stage 6.2)

Produced by [`CumulativeTrialLedger.to_dict()`](../../src/eval/comparison_readiness.py) and [`CumulativeTrialLedger.select_best_trial()`](../../src/eval/comparison_readiness.py):

```json
{
  "ledger_version": "06.1A-v1",
  "max_validation_trials_per_family": 8,
  "time_cap_seconds_per_run": 7200,
  "budget_summary_by_family": {
    "edgebank": {
      "max_validation_trials": 8,
      "consumed_validation_trials": 1,
      "remaining_validation_trials": 7,
      "total_checkpoint_evaluations": 1
    },
    "midas_r": {
      "max_validation_trials": 8,
      "consumed_validation_trials": 1,
      "remaining_validation_trials": 7,
      "total_checkpoint_evaluations": 3
    },
    "iforest": {
      "max_validation_trials": 8,
      "consumed_validation_trials": 1,
      "remaining_validation_trials": 7,
      "total_checkpoint_evaluations": 3
    },
    "ctdg_proposed_lambda_pos": {
      "max_validation_trials": 8,
      "consumed_validation_trials": "PROVISIONAL_M5_TRIALS_USED",
      "remaining_validation_trials": "PROVISIONAL_M5_TRIALS_REMAINING",
      "total_checkpoint_evaluations": "PROVISIONAL_M5_EPOCH_CHECKPOINTS_SCORED"
    }
  },
  "entries": [
    {
      "trial_id": "<sha256_hex>",
      "stage": "M4_baseline_verify",
      "model_family": "edgebank",
      "dataset": "full",
      "split": "val",
      "manifest_sha256": "373220e61f7ca69fa6e4568638686e8278826d4890e3b02f48eea1c48ee5e592",
      "code_commit": "732740692d6310f911450e26c2eabe3142c7fc43",
      "config_id": "c4f9749694923639ca45efeb667b261b1ff12cf77b85e08cb4db10de145e4665",
      "canonical_config": {
        "key_mode": "directed_pair",
        "mode": "infinite",
        "model": "EdgeBankDetector",
        "scoring": "binary",
        "window_seconds": null,
        "window_span_fraction": null
      },
      "is_deterministic": true,
      "required_seeds": [42],
      "completed_seeds": [42],
      "checkpoint_ids_by_seed": {"42": "m4_edgebank_full_seed42"},
      "checkpoint_eval_count": 1,
      "status": "ok",
      "valid_for_selection": true,
      "consumes_selection_budget": true,
      "mean_ap_overall": 0.005190700531694344,
      "std_ap_overall": 0.0,
      "mean_auroc_overall": 0.5797472618547873,
      "mean_micro_precision_at_50": 0.008148148148148147,
      "mean_micro_recall_at_50": 0.04054054054054054,
      "mean_incident_recall_at_50": 0.4,
      "mean_wall_time_sec": 90.98591254100001,
      "peak_ram_mb": 1903.1796875,
      "per_seed_ap_overall": {"42": 0.005190700531694344},
      "failure_reasons": [],
      "reused_from_stage": "M4_issue44"
    }
  ]
}
```

### 4.2 Schema B: Pre-Test Freeze Manifest (Stage 6.3 Gate)

Constructed by [`build_pre_test_freeze_manifest`](../../src/eval/comparison_readiness.py) and verified by [`validate_pre_test_freeze_manifest`](../../src/eval/comparison_readiness.py). **Held-out test access is programmatically blocked (`PermissionError`) if `independent_review_accepted == False`, if `provisional_m5_dependencies_remaining` is non-empty, or if `freeze_manifest_sha256` fails integrity verification:**

```json
{
  "freeze_version": "06.3-freeze-v1",
  "status": "DRAFT_PROVISIONAL",
  "held_out_test_access_permitted": false,
  "created_at_utc": "2026-11-07T18:00:00Z",
  "protocol_version": "03-Main-2026-11-04",
  "code_commit": "PROVISIONAL_M6_3_FROZEN_COMMIT",
  "split_manifest_sha256": "373220e61f7ca69fa6e4568638686e8278826d4890e3b02f48eea1c48ee5e592",
  "preprocessing_sha256": "PROVISIONAL_FULL_TRAIN_PREPROCESSING_SHA256",
  "selected_models": {
    "edgebank": "<selected_trial_dict_from_stage_6_2>",
    "midas_r": "<selected_trial_dict_from_stage_6_2>",
    "iforest": "<selected_trial_dict_from_stage_6_2>",
    "ctdg_reference_lambda0": "PROVISIONAL_M5_SELECTED_TRIAL_LAMBDA0",
    "ctdg_proposed_lambda_pos": "PROVISIONAL_M5_SELECTED_TRIAL_LAMBDA_POS",
    "ctdg_same_relation_control": "PROVISIONAL_M5_SELECTED_TRIAL_SAME_REL",
    "ctdg_shuffled_training_control": "PROVISIONAL_M5_SELECTED_TRIAL_SHUFFLED"
  },
  "planned_comparisons": [
    {
      "comparison_id": "primary_hypothesis_cross_relation",
      "proposed": "ctdg_proposed_lambda_pos",
      "reference": "ctdg_reference_lambda0",
      "primary_metric": "ap_overall",
      "role": "main_hypothesis_test"
    },
    {
      "comparison_id": "control_same_relation_auxiliary",
      "proposed": "ctdg_proposed_lambda_pos",
      "reference": "ctdg_same_relation_control",
      "primary_metric": "ap_overall",
      "role": "specificity_control"
    },
    {
      "comparison_id": "control_shuffled_alignment",
      "proposed": "ctdg_proposed_lambda_pos",
      "reference": "ctdg_shuffled_training_control",
      "primary_metric": "ap_overall",
      "role": "alignment_control"
    },
    {
      "comparison_id": "benchmark_vs_edgebank",
      "proposed": "ctdg_proposed_lambda_pos",
      "reference": "edgebank",
      "primary_metric": "ap_overall",
      "role": "classical_baseline_comparison"
    },
    {
      "comparison_id": "benchmark_vs_midas_r",
      "proposed": "ctdg_proposed_lambda_pos",
      "reference": "midas_r",
      "primary_metric": "ap_overall",
      "role": "classical_baseline_comparison"
    },
    {
      "comparison_id": "benchmark_vs_iforest",
      "proposed": "ctdg_proposed_lambda_pos",
      "reference": "iforest",
      "primary_metric": "ap_overall",
      "role": "classical_baseline_comparison"
    }
  ],
  "evaluator_settings": {
    "primary_metric": "ap_overall",
    "primary_k": 50,
    "budgets_k": [20, 50, 100],
    "ranking_tie_handling": "shared_threshold_exact",
    "triage_primary_tie_handling": "deterministic_descending_score_ascending_event_idx",
    "triage_supporting_tie_handling": "expected_random_ties_hypergeometric",
    "held_out_replay_rule": "reset_state_then_replay_warmup_train_val_with_fit_detector_false"
  },
  "bootstrap_settings": {
    "n_replicates": 2000,
    "primary_block_length_days": 7,
    "sensitivity_block_lengths_days": [1, 14],
    "ci_percentiles": [2.5, 97.5],
    "rng_algorithm": "PCG64",
    "bootstrap_seed": 42,
    "no_redraw_on_zero_positives": true,
    "reliability_threshold": 0.95
  },
  "trial_ledger_summary": "<CumulativeTrialLedger.to_dict()>",
  "governance_and_signoff": {
    "independent_reviewer_id": "PROVISIONAL_M6_3_REVIEWER",
    "independent_review_accepted": false,
    "instructor_constraint_approved": false,
    "provisional_m5_dependencies_remaining": [
      "M5_learned_history_horizon_H_max",
      "M5_neural_checkpoints_and_configs",
      "M5_neural_per_trial_compute_caps"
    ]
  },
  "freeze_manifest_sha256": "<sha256_self_digest>"
}
```

### 4.3 Schema C: Held-Out Run Verification & Reproduction Package (Stage 6.4)

Before any held-out evaluation JSON (`evaluation_<model>_test_seed<S>.json`) is accepted into Stage 6.4 paired comparisons, [`verify_held_out_run_against_freeze`](../../src/eval/comparison_readiness.py) enforces seven mandatory traceability checks:
1. **Freeze Gate Active:** `validate_pre_test_freeze_manifest(freeze_manifest, require_accepted_for_test=True)` passes (`held_out_test_access_permitted == True`, `independent_review_accepted == True`, zero remaining provisional M5 items, and valid `freeze_manifest_sha256`).
2. **Registered Model Family:** `model_family` exists in `freeze_manifest["selected_models"]`.
3. **Target Split Identity:** `held_out_evaluation["split"] == "test"`.
4. **Code Commit Lock:** `held_out_evaluation["code_commit"] == freeze_manifest["code_commit"]`.
5. **Data Manifest Lock:** `held_out_evaluation["split_manifest"]["sha256"] == freeze_manifest["split_manifest_sha256"]`.
6. **Seed & Frozen Checkpoint Lock:** `str(seed)` is in `frozen_model["required_seeds"]` and `held_out_evaluation["checkpoint_id"] == frozen_model["checkpoint_ids_by_seed"][str(seed)]`.
7. **Hyperparameter Config Lock & Valid Run Status:** `compute_config_id(model_family, held_out_evaluation["config"]) == frozen_model["config_id"]` and `held_out_evaluation["run_status"]["valid_for_primary_comparison"] == True`.

---

## 5. Audit of M4 Baseline Provenance & Trial-0 Retention (Requirement 5)

In accordance with Guardrail 2, we audited the saved Milestone 04 verification artifacts ([`verification/issue41_verification.json`](../../verification/issue41_verification.json) and [`verification/issue44_verification.json`](../../verification/issue44_verification.json)) without re-running full-dataset experiments or touching held-out data.

### 5.1 Canonical Data Pipeline & Split Membership Checksums (`issue41_verification.json`)

* **Source Archive SHA-256 (`r5.2.tar.bz2`):** `88f4e51158a23a378daef2ff5c91a5d8285036b48082b88e56abf9c4b6d22620` (103 source files checked).
* **Split Manifest SHA-256 (`manifests/split_manifest_v1.json`):** `373220e61f7ca69fa6e4568638686e8278826d4890e3b02f48eea1c48ee5e592`.
* **Total Canonical Events:** `2,647,054` (`1,810,070` `SESSION_EVENT` + `836,984` `DEVICE_EVENT`) across `2,000` users and `2,004` computers, with `3,300` positive events across `97` represented insider incidents (`99` total answer files; 2 incidents have 0 events in `{logon, device}`).

| Dataset | Split | Events ($N$) | `SESSION_EVENT` | `DEVICE_EVENT` | Positives ($P$) | Incidents | Event Index Range (`event_idx`) | Timestamp Span (`start_inclusive` $\to$ `last_timestamp_inclusive`) | Partition Membership SHA-256 (`membership_sha256`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- | :--- |
| **`full`** | `warmup` | `39,008` | `26,723` | `12,285` | `0` | `0` | `0 .. 39,007` | `2010-01-02 02:24:51` $\to$ `2010-01-08 23:56:58` | `44ed27a0f36af687d192b00d9d1443c47dfc56db2a559b57c864562da3392efd` |
| **`full`** | `train` | `1,825,644` | `1,247,783` | `577,861` | `2,016` | `53` | `39,008 .. 1,864,651` | `2010-01-09 00:00:03` $\to$ `2010-12-21 07:33:00` | `e4f913da50643ea3d7857ce210bbf77b9d6458b7125835d99c1a0cb8346430f1` |
| **`full`** | `val` | `391,196` | `268,332` | `122,864` | `814` | `40` | `1,864,652 .. 2,255,847` | `2010-12-21 07:33:24` $\to$ `2011-03-11 11:02:33` | `7db19d425ffe485d71e6ed56a7a3660ca3fbd319ae615fc4b3a0e0e6a64fa1fb` |
| **`full`** | `test` *(reserved)* | `391,206` | `267,232` | `123,974` | `470` | `26` | `2,255,848 .. 2,647,053` | `2011-03-11 11:02:40` $\to$ `2011-06-02 06:38:55` | `74134f1540a2643b218a35dfb5250b14013523c238045db033fea3df80cc97d3` |
| **`pilot`** | `warmup` | `39,008` | `26,723` | `12,285` | `0` | `0` | `0 .. 39,007` | `2010-01-02 02:24:51` $\to$ `2010-01-08 23:56:58` | `44ed27a0f36af687d192b00d9d1443c47dfc56db2a559b57c864562da3392efd` |
| **`pilot`** | `train` | `225,251` | `154,220` | `71,031` | `0` | `0` | `39,008 .. 264,258` | `2010-01-09 00:00:03` $\to$ `2010-02-18 16:15:00` | `fec7aa7648f2207cc57cb9306a3846afa8c97226bd016af1588e44f4b8f47a02` |
| **`pilot`** | `val` | `96,521` | `66,454` | `30,067` | `0` | `0` | `264,259 .. 360,779` | `2010-02-18 16:15:09` $\to$ `2010-03-08 23:56:37` | `55836a848cf958665497f979f9c59f62d008b48d5b5c29904ff346997fb81a62` |

### 5.2 Audit of Recorded M4 Baseline Runs & Registration as Ledger `Trial 0` (`issue44_verification.json`)

[`build_m4_initial_trial_ledger`](../../src/eval/comparison_readiness.py) ingests [`verification/issue44_verification.json`](../../verification/issue44_verification.json) (commit `732740692d6310f911450e26c2eabe3142c7fc43`) and registers 6 initial ledger entries: 3 zero-positive `pilot` mechanics entries (`consumes_selection_budget=False`, `valid_for_selection=False`) and 3 `full` validation **Trial 0** entries (`consumes_selection_budget=True`, `valid_for_selection=True`), leaving `7` remaining configuration trials per classical family (`max_validation_trials_per_family = 8`):

| Ledger Stage | Model Family | Dataset / Split | Seed(s) | `ap_overall` (Mean $\pm$ SD) | `auroc_overall` (Mean $\pm$ SD) | `micro_precision_at_50` | `micro_recall_at_50` | `incident_recall_at_50` | Fit / Replay / Infer Time (s) | Infer `ms/1k` | Peak RAM (MB) | Budget Consumed |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | :--- |
| `M4_baseline_verify` | `edgebank` | `pilot / val` | `42` | `None` (0 pos) | `None` (0 pos) | `0.000000` (`0/950`) | `None` | `None` | `0.00 / 8.70 / 3.21` | `33.24` | `444.45` | `0` (Pilot) |
| `M4_baseline_verify` | `midas_r` | `pilot / val` | `42` | `None` (0 pos) | `None` (0 pos) | `0.000000` (`0/950`) | `None` | `None` | `0.00 / 12.11 / 5.71` | `59.17` | `475.14` | `0` (Pilot) |
| `M4_baseline_verify` | `iforest` | `pilot / val` | `42` | `None` (0 pos) | `None` (0 pos) | `0.000000` (`0/950`) | `None` | `None` | `0.87 / 0.56 / 4.21` | `43.62` | `1027.38` | `0` (Pilot) |
| **`M4_baseline_verify` (Trial 0)** | **`edgebank`** | **`full / val`** | **`42`** *(det + repeat verified)* | **`0.005191 ± 0.000000`** | **`0.579747 ± 0.000000`** | **`0.008148`** (`33/4050`) | **`0.040541`** (`33/814`) | **`0.400000`** (`16/40`) | `0.00 / 68.39 / 22.60` | `57.77` | `1903.18` | **`1 / 8`** |
| **`M4_baseline_verify` (Trial 0)** | **`midas_r`** | **`full / val`** | **`42, 43, 44`** | **`0.004989 ± 0.002199`** *(s42: 0.007528, s43: 0.003720, s44: 0.003720)* | **`0.514723 ± 0.008540`** | **`0.006914 ± 0.001283`** | **`0.034398 ± 0.006383`** | **`0.300000 ± 0.025000`** | `0.00 / 91.48 / 38.77` *(mean)* | `99.10` | `2139.68` *(max)* | **`1 / 8`** |
| **`M4_baseline_verify` (Trial 0)** | **`iforest`** | **`full / val`** | **`42, 43, 44`** | **`0.003726 ± 0.000284`** *(s42: 0.003402, s43: 0.003932, s44: 0.003843)* | **`0.736238 ± 0.019277`** | **`0.000576 ± 0.000377`** | **`0.002867 ± 0.001877`** | **`0.050000 ± 0.025000`** | `5.83 / 3.63 / 31.73` *(mean)* | `81.12` | `5866.47` *(max)* | **`1 / 8`** |

### 5.3 Conditions for Reusing M4 Trial-0 Results in Stage 6.2 (`check_m4_trial_reuse_eligibility`)

Implemented in [`check_m4_trial_reuse_eligibility`](../../src/eval/comparison_readiness.py): a saved M4 Trial-0 validation result may be reused in Stage 6.2 without re-running full-data inference **if and only if** all four equivalence conditions hold simultaneously:
1. `compute_config_id(family, candidate_config) == compute_config_id(family, BASELINE_M4_FIXED_SETTINGS[family])`.
2. `current_manifest_sha256 == "373220e61f7ca69fa6e4568638686e8278826d4890e3b02f48eea1c48ee5e592"`.
3. `current_protocol_version == "03-Main-2026-11-04"`.
4. `saved_predictions_and_checksums_valid == True` (all target rows, SHA-256 digests, and recalculated metrics match).
Even when reused without re-execution, M4 Trial 0 **always counts as 1 consumed configuration trial** (`counts_toward_validation_budget = True`) in `CumulativeTrialLedger`.

---

## 6. Formal Mathematical Contract, Evidence, and M5 Dependency Map (Requirement 6)

In compliance with [`docs/DOCUMENTATION.md#mathematical-specification-and-evidence`](../DOCUMENTATION.md), this section states the formal domains, notation, orchestration pseudocode, preconditions/postconditions, invariants, and classified mathematical claims for Task 6.1A.

### 6.1 Notation, Explicit Domains, and Invariants

* **Canonical Event Stream ($\mathcal{E}$):** Ordered sequence of $N_{\text{total}} = 2{,}647{,}054$ events $e_i = (i, t_i, u_i, v_i, r_i, a_i, \mathbf{x}_i)$ for $i \in \{0, \dots, N_{\text{total}}-1\}$, ordered by non-decreasing naive source timestamp $t_0 \le t_1 \le \dots \le t_{N_{\text{total}}-1}$ and deterministic tie-break key $(t_i, r_i, a_i, \text{raw\_id}_i)$.
* **Contiguous Split Partition $(W, T, V, E)$:** Disjoint index intervals partitioning $\{0, \dots, N_{\text{total}}-1\}$ into `warmup` ($W$), `train` ($T$), `val` ($V$), and `test` ($E$) such that every exact-timestamp group $G_t = \{e_i \in \mathcal{E} : t_i = t\}$ lies wholly within a single split ($\forall t,\; |\{\operatorname{split}(e_i) : e_i \in G_t\}| = 1$).
* **Hyperparameter Configuration Space ($\Theta_f$) and Canonical Identity:** For each model family $f$, $\theta \in \Theta_f$ is mapped by $\operatorname{canonicalize}(f, \theta)$ to an execution-invariant dictionary, with SHA-256 digest $\operatorname{id}(\theta) = \operatorname{compute\_config\_id}(f, \theta) \in \{0,\dots,9,\text{a},\dots,\text{f}\}^{64}$.
* **Streaming Detector State ($\mathcal{M}_t$):** Mutable causal memory state after processing all events with timestamp strictly prior to $t$ ($t' < t$). For any exact-timestamp group $G_t$, every event $e_i \in G_t$ is scored using $\mathcal{M}_t$ before any event in $G_t$ transitions the state to $\mathcal{M}_{t^+}$.
* **Cumulative Trial Ledger ($\mathcal{L}$):** Append-only sequence of configuration trial records $\tau_k = (\text{trial\_id}_k, f_k, \operatorname{id}(\theta_k), \mathcal{S}_k, \text{status}_k, \bar{\operatorname{AP}}_k, \bar{T}_k, \sigma_{\operatorname{AP}, k})$ subject to per-family validation budget cap $B_{\max}(f) = 8$.

### 6.2 Orchestration Pseudocode & Preconditions / Postconditions

#### Algorithm 1: Bounded Validation Trial Execution & Frozen-Checkpoint Prefix Replay
* **Preconditions:**
  1. Split request is strictly development (`split == "val"`, `dataset in {"pilot", "full"}`); `load_development` enforces `test` exclusion.
  2. For `dataset == "full"`, `ledger.count_consumed_trials(f) < ledger.max_validation_trials_per_family`.
  3. Candidate $\theta \in \Theta_f$ satisfies `canonicalize_model_config(f, theta, strict_primary_baseline_rules=True)`.
* **Postconditions:**
  1. Exactly one `TrialLedgerEntry` is appended to $\mathcal{L}$; if `dataset == "full"`, `count_consumed_trials(f)` increments by $1$.
  2. Dynamic memory during `val` scoring reflects exact chronological replay of $W \cup T$ without parameter mutation on $V$.
  3. Any timeout ($T_{\text{run}} > T_{\max}$), exception, or non-finite/incomplete score marks `valid_for_selection = False`.

```text
ALGORITHM 1: Execute_Validation_Trial(f, theta, dataset, dev_splits=(W, T, V), ann_V, ledger)
---------------------------------------------------------------------------------------------
1. canon_theta <- canonicalize_model_config(f, theta, strict_primary_baseline_rules=True)
2. cid <- compute_config_id(f, canon_theta)
3. IF dataset == "full" AND check_m4_trial_reuse_eligibility(f, canon_theta, manifest_sha256).reusable THEN
4.     RETURN ledger.register_reused_m4_trial(f, canon_theta, cid)
5. END IF
6. req_seeds <- (42) IF MODEL_DETERMINISM_MAP[f] ELSE (42, 43, 44)
7. seed_evals <- {}
8. FOR EACH s IN req_seeds DO
9.     detector <- Instantiate(f, canon_theta, seed=s)
10.    Fit detector and train-only preprocessor strictly on T (with read-only context W)
11.    Freeze parameters of detector; compute checkpoint_id(detector)
12.    detector.reset_state()                        // Clear mutable memory M <- M_0
13.    detector.update_state(W)                      // Chronological prefix replay warmup
14.    detector.update_state(T)                      // Chronological prefix replay train
15.    FOR EACH timestamp_group G_t IN V (chronological) DO
16.        scores[G_t] <- detector.score_group(G_t, M_t)   // Score strictly before update
17.        M_{t+} <- detector.update_group(G_t, M_t)       // Advance state after group
18.    END FOR
19.    seed_evals[s] <- evaluate_predictions(V, scores, ann_V, time_cap=ledger.time_cap)
20. END FOR
21. RETURN ledger.register_trial_from_seed_evaluations(f, canon_theta, dataset, seed_evals)
```

#### Algorithm 2: Paired Moving-Block Bootstrap with Deterministic-to-Stochastic Broadcast
* **Preconditions:**
  1. Predictions $P_A, P_B$ cover the exact `event_idx` set of `annotations_df` with `status == "ok"`, `error_reason == None`, and finite scores.
  2. Stochastic models provide predictions for all $s \in (42, 43, 44)$; deterministic models provide a single table for $s = 42$.
* **Postconditions:**
  1. Returns point difference $\Delta M = \bar{M}_A - \bar{M}_B$, 95% block-bootstrap percentiles `[ci_95_lower, ci_95_upper]` at $L=7$ (and sensitivity $L \in \{1, 14\}$), and `interval_reliable = (valid_replicates / B >= 0.95)` without redrawing zero-positive replicates.

```text
ALGORITHM 2: Paired_Block_Bootstrap_With_Broadcast(P_A, P_B, ann_df, det_A, det_B, B=2000, L=7)
-----------------------------------------------------------------------------------------------
1. (Aligned_A, Aligned_B, policy) <- align_predictions_for_paired_comparison(P_A, P_B, det_A, det_B)
   // If det_A != det_B, broadcasts the 1 deterministic table across keys {"42", "43", "44"}
2. D_days <- sorted unique calendar days in ann_df (count D = |D_days|)
3. Precompute sufficient day-level statistics S_{m, s, d} for each model m in {A, B}, seed s, day d
4. rng <- PCG64(seed=42); m_blocks <- ceil(D / L)
5. FOR b = 1 TO B DO
6.     Draw i_1, ..., i_{m_blocks} ~ Uniform({0, ..., D - L}) using rng
7.     D_tilde_b <- first D day-slots of Concat(Block(i_1, L), ..., Block(i_{m_blocks}, L))
8.     IF total_positives(D_tilde_b) == 0 THEN
9.         Record NaN for positive-dependent metrics on replicate b (DO NOT REDRAW)
10.    ELSE
11.        Delta_b <- (1 / |Seeds|) * SUM_{s in Seeds} (Metric(A, s, D_tilde_b) - Metric(B, s, D_tilde_b))
12.    END IF
13. END FOR
14. Compute [q_2.5, q_97.5] over finite {Delta_b}; set interval_reliable <- (count_finite / B >= 0.95)
15. RETURN summary dictionary with observed_delta, ci_95, interval_reliable, seed_alignment_policy=policy
```

#### Algorithm 3: Pre-Test Freeze Verification & Held-Out Prefix Replay Gate (Stages 6.3 $\to$ 6.4)
* **Preconditions:**
  1. `freeze_manifest` has `independent_review_accepted == True`, `provisional_m5_dependencies_remaining == []`, `held_out_test_access_permitted == True`, and valid self-digest `freeze_manifest_sha256`.
* **Postconditions:**
  1. Held-out `test` is scored exactly once per frozen `(model_family, seed)` after replaying `warmup + train + val` without refitting parameters on `val` or `test`.

```text
ALGORITHM 3: Execute_And_Verify_Held_Out_Evaluation(freeze_manifest, model_family, splits=(W, T, V, E))
-------------------------------------------------------------------------------------------------------
1. validate_pre_test_freeze_manifest(freeze_manifest, require_accepted_for_test=True) // Raises PermissionError if not accepted
2. frozen_spec <- freeze_manifest.selected_models[model_family]
3. FOR EACH s IN frozen_spec.required_seeds DO
4.     detector <- Restore_Frozen_Checkpoint(frozen_spec.checkpoint_ids_by_seed[s])
5.     detector.reset_state()
6.     detector.update_state(W)   // No parameter fitting
7.     detector.update_state(T)   // No parameter fitting
8.     detector.update_state(V)   // Replay validation into dynamic memory WITHOUT refitting
9.     test_scores <- detector.score_and_update(E)
10.    eval_record <- evaluate_predictions(E, test_scores, ann_E)
11.    verify_held_out_run_against_freeze(freeze_manifest, eval_record, model_family=model_family)
12. END FOR
```

### 6.3 Formal Claims, Proofs/Derivations, and Verification Evidence

#### Claim 6.1A-1 (`Proved Conditional Claim` & `Implementation Check`): Seed-Invariance and Protocol Guardrails of Canonical `config_id`
* **Assumptions:** Let $\theta_1, \theta_2$ be two configuration dictionaries for model family $f \in \{\text{edgebank}, \text{midas\_r}, \text{iforest}\}$ that have identical mathematical hyperparameters on $\Theta_f$ and differ only in dictionary key order, numeric container representation (`tuple` vs. `list`, `int` vs. equivalent `float`), or execution metadata keys $K_{\text{exec}} = \{\text{seed}, \text{n\_jobs}, \text{use\_precomputed\_elapsed}, \text{num\_engineered\_features}, \text{manifest\_verified}, \text{dataset}, \text{validation\_trials}, \text{parameter\_search}\}$.
* **Mathematical Statement:**
  $$\operatorname{compute\_config\_id}(f, \theta_1) = \operatorname{compute\_config\_id}(f, \theta_2)$$
  Furthermore, any $\theta$ with $\theta[\text{"key\_mode"}] \neq \text{"directed\_pair"}$ for $f = \text{edgebank}$ or $\theta[\text{"contamination"}] \neq \text{"auto"}$ for $f = \text{iforest}$ is rejected with `ValueError` when `strict_primary_baseline_rules = True`.
* **Proof / Derivation:** By construction in [`canonicalize_model_config`](../../src/eval/comparison_readiness.py), all keys in $K_{\text{exec}}$ are projected out before type normalization (`int`/`float`/`list`), and [`canonical_json_dumps`](../../src/eval/comparison_readiness.py) serializes the resulting dictionary with total lexicographic key ordering (`sort_keys=True`). Because SHA-256 is a deterministic function on byte strings, identical normalized dictionaries produce identical 64-hex digests.
* **Implementation & Test Links:** [`canonicalize_model_config`](../../src/eval/comparison_readiness.py), [`compute_config_id`](../../src/eval/comparison_readiness.py); verified by `test_baseline_m4_fixed_settings_match_adapter_defaults`, `test_config_id_invariance_to_seed_and_key_order`, and `test_protocol_guardrails_reject_disallowed_baseline_overrides` in [`tests/test_comparison_readiness.py`](../../tests/test_comparison_readiness.py).
* **Verification Status:** Verified (`pytest` passing).

#### Claim 6.1A-2 (`Proved Conditional Claim` & `Implementation Check`): Budget Monotonicity and Failed/Pilot Trial Exclusion in `CumulativeTrialLedger`
* **Assumptions:** Consider a sequence of trial registrations $\tau_1, \dots, \tau_m$ for family $f$ into [`CumulativeTrialLedger`](../../src/eval/comparison_readiness.py) with budget cap $B_{\max}(f) \ge 1$.
* **Mathematical Statement:**
  1. Each registration with `dataset == "full"` and `split == "val"` increments $C(f) = \text{count\_consumed\_trials}(f)$ by $1$ regardless of whether $\text{status}(\tau_k) \in \{\text{"ok"}, \text{"failed"}, \text{"timeout"}\}$, and any registration attempt when $C(f) = B_{\max}(f)$ raises `RuntimeError`.
  2. Each registration with `dataset == "pilot"` leaves $C(f)$ unchanged ($\Delta C(f) = 0$) and sets `valid_for_selection = False`.
  3. The selected trial $\tau^* = \operatorname{select\_best\_trial}(f)$ satisfies $\tau^* \in \mathcal{L}_{\text{elig}}(f) = \{\tau \in \mathcal{L}(f) : \text{dataset}=\text{"full"} \land \text{status}=\text{"ok"} \land \text{valid\_for\_selection}=\text{True} \land \bar{\operatorname{AP}}(\tau) \in \mathbb{R}\}$ and uniquely minimizes $(-\bar{\operatorname{AP}}(\tau), \bar{T}(\tau), \sigma_{\operatorname{AP}}(\tau), \text{config\_id}(\tau))$.
* **Proof / Derivation:** Follows directly from the predicate `consumes_budget = (ds == "full")` at line 670 of [`src/eval/comparison_readiness.py`](../../src/eval/comparison_readiness.py), the pre-registration guard `self.count_consumed_trials(fam) >= self.max_validation_trials_per_family`, the eligibility filter at lines 845–853, and the strict total order induced by `_sort_key` (since `config_id` is unique per distinct hyperparameter configuration, ties in $(-\bar{\operatorname{AP}}, \bar{T}, \sigma_{\operatorname{AP}})$ are broken deterministically).
* **Implementation & Test Links:** [`CumulativeTrialLedger`](../../src/eval/comparison_readiness.py); verified by `test_build_m4_initial_trial_ledger_from_issue44_verification` and `test_ledger_budget_cap_failure_exclusion_and_tie_breaking` in [`tests/test_comparison_readiness.py`](../../tests/test_comparison_readiness.py).
* **Verification Status:** Verified (`pytest` passing).

#### Claim 6.1A-3 (`Proved Conditional Claim` & `Cited Result`): Exactness of Hypergeometric Expected Daily Triage Metrics Under Ties
* **Assumptions:** On calendar day $d$ with $n_d$ events and daily budget $k_d = \min(K, n_d)$, let $\tau_d$ be the $k_d$-th largest score, $n_> = |\{i : s_i > \tau_d\}|$, $p_> = \sum_{s_i > \tau_d} y_i$, $n_= = |\{i : s_i = \tau_d\}| \ge 1$, and $p_= = \sum_{s_i = \tau_d} y_i$. Suppose the $r_d = k_d - n_>$ remaining alert slots are chosen uniformly at random without replacement from the $n_=$ tied events.
* **Mathematical Statement:** The random number of selected tied positives $X_d \sim \operatorname{Hypergeometric}(N = n_=, K = p_=, n = r_d)$ has expectation $\mathbb{E}[X_d] = r_d \frac{p_=}{n_=}$, so expected total true positives on day $d$ is:
  $$\mathbb{E}[a_d] = p_> + (k_d - n_>) \frac{p_=}{n_=}$$
  and for an incident $c$ with $m_{c, >} = 0$ positives above $\tau_d$ and $m_{c, =}$ positives tied at $\tau_d$, the probability that at least one of its tied positives is selected on day $d$ is $1 - \binom{n_= - m_{c,=}}{r_d} / \binom{n_=}{r_d}$.
* **Proof / Derivation:** By linearity of expectation over $r_d$ indicator variables drawn without replacement from a finite population of size $n_=$ containing $p_=$ successes, each indicator has marginal probability $p_= / n_=$, giving $\mathbb{E}[X_d] = r_d (p_= / n_=)$. For incident $c$, the event of zero hits among $r_d$ draws without replacement occurs for $\binom{n_= - m_{c,=}}{r_d}$ out of $\binom{n_=}{r_d}$ equally likely subsets.
* **Implementation & Test Links:** [`compute_daily_triage_metrics_for_k`](../../src/eval/metrics.py) (`tie_handling="expected_random_ties"`); verified in [`tests/test_evaluator_synthetic.py`](../../tests/test_evaluator_synthetic.py).
* **Verification Status:** Verified (`pytest` passing).

#### Claim 6.1A-4 (`Proved Conditional Claim` & `Implementation Check`): Algebraic Equivalence and Zero Artificial Variance of Deterministic-to-Stochastic Broadcast in Paired Block Bootstrap
* **Assumptions:** Let model $A$ be stochastic with prediction tables $\{P_{A, s}\}_{s \in \mathcal{S}}$ ($|\mathcal{S}| = S = 3$) and model $B$ be deterministic with a single prediction table $P_B$. Let $P_{B, s}^{\text{broad}} = P_B$ for all $s \in \mathcal{S}$.
* **Mathematical Statement:** For every bootstrap day-block resample $\tilde{D}_b$ ($b \in \{1, \dots, B\}$) on which metric $M$ is defined:
  $$\Delta_b^{\text{broad}} = \frac{1}{S}\sum_{s \in \mathcal{S}} \left(M(P_{A,s}, \tilde{D}_b) - M(P_{B,s}^{\text{broad}}, \tilde{D}_b)\right) = \left(\frac{1}{S}\sum_{s \in \mathcal{S}} M(P_{A,s}, \tilde{D}_b)\right) - M(P_B, \tilde{D}_b)$$
  Furthermore, if two identical deterministic prediction tables $(P_B, P_B)$ are compared, $\Delta_b = 0$ for all $b$ and `observed_delta == ci_95_lower == ci_95_upper == 0.0`.
* **Proof / Derivation:** Since $P_{B,s}^{\text{broad}} = P_B$ is independent of $s$, $M(P_{B,s}^{\text{broad}}, \tilde{D}_b) = M(P_B, \tilde{D}_b)$ is constant across $s \in \mathcal{S}$. Summing over $s \in \mathcal{S}$ and dividing by $S$ yields $\frac{1}{S}\sum_{s \in \mathcal{S}} M(P_{A,s}, \tilde{D}_b) - \frac{1}{S} \cdot S \cdot M(P_B, \tilde{D}_b)$.
* **Implementation & Test Links:** [`align_predictions_for_paired_comparison`](../../src/eval/comparison_readiness.py), [`run_aligned_paired_comparison`](../../src/eval/comparison_readiness.py); verified by `test_deterministic_to_stochastic_broadcast_alignment_and_paired_bootstrap` in [`tests/test_comparison_readiness.py`](../../tests/test_comparison_readiness.py).
* **Verification Status:** Verified (`pytest` passing).

#### Claim 6.1A-5 (`Proved Conditional Claim` & `Implementation Check`): Complete Target Membership & Disjointness Invariant
* **Assumptions:** Let $\mathcal{E}_{\text{target}}$ be a target evaluation split (`val` or `test`) with ordered event indices $\mathbf{i}_{\text{target}} = (i_1, \dots, i_N)$ and prefix splits $(W, T)$ (for `val`) or $(W, T, V)$ (for `test`).
* **Mathematical Statement:**
  1. Prefix and target index sets are pairwise disjoint and strictly chronological: $\max(t_W) < \min(t_T)$, $\max(t_{\text{prefix}}) < \min(t_{\text{target}})$, and $\mathcal{I}_{\text{prefix}} \cap \mathcal{I}_{\text{target}} = \emptyset$.
  2. Every prediction table $P$ emitted by [`run_detector_evaluation`](../../src/eval/runner.py) preserves exact 1-to-1 ordered membership $\mathbf{i}(P) = \mathbf{i}_{\text{target}}$ ($|P| = N$). A run is marked `valid_for_primary_comparison = True` if and only if $\forall k \in \{1, \dots, N\}$, $s_k \in \mathbb{R}$ is finite (`np.isfinite(s_k)`), `status_k == "ok"`, and `error_reason_k is None`; otherwise all $N$ target rows are still preserved on disk with `status_k == "error"` and `valid_for_primary_comparison = False`.
* **Proof / Derivation:** Preflight checks in `_preflight_inputs` ([`src/eval/runner.py`](../../src/eval/runner.py)) verify disjointness, contiguous membership, and strict timestamp ordering before `fit()` is called. During scoring or exception recovery, [`require_exact_ids`](../../src/eval/validation.py) and [`require_valid_scores`](../../src/eval/validation.py) verify exact array equality `np.array_equal(pred.event_idx, target.event_idx)` and finite scores; on any failure, the `except` handler constructs a full $N$-row fallback frame with `status="error"` and `valid_for_primary_comparison=False`.
* **Implementation & Test Links:** [`require_exact_ids`](../../src/eval/validation.py), [`require_valid_scores`](../../src/eval/validation.py), [`run_detector_evaluation`](../../src/eval/runner.py); verified by `test_bad_replay_rejected_before_fit` and `test_failures_preserve_all_targets_and_summary` in [`tests/test_experiment_runner.py`](../../tests/test_experiment_runner.py) and [`tests/test_evaluator_contract.py`](../../tests/test_evaluator_contract.py).
* **Verification Status:** Verified (`pytest` passing).

#### Claim 6.1A-6 (`Proved Conditional Claim` & `Implementation Check`): Frozen-Parameter & Causal Prefix Replay Invariant
* **Assumptions:** Let $D_\theta$ be a detector with parameters $\theta$ and train-only preprocessor $\phi_{\text{train}}$ fitted strictly on $T$.
* **Mathematical Statement:**
  1. During validation evaluation (`split = "val"`), `reset_state()` resets mutable memory $\mathcal{M} \leftarrow \mathcal{M}_0$, and `update_state(W)` followed by `update_state(T)` advances memory to $\mathcal{M}_{\min(t_V)}$ with $\Delta\theta = 0$ and $\Delta\phi_{\text{train}} = 0$ before `score_and_update(V)` scores each exact-timestamp group $G_t \subseteq V$ using strictly prior state $\mathcal{M}_t$.
  2. During held-out evaluation (`split = "test"`), `fit_detector = False` restores frozen $(\theta^*, \phi_{\text{train}}^*)$ from Stage 6.3 without calling `fit()` on $V$ or $E$, resets $\mathcal{M} \leftarrow \mathcal{M}_0$, and chronologically replays $W \circ T \circ V$ via `update_state` before scoring $E$. Any drift in `checkpoint_id`, `config_id`, `code_commit`, or `split_manifest` SHA-256 is rejected by [`verify_held_out_run_against_freeze`](../../src/eval/comparison_readiness.py).
* **Proof / Derivation:** In [`run_detector_evaluation`](../../src/eval/runner.py), when `fit_detector=False`, `detector.fit()` is bypassed (`checkpoint_id` required), `detector.reset_state()` clears streaming state, and `warmup_df`, `train_df`, and `additional_prefix_dfs=(val_df,)` are passed sequentially to `detector.update_state()` prior to `detector.score_and_update(target_df)`. Within `score_and_update`, `timestamp_group_boundaries` processes each simultaneous timestamp group $G_t$ in two phases (score all $e_i \in G_t$, then update state).
* **Implementation & Test Links:** [`run_detector_evaluation`](../../src/eval/runner.py), [`verify_held_out_run_against_freeze`](../../src/eval/comparison_readiness.py); verified by `test_restored_checkpoint_replays_validation_without_refitting` in [`tests/test_experiment_runner.py`](../../tests/test_experiment_runner.py), [`tests/test_baselines_causality.py`](../../tests/test_baselines_causality.py), and `test_pre_test_freeze_manifest_and_held_out_verification_gate` in [`tests/test_comparison_readiness.py`](../../tests/test_comparison_readiness.py).
* **Verification Status:** Verified (`pytest` passing).

---

### 6.4 Preparation Findings, Reusable Interfaces, and Unresolved Choices Dependent on Milestone 05

| Component / Decision Area | Status in Task 6.1A | Reusable Code / Interface Ready Now | Unresolved Choice Dependent on Milestone 05 (`PROVISIONAL_M5`) | Stage Where Locked |
| :--- | :--- | :--- | :--- | :--- |
| **Canonical Data Splits & Load-Time Isolation** | **Confirmed & Verified** | [`load_development`](../../src/data/loaders.py), [`verify_prepared`](../../src/data/pipeline.py), `manifests/split_manifest_v1.json` (`373220e6...`) | None (splits and membership SHA-256 digests are permanently fixed by M3/M4) | Locked in M4.1 |
| **Classical Baseline Adapters & M4 Trial-0 Provenance** | **Confirmed & Verified** | [`EdgeBankDetector`](../../src/models/edgebank.py), [`MidasRDetector`](../../src/models/midas.py), [`IsolationForestDetector`](../../src/models/iforest.py), [`build_m4_initial_trial_ledger`](../../src/eval/comparison_readiness.py) | None for M4 Trial 0 (all 11 M4 runs verified and logged in ledger) | Locked in M4.4 / 6.1A |
| **Classical Baseline Bounded Tuning Grids** | **Confirmed (Except IForest >24h Window)** | [`BASELINE_BOUNDED_SEARCH_AXES`](../../src/eval/comparison_readiness.py), [`expand_classical_candidate_grid`](../../src/eval/comparison_readiness.py) (`max_candidates = 8`) | Whether `IsolationForestDetector` may include a `604800s` (7d) rolling count window depends on Milestone 05's declared CTDG history lookback horizon $H_{\max}$ | Locked in M6.1 once M5 finishes |
| **Learned CTDG Reference ($\lambda=0$), Proposed ($\lambda>0$), and M3 Controls** | **Provisional on M5** | [`StreamAnomalyDetector`](../../src/models/base.py) interface, [`canonicalize_model_config`](../../src/eval/comparison_readiness.py), [`CumulativeTrialLedger`](../../src/eval/comparison_readiness.py) | Exact CTDG encoder architecture, auxiliary weight $\lambda > 0$ candidate values, same-relation and shuffled-training control checkpoints, and inference-disruption diagnostic runner | Delivered in M5; verified in M6.1 |
| **Trial Budget & Checkpoint Accounting** | **Confirmed & Verified** | [`CumulativeTrialLedger`](../../src/eval/comparison_readiness.py), [`TrialLedgerEntry`](../../src/eval/comparison_readiness.py), [`check_m4_trial_reuse_eligibility`](../../src/eval/comparison_readiness.py) | Number of M5 development/early-stopping epoch checkpoint evaluations to record in `checkpoint_eval_count` for learned models, and neural per-trial wall-clock/VRAM caps | Locked in M6.1 |
| **Multi-Seed Aggregation & Paired Moving-Block Bootstrap** | **Confirmed & Verified** | [`summarize_multi_seed_runs`](../../src/eval/bootstrap.py), [`run_paired_block_bootstrap`](../../src/eval/bootstrap.py), [`run_aligned_paired_comparison`](../../src/eval/comparison_readiness.py) | None (seeds `(42, 43, 44)` vs. `(42)`, $B=2000$ PCG64 replicates, $L=7$ primary / $L \in \{1, 14\}$ sensitivity, and deterministic broadcast rule are fully implemented) | Locked in M3 / M4.3 / 6.1A |
| **Pre-Test Freeze Gate & Held-Out Traceability Validator** | **Confirmed & Verified** | [`build_pre_test_freeze_manifest`](../../src/eval/comparison_readiness.py), [`validate_pre_test_freeze_manifest`](../../src/eval/comparison_readiness.py), [`verify_held_out_run_against_freeze`](../../src/eval/comparison_readiness.py) | Populating final selected configurations (`Stage 6.2`), resolving `provisional_m5_dependencies_remaining = []`, and obtaining independent reviewer acceptance (`Stage 6.3`) before `Stage 6.4` test access | Locked in M6.3 |

---

## 7. Verification Record (Task 6.1A)

* **Complete Repository Unit Test Suite Executed:**
  ```bash
  python -B -m pytest -q -p no:cacheprovider
  ```
* **Results:** All **125 passed** in `119.17s` across the entire repository test suite (**9 passed** in [`tests/test_comparison_readiness.py`](../../tests/test_comparison_readiness.py) plus all **116 passed** across [`tests/test_data_pipeline.py`](../../tests/test_data_pipeline.py), [`tests/test_baselines_causality.py`](../../tests/test_baselines_causality.py), [`tests/test_evaluator_synthetic.py`](../../tests/test_evaluator_synthetic.py), [`tests/test_evaluator_contract.py`](../../tests/test_evaluator_contract.py), and [`tests/test_experiment_runner.py`](../../tests/test_experiment_runner.py)) with zero real held-out test access and zero modifications to Milestone 04's [`src/eval/experiments.py`](../../src/eval/experiments.py) or [`verification/issue44_verification.json`](../../verification/issue44_verification.json).

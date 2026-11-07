# 04.3 — Triage Evaluation Engine, Moving-Block Bootstrap, and Provenance Logger

**Team overview:** [Main M4 report](../milestones/04-Pipeline-and-Baselines.md). This file retains the detailed issue evidence.

**Status:** Repaired, verified and accepted; teammate approval reported by project owner on 7 November 2026 | **Updated:** 7 November 2026 | **Milestone:** [04 — Shared pipeline and baselines](../../Plan/Milestones/04-Pipeline-and-Baselines.md)

**Current contract (7 November 2026):** Primary daily/event/incident results and their bootstrap use deterministic `(-score, event_idx)` selections. Expected random-tie yield is a supporting check under `expected_random_ties`. AP/AUROC keep shared-threshold ties. Both evaluation and bootstrap check complete membership and prediction status/reasons; annotations must cover exactly the requested target partition. Score-component summaries have been removed. See the repair record at the end for resource definitions, verification and remaining 4.4 work.

The equations for hypergeometric expectation below document supporting sensitivity calculations. They do not define current primary metrics. The original delivery evidence is historical; new checks are recorded separately.

**Goal:** Implement and mathematically verify the standalone evaluation pipeline (`src/eval/`), tie-aware daily SOC triage metrics, paired moving-block temporal bootstrap, and computational provenance logger specified in [03-2 Evaluation and Comparisons](../protocol/03-2-Evaluation-and-Comparisons.md) and [03-3 Interface Spec](../protocol/03-3-Interface-Spec.md).

---

## 1. Software Architecture

| Module | Responsibility | Key Classes / Functions |
| :--- | :--- | :--- |
| [`src/eval/metrics.py`](../../src/eval/metrics.py) | Threshold-free ranking metrics (pooled & per-relation AP and AUROC), tie-aware daily SOC triage metrics ($`K \in \{20, 50, 100\}`$) with analytical hypergeometric expectation, deterministic `event_idx` top-$`K`$ comparisons, scenario/incident Recall@$`K`$, peaceful-day false-alarm tracking. | `compute_ranking_metrics`, `compute_daily_triage_metrics`, `compute_daily_triage_metrics_for_k`, `derive_calendar_days`, `extract_entity_memberships` |
| [`src/eval/bootstrap.py`](../../src/eval/bootstrap.py) | Paired moving-block temporal bootstrap (2,000 replicates, 7-day primary block length, 1-day and 14-day sensitivity checks) and multi-seed summary aggregator (`ddof=1`). | `run_paired_block_bootstrap`, `run_bootstrap_with_sensitivity`, `summarize_multi_seed_runs` |
| [`src/eval/runner.py`](../../src/eval/runner.py) | Wall-clock timing and peak memory tracker (`ResourceTracker`), 1-to-1 `event_idx` & finite-score validator, history-coverage calculator, and strict RFC 8259 JSON artifact writer. | `ResourceTracker`, `evaluate_predictions`, `run_detector_evaluation`, `compute_history_coverage`, `save_evaluation_json`, `build_evaluation_filename` |
| [`src/eval/__init__.py`](../../src/eval/__init__.py) | Public package exports for `src/eval/`. | All public evaluation functions, constants, and `ResourceTracker` |
| [`tests/test_evaluator_synthetic.py`](../../tests/test_evaluator_synthetic.py) | Deterministic `pytest` suite verifying every metric and edge case against hand-calculated analytical values to machine precision (`atol=1e-12`), plus end-to-end integration with Issue 4.2 baselines. | 7 comprehensive verification tests |

---

## 2. Threshold-Free Ranking Metrics (`src/eval/metrics.py`)

`compute_ranking_metrics(df)` evaluates full-split and relation-stratified ranking performance across:

- **Primary Metric (`ap_overall`):** Pooled Average Precision across all scored target events in the split.
- **Per-Relation AP (`ap_session`, `ap_device`):** Average Precision restricted to `relation_id == 0` (`SESSION_EVENT`) and `relation_id == 1` (`DEVICE_EVENT`).
- **Supporting AUROC (`auroc_overall`, `auroc_session`, `auroc_device`):** Area Under the ROC Curve pooled and stratified by relation family.

### 2.1 Shared-Threshold Tie Rule
Per [03-2](../protocol/03-2-Evaluation-and-Comparisons.md) §5 (*"For AP/AUROC, equal scores remain tied at a shared threshold. Do not break these ties using labels or event ordering"*):
- Scores are passed directly to `sklearn.metrics.average_precision_score` and `sklearn.metrics.roc_auc_score`, which collapse identical score values into a single threshold step:

  ```math
  \text{AP} = \sum_{j=1}^{M} \left(R(\tau_j) - R(\tau_{j-1})\right) P(\tau_j), \qquad \tau_1 > \tau_2 > \dots > \tau_M
  ```

- Permuting the row order or `event_idx` of tied events leaves AP and AUROC invariant to machine precision (`atol=1e-15`).

### 2.2 Undefined Slice Guard
Per [03-3](../protocol/03-3-Interface-Spec.md) §4 (*"Use JSON null with an explicit reason for undefined metrics; do not write NaN or replace undefined values with zero"*):

| Slice Condition | `ap_*` Value | `auroc_*` Value | `reason` String |
| :--- | :---: | :---: | :--- |
| $`N_{\text{slice}} = 0`$ (no events in slice) | `None` (`null`) | `None` (`null`) | `"empty_slice"` |
| $`N_{\text{slice}} > 0,\; P = 0`$ (no positive labels) | `None` (`null`) | `None` (`null`) | `"no_positive_labels"` |
| $`N_{\text{slice}} > 0,\; N_{\text{neg}} = 0`$ (all positive labels) | `1.0` | `None` (`null`) | `"no_negative_labels"` (for AUROC) |
| $`P > 0`$ and $`N_{\text{neg}} > 0`$ | Finite `float` $`\in (0, 1]`$ | Finite `float` $`\in [0, 1]`$ | `None` |

---

## 3. Daily Review Metrics and Supporting Random-Tie Calculations (`src/eval/metrics.py`)

Events are grouped by source-calendar day (`YYYY-MM-DD` derived via `derive_calendar_days`, supporting both `datetime64[ns]` and `int64` timestamp representations). CERT's source timezone is unknown: preserve its recorded calendar date without assuming or converting it to UTC. Triage metrics are evaluated at budgets $`K \in \{20, 50, 100\}`$, with $`K = 50`$ designated as the primary headline budget ([03-2](../protocol/03-2-Evaluation-and-Comparisons.md) §6).

### 3.1 Effective Daily Budget ($`k_d`$) & Empty Days ($`N_d = 0`$)
On calendar day $`d`$ with $`N_d`$ scored events:
- If $`N_d = 0`$ (**empty day**): the day is incremented in `empty_days_count` and excluded from all daily precision and recall denominators.
- If $`N_d \ge 1`$ (**evaluated day**): the effective shared daily budget is:

  ```math
  k_d = \min(K, N_d) \ge 1
  ```


### 3.2 Analytical Hypergeometric Expectation at Rank $`k_d`$
Discrete-score baselines (such as `EdgeBankDetector` in binary mode, which outputs `1.0` for all unseen edges and `0.0` for seen edges) frequently produce large tie blocks spanning the rank-$`k_d`$ boundary. Breaking ties purely by ascending `event_idx` biases evaluation toward morning events.

Let $`\tau_d = s_{(k_d)}`$ denote the $`k_d`$-th highest score on day $`d`$. Partition day $`d`$'s events into:
- **Strictly above cutoff ($`S_{>, d}`$):** $`\{i \in d : s_i > \tau_d\}`$ with event count $`n_{>, d} = |S_{>, d}| \lt  k_d`$ and positive count $`p_{>, d} = \sum_{i \in S_{>, d}} y_i`$.
- **Tied at cutoff ($`S_{=, d}`$):** $`\{i \in d : s_i = \tau_d\}`$ with event count $`n_{=, d} = |S_{=, d}| \ge 1`$ and positive count $`p_{=, d} = \sum_{i \in S_{=, d}} y_i`$.
- **Remaining slots filled from tied pool:** $`r_d = k_d - n_{>, d}`$, where $`1 \le r_d \le n_{=, d}`$.

Under uniform random tie-breaking without replacement (hypergeometric expectation), the expected number of true positives and false alarms on day $`d`$ are:

```math
\mathbb{E}[\text{TP}_d(K)] = p_{>, d} + r_d \cdot \frac{p_{=, d}}{n_{=, d}}, \qquad \mathbb{E}[\text{FP}_d(K)] = k_d - \mathbb{E}[\text{TP}_d(K)]
```


When $`n_{=, d} = r_d`$ (no tie split across the boundary), $`\mathbb{E}[\text{TP}_d(K)] = p_{>, d} + p_{=, d}`$ reduces identically to standard top-$`K`$ selection. Alongside the supporting analytical expectation, `compute_daily_triage_metrics` also computes and logs the deterministic `(-score, +event_idx)` top-$`k_d`$ metrics under `"deterministic"` for side-by-side auditability.

### 3.3 Daily Precision@$`K`$, Event Recall@$`K`$, and Peaceful-Day False Alarms
Let $`D_{\text{eval}} = \{d : N_d \ge 1\}`$ be all non-empty evaluated days, $`D^+ = \{d : P_d \ge 1\}`$ be positive days, and $`D^0 = \{d : N_d \ge 1 \;\wedge\; P_d = 0\}`$ be peaceful days:

1. **Daily Precision on Day $`d \in D_{\text{eval}}`$:**

   ```math
   \text{Prec}_d(K) = \frac{\mathbb{E}[\text{TP}_d(K)]}{k_d}
   ```

   On any peaceful day ($`P_d = 0`$), $`\mathbb{E}[\text{TP}_d(K)] = 0`$, so $`\text{Prec}_d(K) = 0.0`$ and $`\mathbb{E}[\text{FP}_d(K)] = k_d`$.
2. **Macro Precision Across All Evaluated Days (`macro_precision_at_k_all_days`):**

   ```math
   \text{Macro-Precision@}K_{\text{all}} = \frac{1}{|D_{\text{eval}}|} \sum_{d \in D_{\text{eval}}} \text{Prec}_d(K)
   ```

3. **Macro Precision Across Positive Days (`macro_precision_at_k_positive_days`):**

   ```math
   \text{Macro-Precision@}K_{\text{pos}} = \frac{1}{|D^+|} \sum_{d \in D^+} \text{Prec}_d(K)
   ```

4. **Micro Precision (`micro_precision_at_k`):**

   ```math
   \text{Micro-Precision@}K = \frac{\sum_{d \in D_{\text{eval}}} \mathbb{E}[\text{TP}_d(K)]}{\sum_{d \in D_{\text{eval}}} k_d}
   ```

5. **Macro & Micro Event-Level Recall@$`K`$ (`macro_recall_at_k_positive_days`, `micro_recall_at_k`):**

   ```math
   \text{Macro-Recall@}K = \frac{1}{|D^+|} \sum_{d \in D^+} \frac{\mathbb{E}[\text{TP}_d(K)]}{P_d}, \qquad \text{Micro-Recall@}K = \frac{\sum_{d \in D^+} \mathbb{E}[\text{TP}_d(K)]}{\sum_{d \in D^+} P_d}
   ```

6. **False-Alarm Volume Metrics:**
   - `mean_false_alarms_per_day`: $`\frac{1}{|D_{\text{eval}}|} \sum_{d \in D_{\text{eval}}} \mathbb{E}[\text{FP}_d(K)]`$
   - `peaceful_days_count`: $`|D^0|`$
   - `mean_false_alarms_peaceful_days`: $`\frac{1}{|D^0|} \sum_{d \in D^0} \mathbb{E}[\text{FP}_d(K)]`$

### 3.4 Analytical Scenario / Incident-Level Recall@$`K`$ (`scenario_recall_at_k`)
Let $`\mathcal{C}_{\text{active}}`$ denote the set of active scenarios/incidents with at least one positive event $`E_c`$ in the evaluated split. On each calendar day $`d`$ where $`E_{c, d} = E_c \cap d \ne \emptyset`$:
- If $`|S_{>, d} \cap E_{c, d}| \ge 1`$ (at least one positive event of $`c`$ is strictly above the cutoff $`\tau_d`$), then $`P(\text{miss } c \text{ on day } d) = 0.0`$.
- Otherwise, let $`m_{c, d} = |S_{=, d} \cap E_{c, d}|`$ be the number of positive events of $`c`$ tied at $`\tau_d`$, competing for $`r_d = k_d - n_{>, d}`$ slots out of $`n_{=, d}`$ total tied events. Under hypergeometric sampling without replacement:

  ```math
  P(\text{miss } c \text{ on day } d) =
  \begin{cases}
  1 & \text{if } m_{c,d}=0,\\
  0 & \text{if } r_d > n_{=,d}-m_{c,d},\\
  \dfrac{\binom{n_{=,d}-m_{c,d}}{r_d}}{\binom{n_{=,d}}{r_d}} & \text{otherwise}.
  \end{cases}
  ```


In the otherwise case, the ratio has the equivalent product form:

```math
\frac{\binom{n_{=,d}-m_{c,d}}{r_d}}{\binom{n_{=,d}}{r_d}}
=\prod_{j=0}^{r_d-1}\frac{n_{=,d}-m_{c,d}-j}{n_{=,d}-j}.
```

Across all days $`d`$ in the split, the probability that scenario/incident $`c`$ has at least one constituent positive event selected is:

```math
P(\text{detect } c \text{ at } K) = 1.0 - \prod_{d : E_{c, d} \ne \emptyset} P(\text{miss } c \text{ on day } d)
```

```math
\text{Scenario-Recall@}K = \frac{1}{|\mathcal{C}_{\text{active}}|} \sum_{c \in \mathcal{C}_{\text{active}}} P(\text{detect } c \text{ at } K)
```


---

## 4. Paired Moving-Block Temporal Bootstrap & Multi-Seed Summary (`src/eval/bootstrap.py`)

### 4.1 Multi-Seed Aggregation (`summarize_multi_seed_runs`)
Per [03-2](../protocol/03-2-Evaluation-and-Comparisons.md) §5 & §7, each model seed $`s \in \{1, \dots, S\}`$ is evaluated independently (never averaging raw event scores into an unplanned ensemble). Across $`S`$ seeds, `summarize_multi_seed_runs` reports individual seed values, sample mean $`\bar{M}`$, and sample standard deviation (`ddof=1` when $`S \ge 2`$, `0.0` when $`S = 1`$).

### 4.2 Paired Moving-Block Bootstrap (`run_paired_block_bootstrap`)
Given ordered source-calendar days $`d_0, d_1, \dots, d_{D-1}`$ and block length $`L \in \{7\text{ (primary)}, 1, 14\}`$:
1. Construct $`M = \max(1, D - \min(L, D) + 1)`$ overlapping moving blocks $`B_m = (d_m, \dots, d_{m + \min(L, D) - 1})`$.
2. In each replicate $`b \in \{1, \dots, 2000\}`$, draw $`\lceil D / \min(L, D) \rceil`$ blocks uniformly with replacement using `np.random.Generator(np.random.PCG64(seed))` and truncate the final block to obtain **exactly $`D`$ sampled day-occurrences** $`(d^*_1, \dots, d^*_D)`$.
3. Apply the **exact same sequence** $`(d^*_1, \dots, d^*_D)`$ to Model A, Model B, and all aligned seeds $`s \in S`$.
4. **Daily Triage Resampling:** Treat repeated occurrences of the same calendar day in $`(d^*_1, \dots, d^*_D)`$ as separate sampled days ([03-2](../protocol/03-2-Evaluation-and-Comparisons.md) §7). Precomputing per-day triage quantities $`(\text{TP}_d, k_d, P_d, \text{Prec}_d, \text{Rec}_d)`$ makes daily triage bootstrap evaluation $`O(D)`$ per replicate.
5. **Pooled AP & AUROC Resampling:** Recompute shared-threshold AP and AUROC over the concatenated event scores and labels of $`(d^*_1, \dots, d^*_D)`$ rather than averaging block-level AP.
6. **Within-Replicate Seed Averaging:** Compute $`\Delta M^{(b)} = \frac{1}{|S|} \sum_{s \in S} \left(M_A^{(b, s)} - M_B^{(b, s)}\right)`$.
7. **No-Redraw & Reliability Guard:** Retain no-positive blocks. If a resampled replicate has 0 total positive events, mark that replicate as undefined and increment `undefined_replicates` without redrawing. Set `"interval_reliable": bool(valid_replicates / n_replicates >= 0.95)`.

---

## 5. Provenance & Resource Tracking Harness (`src/eval/runner.py`)

### 5.1 Timing Boundaries & Memory Tracking (`ResourceTracker`)
`ResourceTracker` uses `time.perf_counter()` (synchronizing CUDA via `torch.cuda.synchronize()` at timing boundaries when available) to isolate:
- `train_time_sec` & `train_sec_per_epoch`: Parameter fitting time (`None` when `train_applicable=False`).
- `prefix_replay_sec`: Warmup and training prefix state reconstruction time (`reset_state()` + `update_state(...)`).
- `val_time_sec`: Validation scoring pass wall-clock seconds.
- `target_inference_sec` & `target_event_count` $`\implies`$ amortized inference cost:

  ```math
  \texttt{infer\_ms\_per\_1k} = \frac{\texttt{target\_inference\_sec} \times 1000.0}{\texttt{target\_event\_count} / 1000.0}
  ```

  **strictly excluding disk I/O, model loading, prefix replay, and metric evaluation** (which are tracked separately in `excluded_io_and_eval_sec`).
- `peak_ram_mb` & `peak_vram_mb`: Peak process resident memory (RSS via `psutil`) and GPU memory in decimal MB ($`10^6\text{ bytes}`$).

### 5.2 Evaluation JSON Schema (`evaluation_<model>_<split>_seed<S>.json`)
`evaluate_predictions` and `save_evaluation_json` enforce 1-to-1 `event_idx` matching, finite-score validation, and strict RFC 8259 JSON serialization (`allow_nan=False`), writing all required [03-3](../protocol/03-3-Interface-Spec.md) §4 top-level fields:
`model`, `split`, `seed`, `protocol_version`, `code_commit`, `data_version`, `split_manifest`, `checkpoint_id`, `config`, `run_status`, `counts`, `metrics`, `evaluation_settings`, `history_coverage`, `resources`.



## Repair and verification — 7 November 2026

- Primary aliases, per-day records, incident/scenario coverage and shared-budget relation metrics now describe one deterministic selected set. Expected yields and detection probabilities remain labelled supporting checks; no extra per-relation review budget is allocated. The existing `deterministic` aliases remain for compatibility.
- `src/eval/validation.py` shares exact identity and successful-score checks between the evaluator and bootstrap. Missing/extra/duplicate keys, noninteger identities, nonfinite scores, absent status/reason columns, error statuses and nonnull success reasons are rejected. Invalid prediction runs retain the evaluator's failed/null-metric result when `strict=False`; malformed annotation/target populations fail before metrics. Pass annotations for the target split only, not the whole collection.
- Bootstrap daily statistics use deterministic selections. Reordered mappings of the same seed keys align correctly. Existing rules for paired blocks, repeated day occurrences, undefined replicates, three-seed differences and tied-threshold AP/AUROC remain unchanged. Incident coverage stays descriptive. Missing incident IDs no longer fall back to scenario templates, or vice versa.
- RAM is sampled during timed stages every 10 ms with boundary samples. The result is a sampled process-RSS peak, not an exact high-water guarantee; shorter spikes can be missed. Unavailable RSS is null with a reason, never Python allocations mislabeled as process RAM. Scoring peaks exclude replay samples. CUDA peaks are reset per stage and current allocation initializes a new tracker, preventing inherited earlier-run peaks. CUDA behavior is checked with a controlled fake device; no real GPU benchmark is claimed.
- The existing classical `fit` wrapper measures total adapter fitting, including internal preprocessing/history replay. This is explicitly labelled `training_measurement`; it must not be reported as pure neural optimization time. Neural epoch/optimization instrumentation belongs with the M5 adapter. Repeated measured training calls accumulate their epoch counts correctly.
- Batch iteration/validation now occurs inside scoring timing. Saved summaries refresh resource records after evaluation and the first JSON write finish. The final metadata-refresh write is excluded and labelled `summary_refresh_write_excluded`; there is no recursive claim that the summary times its own final write.
- Removed `DECOMPOSED_SCORE_COLUMNS`, `summarize_decomposed_scores`, exports, runner calls and result field. M5 may revisit justified diagnostics under M3's scalar-score contract. Previous implementation remains available in Git history at `75e8485:src/eval/metrics.py`; no unused archive copy is added.

**Tests:** the full suite completed with **101 passed** (24 evaluator, 41 detector, 36 data tests), using `python -B -m pytest -q -p no:cacheprovider --basetemp=<temporary directory>` in the clean setup from 4.1. See `tests/test_evaluator_contract.py` for hand-calculated deterministic ties, distinct incident/scenario identities, paired three-seed bootstrap differences, malformed inputs, transient RAM sampling/unavailable RSS, isolated CUDA peaks and completed saved timing records. Supporting random-tie tests retain independent analytical expectations. Aggregate verification is recorded in [verification/issue43_verification.json](../../verification/issue43_verification.json).

**Scope:** teammate review approval was reported by the project owner on 7 November 2026. No dataset/model experiment or real held-out scoring is performed for this repair. These integration steps are implemented and verified in [04.4](04-4-Integration-and-Runs.md): actual manifest propagation, complete replay-prefix validation, failed-run artifacts/summaries and full development baseline experiments. Bootstrap verification here prepares tools for M6; it does not establish model benefit.

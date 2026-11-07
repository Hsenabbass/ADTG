# 4.3 — Evaluate scores, compare runs and record costs

[Main M4 report](../milestones/04-Pipeline-and-Baselines.md) · [Issue #29](https://github.com/Hsenabbass/ADTG/issues/29)

**Status:** Repaired, verified and accepted; teammate approval reported by project owner, 7 November 2026. Individual reviewer names were not supplied. Original evaluator work and Codex's repairs are retained below. **Updated:** 7 November 2026.

## Goal and route

Convert complete scored events into **checked ranking/review results and reproducible resource records** under [3.2](../protocol/03-2-Evaluation-and-Comparisons.md) and [3.3](../protocol/03-3-Interface-Spec.md).

Read: validate population → rank events → select daily reviews → count incident coverage → summarize seeds/uncertainty → measure/save costs. **Current policy:** deterministic daily selections are primary; analytical random-tie expectations are supporting only. Historical expected-primary behavior was repaired, not retained as an alternative protocol.

## Step 1 — Verify exactly which events are being evaluated

`src/eval/validation.py` shares checks between evaluator/bootstrap: exact target/annotation/prediction membership, integer unique IDs, successful finite scores and valid status/reason columns. Reject missing/extra/duplicate events, error statuses, nonfinite scores and nonnull success reasons. Supply annotations for the target split, not the whole collection.

Malformed populations fail before metrics. For invalid prediction runs with strict=False, preserve failed/null-metric output; do not silently inner-join away missing rows. `allow_nan=False` enforces JSON null/reason instead of invalid NaN values. Failed events remain visible in 4.4 artifacts.

## Step 2 — Measure complete-split ranking

AP summarizes precision as score thresholds recover more positives; AUROC summarizes positive/background ordering. P_j is selected matches/selected events and R_j selected matches/all matches at distinct threshold j, starting at recall zero:

```math
 \mathrm{AP}=\sum_j(R_j-R_{j-1})P_j.
```

Example: positives at distinct ranks 1 and 3 give AP=½×1+½×⅔≈0.833. This is illustrative, not measured data. Compute whole-split AP, not an average of batch values. Return ap_overall/ap_session/ap_device and analogous auroc fields using sklearn's shared-score thresholds. Reordering tied event IDs does not change ranking measures (historical tolerance 1e-15).

| Slice | AP | AUROC | Recorded reason |
|---|---|---|---|
| Empty | null | null | empty_slice |
| No positive | null | null | no_positive_labels |
| All positive | 1.0 | null | no_negative_labels for AUROC |
| Both classes | Defined | Defined | none |

High AUROC need not imply high top-review yield. Report counts/prevalence with metrics; answer-key background is not verified harmless activity.

## Step 3 — Select one daily review set

Use the recorded source-calendar date, derived from datetime64[ns] or integer timestamp representations without assuming UTC. Supported budgets are 20/50/100; **50 is primary and shared across both relations**. On day d with N_d events, select k_d=min(K,N_d), descending score then ascending event_idx.

Let a_d be actual selected matches and P_d all matches that day. Daily precision=a_d/k_d; recall=a_d/P_d for positive denominators. Example: four matches among 50 reviews out of 20 total gives precision=0.08, recall=0.20. These counts describe the one deterministic set used for primary aliases, per-day records, relation shares and applicable bootstrap comparisons. Compatibility aliases under deterministic remain.

| Aggregation | Population/calculation |
|---|---|
| macro_precision_at_k_all_days | Mean daily precision over nonempty evaluated days |
| macro_precision_at_k_positive_days | Mean precision restricted to positive days (supporting slice) |
| micro_precision_at_k | Sum selected matches / sum selections |
| macro_recall_at_k_positive_days | Mean recall on positive days |
| micro_recall_at_k | Sum selected matches / sum positive observations |
| mean_false_alarms_per_day | Mean unmatched selections over nonempty days |
| mean_false_alarms_peaceful_days | Mean unmatched selections over nonempty no-positive days |

No-positive nonempty (“peaceful”) days have zero precision, undefined recall and k_d apparent false alerts. Empty days increment empty_days_count but have no daily denominators. Null/reasons handle empty aggregation populations. Relation-specific review consumes no additional budget. AP/AUROC ties remain threshold ties; the daily tie-breaker does not change them.

## Step 4 — Count incidents without confusing them with scenarios

Primary **incident coverage** is represented instances with ≥1 matched event selected / instances represented by matched events in the evaluated split. Count each once and preserve multi-memberships. Scenario-template coverage is separate. Missing incident IDs never fall back to scenario IDs, or vice versa. Zero represented instances is undefined. This is neither event recall nor complete campaign reconstruction; unobservable incidents and split overlap must be disclosed.

Chronological tie-breaking can favor morning events, so retain analytical uniform random-tie yield under expected_random_ties as a supporting check. It is not an actual selected set and does not replace primary event/incident metrics.

<details>
<summary>Supporting random-tie calculations and their assumptions</summary>

For a day's cutoff, n_>/p_> count events/matches strictly above it, n_=/p_= the tied pool, and r=k_d−n_> its remaining slots. Uniform selection without replacement gives:

```math
 \mathbb E[\mathrm{TP}_d]=p_>+r\frac{p_=}{n_=},\qquad
 \mathbb E[\mathrm{FP}_d]=k_d-\mathbb E[\mathrm{TP}_d].
```

Example: one positive above, two remaining slots among four tied events with two positives gives expected TP=2. If every tied event is selected, this reduces to the actual entire-tie yield. Supporting daily/macro/micro/false-alarm quantities use the primary aggregations with these expectations substituted, never mislabeled deterministic results.

For incident or scenario c, E_c,d is its matched event set on day d; m_c,d counts its tied events. Any above-cutoff member makes miss probability zero. Otherwise:

```math
 P(\mathrm{miss}\ c\mathrm{\ on\ day}\ d)=\begin{cases}
 1 & m_{c,d}=0,\\
 0 & r_d>n_{=,d}-m_{c,d},\\
 \dfrac{\binom{n_{=,d}-m_{c,d}}{r_d}}{\binom{n_{=,d}}{r_d}} & \mathrm{otherwise}.
 \end{cases}
```

This counts subsets avoiding all members divided by all possible tied subsets. The ratio also equals the product, for j=0…r_d−1, of (n_=,d−m_c,d−j)/(n_=,d−j). With independent daily random tie choices, probability of detecting c is one minus the product of daily miss probabilities over its active days. Average these detection probabilities over represented instances for supporting expected coverage (scenario_recall_at_k applies the chosen scenario memberships). This is conditional on fixed scores/labels and the specified random tie policy, not an attack/detection guarantee.

</details>


## Step 5 — Summarize seed variation and paired temporal uncertainty

`summarize_multi_seed_runs` retains each seed's metrics, mean and sample SD (ddof=1 with ≥2 seeds, reported 0.0 for one). Never average raw scores into an unplanned ensemble. Three-seed spread is not a confidence interval.

`run_paired_block_bootstrap` operates on saved predictions for ordered source-calendar days d₀…d_D−1:

1. Use length L=7 primary, with L=1/14 sensitivities. Effective length is min(L,D); there are max(1,D−min(L,D)+1) overlapping blocks.
2. With NumPy Generator(PCG64(seed)), draw ceil(D/min(L,D)) blocks uniformly with replacement and truncate to exactly D day occurrences. Do this for 2,000 replicates.
3. Apply identical occurrences to both models/all aligned seeds; mapping order does not change seed pairing. Repeated days remain separate occurrences.
4. Recompute pooled AP/AUROC from concatenated events, not averaged block metrics. For daily measures use the deterministic per-day quantities; this evaluation is O(D) per replicate.
5. Within each replicate average aligned seed differences A−B; report 95% percentile intervals, valid/undefined counts and random seed. Keep no-positive blocks and undefined replicates without redraw. interval_reliable is false below 95% valid.

`run_bootstrap_with_sensitivity` applies the three block lengths. Report evaluation duration/available blocks and limitations from sparse positives, drift/long incidents/short streams. Resampling conditions on fitted models and does not replay state/train again. Incident coverage stays descriptive. These are tools verified for M6, not final observed-model benefit evidence.

## Step 6 — Measure and save costs with clear boundaries

`ResourceTracker` uses perf_counter, synchronizing CUDA at timing boundaries when available. Distinguish adapter fit/epoch, warmup+training prefix reset/replay, validation scoring and excluded I/O/evaluation. Target inference includes batching/validation, causal features, transfers, scoring and updates:

```math
 \mathrm{ms\ per\ 1000}=\frac{T\times10^6}{N}.
```

T is target scoring seconds, N target events. Example T=2 seconds for 10,000 events gives 200 ms/1,000. It excludes loading/model loading, prefix replay, metrics and writing, which are reported separately. This is amortized processing, not per-event latency.

RAM is sampled process RSS every 10 ms plus boundaries; brief peaks may be missed. Missing RSS is null/reason, never Python allocation bytes mislabeled RAM. Scoring peaks exclude replay samples. Reset CUDA peaks per stage and initialize with current allocation; report allocated/reserved peaks separately in decimal MB. CUDA behavior was checked with a fake device, not a real GPU benchmark.

The classical fit wrapper includes preprocessing/internal replay and labels that measurement explicitly; it is not pure neural optimization. M5 adds actual neural instrumentation. Repeated fitting accumulates actual epoch counts. Save after evaluation/first write completes, then refresh resource metadata; that final summary_refresh_write_excluded write is not recursively timed as its own complete serialization.

The JSON fields remain model/split/seed, protocol_version/code_commit/data_version, split_manifest/checkpoint_id/config, run_status/counts/metrics/evaluation_settings/history_coverage/resources. Actual manifest propagation and complete-prefix/failure integration are recorded in 4.4. Removed score-component summaries remain historical at `75e8485:src/eval/metrics.py`, not an active requirement or unused archive.

## Verification and acceptance

Historical full suite: 101 passes (24 evaluator, 41 detector, 36 data), run with `python -B -m pytest -q -p no:cacheprovider --basetemp=<temporary directory>` in 4.1's clean environment. `tests/test_evaluator_contract.py` covers hand-calculated ties, distinct memberships, three-seed paired bootstrap, malformed inputs, RAM unavailability/transients, isolated CUDA peaks and completed saved timings. Original `tests/test_evaluator_synthetic.py` had seven comprehensive tests with analytical tolerance 1e-12; random-tie checks remain supporting only.

<details>
<summary>Repair and verification record — 7 November 2026</summary>

- Primary aliases, per-day records, incident/scenario coverage and shared-budget relation metrics now describe one deterministic selected set. Expected yields and detection probabilities remain labelled supporting checks; no extra per-relation review budget is allocated. The existing `deterministic` aliases remain for compatibility.
- `src/eval/validation.py` shares exact identity and successful-score checks between the evaluator and bootstrap. Missing/extra/duplicate keys, noninteger identities, nonfinite scores, absent status/reason columns, error statuses and nonnull success reasons are rejected. Invalid prediction runs retain the evaluator's failed/null-metric result when `strict=False`; malformed annotation/target populations fail before metrics. Pass annotations for the target split only, not the whole collection.
- Bootstrap daily statistics use deterministic selections. Reordered mappings of the same seed keys align correctly. Existing rules for paired blocks, repeated day occurrences, undefined replicates, three-seed differences and tied-threshold AP/AUROC remain unchanged. Incident coverage stays descriptive. Missing incident IDs no longer fall back to scenario templates, or vice versa.
- RAM is sampled during timed stages every 10 ms with boundary samples. The result is a sampled process-RSS peak, not an exact high-water guarantee; shorter spikes can be missed. Unavailable RSS is null with a reason, never Python allocations mislabeled as process RAM. Scoring peaks exclude replay samples. CUDA peaks are reset per stage and current allocation initializes a new tracker, preventing inherited earlier-run peaks. CUDA behavior is checked with a controlled fake device; no real GPU benchmark is claimed.
- The existing classical `fit` wrapper measures total adapter fitting, including internal preprocessing/history replay. This is explicitly labelled `training_measurement`; it must not be reported as pure neural optimization time. Neural epoch/optimization instrumentation belongs with the M5 adapter. Repeated measured training calls accumulate their epoch counts correctly.
- Batch iteration/validation now occurs inside scoring timing. Saved summaries refresh resource records after evaluation and the first JSON write finish. The final metadata-refresh write is excluded and labelled `summary_refresh_write_excluded`; there is no recursive claim that the summary times its own final write.
- Removed `DECOMPOSED_SCORE_COLUMNS`, `summarize_decomposed_scores`, exports, runner calls and result field. M5 may revisit justified diagnostics under M3's scalar-score contract. Previous implementation remains available in Git history at `75e8485:src/eval/metrics.py`; no unused archive copy is added.

**Tests:** the full suite completed with **101 passed** (24 evaluator, 41 detector, 36 data tests), using `python -B -m pytest -q -p no:cacheprovider --basetemp=<temporary directory>` in the clean setup from 4.1. See `tests/test_evaluator_contract.py` for hand-calculated deterministic ties, distinct incident/scenario identities, paired three-seed bootstrap differences, malformed inputs, transient RAM sampling/unavailable RSS, isolated CUDA peaks and completed saved timing records. Supporting random-tie tests retain independent analytical expectations. Aggregate verification is recorded in [verification/issue43_verification.json](../../verification/issue43_verification.json).

**Scope:** teammate review approval was reported by the project owner on 7 November 2026. No dataset/model experiment or real held-out scoring is performed for this repair. These integration steps are implemented and verified in [04.4](04-4-Integration-and-Runs.md): actual manifest propagation, complete replay-prefix validation, failed-run artifacts/summaries and full development baseline experiments. Bootstrap verification here prepares tools for M6; it does not establish model benefit.

</details>


Modules: metrics.py computes ranking/review/memberships; bootstrap.py computes seed/paired summaries; runner.py coordinates validation/provenance/resources; __init__.py exports public functions. See [aggregate evidence](../../verification/issue43_verification.json) and [4.4's later runs](04-4-Integration-and-Runs.md). No model experiment/real holdout scoring occurred during this issue's repair. Acceptance is unchanged; this rewrite reruns no historical model tests.

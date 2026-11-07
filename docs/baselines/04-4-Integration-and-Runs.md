# 4.4 — Integrated development runs and saved evidence

[Main M4 report](../milestones/04-Pipeline-and-Baselines.md) · [Issue #30](https://github.com/Hsenabbass/ADTG/issues/30)

**Status:** Complete/accepted for M4; teammate approval reported by project owner, 7 November 2026. Individual reviewer names were not supplied; another-machine reproduction remains M8 work. **Updated:** 7 November 2026.

## Goal and route

Connect the prepared data, causal baseline adapters and evaluator into **one traceable development experiment**. Read: fixed run plan → preflight population checks → fit/frozen replay/score → save and verify results → reproduce later on another machine.

M4 records working execution and fixed-setting measurements, not tuned performance ceilings or neural/test evidence. Original sources remain untouched and generated artifacts stay grouped locally.

## Step 1 — Run the declared configuration matrix

With the requirements.txt environment, use:

```sh
python -m src.eval.experiments --prepared-root "<prepared directory>" --output-root "<new runs directory>"
```

Use a fresh output directory; existing roots are not overwritten. Recorded outputs are under `prepared_m4_41_v2/runs/m4_v1/`. The entry point exposes only warmup/training/validation: pilot first, then full validation, then a fresh-process full EdgeBank repeat. No real-test option or test scoring. Pilot has no positives, so AP/AUROC stay undefined and support no selection claim.

Predeclared budget: **one configuration per method, no search, 7,200 seconds per worker**, batch target 500 with complete groups. Stochastic seeds 42/43/44, deterministic EdgeBank once at 42; pilot mechanics uses 42. Forest uses one job.

| Method | Settings |
|---|---|
| EdgeBank | Infinite memory, directed endpoint pair, binary unseen-pair score. |
| MIDAS-R | 2 sketch rows, 2,719 buckets, 60-second ticks, decay 0.5; documented causal adaptation. |
| Isolation Forest | 150 trees, `max_samples=auto`, `contamination=auto`, one-hot encoding, zero missing-elapsed imputation plus masks, 1h/24h causal counts. |

Three pilots + seven full validation fits/runs + one EdgeBank repeat = 11 workers. Stochastic repeats measure variability, not tuning trials. M6 must fairly tune all three baselines alongside learned comparisons with declared budgets that account for this previous exposure. Do not treat fixed settings as optimal or a final freeze.

## Step 2 — Validate identities and replay prefixes before fitting

Check each partition is nonempty, correctly labeled, increasing and complete, beginning at the expected zero-based identity; enforce chronological separation and adjacency across parts. Production runs verify the actual manifest SHA256, full/pilot namespace, counts, membership digests and time bounds. Annotation preparation identity must match; loaders preserve it in frame attrs. Bare synthetic frames are allowed for tests but marked manifest_verified=False, not production evidence.

Validation prefix is warmup+training. Final-test plumbing accepts restored checkpoints only with fit_detector=False and explicit validation prefix; M4 checked that path with artificial fixtures only. Reject future/equal/overlapping/missing prefixes or mixed preparations before fitting. Correct invalid input rather than reusing a partially updated detector.

## Step 3 — Fit, rebuild state and score complete groups

Fit on training where applicable, freeze parameters/preprocessing, reset and replay the full prefix, then score validation chronologically. Whole timestamp groups read earlier state before observed commits. Example: two actions at 09:00 cannot influence each other's score even when one computational batch holds both.

Forest execution computes causal features group by group then predicts the computational batch once; frozen trees read only those features, not later updated state. Prefix replay commits chronological arrays. Checked cached training features may be reused for fitting; live scoring includes feature construction. Dynamic/cached fitting, reset/replay and batch-size checks protected score equivalence. This changes cost, not information or the model definition.

Runtime fit/replay/scoring failures and timeouts retain all target rows: earlier successful chunks remain, failed/unknown rows get null score/reason. Mark the run invalid and primary metrics undefined. A failed worker stops the plan; never hide failed events or overwrite them with an unlabeled retry.

## Step 4 — Save results, then check the saved artifacts

Successful runs save predictions, evaluator/provenance/resources, a reset fitted-model checkpoint and hashes. Summaries retain seed-specific metrics and aggregate them without averaging scores. Costs separate preparation/loading/fit/replay/scoring/checkpoint write/evaluation. The fresh-process repeat tests repetition, not independent teammate portability.

**Recorded completed population:** 391,196 validation events, 814 matches, prevalence 0.002081, after 39,008 warmup and 1,825,644 training events. Run revision `7327406`. Final suite 116 passes; initial integration suite 115 passes. These are historical results, not tests executed by this readability edit.

| Method | Seeds | Pooled AP | AUROC | Micro Precision@50 | Micro Recall@50 | Incident coverage |
|---|---|---:|---:|---:|---:|---:|
| edgebank | 42 (deterministic) | 0.005191 | 0.579747 | 0.008148 | 0.040541 | 0.400000 |
| midas_r | 42, 43, 44 | 0.004989 ± 0.002199 | 0.514723 ± 0.008540 | 0.006914 ± 0.001283 | 0.034398 ± 0.006383 | 0.300000 ± 0.025000 |
| iforest | 42, 43, 44 | 0.003726 ± 0.000284 | 0.736238 ± 0.019277 | 0.000576 ± 0.000377 | 0.002867 ± 0.001877 | 0.050000 ± 0.025000 |

Fractions, not percentages; stochastic ± is three-seed sample SD, not a confidence interval. The deterministic repeat is not another seed. No model was selected or tuned from these outcomes.

| Method | Fit wall time, seconds | Prefix replay, seconds | Scoring, ms/1,000 events | Sampled peak RSS, MB |
|---|---:|---:|---:|---:|
| edgebank | N/A (no parameter fitting) | 68.39 | 57.77 | 1903.2 |
| midas_r | N/A (no parameter fitting) | 91.48 | 99.10 | 2086.3 |
| iforest | 5.84 | 3.63 | 81.12 | 5665.0 |

These are recorded CPU averages, not hardware-independent rankings. Forest fit includes preprocessing/internal replay, not pure optimization. Preparation/loading/checkpoint costs are separately stored; sampled RSS at 10 ms can miss brief spikes. Final metadata-refresh serialization is excluded.

All 11 workers passed. Predictions/artifact hashes and every saved metric dictionary recalculated identically; independent sorting/grouping confirmed selected positives, recall and coverage. All 103 input hashes stayed unchanged. Restored forest reproduced the first 1,024 validation scores exactly after full replay; fresh-process EdgeBank matched all predictions/metrics. [Aggregate evidence](../../verification/issue44_verification.json) supports these checks; detailed outputs/checkpoints remain local.

**Meaning:** absolute AP/review yield is low. MIDAS-R varies by seed. Untyped EdgeBank assigns every device event zero because its pair appeared earlier in session history. Forest AUROC is higher but top-50 yield is poor. Score direction, full populations and selected counts were checked; unfavorable findings were retained. None establishes deployment readiness or the proposed cross-relation contribution.

<a id="independent-teammate-reproduction--m8"></a>

## Step 5 — Preserve the reproduction recipe for M8

M4 passed local repetition/checkpoint tests and teammate approval. The owner explicitly moved independent reproduction on another machine to M8; it has not occurred and is not an M4 blocker. M8 reproduces a frozen final main result and representative baseline, updating this development recipe as needed.

```sh
python -m src.eval.experiments --worker --prepared-root "<prepared>" --output-root "<new repeat directory>" --dataset full --model edgebank --seed 42
```

Use matching revision/packages and each member's local prepared data. Compare source hashes and split membership first, then prediction identities/status/scores and metrics at tolerance 1e-12. Separate preparations may have different manifest hashes due to environment/time; retain each actual hash. Timing/RAM can differ. Record named teammate, date, command, environment and outcome before M8 sign-off. Load only trusted project checkpoints and keep them local.

**Handoff:** working runner, verified failure/identity/replay paths, baseline settings/results and artifacts. M5 adds neural training/controls; M6 owns fair tuning and frozen real-test comparisons; M8 owns cross-machine evidence. M4 acceptance and the absence of real held-out scoring remain unchanged.

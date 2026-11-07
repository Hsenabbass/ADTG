# 04.4 — Integrated development runs

**Team overview:** [Main M4 report](../milestones/04-Pipeline-and-Baselines.md). This file retains the detailed issue evidence.

**Updated:** 7 November 2026 | **Status:** Complete for M4; implementation/runs verified and teammate reviews approved, as reported by the project owner on 7 November 2026. Cross-machine reproduction is deferred to M8.

## Scope and entry point

Use `python -m src.eval.experiments --prepared-root "<prepared directory>" --output-root "<new runs directory>"` with the environment from `requirements.txt`. Original CSVs stay in the dataset folder. Store outputs in `prepared_m4_41_v2/runs/m4_v1/` so generated files remain grouped. Existing run roots are never overwritten.

The entry point loads only warmup, training and validation. It runs the fixed pilot first, then full validation, then repeats full EdgeBank in a fresh process. It never scores the real held-out test. The pilot has no positives and is for correctness/resources; AP/AUROC must remain undefined.

## Fixed plan before results

There is **one configuration per method and no parameter search**. Trial budget: one configuration, with the same 7,200-second cap per run; stochastic repetitions are not extra tuning trials. EdgeBank uses one seed because it is deterministic; MIDAS-R sketches and Isolation Forest use seeds 42, 43, 44. Pilot mechanics runs use seed 42. Batch size is 500 and Isolation Forest uses one job.

| Method | Settings |
|---|---|
| EdgeBank | Infinite memory, directed endpoint pair, binary unseen-pair score. |
| MIDAS-R | 2 sketch rows, 2,719 buckets, 60-second ticks, decay 0.5; documented causal adaptation. |
| Isolation Forest | 150 trees, `max_samples=auto`, `contamination=auto`, one-hot encoding, zero missing-elapsed imputation plus masks, 1h/24h causal counts. |

These are declared M4 development baselines, not claims of optimal settings. Their purpose is to check the complete pipeline, costs, artifact integrity and evaluation on real development data. M6.1 must declare fair search spaces/budgets for **all three** baselines; M6.2 tunes/selects them on full validation alongside learned models. M4 results are retained as starting configurations, not final tuned comparisons or performance ceilings. M5/M6 must preserve split/input rules and match/disclose tuning budgets before comparisons; any new search needs a new recorded budget and validation-only selection. Shared data-preparation cost, loading, fitting, replay, inference, checkpoint writing and evaluation are recorded separately.

## Integration checks and failure behavior

- All replay partitions are checked before fitting: nonempty correct split, increasing complete identities beginning at zero, strict timestamp separation and adjacency across parts. Manifest-backed runs additionally check the actual manifest SHA-256, full/pilot namespace, counts, membership digests and time bounds. Annotations must carry the same preparation identity. Loader frames retain that identity in `attrs`; bare low-level synthetic frames can still be used for tests, but are labelled `manifest_verified=False` and are not production evidence.
- Validation replay is warmup + training. Test replay is supported only for restored checkpoints with `fit_detector=False` and an explicit validation prefix. The real experiment entry point exposes no test option; the final lifecycle is tested on artificial fixtures only.
- Runtime fitting/replay/scoring failures preserve all target rows. Earlier successful chunks remain; unknown/failed targets have null scores and reasons. Summaries mark failed runs invalid and leave primary metrics undefined. Invalid input fails preflight before fitting; callers must correct it rather than retrying a partially updated detector. Timeouts preserve invalid target artifacts too. A failed worker stops the experiment plan.
- Successful runs save predictions, evaluation/provenance, a reset fitted-model checkpoint and checksums. Summaries aggregate seeds without averaging scores. The fresh-process repeat checks prediction equality; it does not replace independent teammate reproduction.

## Isolation Forest execution

The frozen forest now scores a computational batch once after causal features have been constructed timestamp group by timestamp group. Its tree predictions read only those features, not the subsequently updated history. Replay commits timestamp arrays directly. Fitting may reuse 4.1's checked training features; scoring computes elapsed times, masks and counts from live replay history, so scoring timing includes causal feature work. Dynamic/cached fitting, reset/replay and batch-size checks protect equivalence. No model information, score definition or split is changed by these execution improvements.

## Evidence and completion

Integration regressions cover future/equal/overlapping/missing replay, mixed namespaces, real manifest propagation, fit/replay/scoring/nonfinite failures, timeout artifacts and restored-checkpoint test replay on fixtures. Initial full suite: **115 passed**. Full-data results are recorded below after the fixed plan completed.

Completed: pilot/full runs, saved-result verification and teammate review approval reported by the project owner on 7 November 2026. The owner moved cross-machine reproduction to M8, so it is not an M4 acceptance requirement. No cross-machine reproduction is claimed.

## Independent teammate reproduction — M8

This recipe is retained for the M8 reproduction task, not required before M5. M8 should reproduce a frozen final main result and a representative baseline on another machine, updating this development-run recipe as needed. Use the same code revision/package versions and each member's local prepared dataset. To repeat just EdgeBank in a new directory:

```sh
python -m src.eval.experiments --worker --prepared-root "<prepared>" --output-root "<new repeat directory>" --dataset full --model edgebank --seed 42
```

Compare source checksums and split membership digests first, then prediction identities/statuses/scores and evaluation metrics (tolerance 1e-12). Separately prepared manifest hashes can differ because they record environment and preparation time; each run must retain its own actual manifest hash. Timing/memory need not be identical on another machine. Record the teammate, command, environment, comparison outcome and date before M8 sign-off. Checkpoints stay local and should only be loaded from trusted project outputs.

Future M6 tuning budgets must account for the M4 development configurations already tried. A new validation-only search requires a new declared budget and fair limits; none of these M4 results are held-out research evidence.


## Completed development results — 7 November 2026

All 11 planned worker runs passed: 3 pilot runs, 7 main full-validation runs and a fresh-process EdgeBank repeat. Each full run scores all **391,196 validation events** (814 incident observations; prevalence **0.002081**), after the 39,008-event warmup and 1,825,644-event training partition. Source code revision: `7327406`. The final test suite passed **116 tests**.

| Method | Seeds | Pooled AP | AUROC | Micro Precision@50 | Micro Recall@50 | Incident coverage |
|---|---|---:|---:|---:|---:|---:|
| edgebank | 42 (deterministic) | 0.005191 | 0.579747 | 0.008148 | 0.040541 | 0.400000 |
| midas_r | 42, 43, 44 | 0.004989 ± 0.002199 | 0.514723 ± 0.008540 | 0.006914 ± 0.001283 | 0.034398 ± 0.006383 | 0.300000 ± 0.025000 |
| iforest | 42, 43, 44 | 0.003726 ± 0.000284 | 0.736238 ± 0.019277 | 0.000576 ± 0.000377 | 0.002867 ± 0.001877 | 0.050000 ± 0.025000 |

Values are fractions, not percentages. Stochastic entries show mean ± sample standard deviation across three seeds, not confidence intervals. EdgeBank uses one deterministic run; its repeat is a reproducibility check, not an extra seed. No model was selected or tuned from these results.

| Method | Fit wall time, seconds | Prefix replay, seconds | Scoring, ms/1,000 events | Sampled peak RSS, MB |
|---|---:|---:|---:|---:|
| edgebank | N/A (no parameter fitting) | 68.39 | 57.77 | 1903.2 |
| midas_r | N/A (no parameter fitting) | 91.48 | 99.10 | 2086.3 |
| iforest | 5.84 | 3.63 | 81.12 | 5665.0 |

Costs are observed CPU measurements on the recorded environment, averaged over the listed main runs. Fit wall time includes preprocessing/internal replay; it is not pure optimization time. Initial loading, shared data preparation and checkpoint-writing costs are stored separately. RSS is sampled at 10 ms and can miss brief spikes. Final metadata-refresh serialization is excluded. Do not treat these implementation timings as hardware-independent method rankings.

**Checks:** all prediction tables and artifact hashes passed; all saved metric dictionaries recalculated identically. Independent sorting/grouping also confirmed daily selected positives, recall and incident coverage for every run. All 103 source-input checksums remain unchanged. A restored real Isolation Forest checkpoint reproduced the first 1,024 validation scores exactly after full prefix replay. The fresh-process EdgeBank predictions and metrics matched exactly. Aggregate evidence: [issue44_verification.json](../../verification/issue44_verification.json). Detailed outputs and checkpoints stay local under `prepared_m4_41_v2/runs/m4_v1/`.

**Observed limits:** absolute AP/review yield remains low. MIDAS-R has visible seed variation. EdgeBank gives every device event score zero, consistent with its untyped pair memory and M2's finding that device pairs already have session history; it cannot distinguish those device events. Isolation Forest has higher AUROC but very poor top-50 review yield: these summarize different parts of the ranking. Score direction, complete populations and selected-positive counts were checked; poor results were retained, not used to change settings. These results do not establish a deployment-ready detector or our later cross-relation contribution.

**Acceptance update (7 November 2026):** the project owner reported teammate approval of the work and explicitly deferred reproduction on another machine to M8. M4 is accepted under that scope; automated fresh-process/checkpoint checks passed, while cross-machine reproduction remains unperformed. No real held-out test events or annotations were loaded during these development runs.

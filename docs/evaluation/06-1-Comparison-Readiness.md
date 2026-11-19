# 6.1 — Comparison readiness

**Milestone:** [M6 plan](../../Plan/Milestones/06-Controlled-Evaluation.md) · [Main report](../milestones/06-Controlled-Evaluation.md)

**Status:** The proposed model’s 10K, 25K and 50K five-epoch runs are complete. The matched references at 10K, 25K and 50K are complete. Tuning is pending.

**Updated:** 19 November 2026

**Contributors:** Codex (setup, execution and verification). The project owner handles review and acceptance. M6 acceptance is pending.

**GitHub:** [#37](https://github.com/Hsenabbass/ADTG/issues/37) — open in [M6](https://github.com/Hsenabbass/ADTG/milestone/6).

## Goal and dependencies

Prepare a defensible comparison using the accepted M5 handoff. Accept 6.1A separately; close this issue only after 6.1B integrates the accepted M5 package and all required implementations are ready.

## AUB lab benchmark

**First lab task for Wednesday, 18 November 2026.** M5 optimized the main ADTG model and measured it on the Mac. This lab session measures the same model on an AUB i9 CPU so the team can budget longer runs.

1. Clone ADTG onto the lab desktop. Download and prepare CERT r5.2 locally using the [setup guide](../../START_HERE.md) and [dataset access record](../data/02-2-Access-and-Selection.md#source-access-and-credibility). Open Codex in the checkout and ask it to follow this section.
2. Run **one epoch at 10K, then 25K, then 50K training targets**, checking each result before moving up. Start with the [same 10K window and settings measured on the Mac](../models/05-7-Runtime-Optimization.md#10k-cold-and-warm-on-mac-cpu). Extend that window for larger runs, keeping whole timestamp groups and replaying the required earlier history. Use the proposed model on CPU with fixed settings. Use training observations only.
3. Record the exact CPU, Git revision, preparation manifest, target count, setup time, training time and any failures. Use the measured time to decide what fits in **5 or 10 hours**. Leave room for validation when budgeting later tuning runs.

| Training targets | Mac CPU, one epoch | AUB i9 CPU, one epoch |
|---|---:|---:|
| 10K | 17–18 min measured | 12–19 min estimated |
| 25K | 43–50 min estimated | 30–48 min estimated |
| 50K | 1.4–1.7 h estimated | 1.0–1.6 h estimated |

These are training times. Setup and validation add time. The longer runs and tuning schedule remain decisions for M6 after the lab measurements.

## Mac 25K diagnostic

The AUB 10K run and this Mac run answer different questions. The Mac run checks the optimized proposed model's one-epoch train, checkpoint and validation workflow on a larger sample. It is a diagnostic for the setup and cost. The M3 selection and held-out protocol still applies.

- **Training.** Start at the same chronological training offset as the 5.7 Mac benchmark and extend to 25,000 targets. The last timestamp group adds seven rows, for **25,007 targets** at zero-based offsets `[912664, 937671)`. The fit uses the full genuine earlier history and no training labels. This one window provides a runtime measurement for its histories.
- **Validation.** Partition the manifest-backed validation stream into chronological blocks of up to 32 events, keeping entire timestamp groups. With seed 42, take blocks containing the middle labeled event of each represented incident, up to half the row budget. Fill the remaining budget with seeded blocks containing no labeled positive. The frozen sample has **2,500 events across 90 blocks**, with **58 labeled positives from 40 distinct incidents**. This gives fewer labels from any single burst and preserves ordinary activity. The selection uses annotations before model scoring. The model uses genuine observations only.
- **Replay and evidence.** Save and restore the epoch-one checkpoint. Replay all warmup and training events and the validation gaps before each scored block. Save matching timestamps' scores in event order, checkpoint hash, training audit, training and validation times, peak sampled RAM, and any failure. Report AP and AUROC for this fixed subset. Its positive fraction is 2.32%, so its AP applies to this enriched subset. Freeze the same event IDs for any later matched diagnostic.
- **Budget.** Use Mac CPU with four intra-op threads and one inter-op thread. Expect roughly 43–50 minutes for training, plus setup and validation. The runner checks a two-hour wall limit, 8 GiB sampled RAM limit, 512 MiB artifact limit and 15 GiB free disk floor.

The [pilot runner](../../tools/m6_mac_pilot.py) separates `prepare` from `run`. Preparation writes the immutable event membership, preparation identity and runner hash to `local_outputs/m6_mac_25k_2026-11-17/plan.json`. The run checks that plan before fitting. Use a fresh local output directory and keep data-bearing artifacts local.

```sh
python -B -m tools.m6_mac_pilot run --prepared "$PREPARED" \
  --plan local_outputs/m6_mac_25k_2026-11-17/plan.json \
  --output local_outputs/m6_mac_25k_2026-11-17/run
```

The standalone one-epoch check remains in the local audit at `local_outputs/m6_mac_25k_2026-11-17/run/`. The five-epoch run below is the 25K comparison record.

### Five-epoch Mac learning curve

A fresh fit reused the frozen 25,007 training targets, 2,500 validation events, seed 42 and model settings. One optimizer ran through all five epochs. Checkpoints at epochs 1, 3 and 5 were restored separately for validation. Recall at 50 counts how many of the 58 positives appear in the 50 highest scores across this subset. Ties use ascending event ID.

| Epoch | Training time while awake | Validation time | AP | Positives in top 50 | Recall at 50 |
|---:|---:|---:|---:|---:|---:|
| 1 | 42 min 43 s | 1 min 59 s | 0.4593 | 26 | 44.8% |
| 2 | 43 min 2 s | — | — | — | — |
| 3 | 43 min 14 s | 2 min 1 s | 0.5000 | 29 | 50.0% |
| 4 | 43 min 22 s | — | — | — | — |
| 5 | 43 min 19 s | 2 min 5 s | 0.3388 | 20 | 34.5% |

Total active run time was 3 h 42 min, or about 4 h 2 min on the clock. The Mac power log records a lid-close sleep in epoch 4. Peak sampled process RAM was 5.33 GB. The epoch-one scores matched the previous run byte for byte. The three checkpoint hashes, frozen event IDs, AP and recall were verified from the saved artifacts.

Among the measured checkpoints, epoch 3 had the highest AP and recall. Epoch 5 had lower training event loss and worse detection on this subset. This single-seed curve does not establish a stopping rule or whether the proposed model beats the matched reference. Hold off on 10 epochs while establishing the matched comparison and evaluation plan. No held-out scoring ran.

The [learning-curve runner](../../tools/m6_mac_learning_curve.py) reuses the frozen plan and validation code. Local artifacts are under `local_outputs/m6_mac_25k_2026-11-17/learning_curve/`.

### Overnight 50K Mac diagnostic

The frozen run extends the 25K window from the same training offset to **50,001 targets** at zero-based offsets `[912664, 962665)`. One extra row keeps the final timestamp group intact. It retains the original 25K events and adds later training events, with the same causal replay. This isolates the effect of extending this particular window and gives the model more updates per epoch.

Start from seed 42 and fresh weights. Train the proposed model for five epochs with the same settings and one continuous optimizer. Score 5,000 frozen validation events at epochs 1, 3 and 5. Keep the original 2,500 events and add seeded complete blocks containing no labeled positives. The expanded set retains 58 positives from 40 incidents. Record AP, recall at 25, 50, 100 and 250, training and validation times, sampled RAM, checkpoints and failures. Compare the models on shared validation events. Use this as a training-size diagnostic under the existing M3 evaluation scope. Keep held-out data untouched.

The 25K timings project to about **7 h 15 min** including validation if cost scales roughly with target count. Allow **7–9 hours awake** because the added histories can cost more to process. The runner guards at 12 hours of active elapsed time, 8 GiB sampled RAM, 512 MiB of output and a 15 GiB free-disk floor. Use AC power and leave the lid open. On the 25K run, closing the lid suspended training despite `caffeinate`.

The executed plan is preserved at `local_outputs/m6_mac_50k_2026-11-18/plan_5k.json`. It includes the full 25K training window and retains every original validation event.

#### Overnight results

All five epochs finished on the Mac CPU with 50,001 targets and 199 optimizer steps per epoch. Total time was **7 h 23 min 19 s** and peak sampled process RAM was **5.11 GB**. Process-tree RAM was unavailable. Training at epochs 2 and 4 took 1 h 26 min 30 s and 1 h 26 min 27 s, respectively.

| Epoch | 50K training | 50K validation | 50K AP | Recall at 25 | Recall at 50 | Recall at 100 | Recall at 250 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 h 26 min 4 s | 3 min 43 s | 0.2782 | 22.4% | 22.4% | 24.1% | 53.4% |
| 3 | 1 h 26 min 20 s | 3 min 42 s | 0.2049 | 17.2% | 32.8% | 37.9% | 41.4% |
| 5 | 1 h 26 min 28 s | 3 min 42 s | 0.1296 | 17.2% | 17.2% | 22.4% | 24.1% |

The recall denominator is 58 labeled positives. We restored the three saved 25K checkpoints and scored the same 5,000 events without fitting again. Both training sizes use the proposed model.

| Epoch | 25K AP | 50K AP | 25K recall at 50 | 50K recall at 50 | 25K recall at 100 | 50K recall at 100 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.4121 | 0.2782 | 43.1% | 22.4% | 46.6% | 24.1% |
| 3 | 0.4680 | 0.2049 | 50.0% | 32.8% | 56.9% | 37.9% |
| 5 | 0.3006 | 0.1296 | 31.0% | 17.2% | 36.2% | 22.4% |

The 25K fit led at all recorded checkpoints on AP, recall at 50 and recall at 100. This ordering also held on the original 2,500 events. The 50K fit had 199 updates per epoch versus 100 for 25K, so equal epochs compare a combined change in training data and update count. On this one seed and window, extending the training set took about twice as long and did not improve the diagnostic. The best observed checkpoint was 25K at epoch 3. These tables compare proposed-model training sizes. The matched reference results are recorded below.

We verified all six checkpoint hashes, score coverage and metrics. Rescoring the 25K checkpoints reproduced their original metrics on the shared 2.5K events. Local evidence is under `local_outputs/m6_mac_50k_2026-11-18/`. The `run/` directory holds the fit artifacts and `comparison/comparison.json` records both shared-population comparisons and the 25K rescoring times.

### 10K proposed run and reference comparison

The comparison uses one continuous five-epoch fit per model and size, with validation at epochs 1, 3 and 5. Use the original validation population for each proposed/reference pair: 1K at 10K, 2.5K at 25K and 5K at 50K. The shared 5K and 1K tables compare proposed-model sizes. Earlier training-only timing checks and the standalone 25K check are historical audit evidence.

The 10K proposed fit used the first 10,000 events of the 25K window, offsets `[912664, 922664)`, with complete timestamp groups. For validation, select exactly 1,000 events from the original 2,500. Keep the complete timestamp group of every labeled positive, then fill with seeded timestamp groups containing no labeled positives. This preserves all 58 positives across 40 incidents and gives 942 events without a positive label. Replay the genuine observations between sampled groups. Keep the same seed, model settings, AP, recall cutoffs and timing records. The frozen plan and run artifacts are local.

```sh
caffeinate -is python -B -m tools.m6_mac_learning_curve \
  --prepared "$HOME/Desktop/CERT r5.2/prepared_m4_41_v2" \
  --plan local_outputs/m6_mac_25k_2026-11-17/plan.json \
  --extended-plan local_outputs/m6_mac_10k_2026-11-18/plan_1k.json \
  --output local_outputs/m6_mac_10k_2026-11-18/run
```

The 10K run finished in **1 h 29 min 22 s**, with **5.24 GB** peak sampled process RAM. It completed 40 optimizer updates per epoch. Training for epochs 2 and 4 took 17 min 6 s and 16 min 59 s, respectively.

| Epoch | 10K training | Validation | 10K AP | Recall at 50 | Recall at 100 |
|---:|---:|---:|---:|---:|---:|
| 1 | 17 min 22 s | 1 min 7 s | 0.4434 | 43.1% (25/58) | 53.4% (31/58) |
| 3 | 17 min 8 s | 1 min 7 s | 0.4792 | 46.6% (27/58) | 50.0% (29/58) |
| 5 | 17 min 5 s | 1 min 6 s | 0.5145 | 50.0% (29/58) | 56.9% (33/58) |

Filtering the saved 25K and 50K predictions to the same 1,000 events gives these AP results:

| Epoch | 10K AP | 25K AP | 50K AP |
|---:|---:|---:|---:|
| 1 | 0.4434 | 0.5893 | 0.4194 |
| 3 | 0.4792 | 0.6131 | 0.4004 |
| 5 | 0.5145 | 0.4946 | 0.2419 |

Epoch 5 was the strongest measured 10K checkpoint. The strongest overall AP on this subset was 25K at epoch 3, with 31 of 58 positives in the top 50. The 25K epoch-one checkpoint had the highest recall at 100, with 41 of 58. Verified the three 10K checkpoint hashes, score coverage and saved metrics. The local `run/summary.json` and `comparison_1k.json` in `local_outputs/m6_mac_10k_2026-11-18/` include recall at 25 and 250.

The reference comparison uses five epochs at each training size. For each size, match the proposed run’s training window, seed, genuine replay, validation IDs and checkpoint schedule. The reference sets the cross-relation loss weight to zero. To compare all three training sizes on equal footing, filter the saved 25K and 50K predictions to the same 1,000 IDs and recompute the metrics. Keep their existing 5K results in the record. This smaller subset has a 5.8% positive fraction by construction. Its metrics describe this development diagnostic.

#### Matched 10K reference results

The reference ran all five epochs on the same 10K training window, seed 42 and 1K validation set. The auxiliary weight was zero for the reference and 0.5 for the proposed model. Event-contrast and optimizer-boundary hashes matched in all five epochs. The first preflight rejected a representation mismatch in the run configuration before training. Normalizing the configuration to its recorded JSON format and accounting for the reference’s implicit variant fixed the check.

| Epoch | Reference training | Reference validation | AP, reference / proposed | Recall at 50, reference / proposed | Recall at 100, reference / proposed |
|---:|---:|---:|---:|---:|---:|
| 1 | 15 min 46 s | 1 min 5 s | 0.4575 / 0.4434 | 43.1% / 43.1% | 51.7% / 53.4% |
| 3 | 15 min 53 s | 1 min 6 s | 0.4602 / 0.4792 | 44.8% / 46.6% | 48.3% / 50.0% |
| 5 | 15 min 43 s | 1 min 6 s | 0.5002 / 0.5145 | 44.8% / 50.0% | 55.2% / 56.9% |

The reference took **1 h 22 min 23 s** total versus **1 h 29 min 22 s** for the proposed model. At epoch 5 the proposed model found three more positives in the top 50 and one more in the top 100. At the tighter top-25 cutoff, the reference found 23 positives versus 21 for the proposed model. These differences come from one seed and the enriched validation subset.

The local `reference_comparison.json` stores AP, AUROC, recall at 25, 50, 100 and 250, and timings. We verified all six checkpoint hashes and recomputed metrics from the saved scores. The 25K reference was subsequently run as recorded below. The 50K reference subsequently completed as recorded below.

#### Matched 25K reference results

The reference completed five epochs with the same 25,007 training events, original 2,500 validation IDs, seed, settings and optimizer boundaries as the proposed model. Only the auxiliary objective was disabled. All five paired event-plan and optimizer-boundary hashes matched.

| Epoch | Reference training | Reference validation | AP, reference / proposed | Recall at 50, reference / proposed | Recall at 100, reference / proposed |
|---:|---:|---:|---:|---:|---:|
| 1 | 39 min 1 s | 2 min 3 s | 0.4127 / 0.4593 | 41.4% / 44.8% | 48.3% / 50.0% |
| 3 | 38 min 50 s | 2 min 2 s | 0.4368 / 0.5000 | 39.7% / 50.0% | 69.0% / 62.1% |
| 5 | 39 min 50 s | 2 min 1 s | 0.3747 / 0.3388 | 36.2% / 34.5% | 50.0% / 56.9% |

The reference consumed **3 h 23 min 4 s** of active run time and peaked at **5.16 GB** sampled process RAM. Lid-close sleep suspended the process during epoch 4. After wake, CPU activity and completion confirmed that the same process resumed. Actual time away from the computer includes that sleep interval.

The proposed model led on AP and recall at 50 at epoch 3, the best AP checkpoint for both fits. The reference led on recall at 100 at epoch 3 and AP at epoch 5. This single-seed result is mixed and does not establish a general gain. The original 2.5K subset is the comparison population here.

Verified six checkpoint hashes, complete score membership, AP, AUROC and recall at 25, 50, 100 and 250. Local evidence is in `local_outputs/m6_mac_25k_2026-11-17/reference/` and `reference_comparison.json`. The 50K reference subsequently completed as recorded below.

#### Matched 50K reference results

The reference completed five epochs on the same 50,001 training events, seed 42, model settings and 5,000 validation IDs as the proposed model. The reference auxiliary weight was zero. Event-plan and optimizer-boundary hashes matched in all five epochs.

| Epoch | Reference training | Reference validation | AP, reference / proposed | Recall at 50, reference / proposed | Recall at 100, reference / proposed |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 h 17 min 25 s | 3 min 40 s | 0.2908 / 0.2782 | 24.1% / 22.4% | 25.9% / 24.1% |
| 3 | 1 h 18 min 7 s | 3 min 41 s | 0.2691 / 0.2049 | 27.6% / 32.8% | 27.6% / 37.9% |
| 5 | 1 h 18 min 31 s | 3 min 42 s | 0.2107 / 0.1296 | 22.4% / 17.2% | 25.9% / 22.4% |

Total reference runtime was **6 h 41 min 10 s**, versus **7 h 23 min 19 s** for the proposed model. Peak sampled process RAM was **5.87 GB**. The reference led on AP at all three checkpoints, while the proposed model led on recall at 50 and 100 at epoch 3. Both models lost AP from epoch 1 to epoch 5 on this subset. This mixed single-seed evidence does not establish a general improvement from the auxiliary objective.

The local `local_outputs/m6_mac_50k_2026-11-18/reference_comparison.json` records AP, AUROC, recall at 25, 50, 100 and 250, and checkpoint timings. Checkpoint hashes, full score coverage, metrics and matching event/update plans were verified. The temporary training environment lost package files after fitting; metric verification used a new temporary environment and the saved scores. All three sizes now have a completed proposed/reference diagnostic pair. Validation populations differ by size, so cross-size ranking requires the shared-ID comparisons already recorded. No held-out scoring was performed.

The [aggregate evidence](../../verification/m6_mac_diagnostics.json) records all six completed fits, configurations, checkpoint and score hashes, metrics, timing and resource measurements. Raw observations, event memberships and checkpoints stay local.

## Existing foundation

Planning reviewed the project instructions, M3's approved protocol, M4's completion/run record, current M5 exit requirements, M6–M8 plans and evaluation/loader interfaces. It did not execute models or inspect real held-out records.

| Existing work | Reuse and limits |
|---|---|
| [M1](../milestones/01-Research-Foundations.md) and [M2](../milestones/02-Data-Feasibility.md) | Contribution is explicit learning, not typed inputs alone. CERT label/history/local-use limits remain. |
| [M3](../milestones/03-Study-Design.md) and [comparison detail](../protocol/03-2-Evaluation-and-Comparisons.md) | Settled losses, controls, fairness, chronological replay, metrics and uncertainty; do not redesign them in M6. |
| [M4](../milestones/04-Pipeline-and-Baselines.md), [4.4](../baselines/04-4-Integration-and-Runs.md), [verification](../../verification/issue44_verification.json) | Recorded 116 tests and 11 fixed-setting development workers. Preserve their evidence; no need to repeat them merely to prepare M6. These are not tuned final comparisons. |
| [M5 plan](../../Plan/Milestones/05-Model-Development.md) and [5.6](../models/05-6-Pilots-and-M6-Handoff.md) | M5 delivered the model, causal replay, checkpoint checks and measured Mac runtime. The bounded handoff and its comparison limits are accepted. |
| Current source | src/eval/experiments.py is a fixed classical-only development plan, not a general tuning service. Reuse runner replay/failure/provenance guards, metrics, ResourceTracker and bootstrap/seed tools; load_development excludes real test and annotations. |
| [M7](../../Plan/Milestones/07-Analysis-and-Extensions.md) and [M8](../../Plan/Milestones/08-Report-and-Release.md) | Prepare claim/evidence and reproduction inputs now; final analysis and another-machine reproduction retain their later ownership. |

No evidenced missing M4 prerequisite requires reopening it. M6 preparation extends orchestration/specifications where needed; M5 core behavior remains M5 work.

## 6.1A — Independent preparation

- [ ] Inventory baseline configuration support and propose bounded search dimensions for EdgeBank retention/scores, MIDAS-R ticks/decay/sketches and Isolation Forest trees/samples/features/windows.
- [ ] Design configurable trial execution and records around existing adapters/evaluator. Specify trial/configuration/checkpoint/seed identities, caps, stop/failure rules, artifact validation and cumulative budget accounting; use artificial fixtures when implementation is later authorized.
- [ ] Draft statistics and comparison specifications: target populations, paired gain, per-seed aggregation, deterministic ties, uncertainty assumptions, undefined cases and interpretation. Reuse M3 definitions and existing bootstrap tools.
- [ ] Draft freeze/run/reproduction schemas and traceability checks for 6.3/6.4. Keep actual M5 history, checkpoints, resource caps and learned search spaces provisional.
- [ ] Check baseline source/data/checkpoint identities and retain M4's previous settings in the trial inventory. Avoid loading test data or repeating full runs.
- [ ] Record preparation findings, reusable interfaces, unresolved choices and how each depends on M5. No model or benchmark winner is chosen here.

**6.1A exit:** baseline/search and statistics specifications, shared records/interfaces and artificial-check plan are concrete. This is not full comparison readiness.

## 6.1B — Integrated readiness after M5

Use the [5.7 timing evidence](../models/05-7-Runtime-Optimization.md) to price each fit and checkpoint evaluation. Propose the training-size ladder, sample membership rules, checkpoint cadence and a total budget before search. If validation or test scoring is reduced, use shared populations, define how incident support and daily metrics will be handled, and record any needed M3 amendment before quality comparisons. Apply the accepted M5 exit criteria when reviewing the handoff. [Proposed M6 scope](../../Plan/Milestones/06-Controlled-Evaluation.md#resource-focused-scope)

- [ ] Verify the accepted bounded M5 handoff, including the matched fit and checkpoint checks, causal/context/loss/eligibility evidence, formal arguments, costs and development ledger. Carry the accepted strict-shuffle and joint-encoder limits into the comparison plan.
- [ ] Finalize the comparison/input/history matrix, including tabular window alignment, common auxiliary eligibility, training-step/capacity matching, source adaptations and exclusions.
- [ ] Declare actual small grids and equal validation-scored trial allowances/per-trial compute caps, checkpoint accounting, stopping and seed/selection rules. Reconcile M4, all M5 development and any explicitly approved early classical tranche before further search.
- [ ] Resolve practical-usefulness criteria and any instructor approval needed by dependent work. Record prior validation exposure honestly; this is not a claim of a previously unseen validation set.
- [ ] Include an optional additional learned baseline only with a reason, suitable source/license/adaptation checks and protected extra budget. It does not replace required controls or consume reporting/core comparison resources.
- [ ] Check implementations, schema, manifest, preprocessing, causal replay, complete failures and score direction on development/artificial inputs. Return core model defects to M5.
- [ ] Record dated readiness acceptance and unresolved nonblocking limitations, with project-owner acceptance under the current review arrangement.

## Formal contract and evidence

Specify orchestration pseudocode and claims for complete membership, frozen replay and failed-run exclusion. State assumptions, code/test links and source results under the [mathematical standard](../DOCUMENTATION.md#mathematical-specification-and-evidence). A convenience interface or valid-looking metric is not proof of comparability.

**Done when:** both packages have evidence and all required comparisons can enter 6.2 under a predeclared fair plan. Record commands, checks and actual outcomes here during work; none exist from this planning update.

**Handoff:** readiness/decision record, comparison matrix, actual budgets/search spaces, interfaces and cumulative history for 6.2.

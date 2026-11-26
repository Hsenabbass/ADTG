# 6.1 — Shared experiment pipeline

**Milestone:** [M6 plan](../../Plan/Milestones/06-Controlled-Evaluation.md) · [Main report](../milestones/06-Controlled-Evaluation.md) · [Issue #37](https://github.com/Hsenabbass/ADTG/issues/37)

**Updated:** 26 November 2026. **Status:** Revised design for review. **Planning contributor:** Codex. **Implementation and review:** Pending assignment and evidence.

## Goal and reading route

Run a declared set of experiments through one local workflow. The workflow should restore and validate many checkpoints without custom scripts for each comparison. Start with the comparison contract, then follow a candidate from configuration through fit, replay, scoring and recorded outcome. Finish with the first end-to-end check and the measured handoff to 6.2. Earlier development evidence follows the current plan for trial accounting.

## Comparison contract

A **study specification** is the versioned input that describes the data, methods, allowed configurations, random seeds, checkpoint schedule and budgets. A **model adapter** is the model-specific code that fits a model, restores its fitted state and implements chronological scoring through a shared interface. For a model with no parameter fitting, the adapter still records its configuration and rebuilds its streaming state from the same prefix. For a neural model, a **checkpoint** includes fitted weights and the preprocessing state or exact reference needed to restore them. Streaming history is rebuilt for scoring.

In this study R means adding the other-history replacement exercise to graph model training. The table specifies the starting study with the accepted one-hop model. Recheck affected inputs, replay, eligibility and control matching for any candidate advanced during model development in 6.2. The primary pair, the specificity controls and the baseline comparisons answer different questions. [Model development in 6.2](06-2-Validation-Tuning-and-Selection.md#develop-the-proposed-model-before-final-tuning)

| Comparison | Shared and deliberately varied conditions |
|---|---|
| **Primary R-on versus R-off** | Match input features, capacity, history access, training target IDs, per-seed initial weights, ordinary event contrast plans, optimizer boundaries and checkpoint pass. Enable the accepted M5 R loss at weight 0.5 for R-on and use weight zero for R-off. R-on uses ordinary M5 R eligibility. Both score genuine histories. |
| **Same-relation auxiliary** | Compare a proposed fit restricted to the common auxiliary-eligible targets with a fit that swaps same-relation history there. Match weight, repeated genuine positive, contrast counts, event exercise, steps, capacity and tuning opportunity. Event training keeps its ordinary eligibility. Measure common coverage by relation and report this comparison separately from the broader primary pair. |
| **Shuffled training** | Replace other-history alignment consistently on every training input path through seeded causal, matched reassignments. Preserve genuine observed state. Match the comparator's eligible training targets, losses and contrast counts and evaluate both on genuine histories. Define the shared support and audit positive, event-alteration and auxiliary input paths explicitly. |
| **Inference disruption** | Rescore the frozen R-on checkpoint with a fixed seeded causal replacement of other history under the predeclared intervention. Keep its original predictions and genuine state. This is a sensitivity check. |
| **Classical baselines** | Tune EdgeBank, adapted MIDAS-R and Isolation Forest on the same validation targets under the shared budget. Record their method-specific features and causal update rules. EdgeBank and MIDAS-R intentionally use endpoint-based information. Compare Isolation Forest's rolling counts and elapsed inputs against the one-hop count windows and retention by scope. The accepted one-hop default has 24-hour counts and retains up to eight events per group, including older ones where available. |

Each graph variant uses strictly earlier warmup/training donors and separates eligibility for the ordinary event exercise and the auxiliary exercise. An audit must identify accepted units, rejections and donor differences such as recency or available volume. Matching counts and occupancy alone leaves possible differences in donor difficulty. Check the same-relation and shuffled controls on synthetic cases and measure feasibility on training observations before promising a comparison. If shared support or cost prevents a required comparison, record the effect on the claim and obtain an explicit scope decision under M3 before selection. [Approved comparison definitions](../protocol/03-2-Evaluation-and-Comparisons.md#step-3--isolate-the-extra-objective-with-controls) · [One-hop design](../models/05-1-Design-and-Development-Contract.md) · [Swap audit](../models/05-4-Cross-Relation-Objective-and-Controls.md)

## Runner design

The runner owns the canonical prepared manifest, split access, whole timestamp groups, run identity, limits, checkpoint cadence, prediction validation, evaluator invocation and result records. The adapter owns training, native model state and score calculation, train-only preprocessing where applicable, and allowed model-specific history or interventions. Use the M4 interfaces and evaluator where they already provide these behaviors. Adapters receive observed data only. The evaluator joins annotations after predictions are saved and returns aggregate selection metrics.

Each adapter declares the configurations and checkpoint steps it accepts, whether its fit is deterministic, and which study interventions it supports. Adding a model should require its adapter, supported candidate definitions and targeted checks. Keep candidate generation and result ranking separate from execution so both can change with a versioned study specification while replay, validation and accounting stay common.

Use three levels of identity. A configuration names the adapter, variant and normalized settings. A planned evaluation binds that configuration to the study, seed, training targets, checkpoint step and canonical validation population. An attempt records a particular execution, including its environment, run status and timestamps. Tie the saved checkpoint and predictions to content hashes. Within a matched pair, also record the common configuration and field-level differences permitted by the treatment. Configuration normalization and fit/scoring identities need to distinguish changes to preprocessing, training membership, seeds and history while permitting repeated attempts to retain the same planned evaluation.

A worker executes one fit per configuration and seed and saves checkpoints at declared steps. A separate scoring instance restores each checkpoint, resets and replays warmup and all training observations, then scores the full validation split in order. **Training targets** are the rows that supply the loss. **Replay observations** are genuine earlier rows that supply history. A reduced set of training targets still keeps the required full causal replay and the declared train-only preprocessing population. Save one result row for every target. Failed or unscored targets carry explicit status and reason, and an incomplete, nonfinite or mismatched result is ineligible for selection.

Persist attempt registration and budget reservations before starting a worker. Commit accepted artifacts only after validation. Resume from a prior accepted artifact only if the planned identity and hashes verify. Retain failed, timed-out or interrupted attempts, and charge retries against a declared finite allowance. An interrupted worker may have spent resources even if no usable artifact survived. Record unknown cost as unknown and retain the reservation or a conservative charge when deciding what remains. Keep local execution serial initially to simplify resource measurement and recovery.

Existing entry points include [the M4 runner](../../src/eval/runner.py), [classical development plans](../../src/eval/experiments.py), [one-hop fit and score](../../src/eval/one_hop_runs.py), [comparison utilities](../../src/eval/comparison_readiness.py) and [split loaders](../../src/data/loaders.py). Inspect and reuse compatible components after checking their assumptions. The one-hop trainer currently requires a positive R weight and the one-hop score entry point is validation-specific. The revised workflow needs the equivalent behavior verified for the accepted one-hop inputs. [One-hop trainer](../../src/models/one_hop_training.py)

### Procedure and reasoning

Inputs are a validated finite study specification, the local manifest, registered adapters and the append-only attempt ledger. The output is a ledger and artifact set for exact-coverage validation and selection. Start in development mode with test access disabled. For a batch of checkpoints from one fit, record fit, scoring and metric-exposure outcomes at their respective levels.

```text
validate the plan, manifest, adapter capabilities and development split roles
expand the declared configurations, seeds and checkpoint steps into an ordered queue
for each queued configuration and seed:
    verify or reserve its fit and declared evaluation budget before dispatch
    record the fit attempt and restore a verified fit or run a bounded worker
    for each declared checkpoint:
        verify its identity, commit the attempt record and restore in a fresh scorer
        replay warmup and all training with fitting disabled
        for each complete validation timestamp group in order:
            score every target against strictly earlier state
            commit the genuine group after scoring
        save prediction rows and validate exact ordered IDs, status and finiteness
        evaluate persisted predictions externally when the plan permits metrics
        record artifacts, costs and status, including failures and charged retries
return attempts and verified eligible artifact references
```

- **6.1-C1 · Conditional causal replay.** Given a validated chronological prefix and a scoring adapter that reads the current group before it commits, state before the first validation group contains only warmup and training observations. If state before a group contains only strictly earlier observations, a successful commit of the genuine group adds only events earlier than the next timestamp. Induction gives this invariant for each successful group. Frozen scoring and reset are adapter obligations. Check them with simultaneous-event, state-reset and fresh-restore fixtures and explicit parameter/preprocessor identity checks. The argument does not certify an adapter before those checks. **Review pending.**
- **6.1-C2 · Conditional bounded execution.** A finite expanded queue with bounded retry reservations gives a finite number of dispatches. If workers are terminated at their deadlines and the scheduler bounds recovery and commit work, each dispatch ends and the queue terminates or reports a terminal blocked or failed study. Before relying on this, exercise interruption after fit, during scoring and before commit. Verify that invalid or partial predictions cannot become eligible. **Review pending.**
- **6.1-C3 · Unresolved matching.** Verify exact initial-weight, ordinary contrast-plan and optimizer-boundary equality for the primary pair, even if R-off avoids computing R examples. A seeded sampler must preserve the ordinary random streams under that change. Define what the donor distributions and common support identify for each auxiliary control, then connect the argument to source, empirical audit and tolerances. **Implementation and evidence pending.**

### Research basis

TGB and TGB 2.0 show how shared data and evaluation tooling can support comparisons across different temporal-graph models. ADTG applies that architecture to causal observed-event anomaly scoring using its own labels, splits and metrics. The papers evaluate different prediction tasks. [Huang et al., TGB](https://papers.nips.cc/paper/2023/hash/066b98e63313162f6562b35962671288-Abstract-Datasets_and_Benchmarks.html) · [Gastinger et al., TGB 2.0](https://arxiv.org/abs/2406.09639)

## First implementation and exit checks

1. Run one synthetic study specification containing the R-on/R-off pair, EdgeBank, fixed candidate settings and a small replay. Include multiple neural checkpoints, one seed for the mechanics exercise, complete timestamp groups, one deliberately failing attempt and a restart. Check the selected record on eligible synthetic fixtures and block synthetic selection when AP is undefined.
2. Integrate adapted MIDAS-R, Isolation Forest and the required one-hop controls through that same entry point. Verify their permitted features, score direction, causal behavior, ordered coverage and matching. Check that the runner can accept a new adapter without changing the evaluator or split policy. Preflight per-variant support and record any required scope decision.
3. On local CERT development data, run a declared fixed-schedule preflight to measure index setup, fit/optimizer time, checkpoint restoration, full warmup and training replay, scoring all 391,196 validation targets, peak memory and artifacts. Keep outcome metrics out of the preflight selection path. Use the [one-hop measurements below](#one-hop-timing) as a starting point. Record local hardware, software and actual resource figures, including the cost of scoring the full validation split. Measure representative baseline and control workloads before pricing their trial allowances.
4. Hand 6.2 the verified interfaces, comparison matrix, full-workload measurements and historical exposure references. Obtain recorded review of the checks and control feasibility. The synthetic fixtures and measurements above are planned for future execution.

## Inherited development evidence

M4 verified the classical baseline workflow at fixed settings. M5 verified bounded one-hop training and checkpoint replay. Carry these runs forward as developmental evidence. Full-validation selection and held-out evaluation remain pending. [M4 evidence](../milestones/04-Pipeline-and-Baselines.md) · [M5 handoff](../models/05-6-Pilots-and-M6-Handoff.md)

## One-hop exploratory validation

Four fits used the proposed model with the R exercise enabled, the approved [5.1 starting settings](../models/05-1-Design-and-Development-Contract.md#pilot-defaults-and-tunable-settings), Mac CPU and seed 42. They scored the same frozen, label-enriched sample of 1,000 validation events, with 58 labeled positives across 40 incidents. The evaluator joined annotations after scoring. These runs measure behavior on that sample and count as four fits and 15 checkpoint evaluations.

### One-hop timing

Training time measures work inside the training passes. Fit time also includes setup and checkpoint saves. Full run time includes checkpoint scoring on the same enriched sample of 1,000 validation events. M6 still needs a cost measurement on the full validation split.

| Training events | Passes | Training time | Fit with setup and saves | Full run with sample validation |
|---:|---:|---:|---:|---:|
| 10,000 | 5 | 14.27 s | 28.33 s | 90.17 s |
| 10,000 | 20 | 55.69 s | 69.43 s | 149.88 s |
| 50,001 | 20 | 275.15 s | 288.89 s | 368.62 s |
| 100,000 | 20 | 549.97 s | 563.90 s | 645.33 s |

[Run archive](../../verification/one_hop_mac_diagnostics.json) · [Accepted one-hop handoff](../models/05-6-Pilots-and-M6-Handoff.md)

### Five-pass 10K diagnostic

The fit used 10,000 training events at offsets `[912664, 922664)` and evaluated passes 1, 3 and 5. Frozen checkpoints scored the fixed sample after replaying warmup, training and the genuine validation events between sampled groups. Recall at each cutoff divides selected positives by the 58 labeled positives, sorting higher scores first and breaking ties by increasing event ID.

| Pass | AP | Recall@50 | Recall@100 |
|---:|---:|---:|---:|
| 1 | 0.2321 | 34.5% | 46.6% |
| 3 | 0.2767 | 41.4% | 43.1% |
| 5 | 0.3125 | 39.7% | 39.7% |

### Twenty-pass follow-up

The project owner requested a longer run on 25 November 2026. The run used seed 42, the same proposed-model settings and the exact 10,000 training and 1,000 validation events. It started from the same seeded initialization and completed 20 passes on the Mac CPU. Pass 5 reproduced all 1,000 scores from the earlier 10K run exactly.

| Pass | Average precision | Recall@50 | Recall@100 |
|---:|---:|---:|---:|
| 5 | 0.3125 | 39.7% (23/58) | 39.7% (23/58) |
| 10 | 0.3258 | 32.8% (19/58) | 39.7% (23/58) |
| 15 | 0.3400 | 32.8% (19/58) | 36.2% (21/58) |
| 20 | 0.2964 | 29.3% (17/58) | 34.5% (20/58) |

Pass 15 had the highest average precision among these four checkpoints. Pass 5 had the best top-50 recall and tied pass 10 for the best top-100 recall. The 20-pass fit used 55.69 seconds of training and 69.43 seconds including setup and checkpoint saves. The full run took 149.88 seconds. The saved scores, exact plan, checkpoints and hashes are under `local_outputs/m6_mac_one_hop_10k_20pass_2026-11-25/`. The follow-up adds one single-seed fit and four validation checkpoint exposures, including the repeated pass 5. Both 10K diagnostics together account for two fits and seven checkpoint scoring runs on this same sample.

### 50K follow-up

The owner requested a 20-pass fit on the frozen 50K training window. It starts at the same offset as the 10K runs and uses 50,001 events at offsets `[912664, 962665)` to preserve the final timestamp group. It keeps the proposed-model settings, seed 42, Mac CPU, and the same 1,000 validation events with 58 labeled positives. A separate annotation check at the owner's request found zero labeled positives in both training windows. The fit uses only observed event data. Score the saved checkpoints at passes 5, 10, 15 and 20. At equal passes, the larger window also gives the optimizer more updates.

| Pass | Average precision 10K / 50K | Recall@50 10K / 50K | Recall@100 10K / 50K |
|---:|---:|---:|---:|
| 5 | 0.3125 / 0.5026 | 39.7% / 46.6% | 39.7% / 53.4% |
| 10 | 0.3258 / 0.5798 | 32.8% / 58.6% | 39.7% / 65.5% |
| 15 | 0.3400 / 0.5780 | 32.8% / 55.2% | 36.2% / 67.2% |
| 20 | 0.2964 / 0.5050 | 29.3% / 50.0% | 34.5% / 63.8% |

The 50K fit led at all four matched checkpoints. Its best average precision and top-50 count came at pass 10, with 34 of 58 positives in the top 50. Pass 15 had the best top-100 count, with 39 of 58. The 50K fit used 193 optimizer steps per pass and took 275.15 seconds of training. Fit setup and checkpoint writes brought that to 288.89 seconds. The full run took 368.62 seconds, including four validations. All scores and metrics were checked from the saved files. The local output root is `local_outputs/m6_mac_one_hop_50k_20pass_2026-11-25/`. This adds one fit and four scoring runs on the same enriched validation sample. Across the three proposed-model diagnostics, that makes three single-seed fits and eleven checkpoint scoring runs. Full-validation selection and held-out quality remain open.

### 100K follow-up

The owner requested a 100K diagnostic before planning the next set of experiments. It extends the same training window to exactly 100,000 events at offsets `[912664, 1012664)`, with complete timestamp groups. It uses seed 42, the same proposed-model settings, Mac CPU and the exact same 1,000 validation events. Fit for 20 passes and score the saved checkpoints at passes 5, 10, 15 and 20. This compares a larger window and more weight updates per pass.

| Pass | Average precision 50K / 100K | Recall@50 50K / 100K | Recall@100 50K / 100K |
|---:|---:|---:|---:|
| 5 | 0.5026 / 0.4994 | 46.6% / 44.8% | 53.4% / 50.0% |
| 10 | 0.5798 / 0.5246 | 58.6% / 44.8% | 65.5% / 58.6% |
| 15 | 0.5780 / 0.4568 | 55.2% / 43.1% | 67.2% / 55.2% |
| 20 | 0.5050 / 0.4275 | 50.0% / 41.4% | 63.8% / 48.3% |

The 50K run led on every metric at every matched checkpoint. For 100K, pass 10 had the highest average precision and top-100 recall. Passes 5 and 10 tied at 26 of 58 positives in the top 50. The 100K run used 385 weight updates per pass. Five 100K passes and ten 50K passes took nearly the same number of updates (1,925 and 1,930) and reached 0.4994 and 0.5798 AP, respectively. This is a comparison of the two schedules and windows on one seed and one reused validation sample.

Training took 549.97 seconds, or 563.90 seconds including setup and saving. The complete run took 645.33 seconds with validation. The run checked the exact event IDs and score-file hashes, and an independent calculation reproduced all reported metrics. The local output root is `local_outputs/m6_mac_one_hop_100k_20pass_2026-11-25/`. The proposed model has now had four single-seed diagnostic fits and 15 checkpoint scoring runs on this 1,000-event sample. Full-validation selection and held-out quality remain open.

On 26 November the owner confirmed that these were exploratory runs to understand the new model's behavior before formal M6 tuning. The [aggregate archive](../../verification/one_hop_mac_diagnostics.json) records all four fits and 15 scoring runs, including settings, timing, metrics and verified artifact hashes. Exact validation IDs, event-level scores and checkpoints remain in the local run directories. Increasing the window from 10K to 50K helped on this sample. The move from 50K to 100K did not improve the matched checkpoints. These results inform planning on the tested window, seed and validation sample.

## Earlier preparation checks

The comparison-readiness utilities passed nine synthetic tests. The combined check with M4 data, baseline and evaluator tests passed 125 tests. Independent review of those utilities was pending. The shared runner and its control adapters still require the checks specified above. [Comparison-readiness tests](../../tests/test_comparison_readiness.py)

# 6.1 — Shared experiment pipeline

**Milestone:** [M6 plan](../../Plan/Milestones/06-Controlled-Evaluation.md) · [Main report](../milestones/06-Controlled-Evaluation.md) · [Issue #37](https://github.com/Hsenabbass/ADTG/issues/37)

**Updated:** 26 November 2026. **Status:** Revised design for review. **Planning contributor:** Codex. **Implementation and review:** Pending assignment and evidence.

## Goal and reading route

Run a declared set of experiments through one local workflow. The workflow should restore and validate many checkpoints without custom scripts for each comparison. Start with the comparison contract, then follow a candidate from configuration through fit, replay, scoring and recorded outcome. Finish with the first end-to-end check and the measured handoff to 6.2. Earlier development evidence follows the current plan for trial accounting.

<a id="61b--integrated-readiness-after-m5"></a>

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

Existing entry points include [the M4 runner](../../src/eval/runner.py), [classical development plans](../../src/eval/experiments.py), [one-hop fit and score](../../src/eval/one_hop_runs.py), [comparison utilities](../../src/eval/comparison_readiness.py) and [split loaders](../../src/data/loaders.py). Inspect and reuse compatible components after checking their assumptions. The one-hop trainer currently requires a positive R weight and the one-hop score entry point is validation-specific. Version 1 control code is prior evidence. The revised workflow needs the equivalent behavior verified for the accepted one-hop inputs. [One-hop trainer](../../src/models/one_hop_training.py) · [Version 1 controls](../../src/models/reference_controls.py)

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
3. On local CERT development data, run a declared fixed-schedule preflight to measure index setup, fit/optimizer time, checkpoint restoration, full warmup and training replay, scoring all 391,196 validation targets, peak memory and artifacts. Keep outcome metrics out of the preflight selection path. Use the [one-hop measurements below](#version-2-one-hop-timing) as a starting point. Record local hardware, software and actual resource figures, including the cost of scoring the full validation split. Measure representative baseline and control workloads before pricing their trial allowances.
4. Hand 6.2 the verified interfaces, comparison matrix, full-workload measurements and historical exposure references. Obtain recorded review of the checks and control feasibility. The synthetic fixtures and measurements above are planned for future execution.

## Inherited development evidence

M4 established the classical baseline workflow at fixed settings. M5 established bounded one-hop training and checkpoint replay. The diagnostics below were run before this plan. Their metrics describe the indicated samples and model versions. The earlier heavy TGAT-inspired model is Version 1. Its recorded results below and its tracked aggregate are historical trial evidence. The 6.1 runner starts from the accepted one-hop model and the canonical CERT preparation. [Version 1 aggregate](../../verification/m6_mac_diagnostics.json) · [M4 evidence](../milestones/04-Pipeline-and-Baselines.md) · [Accepted M5 evidence](../models/05-6-Pilots-and-M6-Handoff.md)

## Version 2 one-hop timing

These four exploratory fits used the accepted lightweight one-hop model with the auxiliary exercise enabled, on Mac CPU with seed 42. Training time measures work inside the training passes. Fit time also includes setup and checkpoint saves. Full run time includes checkpoint scoring on the same enriched sample of 1,000 validation events. M6 still needs a cost measurement on the full validation split.

| Training events | Passes | Training time | Fit with setup and saves | Full run with sample validation |
|---:|---:|---:|---:|---:|
| 10,000 | 5 | 14.27 s | 28.33 s | 90.17 s |
| 10,000 | 20 | 55.69 s | 69.43 s | 149.88 s |
| 50,001 | 20 | 275.15 s | 288.89 s | 368.62 s |
| 100,000 | 20 | 549.97 s | 563.90 s | 645.33 s |

[Version 2 run archive](../../verification/m6_mac_v2_diagnostics.json) · [Accepted one-hop handoff](../models/05-6-Pilots-and-M6-Handoff.md)

<a id="fixed-10k-validation-diagnostic"></a>

## Cross-version 10K diagnostic — TGAT-inspired V1 and one-hop V2

On 25 November 2026 the project owner requested a matched development comparison of the TGAT-inspired V1 and one-hop V2 designs. The V2 fit used the same 10,000 training events at offsets `[912664, 922664)`, seed 42 and a continuous five-pass fit on the Mac CPU. Its settings are the approved 5.1 defaults. The run evaluated frozen checkpoints from passes 1, 3 and 5 without feeding validation results back into training.

The comparison used the same 1,000 validation event IDs as the [Version 1 10K run](#10k-proposed-run-and-reference-comparison), including 58 labeled positives across 40 incidents. It verified the plan hash, preparation identity, checkpoint hashes and saved Version 1 score IDs before rebuilding the graph for each one-hop checkpoint. The external evaluator joined annotations after scoring. Both versions used pooled AP and recall at each cutoff, sorting higher scores first and breaking exact top-list ties by increasing event ID.

| Pass | AP, TGAT V1 / one-hop V2 | Recall@50, TGAT V1 / one-hop V2 | Recall@100, TGAT V1 / one-hop V2 |
|---:|---:|---:|---:|
| 1 | 0.4434 / 0.2321 | 43.1% / 34.5% | 53.4% / 46.6% |
| 3 | 0.4792 / 0.2767 | 46.6% / 41.4% | 50.0% / 43.1% |
| 5 | 0.5145 / 0.3125 | 50.0% / 39.7% | 56.9% / 39.7% |

TGAT V1 led on all three measures at every checked pass. One-hop V2's average precision improved over the five passes. Its top-50 count peaked at 24 of 58 at pass 3, and its top-100 count fell from 27 to 25 to 23. At pass 5, TGAT V1 found 29 positives in the top 50 and 33 in the top 100. One-hop V2 found 23 at both cutoffs.

The one-hop V2 fit used 14.27 seconds of training and 28.33 seconds including setup and checkpoint saves. Validation took 19.75, 19.34 and 19.21 seconds per checkpoint including frozen restore and replay. The whole run took 90.17 seconds, compared with 1 hour 29 minutes 22 seconds for the earlier Version 1 diagnostic. Peak sampled process RAM for the proposed fit was 3.27 GB during fit and 4.20 GB during validation. The local output root `local_outputs/m6_mac_v2_10k_2026-11-25/` preserves the runner, frozen plan, fit settings, scores, checkpoint hashes, and comparison summary. The one-hop files include the exact validation membership. The original side-by-side runner required the Version 1 checkpoints and scores, which have been retired. The Version 1 plan SHA-256 was `f591440d08af8cd6f22f57899accaa9764afe535375c4139898255132c19c77d`.

This fixed diagnostic adds one fit of the proposed configuration at one seed and three validation checkpoint exposures to the cumulative record. The validation subset was enriched to contain 5.8% labeled positives. The observed results describe this shared subset. Full-validation selection and held-out evaluation remain pending under M3.

### Twenty-pass follow-up

The project owner requested a longer run on 25 November 2026. The run used seed 42, the same proposed-model settings and the exact 10,000 training and 1,000 validation events. It started from the same seeded initialization and completed 20 passes on the Mac CPU. Pass 5 reproduced all 1,000 scores from the earlier 10K run exactly.

| Pass | Average precision | Recall@50 | Recall@100 |
|---:|---:|---:|---:|
| 5 | 0.3125 | 39.7% (23/58) | 39.7% (23/58) |
| 10 | 0.3258 | 32.8% (19/58) | 39.7% (23/58) |
| 15 | 0.3400 | 32.8% (19/58) | 36.2% (21/58) |
| 20 | 0.2964 | 29.3% (17/58) | 34.5% (20/58) |

Pass 15 had the highest average precision among these four checkpoints. Pass 5 had the best top-50 recall and tied pass 10 for the best top-100 recall. The 20-pass fit used 55.69 seconds of training and 69.43 seconds including setup and checkpoint saves. The full run took 149.88 seconds. The saved scores, exact plan, checkpoints and hashes are under `local_outputs/m6_mac_v2_10k_20pass_2026-11-25/`. The follow-up adds one single-seed fit and four validation checkpoint exposures, including the repeated pass 5. Both 10K diagnostics together account for two fits and seven checkpoint scoring runs on this same sample.

### 50K follow-up

The owner requested a 20-pass fit on the frozen 50K training window. It starts at the same offset as the 10K runs and uses 50,001 events at offsets `[912664, 962665)` to preserve the final timestamp group. It keeps the proposed-model settings, seed 42, Mac CPU, and the same 1,000 validation events with 58 labeled positives. A separate annotation check at the owner's request found zero labeled positives in both training windows. The fit uses only observed event data. Score the saved checkpoints at passes 5, 10, 15 and 20. At equal passes, the larger window also gives the optimizer more updates.

| Pass | Average precision 10K / 50K | Recall@50 10K / 50K | Recall@100 10K / 50K |
|---:|---:|---:|---:|
| 5 | 0.3125 / 0.5026 | 39.7% / 46.6% | 39.7% / 53.4% |
| 10 | 0.3258 / 0.5798 | 32.8% / 58.6% | 39.7% / 65.5% |
| 15 | 0.3400 / 0.5780 | 32.8% / 55.2% | 36.2% / 67.2% |
| 20 | 0.2964 / 0.5050 | 29.3% / 50.0% | 34.5% / 63.8% |

The 50K fit led at all four matched checkpoints. Its best average precision and top-50 count came at pass 10, with 34 of 58 positives in the top 50. Pass 15 had the best top-100 count, with 39 of 58. The 50K fit used 193 optimizer steps per pass and took 275.15 seconds of training. Fit setup and checkpoint writes brought that to 288.89 seconds. The full run took 368.62 seconds, including four validations. All scores and metrics were checked from the saved files. The local output root is `local_outputs/m6_mac_v2_50k_20pass_2026-11-25/`. This adds one fit and four scoring runs on the same enriched validation sample. Across the three proposed-model diagnostics, that makes three single-seed fits and eleven checkpoint scoring runs. Full-validation selection and held-out quality remain open.

### 100K follow-up

The owner requested a 100K diagnostic before planning the next set of experiments. It extends the same training window to exactly 100,000 events at offsets `[912664, 1012664)`, with complete timestamp groups. It uses seed 42, the same proposed-model settings, Mac CPU and the exact same 1,000 validation events. Fit for 20 passes and score the saved checkpoints at passes 5, 10, 15 and 20. This compares a larger window and more weight updates per pass.

| Pass | Average precision 50K / 100K | Recall@50 50K / 100K | Recall@100 50K / 100K |
|---:|---:|---:|---:|
| 5 | 0.5026 / 0.4994 | 46.6% / 44.8% | 53.4% / 50.0% |
| 10 | 0.5798 / 0.5246 | 58.6% / 44.8% | 65.5% / 58.6% |
| 15 | 0.5780 / 0.4568 | 55.2% / 43.1% | 67.2% / 55.2% |
| 20 | 0.5050 / 0.4275 | 50.0% / 41.4% | 63.8% / 48.3% |

The 50K run led on every metric at every matched checkpoint. For 100K, pass 10 had the highest average precision and top-100 recall. Passes 5 and 10 tied at 26 of 58 positives in the top 50. The 100K run used 385 weight updates per pass. Five 100K passes and ten 50K passes took nearly the same number of updates (1,925 and 1,930) and reached 0.4994 and 0.5798 AP, respectively. This is a comparison of the two schedules and windows on one seed and one reused validation sample.

Training took 549.97 seconds, or 563.90 seconds including setup and saving. The complete run took 645.33 seconds with validation. The run checked the exact event IDs and score-file hashes, and an independent calculation reproduced all reported metrics. The local output root is `local_outputs/m6_mac_v2_100k_20pass_2026-11-25/`. The proposed model has now had four single-seed diagnostic fits and 15 checkpoint scoring runs on this 1,000-event sample. Full-validation selection and held-out quality remain open.

On 26 November the owner confirmed that these were exploratory runs to understand the new model's behavior before formal M6 tuning. The [aggregate archive](../../verification/m6_mac_v2_diagnostics.json) records all four fits and 15 scoring runs, including settings, timing, metrics and verified artifact hashes. Exact validation IDs, event-level scores and checkpoints remain in the local run directories. Increasing the window from 10K to 50K helped on this sample. The move from 50K to 100K did not improve the matched checkpoints. These results inform planning on the tested window, seed and validation sample.

---

## AUB lab benchmark

**Superseded Version 1 benchmark plan, 18 November 2026.** The proposal was to measure the earlier model on an AUB i9 CPU. The [6.1 preflight](#first-implementation-and-exit-checks) sets the current runtime measurement.

The proposal called for one epoch each at 10K, 25K and 50K training targets using the same starting window as the earlier Mac benchmark. It would have measured setup, training and failures against a five- or ten-hour lab budget.

| Training targets | Mac CPU, one epoch | AUB i9 CPU, one epoch |
|---|---:|---:|
| 10K | 17–18 min measured | 12–19 min estimated |
| 25K | 43–50 min estimated | 30–48 min estimated |
| 50K | 1.4–1.7 h estimated | 1.0–1.6 h estimated |

The table gives training times for Version 1. Setup and validation add time.

## Mac 25K diagnostic

**Historical TGAT V1 evidence.** This and the following Mac results document runs of the earlier model. The tracked archive calls its auxiliary-off arm reference and its auxiliary-on arm proposed. The local artifacts were retired. Use the [tracked aggregate](../../verification/m6_mac_diagnostics.json) for trial accounting. The [previous 6.1 revision](https://github.com/Hsenabbass/ADTG/blob/64ab55473db6e9f21376764eadda1791a24a9af0/docs/evaluation/06-1-Comparison-Readiness.md#mac-25k-diagnostic) records the original commands.

The 25K Mac run tested the Version 1 fit, checkpoint and validation workflow on a larger sample to measure setup and cost.

- **Training.** Start at the same chronological training offset as the 5.7 Mac benchmark and extend to 25,000 targets. The last timestamp group adds seven rows, for **25,007 targets** at zero-based offsets `[912664, 937671)`. The fit uses the full genuine earlier history and no training labels. This one window provides a runtime measurement for its histories.
- **Validation.** Partition the manifest-backed validation stream into chronological blocks of up to 32 events, keeping entire timestamp groups. With seed 42, take blocks containing the middle labeled event of each represented incident, up to half the row budget. Fill the remaining budget with seeded blocks containing no labeled positive. The frozen sample has **2,500 events across 90 blocks**, with **58 labeled positives from 40 distinct incidents**. This gives fewer labels from any single burst and preserves ordinary activity. The selection uses annotations before model scoring. The model uses genuine observations only.
- **Replay and evidence.** Save and restore the epoch-one checkpoint. Replay all warmup and training events and the validation gaps before each scored block. Save matching timestamps' scores in event order, checkpoint hash, training audit, training and validation times, peak sampled RAM, and any failure. Report AP and AUROC for this fixed subset. Its positive fraction is 2.32%, so its AP applies to this enriched subset. Freeze the same event IDs for any later matched diagnostic.
- **Budget.** Use Mac CPU with four intra-op threads and one inter-op thread. Expect roughly 43–50 minutes for training, plus setup and validation. The runner checks a two-hour wall limit, 8 GiB sampled RAM limit, 512 MiB artifact limit and 15 GiB free disk floor.

The earlier pilot runner froze event membership and preparation identity before fitting. A standalone one-epoch run checked mechanics before the five-epoch comparison below.

### Five-epoch Mac learning curve

A fresh fit reused the frozen 25,007 training targets, 2,500 validation events, seed 42 and model settings. One optimizer ran through all five epochs. Checkpoints at epochs 1, 3 and 5 were restored separately for validation. Recall at 50 counts how many of the 58 positives appear in the 50 highest scores across this subset. Ties use ascending event ID.

| Epoch | TGAT V1 training while awake | TGAT V1 validation | V1 AP | Positives in top 50 | Recall at 50 |
|---:|---:|---:|---:|---:|---:|
| 1 | 42 min 43 s | 1 min 59 s | 0.4593 | 26 | 44.8% |
| 2 | 43 min 2 s | — | — | — | — |
| 3 | 43 min 14 s | 2 min 1 s | 0.5000 | 29 | 50.0% |
| 4 | 43 min 22 s | — | — | — | — |
| 5 | 43 min 19 s | 2 min 5 s | 0.3388 | 20 | 34.5% |

Total active run time was 3 h 42 min, or about 4 h 2 min on the clock. The Mac power log records a lid-close sleep in epoch 4. Peak sampled process RAM was 5.33 GB. The epoch-one scores matched the previous run byte for byte. The three checkpoint hashes, frozen event IDs, AP and recall were verified from the saved artifacts.

Among the measured checkpoints, epoch 3 had the highest AP and recall. Epoch 5 had lower training event loss and worse detection on this subset. This single-seed curve does not establish a stopping rule or whether the TGAT V1 auxiliary-on arm beats the matched reference. No held-out scoring ran.

The learning-curve runner reused the frozen plan and validation code.

### Overnight 50K Mac diagnostic

The frozen run extends the 25K window from the same training offset to **50,001 targets** at zero-based offsets `[912664, 962665)`. One extra row keeps the final timestamp group intact. It retains the original 25K events and adds later training events, with the same causal replay. This isolates the effect of extending this particular window and gives the model more updates per epoch.

Start from seed 42 and fresh weights. Train the TGAT V1 auxiliary-on arm for five epochs with the same settings and one continuous optimizer. Score 5,000 frozen validation events at epochs 1, 3 and 5. Keep the original 2,500 events and add seeded complete blocks containing no labeled positives. The expanded set retains 58 positives from 40 incidents. Record AP, recall at 25, 50, 100 and 250, training and validation times, sampled RAM, checkpoints and failures. Compare the models on shared validation events. Use this as a training-size diagnostic under the existing M3 evaluation scope. Keep held-out data untouched.

The 25K timings project to about **7 h 15 min** including validation if cost scales roughly with target count. Allow **7–9 hours awake** because the added histories can cost more to process. The runner guards at 12 hours of active elapsed time, 8 GiB sampled RAM, 512 MiB of output and a 15 GiB free-disk floor. Use AC power and leave the lid open. On the 25K run, closing the lid suspended training despite `caffeinate`.

The executed plan included the full 25K training window and retained every original validation event.

#### Overnight results

All five epochs finished on the Mac CPU with 50,001 targets and 199 optimizer steps per epoch. Total time was **7 h 23 min 19 s** and peak sampled process RAM was **5.11 GB**. Process-tree RAM was unavailable. Training at epochs 2 and 4 took 1 h 26 min 30 s and 1 h 26 min 27 s, respectively.

| Epoch | TGAT V1 50K training | TGAT V1 50K validation | V1 50K AP | Recall at 25 | Recall at 50 | Recall at 100 | Recall at 250 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 h 26 min 4 s | 3 min 43 s | 0.2782 | 22.4% | 22.4% | 24.1% | 53.4% |
| 3 | 1 h 26 min 20 s | 3 min 42 s | 0.2049 | 17.2% | 32.8% | 37.9% | 41.4% |
| 5 | 1 h 26 min 28 s | 3 min 42 s | 0.1296 | 17.2% | 17.2% | 22.4% | 24.1% |

The recall denominator is 58 labeled positives. We restored the three saved 25K checkpoints and scored the same 5,000 events without fitting again. Both training sizes use the TGAT V1 auxiliary-on arm.

| Epoch | 25K AP | 50K AP | 25K recall at 50 | 50K recall at 50 | 25K recall at 100 | 50K recall at 100 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.4121 | 0.2782 | 43.1% | 22.4% | 46.6% | 24.1% |
| 3 | 0.4680 | 0.2049 | 50.0% | 32.8% | 56.9% | 37.9% |
| 5 | 0.3006 | 0.1296 | 31.0% | 17.2% | 36.2% | 22.4% |

The 25K fit led at all recorded checkpoints on AP, recall at 50 and recall at 100. This ordering also held on the original 2,500 events. The 50K fit had 199 updates per epoch versus 100 for 25K, so equal epochs compare a combined change in training data and update count. On this one seed and window, extending the training set took about twice as long and did not improve the diagnostic. The best observed checkpoint was 25K at epoch 3. These tables compare proposed-model training sizes. The matched reference results are recorded below.

We verified all six checkpoint hashes, score coverage and metrics. Rescoring the 25K checkpoints reproduced their original metrics on the shared 2.5K events. The aggregate preserves the shared-population comparison metrics.

<a id="10k-proposed-run-and-reference-comparison"></a>

### Historical TGAT V1 — 10K run and comparison setup

The comparison uses one continuous five-epoch fit per model and size, with validation at epochs 1, 3 and 5. Use the original validation population for each proposed/reference pair: 1K at 10K, 2.5K at 25K and 5K at 50K. The shared 5K and 1K tables compare proposed-model sizes. Earlier training-only timing checks and the standalone 25K check are historical audit evidence.

The 10K TGAT V1 auxiliary-on fit used the first 10,000 events of the 25K window, offsets `[912664, 922664)`, with complete timestamp groups. For validation, select exactly 1,000 events from the original 2,500. Keep the complete timestamp group of every labeled positive, then fill with seeded timestamp groups containing no labeled positives. This preserves all 58 positives across 40 incidents and gives 942 events without a positive label. Replay the genuine observations between sampled groups. Keep the same seed, model settings, AP, recall cutoffs and timing records. The runner used a frozen plan.


The 10K run finished in **1 h 29 min 22 s**, with **5.24 GB** peak sampled process RAM. It completed 40 optimizer updates per epoch. Training for epochs 2 and 4 took 17 min 6 s and 16 min 59 s, respectively.

| Epoch | TGAT V1 10K training | TGAT V1 validation | V1 10K AP | Recall at 50 | Recall at 100 |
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

Epoch 5 was the strongest measured 10K checkpoint. The strongest overall AP on this subset was 25K at epoch 3, with 31 of 58 positives in the top 50. The 25K epoch-one checkpoint had the highest recall at 100, with 41 of 58. Verified the three 10K checkpoint hashes, score coverage and saved metrics. The aggregate also records recall at 25 and 250.

The reference comparison uses five epochs at each training size. For each size, match the TGAT V1 auxiliary-on run’s training window, seed, genuine replay, validation IDs and checkpoint schedule. The reference sets the cross-relation loss weight to zero. To compare all three training sizes on equal footing, filter the saved 25K and 50K predictions to the same 1,000 IDs and recompute the metrics. Keep their existing 5K results in the record. This smaller subset has a 5.8% positive fraction by construction. Its metrics describe this development diagnostic.

<a id="matched-10k-reference-results"></a>

#### Historical TGAT V1 — matched 10K auxiliary-off vs. auxiliary-on

Both arms used TGAT V1. The first arm disabled the auxiliary objective. The second used the V1 auxiliary weight of 0.5.

The reference ran all five epochs on the same 10K training window, seed 42 and 1K validation set. The auxiliary weight was zero for the reference and 0.5 for the TGAT V1 auxiliary-on arm. Event-contrast and optimizer-boundary hashes matched in all five epochs. The first preflight rejected a representation mismatch in the run configuration before training. Normalizing the configuration to its recorded JSON format and accounting for the reference’s implicit variant fixed the check.

| Epoch | TGAT V1 auxiliary-off training | TGAT V1 auxiliary-off validation | V1 AP, off / on | V1 recall at 50, off / on | V1 recall at 100, off / on |
|---:|---:|---:|---:|---:|---:|
| 1 | 15 min 46 s | 1 min 5 s | 0.4575 / 0.4434 | 43.1% / 43.1% | 51.7% / 53.4% |
| 3 | 15 min 53 s | 1 min 6 s | 0.4602 / 0.4792 | 44.8% / 46.6% | 48.3% / 50.0% |
| 5 | 15 min 43 s | 1 min 6 s | 0.5002 / 0.5145 | 44.8% / 50.0% | 55.2% / 56.9% |

The reference took **1 h 22 min 23 s** total versus **1 h 29 min 22 s** for the TGAT V1 auxiliary-on arm. At epoch 5 the TGAT V1 auxiliary-on arm found three more positives in the top 50 and one more in the top 100. At the tighter top-25 cutoff, the reference found 23 positives versus 21 for the TGAT V1 auxiliary-on arm. These differences come from one seed and the enriched validation subset.

The tracked Version 1 aggregate preserves AP, AUROC, recall at 25, 50, 100 and 250, and timings. We verified all six checkpoint hashes and recomputed metrics from the saved scores. The 25K reference was subsequently run as recorded below. The 50K reference subsequently completed as recorded below.

<a id="matched-25k-reference-results"></a>

#### Historical TGAT V1 — matched 25K auxiliary-off vs. auxiliary-on

Both arms used TGAT V1. The first arm disabled the auxiliary objective. The second used the V1 auxiliary weight of 0.5.

The reference completed five epochs with the same 25,007 training events, original 2,500 validation IDs, seed, settings and optimizer boundaries as the TGAT V1 auxiliary-on arm. Only the auxiliary objective was disabled. All five paired event-plan and optimizer-boundary hashes matched.

| Epoch | TGAT V1 auxiliary-off training | TGAT V1 auxiliary-off validation | V1 AP, off / on | V1 recall at 50, off / on | V1 recall at 100, off / on |
|---:|---:|---:|---:|---:|---:|
| 1 | 39 min 1 s | 2 min 3 s | 0.4127 / 0.4593 | 41.4% / 44.8% | 48.3% / 50.0% |
| 3 | 38 min 50 s | 2 min 2 s | 0.4368 / 0.5000 | 39.7% / 50.0% | 69.0% / 62.1% |
| 5 | 39 min 50 s | 2 min 1 s | 0.3747 / 0.3388 | 36.2% / 34.5% | 50.0% / 56.9% |

The TGAT V1 auxiliary-off arm consumed **3 h 23 min 4 s** of active run time and peaked at **5.16 GB** sampled process RAM. Lid-close sleep suspended the process during epoch 4. After wake, CPU activity and completion confirmed that the same process resumed. Actual time away from the computer includes that sleep interval.

The TGAT V1 auxiliary-on arm led on AP and recall at 50 at epoch 3, the best AP checkpoint for both fits. The reference led on recall at 100 at epoch 3 and AP at epoch 5. This single-seed result is mixed and does not establish a general gain. The original 2.5K subset is the comparison population here.

Verified six checkpoint hashes, complete score membership, AP, AUROC and recall at 25, 50, 100 and 250. The 50K reference subsequently completed as recorded below.

<a id="matched-50k-reference-results"></a>

#### Historical TGAT V1 — matched 50K auxiliary-off vs. auxiliary-on

Both arms used TGAT V1. The first arm disabled the auxiliary objective. The second used the V1 auxiliary weight of 0.5.

The reference completed five epochs on the same 50,001 training events, seed 42, model settings and 5,000 validation IDs as the TGAT V1 auxiliary-on arm. The reference auxiliary weight was zero. Event-plan and optimizer-boundary hashes matched in all five epochs.

| Epoch | TGAT V1 auxiliary-off training | TGAT V1 auxiliary-off validation | V1 AP, off / on | V1 recall at 50, off / on | V1 recall at 100, off / on |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 h 17 min 25 s | 3 min 40 s | 0.2908 / 0.2782 | 24.1% / 22.4% | 25.9% / 24.1% |
| 3 | 1 h 18 min 7 s | 3 min 41 s | 0.2691 / 0.2049 | 27.6% / 32.8% | 27.6% / 37.9% |
| 5 | 1 h 18 min 31 s | 3 min 42 s | 0.2107 / 0.1296 | 22.4% / 17.2% | 25.9% / 22.4% |

Total TGAT V1 auxiliary-off runtime was **6 h 41 min 10 s**, versus **7 h 23 min 19 s** for the TGAT V1 auxiliary-on arm. Peak sampled process RAM was **5.87 GB**. The reference led on AP at all three checkpoints, while the TGAT V1 auxiliary-on arm led on recall at 50 and 100 at epoch 3. Both models lost AP from epoch 1 to epoch 5 on this subset. This mixed single-seed evidence does not establish a general improvement from the auxiliary objective.

The tracked aggregate records AP, AUROC, recall at 25, 50, 100 and 250, and checkpoint timings. Checkpoint hashes, full score coverage, metrics and matching event/update plans were verified. The temporary training environment lost package files after fitting; metric verification used a new temporary environment and the saved scores. All three sizes now have a completed proposed/reference diagnostic pair. Validation populations differ by size, so cross-size ranking requires the shared-ID comparisons already recorded. No held-out scoring was performed.

The [aggregate evidence](../../verification/m6_mac_diagnostics.json) records all six completed fits, configurations, checkpoint and score hashes, metrics, timing and resource measurements.

---

## Earlier preparation checks

The predecessor plan called its independent preparation 6.1A. Its utilities were checked on synthetic fixtures, and independent review was pending. These checks apply to that version of the preparation tools. The revised runner and controls require their own checks. The [pre-replan issue revision](https://github.com/Hsenabbass/ADTG/blob/527867f1a2698b860d5f3599fc228b2db53f3f3b/docs/evaluation/06-1-Comparison-Readiness.md) preserves the earlier design and contributor record.

* **Checks & Recorded Outcomes (After Merging `origin/main` Into `Zahweh`):**
  * **Documentation & Formula Guard (`python tools/check_docs.py --self-test`, `--staged`, and working tree):** `Documentation checker regression cases passed. Checked 53 Markdown files: 0 errors.`
  * **M4 + Task 6.1A Suite (`python -B -m pytest -q -p no:cacheprovider tests/test_comparison_readiness.py tests/test_data_pipeline.py tests/test_baselines_causality.py tests/test_evaluator_synthetic.py tests/test_evaluator_contract.py tests/test_experiment_runner.py`):** **125 passed, 0 failed** (`9` passed in [`tests/test_comparison_readiness.py`](../../tests/test_comparison_readiness.py) + `116` passed across M4 pipeline, causality, evaluator, contract, and experiment runner tests). Merging `Zahweh`'s `.as_posix()` path normalization in [`src/data/pipeline.py`](../../src/data/pipeline.py) also resolved all 24 Windows `KeyError` failures observed on unmerged `origin/main`.
  * **Full Merged Repository Suite (`python -B -m pytest -q -p no:cacheprovider`, 190 tests across M4 + M5 + M6.1A):** **187 passed, 1 failed, 2 skipped** in `310.29s`. The single failure occurs in unmodified M5 [`tests/test_dependency_probes.py::test_view_masks_exclude_explicit_time_and_action_fields`](../../tests/test_dependency_probes.py#L195-L211) (`Expected -0.03765147924423218 but got -0.03765109181404114`, absolute difference `3.874e-07` vs. `atol=1e-7, rtol=0`), a pre-existing `origin/main` Windows x86_64 CPU `float32` 2-item batch accumulation difference (~3.25 `float32` ULPs) also observed identically on unmerged `main` (`2b1077f`). Single-item forward evaluation (`model((cases[0],))` vs. `model((shifted[0],))` and `model((original,))` vs. `model((changed,))`) produces bitwise-identical outputs (`-0.03765109181404114` vs. `-0.03765109181404114`, and `-0.10572363436222076` vs. `-0.10572363436222076`, `0.0` difference). M5 files were intentionally left unmodified to preserve the M5 acceptance boundary; this is flagged as a Windows `float32` tolerance compatibility note for review if this path is used.

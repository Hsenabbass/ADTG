# 6.1 — Shared experiment pipeline

**Milestone:** [M6 plan](../../Plan/Milestones/06-Controlled-Evaluation.md) · [Main report](../milestones/06-Controlled-Evaluation.md) · [Issue #37](https://github.com/Hsenabbass/ADTG/issues/37)

**Updated:** 26 November 2026. **Status:** Implemented and locally verified. The project owner approved the handoff and directed closure on 26 November 2026. **Contributor:** Codex. **Independent review:** No independent sign-off is recorded.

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

The [study entry point](../../src/eval/study.py) dispatches the [worker](../../src/eval/study_worker.py), which uses [M4 evaluation](../../src/eval/runner.py) and [canonical split loaders](../../src/data/loaders.py). Each registered [adapter](../../src/eval/study_adapters.py) normalizes settings and provides fit, restore, replay setup and a fitted-state fingerprint. Each score process checks fitted-state equality before and after replay. The one-hop adapter hashes the frozen tensors, model configuration, vocabularies and preparation identity. Classical adapters check the fitted detector after resetting its streaming state. Checkpoints and predictions have file SHA-256 digests. Only load a classical checkpoint from a trusted local study directory. The serialized object can run code when loaded.

A run directory stores the normalized plan, source hashes and prepared-manifest digest in `study.json`. Each attempt directory has the request and a durable reservation before the worker runs. The worker writes a draft result and the scheduler commits a result after checking artifact hashes. On restart it checks those hashes again. An uncommitted attempt becomes an interruption with unknown elapsed time, and the explicit retry consumes another reservation. The scheduler reserves the full worker wall limit against the candidate across its seeds, fits and checkpoint stages, and against the study as a whole. It also enforces absolute attempt limits. Score-stage failures retain verified prediction rows when available. If a hard termination leaves no result table, the scheduler writes one error row for each validation ID reconstructed from manifest-verified contiguous membership. Failed evaluations remain ineligible, including when a prediction file survives.

The local scheduler uses a process-group deadline and a file lock on macOS or Linux. Use the [fixed preflight plan](../../verification/issue37_preflight_plan.json) as a runnable example. The same command accepts a `validation` specification for a labeled development study. `preflight` saves full local predictions, computes coverage, and lacks the annotation join and AP. The eligibility helper requires both validation classes, all requested arms and seeds, and valid pooled AP for each included checkpoint. The 6.2 configuration priority, search budget, and final selection rule remain with that issue.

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

- **6.1-C1 · Conditional causal replay.** Given a validated chronological prefix and an adapter that reads a complete group before it commits, the first validation group sees only warmup and training observations. Inductively, committing a genuine group adds only observations earlier than the next group. This holds for successful groups. Exact-ID, before-update, reset and frozen-parameter checks bind those assumptions to the implementation. The synthetic control test additionally checks that a train-only donor remains train-only after a genuine validation prefix has been committed. [Baseline causality checks](../../tests/test_baselines_causality.py) · [One-hop controls](../../tests/test_one_hop_study_controls.py)
- **6.1-C2 · Conditional bounded execution.** The finite candidate/seed/pass queue fixes the work types. A positive reservation reduces finite study and candidate budgets on every dispatch, including failed and interrupted ones. An attempt limit further bounds dispatches. A waiting scheduler kills the worker process group at the wall deadline, and the worker has a separate timer for an orphaned run. The scheduler's own hash checks, filesystem operations and failure-table writes are overhead outside reservation time. Termination assumes these operations return. Resource memory and free-space checks use sampled RSS and phase or batch guard points. This establishes bounded dispatch under those assumptions. [Failure and recovery tests](../../tests/test_study.py)
- **6.1-C3 · Paired input and control matching.** Every ordinary event-contrast draw is keyed by seed, pass, event ID and its own family or alteration stream. Turning off R omits the donor stream, leaving the ordinary draws and event-eligible optimizer boundary decisions identical. The fit checks initialized weights and hashes the ordinary event plans, effective training target IDs and optimizer-update boundaries. Control pairs also hash the auxiliary target IDs. These checks establish equality for the measured fits. They cannot establish equal donor difficulty or a detection gain. [Sampler](../../src/models/one_hop.py) · [Trainer](../../src/models/one_hop_training.py) · [Control implementation](../../src/models/one_hop_controls.py)

### Control support and causal donors

A donor is a different user/computer pair observed strictly before the applicable cutoff. For each of the pair, user-other-computer, and computer-other-user scopes, match the history's prefix-count bin. Count zero is its own bin. For a positive count, the bin is the floor of the base-two logarithm of one plus that count. Counts 3 and 4 match, while counts 2 and 3 fall in different bins. The seeded search considers up to 16 distinct pairs in random order and accepts the first match whose visible history differs. Search is finite. The distribution is conditional on candidate support, the cap and the visible-state constraint. Recency and retained volume can differ within an accepted match. The audit records outcomes by target relation and exercise, accepted scope occupancy, volume and age differences, and training margins where the objective applies.

- For the **same-relation comparison**, form the intersection where both the ordinary R donor and the independently seeded same-relation donor exist. The two fits retain all ordinarily eligible event examples and apply their two-point auxiliary loss only on that intersection. In the same-relation arm the auxiliary negative changes only same-relation history.
- For the **shuffled-training comparison**, draw a separate other-history donor for the ordinary positive and another for the structural or temporal alteration at that altered event's anchor. An action-only alteration shares the positive donor so action remains the only difference. The auxiliary positive reuses the shuffled ordinary positive. Its negative uses the accepted ordinary R donor, which differs from the shuffled positive by pair and visible representation. When either replacement needed for the event exercise is unavailable, both arms omit the event and auxiliary losses for that target. For targets retained by both arms, auxiliary eligibility also requires the ordinary R donor. Each arm advances history with every genuine observation, including targets without losses. This compares alignment only on the resulting common support.
- For **inference disruption**, the independently restored R-on checkpoint applies seeded donor replacements with a history cutoff at the end of training. Ages and count windows still use the validation target's time. The genuine target stays in the replay state. If the search has no eligible match, that target uses genuine inputs and the audit records the fallback. The sensitivity addresses the policy including its fallbacks.

Matching support concerns which loss terms enter training. All variants use the complete validation population. Only inference disruption changes the scoring inputs. The distinct donor streams and first-acceptable search do not imply uniformity over graph histories, and a nonzero support count does not establish representativeness.

### Research basis

TGB and TGB 2.0 show how shared data and evaluation tooling can support comparisons across different temporal-graph models. ADTG applies that architecture to causal observed-event anomaly scoring using its own labels, splits and metrics. The papers evaluate different prediction tasks. [Huang et al., TGB](https://papers.nips.cc/paper/2023/hash/066b98e63313162f6562b35962671288-Abstract-Datasets_and_Benchmarks.html) · [Gastinger et al., TGB 2.0](https://arxiv.org/abs/2406.09639)

## First implementation and exit checks

The full regression suite passed 231 tests. The three Apple GPU checks were skipped because MPS was unavailable in this environment. The first end-to-end synthetic run used a two-pass R-on and R-off fit and an EdgeBank configuration. It exercised the same grouped chronological scorer and strict evaluator used for all adapters. The [study tests](../../tests/test_study.py) cover multiple checkpoints, symmetric selection eligibility, undefined AP, hard deadlines, a restart after fit and score interruption, refusal to reuse a changed checkpoint, and a run with validation annotations and held-out artifacts unavailable. Existing [baseline](../../tests/test_baselines_causality.py) and [one-hop](../../tests/test_one_hop_training.py) checks cover timestamp ties, state isolation and replay. The [control fixtures](../../tests/test_one_hop_study_controls.py) test both matched supports, frozen weights and the separate replacement paths.

### Full-validation preflight

Run the fixed plan from the repository root in an environment installed from `requirements-reference.txt`. Use a separate output directory outside the prepared data. A restart uses the same plan and directory.

```sh
python -B -m src.eval.study \
  --prepared-root "/path/to/prepared" \
  --output-root local_outputs/m6_61_preflight \
  --plan verification/issue37_preflight_plan.json
```

The proposed model and controls share seed 42, one scheduled pass and the 10,000 training targets at offsets `[912664, 922664)`. Replay still includes every canonical warmup and training observation. The two extra seeds and larger schedules are 6.2 decisions. The baselines use their fixed M4 settings, with Isolation Forest using a 24-hour count window to match the graph configuration. The EdgeBank and MIDAS-R fit adapters run M4's prefix update as part of fit setup. The validation worker then independently rebuilds that state. Isolation Forest trains on all canonical training rows, using action, relation, calendar, role, department, elapsed values and availability masks. The windows and inclusive elapsed scopes align. Isolation Forest uses inclusive user, computer and pair counts. The graph uses disjoint pair and remainder counts and retains up to eight events per disjoint scope, including events older than 24 hours. EdgeBank scores unseen endpoint pairs higher. MIDAS-R scores larger causal burst statistics higher. Isolation Forest uses the negative of its fitted score for anomaly ordering. The graph uses the sigmoid of the negated compatibility logit.

The preflight uses CPU with four numerical threads and one torch inter-op thread. Each worker has a 600-second wall cap, an 8,192 MiB sampled memory limit, a 512 MiB output cap and a 15,360 MiB free disk floor. The plan allows up to 24 worker attempts, at most two per job, 14,400 reserved worker seconds in total and 3,600 per candidate. Work runs serially. Table values are observed costs under these settings. They establish a starting point for the numerical budget in 6.2.

All 19 workers completed on the first attempt. Nine workers fitted models and ten restored a checkpoint to score the exact ordered validation population of 391,196 events. The ten saved score tables had finite scores and matching membership digests. A separate read of the saved tables verified the artifact hashes and ordered rows. No validation annotations or held-out data were read. All three matched-fit comparisons passed. The preflight recorded 18.9 minutes of worker time and 43.0 MB of checkpoints and predictions. The scheduler conservatively reserved 190 minutes across attempts.

| Model or arm | Fit worker (s) | Restore and bind (s) | Prefix replay (s) | Validation scoring (s) | Score worker (s) | Peak RSS (GB) |
|---|---:|---:|---:|---:|---:|---:|
| R-on | 17.6 | 13.1 | 5.9 | 54.4 | 77.9 | 3.78 |
| Inference disruption | Shared | 13.5 | 6.2 | 87.7 | 112.0 | 3.86 |
| R-off | 17.8 | 13.7 | 6.0 | 54.9 | 79.3 | 3.83 |
| R-on on same-relation support | 19.8 | 14.0 | 6.1 | 54.0 | 78.9 | 3.85 |
| Same-relation | 18.5 | 13.0 | 5.9 | 53.4 | 76.9 | 3.82 |
| R-on on shuffle support | 18.5 | 12.7 | 5.8 | 53.4 | 76.5 | 3.74 |
| Shuffled training | 18.8 | 12.9 | 5.7 | 53.7 | 76.9 | 3.86 |
| EdgeBank | 74.2 | 0.0 | 65.5 | 21.6 | 91.4 | 1.91 |
| MIDAS-R | 94.9 | 0.0 | 98.8 | 40.1 | 143.2 | 1.91 |
| Isolation Forest | 7.6 | 0.0 | 4.5 | 27.0 | 35.8 | 5.70 |

Worker times include startup, input loading, verification and writes. Restore and bind include the scoring index setup for the graph. Fit and score run separately. Peak RSS is the larger sampled process peak across the two workers. Process-tree RSS was unavailable under the local process permissions. No accelerator was used. The machine was an 11-core Apple M3 Pro with 18 GB RAM. The archive includes package versions, build/source hashes, stage timings including graph optimizer work, and checkpoint and prediction sizes and hashes. Local results are under `local_outputs/m6_61_preflight_2026-11-26/`. [Machine-readable verification](../../verification/issue37_preflight_verification.json)

For budgeting 6.2, one genuine-input graph validation worker took 76–79 seconds on this machine, compared with 112 seconds for one disrupted score run. A baseline fit plus one validation took 166 seconds for EdgeBank, 238 for MIDAS-R and 43 for Isolation Forest. As a planning estimate, a 50,001-target configuration at 20 passes, two arms, three seeds and four checkpoints would take about 61 worker minutes for the primary pair alone. The estimate uses the prior 50K fit time and the upper observed genuine-input checkpoint cost per score worker. Add labeled evaluator time, the other comparisons, failed and repeated attempts, and the final evaluation reserve before selecting any formal budget. The estimate prices a workload without advancing a candidate or choosing a pass.

### What the controls covered

The primary fits used all 10,000 training targets and matched at 39 optimizer steps. The R-on checkpoint matched the earlier 10K diagnostic's pass-1 weight tensors exactly. Across the training window, 6,394 targets were session events and 3,606 were device events.

| Training arm | Event-loss targets | Auxiliary targets | Session auxiliary | Device auxiliary |
|---|---:|---:|---:|---:|
| R-on | 10,000 | 4,241 | 3,922 | 319 |
| R-off | 10,000 | 0 | 0 | 0 |
| Either same-relation comparison arm | 10,000 | 785 | 759 | 26 |
| Either shuffled-training comparison arm | 3,353 | 3,094 | 3,046 | 48 |

Both controls have nonempty support on this window. The same-relation restriction preserves ordinary training and changes the auxiliary population. The shuffled comparison also limits ordinary training to its common support. Both controls have particularly sparse device auxiliary coverage here. The [audit archive](../../verification/issue37_preflight_verification.json) records the fallback and rejection reasons and paired age and volume differences.

The inference intervention replaced history for 187,071 of 391,196 validation targets. It covered 179,998 of 268,332 session targets (67.08%) and 7,073 of 122,864 device targets (5.76%). All other targets used genuine history. This asymmetry limits the interpretation of the sensitivity and gives the reviewer a concrete feasibility check before 6.2. The preflight measured matching and coverage without using detection labels.

## Approved starting schedule for 6.2

On 26 November 2026, the project owner approved the following starting schedule for the graph model. This section records the 6.1 handoff. The [revised 6.2 split plan](06-2-Validation-Tuning-and-Selection.md#fix-the-split-for-each-training-size) now assigns the following 20,006 training-period events to 100K development validation and reserves canonical validation for full-scale fits. The measured [6.1 preflight](#full-validation-preflight) used one pass on 10,000 training targets. Its evidence and runnable plan retain that schedule.

- **Training targets.** Use the existing 100,000-event window at zero-based training offsets `[912664, 1012664)`, with the start included and the end excluded. The window runs from 25 June 2010 at 13:08:15 to 15 July 2010 at 13:41:15 in the source calendar. Both boundaries preserve whole timestamp groups. Every paired fit shares the exact targets. Earlier observations supply chronological history. At validation, restore frozen weights and replay all 39,008 warmup and 1,825,644 training observations.
- **Coverage.** The window spans 21 calendar days and includes all four actions, 1,945 of 2,000 users and 1,949 of 2,004 computers. Device actions account for 32.1% of the window and 31.7% of all training observations. The window contains 26 answer-key matches across four incidents. The full training partition has 2,016 matches across 53 incidents. The descriptive count informs interpretation of the fixed window. Training receives observed features and generated contrasts. The warmup covers all 2,000 users and 2,004 computers across 3,592 user–computer pairs.
- **Default trial.** Train for ten passes per setting and seed and score checkpoint ten once on all 391,196 validation events. This validation block spans 81 source-calendar days and includes 814 labeled events across 40 incidents and all four scenario types. Labels are evaluator-only. Pass ten led the single-seed 100K diagnostic on the enriched sample. The planned full-validation check will test whether to keep that pass count.
- **Pass-count check.** The [approved 6.2 sequence](06-2-Validation-Tuning-and-Selection.md#develop-the-proposed-model-before-final-tuning) checks the pass count after R-on screening and matched finalist runs. For the selected design, fit to 15 passes with both R arms and the declared paired seeds. Save at passes 5, 10 and 15, then validate each checkpoint on the same full validation block. Choose one pass for both arms using their joint mean pooled AP. Declare the AP tolerance and budget before staging the check. Prefer the shortest schedule within tolerance of the best joint score and count every fit and score in the trial ledger. [6.2 check and selection rules](06-2-Validation-Tuning-and-Selection.md#check-the-training-pass-count)

### Work carried forward

6.2 begins with declaring the numerical trial budget, the candidate and checkpoint order, and the AP tolerance for the pass-count check. Complete the selection and exposure records across configurations, including the earlier M4 and one-hop runs and every new checkpoint evaluation. [6.2 planning and accounting](06-2-Validation-Tuning-and-Selection.md)

Measure control support by relation again on the 100K window before committing to control tuning. The 10K preflight found sparse device support for both matched training controls and the inference intervention. If the counts remain too small for a planned claim, document the limitation and use the M3 scope process for any necessary change. [6.1 control coverage](#what-the-controls-covered)

A second 100K window chosen in advance by chronology would test sensitivity to the training period. Consider it only if the main comparisons fit the budget. Use exact shared membership within each pair and keep the canonical validation set fixed. More extensive time-window experiments belong with the [M7 extension decisions](../../Plan/Milestones/07-Analysis-and-Extensions.md). As of closure, 6.2 is planned and awaits authorization to begin.

## Inherited development evidence

M4 recorded three mechanics workers on the pilot partition and eight full-validation baseline workers at fixed settings. The eight include an EdgeBank repeat and three seeds each for adapted MIDAS-R and Isolation Forest. Preserve all attempts in the 6.2 ledger. M5 verified bounded one-hop training and checkpoint replay. The four enriched-sample fits below account for 15 checkpoint evaluations. Record preflight full-population scores as mechanics and cost evidence with zero labeled metric exposures. Full-validation selection and held-out evaluation remain pending. [M4 evidence](../milestones/04-Pipeline-and-Baselines.md) · [M5 handoff](../models/05-6-Pilots-and-M6-Handoff.md)

## One-hop exploratory validation

Four fits used the proposed model with the R exercise enabled, the approved [5.1 starting settings](../models/05-1-Design-and-Development-Contract.md#pilot-defaults-and-tunable-settings), Mac CPU and seed 42. They scored the same frozen, label-enriched sample of 1,000 validation events, with 58 labeled positives across 40 incidents. The evaluator joined annotations after scoring. These runs measure behavior on that sample and count as four fits and 15 checkpoint evaluations.

### One-hop timing

Training time measures work inside the training passes. Fit time also includes setup and checkpoint saves. Full run time includes checkpoint scoring on the same enriched sample of 1,000 validation events. See the full-validation preflight above for the 391,196-event workload.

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

The comparison-readiness utilities passed nine synthetic tests. The combined check with M4 data, baseline and evaluator tests passed 125 tests. Independent review of those utilities was pending. The implementation checks for the shared runner and its controls appear above. [Comparison-readiness tests](../../tests/test_comparison_readiness.py)

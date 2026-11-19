# 06 — Controlled evaluation

**Team reading:** [Main M6 report](../../docs/milestones/06-Controlled-Evaluation.md).

**Status:** 6.1A implemented and verified on synthetic fixtures, with review pending. M6.1 Mac diagnostics complete. The 25K Mac learning curve is recorded and the [50K overnight diagnostic](../../docs/evaluation/06-1-Comparison-Readiness.md#overnight-50k-mac-diagnostic) is complete and compared with 25K. The [10K proposed fit](../../docs/evaluation/06-1-Comparison-Readiness.md#10k-proposed-run-and-reference-comparison) is complete. The matched 10K, 25K and 50K reference runs are complete. Tuning is pending.

**Updated:** 19 November 2026

**Dependencies:** M3 approved rules and M4 completed tools support independent preparation; accepted M5 delivery gates integrated readiness and final evaluation.

**Assignments:** The project owner handles ownership and review under the decision recorded during M5.

**GitHub:** [06-Controlled-Evaluation](https://github.com/Hsenabbass/ADTG/milestone/6) — open with four planned issues: [6.1 / #37](https://github.com/Hsenabbass/ADTG/issues/37), [6.2 / #38](https://github.com/Hsenabbass/ADTG/issues/38), [6.3 / #39](https://github.com/Hsenabbass/ADTG/issues/39), [6.4 / #40](https://github.com/Hsenabbass/ADTG/issues/40). All four issues are open and planned as of 14 November 2026.

## High-level goals

1. Determine whether explicit cross-relation learning adds observed-event detection value beyond the same-information reference and matched controls.
2. Give EdgeBank, adapted MIDAS-R and Isolation Forest fair validation tuning alongside learned comparisons.
3. Produce traceable, comparable results with defensible statistical interpretation, uncertainty and resource costs.
4. Separate development/selection from reviewed frozen held-out evaluation, preserving unfavorable findings and failures.
5. Give M7 evidence suitable for claims/limitations and M8 a frozen reproducible result package.

M6 requires a defensible comparison, not a favorable outcome. M5 is complete under the accepted bounded scope. The first lab task is the [6.1 AUB benchmark](../../docs/evaluation/06-1-Comparison-Readiness.md#aub-lab-benchmark), which will inform training and resource choices.

## Existing work and gaps

The [6.1 review](../../docs/evaluation/06-1-Comparison-Readiness.md#existing-foundation) links M1–M5 findings and current source interfaces. M3 is settled and M4 complete. Reuse its prepared data/manifests, baseline adapters, replay and failure guards, evaluator, seed summaries, bootstrap and resource records. Existing fixed-setting baseline results establish execution, not tuned ceilings.

M5 supplies the encoder/reference/proposed variants, same-relation and shuffled-training controls, inference disruption, actual history/eligibility contract, formal arguments, readiness results and development ledger. Do not duplicate those implementations in M6 or substitute optional learned baselines for the main same-encoder comparison.

## Four issues and start conditions

| Issue | Start now, once work is activated | Depends on M5 or earlier M6 gates | Completion |
|---|---|---|---|
| **6.1 — Comparison readiness** ([record](../../docs/evaluation/06-1-Comparison-Readiness.md)) | **6.1A:** baseline/search planning, reusable execution/record design, statistical specification and artificial-fixture checks (implemented & verified on synthetic fixtures; independent review pending). | **6.1B:** integrate accepted M5 delivery; finalize histories, comparisons, actual budgets and readiness. | Independent preparation accepted separately; full issue closes only after integrated readiness. |
| **6.2 — Fair validation tuning and selection** ([record](../../docs/evaluation/06-2-Validation-Tuning-and-Selection.md)) | Draft trial/selection specifications under 6.1A; no automatic permission for search. | Ordinary execution requires 6.1B. A bounded early classical-only tranche is conditional on the explicit safeguards below. | Every required method has selected settings/checkpoints, with complete trials/seeds/costs. |
| **6.3 — Freeze and review** ([record](../../docs/evaluation/06-3-Freeze-and-Review.md)) | Draft freeze schema/checklist and artificial audit cases under 6.1A. | Actual freeze requires accepted M5, 6.1 and 6.2. | Dated reviewed freeze accepted before real held-out access. |
| **6.4 — Held-out evaluation and evidence handoff** ([record](../../docs/evaluation/06-4-Held-Out-Evaluation-and-Handoff.md)) | Draft run/analysis artifact requirements under 6.1A; artificial data only. | After 6.3, run frozen held-out evaluation, then aggregate saved predictions and hand off evidence. | Traceable results/failures, paired uncertainty, costs and M7/M8 package. |

Only 6.1 uses A/B work packages to separate independent preparation from M5-dependent integration; 6.2–6.4 remain single issues with ordinary ordered tasks. The start conditions define dependencies. Mac diagnostic execution and its evidence are recorded in 6.1.

## Parallel work without weakening dependencies

**M4 → 6.1A can proceed alongside M5. Accepted M5 + 6.1A → 6.1B → 6.2 → 6.3 → 6.4.**

Independent work can be grouped into baseline/search preparation, statistical reasoning, and records/orchestration. Agree shared interfaces first. Use existing M4 tools and artificial fixtures; leave model-dependent settings visibly provisional. Avoid competing implementations of M5's trainer or another evaluator.

The default is to prepare now and run tuning after 6.1B. An early classical-only validation tranche is optional, not required: before its first validation evaluation, record small actual search spaces, equal comparison trial allowances/per-trial compute caps, seed/selection/stopping rules, prior M4/M5 exposure known so far, and capacity reserved for unfinished learned comparisons. Do not make history/window choices that prejudge M5. Review this plan before runs; count every trial/checkpoint/failure cumulatively. If a defensible comparable allowance cannot yet be set, wait for 6.1B.

Reconcile any early work in 6.1B. Preserve results as development history; reuse for final selection only when code/data/history/settings/evaluation match. Otherwise rerun the affected configuration and count both attempts. Never retroactively call an unbudgeted search fair.

## Resource-focused scope

[5.7](../../docs/models/05-7-Runtime-Optimization.md) supplies measured speedups for the same model. M6 uses those costs to design the study and spend its learned-model budget on a few changes that could affect both cost and detection.

- In 6.1A, prepare sample and trial specifications. In 6.1B, use the M5 handoff to set training-target counts, validation and test populations, epoch caps, checkpoint cadence and the total fit budget. Start cost planning at 10K targets and make each larger size conditional on measured cost and validation evidence. Record any reduced evaluation scope through the M3 amendment process.
- In 6.2, establish the optimized reference/proposed pair first. Test a small number of model choices in matched pairs, such as fewer retained neighbors and one-hop retrieval. Change one factor at a time and measure pooled validation AP, paired gain, runtime and memory. Use a declared quality tolerance and cost ceiling to decide which candidates advance. Keep the core question about cross-relation learning and preserve limited, fair search opportunities for the three classical baselines.
- Use 6.3 to freeze the chosen design, population, checkpoints and analysis. Run the held-out comparison in 6.4 against that freeze.

The plan leaves the actual epoch count, sample sizes for quality comparisons, trial count and model candidates to M6 after measurement. The current evaluation requirements below govern until any amendments are recorded.

## Required comparison and tuning contract

| Method | Candidate search dimensions, not a selected grid |
|---|---|
| EdgeBank | Retention/lookback and supported score variants; disclose endpoint-only information. |
| Adapted MIDAS-R | Tick width, decay and sketch sizes; preserve causal adaptation/native direction. |
| Isolation Forest | Trees, per-tree samples and supported feature/window choices; training-only transforms and matched/disclosed history access. |
| Learned reference/proposed and auxiliary controls | M5-compatible history, training and loss settings under matched input/capacity/eligibility/training-step and tuning rules. |
| Optional learned baseline | A named research reason, source/adaptation checks and bounded extra budget in 6.1B; omission documented if not included. |

All three classical baselines must receive fair tuning, not just reuse M4 settings unchanged against a tuned proposed model. Declare equal validation-scored trial allowances, equal per-trial compute caps, checkpoint-evaluation accounting and stopping/selection rules before dependent search. Log actual compute, failures, timeouts and unused deterministic budget; do not manufacture redundant trials. Include all earlier M4 settings and M5 development/checkpoint evaluations in the cumulative history.

Select using pooled complete full-validation AP under one declared seed/aggregation policy. Use three recorded seeds (initial proposal: 42, 43, 44) for neural/stochastic methods and retain per-seed metrics; deterministic methods need no artificial repeats. Never average seed scores into an undeclared ensemble. The fixed pilot has zero positives and supports mechanics/resources only.

## Formal reasoning and fixed evaluation rules

Follow the [mathematical standard](../../docs/DOCUMENTATION.md#mathematical-specification-and-evidence) continuously. Define populations/estimands, trial/checkpoint accounting, selection/randomization and pseudocode before execution; carry proofs and numerical limits with the relevant issue. Statistical sources/arguments must state temporal dependence, sparse labels, seed and selection limits. Approximate bootstrap intervals are not exact coverage guarantees.

Preserve M3: both streams and all eligible observed events, pooled AP primary, pooled/per-relation AP/AUROC and prevalence, a shared 50-event source-calendar daily budget with deterministic score/event-index ties, expected random-tie sensitivity, incident coverage distinct from scenario templates, and complete failure-aware predictions. Use three recorded stochastic seeds, 2,000 paired moving-block replicates, seven-day primary blocks, one-/fourteen-day sensitivities, 95% percentile intervals, paired blocks across models/seeds, undefined replicates retained without redrawing, and reliability warning below 95% valid replicates. Incident coverage remains descriptive.

## Flexibility and decision records

Maintain decisions inside the relevant issue: settled M3 rule, provisional M5-dependent choice, or selected/frozen setting; record evidence, date/revision, reason and affected checks/runs. Leave actual grids, numerical budgets, hardware schedule, optional models, exact checkpoint policy and cost thresholds open until their dependencies are available. Resolve M3's practical-usefulness criterion before final evaluation commitments, and instructor constraint approval before any work that requires it.

Before test access, implementation/history changes return to 6.1B (core defects to M5), repeat affected selection and create a new freeze. Budget changes are prospective and recorded before further trials. After test access, preserve original results and freeze; new development is exploratory and needs fresh held-out evaluation where feasible. No retuning, refitting on validation, favorable population changes or hidden result replacement.

## Done when

- [ ] 6.1A preparation and 6.1B integrated readiness have actual accepted evidence.
- [ ] All three classical baselines and required learned comparisons have fair documented tuning/selection, prior-trial accounting and complete seed records.
- [ ] 6.3 has a dated independently reviewed freeze covering exact code/data/preprocessing/models/checkpoints/seeds/evaluator/analysis choices.
- [ ] 6.4 replays frozen warmup + training + validation without optimization, scores the full test population, and preserves results/failures.
- [ ] 6.4 completes seed/paired uncertainty summaries, resources, formal/statistical limitations and traceable M7/M8 handoff.
- [ ] Every omission is justified, does not hide a missing required comparison, and constrains the corresponding claims. A core defect or unperformed required comparison blocks completion until resolved or explicitly agreed as a scope revision.
- [ ] Main report and issue records contain actual evidence and distinguish implementation verification, independent review and acceptance.

M8 retains independent reproduction of a final main result and representative baseline on another machine. M6 prepares its frozen recipes/artifacts; it does not claim that reproduction occurred.

**Next action:** Review the six Mac diagnostic fits and complete the remaining 6.1 readiness and budget decisions before further experiments.

## Working record

- **6.1A status:** Independent comparison preparation is implemented and verified on synthetic fixtures in [`docs/evaluation/06-1-Comparison-Readiness.md`](../../docs/evaluation/06-1-Comparison-Readiness.md), [`src/eval/comparison_readiness.py`](../../src/eval/comparison_readiness.py), and [`tests/test_comparison_readiness.py`](../../tests/test_comparison_readiness.py) (independent review pending).
- **M4 handoff:** Baseline development runs and verified bootstrap/seed-summary tools do not constitute final research comparisons. M6 owns real held-out scoring and final model/control comparisons using M3's settled metrics, deterministic primary daily ties, three seeds, and 2,000 paired day-block replicates. Freeze settings/checkpoints before test access; do not refit on validation.
- **Next actions:** Independently review 6.1A, run the [6.1 AUB lab benchmark](../../docs/evaluation/06-1-Comparison-Readiness.md#aub-lab-benchmark) on 10K/25K/50K training targets, and execute 6.1B integrated readiness using the accepted M5 delivery to reconcile provisional M5 choices (Isolation Forest windows beyond `(3600s, 86400s)`, neural CTDG checkpoints/grids, and neural compute caps) before Stage 6.2 selection.

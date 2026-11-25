# Milestone 6 — Controlled evaluation

**Updated:** 26 November 2026

**Status:** 6.1A is implemented and verified on synthetic fixtures, with independent review pending. The M5 handoff was accepted on 26 November. Integrated readiness, tuning and held-out evaluation remain pending. Exploratory Mac results for both model versions are recorded below.

**Purpose:** Main team reference linked from the [execution plan](../../Plan/Milestones/06-Controlled-Evaluation.md).

**GitHub:** [M6](https://github.com/Hsenabbass/ADTG/milestone/6) is open with [6.1 / #37](https://github.com/Hsenabbass/ADTG/issues/37), [6.2 / #38](https://github.com/Hsenabbass/ADTG/issues/38), [6.3 / #39](https://github.com/Hsenabbass/ADTG/issues/39), [6.4 / #40](https://github.com/Hsenabbass/ADTG/issues/40). The issue records distinguish completed diagnostics from acceptance.

## Goal and transition

M6 tests whether explicit cross-relation learning adds useful observed-event detection value relative to a matched reference and controls, while comparing fairly with three classical baselines and measuring costs/uncertainty. A negative or inconclusive outcome can still be a valid completed study.

M1 established that using multiple relations alone is not a contribution. M2 established CERT session/device feasibility and label/local-use limits. M3 fixed the task, score, chronology, comparisons and evaluation. M4 delivered checked preparation, baselines, evaluator and fixed-setting development runs. The accepted M5 handoff supplies the proposed CPU model and its verified local workflow. [M5 model handoff](../models/05-6-Pilots-and-M6-Handoff.md#handoff-to-m6)

The [6.1 foundation review](../evaluation/06-1-Comparison-Readiness.md#existing-foundation) links prior findings and current interfaces. Existing seed/bootstrap, replay/failure and provenance tools should be reused. The fixed M4 entry point does not itself implement configurable search or neural orchestration.

## Issue summaries

| Issue | Planned outcome | Timing and current evidence |
|---|---|---|
| [6.1 — Comparison readiness](../evaluation/06-1-Comparison-Readiness.md) | Search/execution/statistical specifications, then integrated comparison matrix and actual fair budgets. | 6.1A verified on synthetic fixtures and awaiting independent review. Next is 6.1B review of the accepted M5 model handoff. |
| [6.2 — Validation tuning](../evaluation/06-2-Validation-Tuning-and-Selection.md) | Fair selected configurations/checkpoints and complete development/seed/cost records. | Normally waits for 6.1B; any early classical tranche needs its own predeclared reviewed safeguards. No search started. |
| [6.3 — Freeze and review](../evaluation/06-3-Freeze-and-Review.md) | Dated accepted artifact/analysis freeze before held-out access. | Schema drafting can begin independently; acceptance needs M5/6.1/6.2. No freeze exists yet. |
| [6.4 — Evaluation and handoff](../evaluation/06-4-Held-Out-Evaluation-and-Handoff.md) | Frozen test runs followed by saved-prediction statistics, resource findings and M7/M8 packages. | Blocked on accepted 6.3. No held-out result exists yet. |

## Method and fixed rules

The first learned comparison after readiness is the matched R-off reference and R-on proposed model. Set training sizes, epochs, trial budgets and checkpoint frequency from measured costs. Evaluate a few changes to the model or its input histories to see how much speed they buy and how they affect detection. Use shared populations and bounded tuning for the classical baselines. Changes to the evaluation population go through the M3 amendment process before use. [Proposed M6 scope](../../Plan/Milestones/06-Controlled-Evaluation.md#resource-focused-scope)

Independent preparation can proceed alongside M5: inspect supported baseline settings, design trial/freeze records, specify statistical quantities/assumptions and plan artificial checks. The default search gate requires accepted M5 model readiness plus integrated 6.1B readiness. Preparation readiness does not imply model readiness.

All three classical baselines receive fair bounded validation tuning: EdgeBank retention/score options, adapted MIDAS-R tick/decay/sketch settings and Isolation Forest trees/samples/features/windows. Actual grids and numerical budgets remain provisional until their dependencies are known. Match/disclose history/input restrictions and preserve training-only preprocessing; M4's low fixed-setting yields are not performance ceilings.

The central comparison is the same-encoder reference versus proposed model, with matched same-relation auxiliary and shuffled-training controls and separately reported inference disruption. Optional extra learned baselines require a reason and protected budget in 6.1B. They cannot replace the central pair or controls.

Declare trial/compute/checkpoint allowances, seeds, stopping/selection and actual costs before search, counting M4 settings, all M5 development and any early M6 tranche. Select on pooled complete full-validation AP through the evaluator. The fixed zero-positive pilot supports mechanics/resources only. Freeze exact implementations/configurations/checkpoints and analysis settings before scoring real test; do not refit on validation.

Retain M3's pooled/per-relation measures, shared daily budget 50 with deterministic ties, incident memberships, three stochastic seeds and 2,000 paired day-block replicates (7-day primary, 1-/14-day sensitivities, 95% percentile intervals). Undefined bootstrap replicates are retained; below 95% valid intervals are flagged unreliable. Incident coverage remains descriptive.

## Important mathematics and its limits

The main paired gain is pooled AP_proposed minus AP_reference. Bootstrap replicates recompute the frozen metrics from the same sampled day occurrences across models/seeds and average paired differences over seeds. See [6.4's definitions](../evaluation/06-4-Held-Out-Evaluation-and-Handoff.md#mathematical-definitions-and-scope) and [M3](03-Study-Design.md#8-how-success-is-measured) for formulas.

Define populations, estimands, randomization, selection and undefined cases before relying on results. Keep derivations/proofs or applicable sources with each issue under the [mathematical standard](../DOCUMENTATION.md#mathematical-specification-and-evidence). Check pseudocode/arguments against actual code and numerical limits. Approximate temporal-bootstrap intervals, seed variation and diagnostic sensitivity do not establish universal detection, calibration or causal guarantees. The 16-combination taxonomy is not CERT ground truth.

## Mac training results

For Version 1 we trained both models for **five epochs**, validating at epochs 1, 3 and 5 with seed 42. Each validation subset contained **58 labeled positives across 40 incidents**. The table shows each model’s best checkpoint by validation average precision (AP). Recall@50 and Recall@100 measure the fraction of labeled positives among the highest-scored 50 and 100 events across the subset.

| Training / validation | Model | Best epoch | AP | Recall@50 | Recall@100 | Total active runtime |
|---|---|---:|---:|---:|---:|---:|
| 10K / 1K | Reference | 5 | 0.500 | 44.8% | 55.2% | 1 h 22 min |
| 10K / 1K | ADTG | 5 | **0.515** | **50.0%** | **56.9%** | 1 h 29 min |
| 25K / 2.5K | Reference | 3 | 0.437 | 39.7% | **69.0%** | 3 h 23 min |
| 25K / 2.5K | ADTG | 3 | **0.500** | **50.0%** | 62.1% | 3 h 42 min |
| 50K / 5K | Reference | 1 | **0.291** | **24.1%** | **25.9%** | 6 h 41 min |
| 50K / 5K | ADTG | 1 | 0.278 | 22.4% | 24.1% | 7 h 23 min |

Runtime includes all five training epochs and three validation passes. ADTG improved best-checkpoint AP at 10K and 25K. The reference led at 50K. Both models’ AP declined after their best measured checkpoints at 25K and 50K.

These are single-seed development results. Different validation sizes limit direct cross-size comparisons. Held-out testing and milestone acceptance remain pending. The [aggregate evidence](../../verification/m6_mac_diagnostics.json) preserves all six runs’ settings, metrics, timings and artifact hashes. Detailed checkpoint metrics and verification are in the [10K record](../evaluation/06-1-Comparison-Readiness.md#matched-10k-reference-results), [25K record](../evaluation/06-1-Comparison-Readiness.md#matched-25k-reference-results) and [50K record](../evaluation/06-1-Comparison-Readiness.md#matched-50k-reference-results).

The proposed model used the same 10,000 training events, 1,000 validation events with 58 labeled positives, and checkpoints at passes 1, 3 and 5 as the earlier TGAT-inspired benchmark. The earlier model led on average precision and recall at 50 and 100 at each checkpoint. At pass 5, average precision was 0.515 for the earlier model and 0.313 for the proposed model. The proposed-model run took 90 seconds on the Mac CPU. These three checkpoint exposures used one seed and the enriched validation subset. [Matched diagnostic results](../evaluation/06-1-Comparison-Readiness.md#fixed-10k-validation-diagnostic)

A 20-pass follow-up on the same data and seed reached its best measured average precision of 0.340 at pass 15. Recall in the top 50 was highest at pass 5 among the four follow-up checkpoints. The follow-up took 150 seconds on the Mac CPU and adds four validation checkpoint exposures. [Twenty-pass results](../evaluation/06-1-Comparison-Readiness.md#twenty-pass-follow-up)

Extending the training window to 50,001 events with the same validation sample and settings improved all three metrics at every matched checkpoint. Average precision reached 0.580 at pass 10, which also gave the best recall at 50. Recall at 100 peaked at pass 15. This run took about 6 minutes 9 seconds on the Mac CPU and adds four validation checkpoint exposures. [50K follow-up](../evaluation/06-1-Comparison-Readiness.md#50k-follow-up)

Extending that window to 100,000 events reduced average precision and recall at both cutoffs at every matched checkpoint. The best measured 100K average precision was 0.525 at pass 10, compared with 0.580 for 50K. The run took about 10 minutes 45 seconds and adds four validation checkpoint exposures on the same sample. [100K follow-up](../evaluation/06-1-Comparison-Readiness.md#100k-follow-up)

## Flexibility, acceptance and handoff

Model-specific grids, history matching, actual hardware budgets, optional learned models and checkpoint policy remain explicitly provisional. Revise them prospectively when M5 evidence arrives, with reason/date and affected checks/runs. Core model defects return to M5. Before test access, affected readiness/selection repeats and a new freeze is recorded; afterward, retain original outcomes and label new development exploratory.

M6 completes only after the [plan's exit checks](../../Plan/Milestones/06-Controlled-Evaluation.md#done-when) have evidence: accepted readiness, fair complete selections, reviewed freeze and traceable held-out/uncertainty/cost results or explicit scoped decisions. Good performance is not required, but hidden required omissions or core correctness failures are unacceptable.

M7 receives evidence for claims/limitations; M8 receives frozen recipes/artifacts for another-machine reproduction of a final main result and representative baseline. No independent cross-machine success is claimed. Assignments/dates are set when work is activated, not invented in this planning report.

**Next action:** Independently review 6.1A. Complete model-dependent readiness and budget decisions after the M5 model handoff.

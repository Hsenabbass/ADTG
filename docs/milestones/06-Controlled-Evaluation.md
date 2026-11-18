# Milestone 6 — Controlled evaluation

**Updated:** 17 November 2026

**Status:** Planning only — four issues defined; no M6 implementation, tuning, final-test access or experimental acceptance has occurred.

**Purpose:** Main team reference linked from the [execution plan](../../Plan/Milestones/06-Controlled-Evaluation.md).

**GitHub:** [M6](https://github.com/Hsenabbass/ADTG/milestone/6) is open with [6.1 / #37](https://github.com/Hsenabbass/ADTG/issues/37), [6.2 / #38](https://github.com/Hsenabbass/ADTG/issues/38), [6.3 / #39](https://github.com/Hsenabbass/ADTG/issues/39), [6.4 / #40](https://github.com/Hsenabbass/ADTG/issues/40). All four issues are open planned work; no execution or acceptance is implied.

## Goal and transition

M6 tests whether explicit cross-relation learning adds useful observed-event detection value relative to a matched reference and controls, while comparing fairly with three classical baselines and measuring costs/uncertainty. A negative or inconclusive outcome can still be a valid completed study.

M1 established that using multiple relations alone is not a contribution. M2 established CERT session/device feasibility and label/local-use limits. M3 fixed the task, loss/score, chronology, comparisons and evaluation. M4 delivered checked preparation, baselines, evaluator and fixed-setting development runs. M5 delivered the model and verified its readiness under the accepted bounded scope. Start with the [6.1 AUB lab benchmark](../evaluation/06-1-Comparison-Readiness.md#aub-lab-benchmark) to measure training time on the campus CPU.

The [6.1 foundation review](../evaluation/06-1-Comparison-Readiness.md#existing-foundation) links prior findings and current interfaces. Existing seed/bootstrap, replay/failure and provenance tools should be reused. The fixed M4 entry point does not itself implement configurable search or neural orchestration.

## Issue summaries

| Issue | Planned outcome | Timing and current evidence |
|---|---|---|
| [6.1 — Comparison readiness](../evaluation/06-1-Comparison-Readiness.md) | Search/execution/statistical specifications, then integrated comparison matrix and actual fair budgets. | 6.1A can begin independently after activation; M5 is accepted. Lab benchmark planned. |
| [6.2 — Validation tuning](../evaluation/06-2-Validation-Tuning-and-Selection.md) | Fair selected configurations/checkpoints and complete development/seed/cost records. | Normally waits for 6.1B; any early classical tranche needs its own predeclared reviewed safeguards. No search started. |
| [6.3 — Freeze and review](../evaluation/06-3-Freeze-and-Review.md) | Dated accepted artifact/analysis freeze before held-out access. | Schema drafting can begin independently; acceptance needs M5/6.1/6.2. No freeze exists yet. |
| [6.4 — Evaluation and handoff](../evaluation/06-4-Held-Out-Evaluation-and-Handoff.md) | Frozen test runs followed by saved-prediction statistics, resource findings and M7/M8 packages. | Blocked on accepted 6.3. No held-out result exists yet. |

## Method and fixed rules

The first priority is the matched reference/proposed comparison using the faster implementation from [5.7](../models/05-7-Runtime-Optimization.md). Set training sizes, epochs, trial budgets and checkpoint frequency from measured costs. Evaluate a few changes to the model or its input histories to see how much speed they buy and how they affect detection. Use shared populations and bounded tuning for the classical baselines. Changes to the evaluation population go through the M3 amendment process before use. [Proposed M6 scope](../../Plan/Milestones/06-Controlled-Evaluation.md#resource-focused-scope)

Independent preparation can proceed alongside M5: inspect supported baseline settings, design trial/freeze records, specify statistical quantities/assumptions and plan artificial checks. The default search gate remains accepted M5 plus integrated 6.1B readiness. Preparation readiness does not imply model readiness.

All three classical baselines receive fair bounded validation tuning: EdgeBank retention/score options, adapted MIDAS-R tick/decay/sketch settings and Isolation Forest trees/samples/features/windows. Actual grids and numerical budgets remain provisional until their dependencies are known. Match/disclose history/input restrictions and preserve training-only preprocessing; M4's low fixed-setting yields are not performance ceilings.

The central comparison is the same-encoder reference versus proposed model, with matched same-relation auxiliary and shuffled-training controls and separately reported inference disruption. Optional extra learned baselines require a reason and protected budget in 6.1B. They cannot replace the central pair or controls.

Declare trial/compute/checkpoint allowances, seeds, stopping/selection and actual costs before search, counting M4 settings, all M5 development and any early M6 tranche. Select on pooled complete full-validation AP through the evaluator. The fixed zero-positive pilot supports mechanics/resources only. Freeze exact implementations/configurations/checkpoints and analysis settings before scoring real test; do not refit on validation.

Retain M3's pooled/per-relation measures, shared daily budget 50 with deterministic ties, incident memberships, three stochastic seeds and 2,000 paired day-block replicates (7-day primary, 1-/14-day sensitivities, 95% percentile intervals). Undefined bootstrap replicates are retained; below 95% valid intervals are flagged unreliable. Incident coverage remains descriptive.

## Important mathematics and its limits

The main paired gain is pooled AP_proposed minus AP_reference. Bootstrap replicates recompute the frozen metrics from the same sampled day occurrences across models/seeds and average paired differences over seeds. See [6.4's definitions](../evaluation/06-4-Held-Out-Evaluation-and-Handoff.md#mathematical-definitions-and-scope) and [M3](03-Study-Design.md#8-how-success-is-measured) for formulas.

Define populations, estimands, randomization, selection and undefined cases before relying on results. Keep derivations/proofs or applicable sources with each issue under the [mathematical standard](../DOCUMENTATION.md#mathematical-specification-and-evidence). Check pseudocode/arguments against actual code and numerical limits. Approximate temporal-bootstrap intervals, seed variation and diagnostic sensitivity do not establish universal detection, calibration or causal guarantees. The 16-combination taxonomy is not CERT ground truth.

## Results and verification state

There are no M6 results yet. M4's recorded 116 tests and 11 fixed-setting workers establish earlier development execution, not M6 tuning or held-out evidence. M5 readiness experiments also remain pending. The planning task changes documentation/GitHub organization only.

During execution, record actual search spaces, numerical limits, trials/checkpoints/seeds, selected validation findings, frozen test metrics/intervals, resources and limitations here. Distinguish validation, held-out results, synthetic checks, automated verification, human review and milestone acceptance.

## Flexibility, acceptance and handoff

Model-specific grids, history matching, actual hardware budgets, optional learned models and checkpoint policy remain explicitly provisional. Revise them prospectively when M5 evidence arrives, with reason/date and affected checks/runs. Core model defects return to M5. Before test access, affected readiness/selection repeats and a new freeze is recorded; afterward, retain original outcomes and label new development exploratory.

M6 completes only after the [plan's exit checks](../../Plan/Milestones/06-Controlled-Evaluation.md#done-when) have evidence: accepted readiness, fair complete selections, reviewed freeze and traceable held-out/uncertainty/cost results or explicit scoped decisions. Good performance is not required, but hidden required omissions or core correctness failures are unacceptable.

M7 receives evidence for claims/limitations; M8 receives frozen recipes/artifacts for another-machine reproduction of a final main result and representative baseline. No independent cross-machine success is claimed. Assignments/dates are set when work is activated, not invented in this planning report.

**Next action after activation:** 6.1A preparation alongside M5. This planning update starts no implementation or experiments.

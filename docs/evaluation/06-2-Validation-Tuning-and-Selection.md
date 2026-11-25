# 6.2 — Fair validation tuning and selection

**Milestone:** [M6 plan](../../Plan/Milestones/06-Controlled-Evaluation.md) · [Main report](../milestones/06-Controlled-Evaluation.md)

**Status:** Planned; ordinary execution waits for accepted 6.1B. No tuning or experiments started.

**Updated:** 25 November 2026

**Contributors:** Codex (planning); assignments and acceptance not recorded.

**GitHub:** [#38](https://github.com/Hsenabbass/ADTG/issues/38) — open in [M6](https://github.com/Hsenabbass/ADTG/milestone/6).

**Depends on:** [6.1](06-1-Comparison-Readiness.md) integrated readiness and the accepted Version 2 M5 handoff. Independent execution/schema preparation belongs to 6.1A.

## Goal

Select each required method fairly on complete full-validation pooled AP. All three classical baselines receive a real tuning opportunity alongside learned comparisons; M4 settings remain previous development evidence.

Count the [fixed 10K, 50K and 100K Version 2 diagnostics](06-1-Comparison-Readiness.md#version-2-fixed-10k-validation-diagnostic) in the earlier development exposure record. The four fits used the same seed and 15 checkpoint scoring runs on the old 1,000-event validation sample, including the repeated 10K pass-5 checkpoint. Full-validation selection remains in this issue.

## Proposed model comparison sequence

Measure quality for the matched Version 2 reference and proposed model at the same training size and schedule after 6.1B. Compare a few predeclared model changes in matched pairs and change one factor at a time. For example, a smaller retained history gives the models less evidence and may save time. Refit both variants, measure pooled AP and the proposed-minus-reference gain alongside runtime and memory, and apply a declared tolerance for acceptable quality loss. Reserve budget for repeating the selected comparison and tuning the classical baselines. [Proposed M6 scope](../../Plan/Milestones/06-Controlled-Evaluation.md#resource-focused-scope)

## Conditional early classical tranche

The default is to wait for 6.1B. The [plan](../../Plan/Milestones/06-Controlled-Evaluation.md#parallel-work-without-weakening-dependencies) permits a separately reviewed early classical-only tranche after numerical budgets/search/seed/selection rules, cumulative accounting and reserved learned-comparison capacity are recorded before its first evaluation. This is not unrestricted search or permission to finalize history/window matching without M5.

If comparability cannot be specified yet, do preparation only. Reconcile early outcomes in 6.1B; preserve all trials, and rerun incompatible configurations rather than treating them as final matched selections. Full issue acceptance still waits for integrated readiness and all required methods.

## Planned work after readiness

- [ ] Use the [Version 2 design](../models/05-1-Design-and-Development-Contract.md) and accepted pilot record when setting learned-model candidates and constraints. Reconcile previous costs and development records before declaring the search space. Count M5 full-validation candidates as prior exposure, including failed evaluations. The preflight uses training-only inputs. Any later M5 full-validation candidates are preliminary development evidence.

- [ ] Execute bounded training/full-validation searches for EdgeBank, adapted MIDAS-R, Isolation Forest, reference/proposed and required auxiliary controls; include only optional models accepted in 6.1.
- [ ] Keep canonical splits/populations and training-only preprocessing. Every checkpoint evaluation resets/replays warmup + training under frozen parameters; the evaluator returns aggregate selection metrics only.
- [ ] Match/disclose feature/history access, auxiliary eligibility, capacity, training steps and tuning opportunity as M3 requires. Baseline-specific hyperparameters need not be identical.
- [ ] Declare whether a configuration's selection value is mean AP across the same three seeds or another explicitly justified M3-compatible seed policy; fix checkpoint/tie/early-stopping rules before outcomes. Preserve per-seed results and complete evaluation counts.
- [ ] Use seeds 42, 43, 44 as the initial proposal for stochastic/neural methods; identify deterministic runs without artificial repeats. Record configuration trials separately from seed repetitions and checkpoint evaluations; none may be hidden as free selection.
- [ ] Log actual costs, timeouts, numerical/scoring failures, abandoned attempts, repairs, reused saved results and unused deterministic budget. Keep all failed target rows/reasons and invalidate incomplete runs for primary comparisons.
- [ ] Select each method by pooled full-validation AP, with corresponding per-relation/supporting measures retained. The zero-positive pilot supports fixed-schedule mechanics/resources only; no AP-based pilot selection or favorable slice search.
- [ ] Save selected configuration/checkpoint/preprocessing identities for every seed and supporting trial records. Do not average raw seed scores into an unplanned ensemble or refit on validation.

## Mathematical logic and revision rules

Define the selection statistic, candidate set, randomness and deterministic tie policy; specify pseudocode and derivations or applicable sources in this issue. Discuss selection optimism and earlier development exposure. Seed SD describes run variation, not an uncertainty interval.

A changed implementation/history returns to 6.1B, with core fixes in M5 and affected selection repeated. Any budget amendment is prospective, dated and recorded before more evaluations, without erasing previous trials. No real-test access or test-guided change is allowed.

**Done when:** each required method has a traceable selected configuration and the planned seed/checkpoint evidence; fairness, costs, failures, unused allowances and deviations are accounted for. Required omissions need an explicit scoped decision, not a quiet skip.

**Handoff:** selected artifacts, full cumulative trial ledger and selection rationale for 6.3. Actual grids, numerical caps, commands/results and review remain pending.

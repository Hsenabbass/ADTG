# 5.6 — Integrated pilots and M6 handoff

**Milestone:** [M5 plan](../../Plan/Milestones/05-Model-Development.md) · [Main report](../milestones/05-Model-Development.md)

**Status:** Planned — implementation and experiments not started.

**Updated:** 7 November 2026

**Contributors:** Codex (planning); assignments outside this request.

**Review:** Implementation review and acceptance have not occurred.

**GitHub:** [#36](https://github.com/Hsenabbass/ADTG/issues/36) — open, planned work.

**Depends on:** [5.1](05-1-Design-and-Development-Contract.md)–[5.5](05-5-Correctness-and-Dependency-Probes.md).

## Goal and entry condition

Demonstrate complete model-family execution on existing data within known resources. Readiness is stronger than toy tests but is not final selection or held-out evidence.

Before expensive runs, verify the design/budget record, causal/sampler checks, reference/checkpoints and required controls. Reuse prepared data and actual manifest identity; preserve M4 artifacts and independent full/pilot preprocessing.

## Planned runs

- [ ] Save the development run plan, numerical schedule/checkpoint/time/memory limits and new output root before execution; retain failed/abandoned trials.
- [ ] Run the fixed M3 pilot with original warmup, every observed user/action and targets in [2010-01-09, 2010-03-09). Pilot train/validation counts are 225,251 / 96,521. Run reference/proposed/same-relation/shuffled variants with seeds **42, 43, 44**, one declared configuration per variant and fixed schedule: **12 fits**.
- [ ] Keep pilot AP/AUROC null with reasons. Report learning behavior, scores, eligibility, seed variation and cost; no AP selection or label-based pilot replacement.
- [ ] Run all four trained variants at full development scale using seed **42**: train on **1,825,644** events, reset/replay **39,008** warmup plus training under frozen checkpoint parameters, then score all **391,196** validation events: **4 additional fits**.
- [ ] Save pooled/per-relation AP/AUROC, shared daily-budget results, incident coverage, context strata and complete predictions using the existing evaluator. The recorded full validation has **814** incident observations; verify actual preparation identity/counts.
- [ ] Run separately saved inference disruption and agreed shortcut/taxonomy probes. Broader-eligibility proposed runs are optional and separately budgeted.
- [ ] Restore a learned checkpoint in a fresh process and reproduce its complete readiness validation predictions/metrics within a written tolerance. Check reload/replay on every variant with focused tests. This is local repetition; another-machine reproduction remains M8.
- [ ] Record actual optimization/epoch, replay, validation, inference including retrieval/features/updates, I/O, total development, memory and hardware/precision. Estimate M6 capacity from measured costs.
- [ ] Investigate incomplete/nonfinite scores, seed instability, trivial contrasts and surprising results on development only. Log repairs/retries and repeat affected checks/runs within declared budgets.

The initial matrix has **16 fits**, plus repeats/diagnostics. Additional evaluated checkpoints, alternatives and repairs consume explicit resources/development opportunity; this issue grants no unlimited retries. Reuse in M6 requires matching code/data/settings/evaluation and cumulative trial accounting. Full/pilot fits are not interchangeable.

## Acceptance evidence and M6 package

- [ ] Include the formal contract, core pseudocode, required derivations/correctness arguments, assumptions and claim status from 5.1–5.5. Demonstrate traceability to code/checks; retain limits and optional unproved questions without presenting them as guarantees. Required core gaps block dependent readiness claims.

- [ ] All six deliverables and the [M5 exit checklist](../../Plan/Milestones/05-Model-Development.md#done-before-m6) have evidence. No unresolved core causality, matching, replay or full-scale feasibility defect remains.
- [ ] Required pilot/full readiness runs are complete. Partial/failed populations are not substitutes; poor detection can be accepted as a finding.
- [ ] Save design/runtime/configuration, source/code versions, preprocessing/data/manifest/checkpoint identities, seeds, commands and cumulative trials/checkpoints/failures. Keep data-bearing artifacts local.
- [ ] Deliver one runnable development recipe, all four adapters/configurations, inference diagnostics, checks and resource/eligibility instrumentation.
- [ ] Summarize actual findings/limits and record verification, human review and explicit milestone acceptance separately.
- [ ] Give M6.1 starting configurations, input/history restrictions, candidate search dimensions, prior trial/checkpoint history and measured resource estimates.
- [ ] Keep M3 usefulness/constraint-approval items visible before dependent decisions; do not define success after held-out outcomes or assume approval.

## Later work and current state

M6.1A may prepare baseline/search specifications, statistics and shared records independently while M5 proceeds. This issue's accepted package gates M6.1B integrated readiness and subsequent final comparisons; early preparation is not acceptance of incomplete models. See the [M6 split](../../Plan/Milestones/06-Controlled-Evaluation.md#four-issues-and-start-conditions).

M6 prepares optional learned baselines, fairly tunes all three classical baselines and learned comparisons, completes full-scale seed runs, reviews the freeze and scores real test. Final paired uncertainty belongs there. M7 consolidates analysis; M8 reproduces a frozen final main result and representative baseline on another machine.

**Current outcome:** planning only. No fit, readiness result, checkpoint, measured runtime or acceptance has been produced.

## Initial 5.1 handoff — 7 November 2026

Apply the [5.1 numerical contract](05-1-Design-and-Development-Contract.md#7-runtime-reuse-and-numerical-development-budget): two epochs; twelve ≤1h pilot fits, four ≤8h full fits, eight total full-validation selection candidates, 8h diagnostics and 12h repairs within 64h total. Enforce 8 GiB process-tree RAM / 6 GiB incremental disk, measure the initial reference cost before full execution, and revise prospectively if infeasible. The required complete 16-fit population/matrix is unchanged.

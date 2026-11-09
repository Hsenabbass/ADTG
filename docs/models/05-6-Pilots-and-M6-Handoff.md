# 5.6 — Integrated pilots and M6 handoff

**Milestone:** [M5 plan](../../Plan/Milestones/05-Model-Development.md) · [Main report](../milestones/05-Model-Development.md)

**Status:** Planned — implementation and experiments not started.

**Updated:** 9 November 2026

**Contributors:** Codex (planning); assignments outside this request.

**Review:** Implementation review and acceptance have not occurred.

**GitHub:** [#36](https://github.com/Hsenabbass/ADTG/issues/36) — open, planned work.

**Depends on:** [5.1](05-1-Design-and-Development-Contract.md)–[5.5](05-5-Correctness-and-Dependency-Probes.md).

**Current planning, 9 November:** the owner approved the [design in Gate E](05-1-Design-and-Development-Contract.md#gate-e-approved). The owner approved the [Gate F preflight](05-1-Design-and-Development-Contract.md#gate-f-approved). Later run limits await measurements.

## Goal and entry condition

Demonstrate complete model-family execution on existing data within known resources. Readiness is stronger than toy tests but is not final selection or held-out evidence.

Before expensive runs, verify the design/budget record, causal/sampler checks, reference/checkpoints and required controls. Reuse prepared data and actual manifest identity; preserve M4 artifacts and independent full/pilot preprocessing.

## Preflight and later run budget

- [ ] Use the [8-hour Gate F preflight](05-1-Design-and-Development-Contract.md#gate-f-approved) to compare CPU and Mac GPU on the same chronological training blocks. Record time, memory, backend limitations and shuffle coverage. Keep it separate from the fixed pilot and full-validation candidate runs.
- [ ] Use those measurements to set the later run matrix, epoch schedule, seeds, checkpoint exposure, diagnostics and retry limits. Prioritize the full-input reference and proposed model, then the auxiliary controls. Keep the remaining comparison configurations in Gate E’s inventory.
- [ ] When budgeted, use the existing pilot and full-development splits and frozen replay. Pilot AP/AUROC remain null with reasons. Full runs score all validation targets and retain complete predictions, metrics, eligibility and cost records.
- [ ] Budget checkpoint replay and inference disruption separately from selection. Retain cumulative validation exposure, failures and repairs. Cross-machine reproduction remains M8.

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

## Superseded handoff and current dependency

The numerical handoff below is historical. See the current [5.1 design and preflight](05-1-Design-and-Development-Contract.md).

<details>
<summary>Historical 7 November candidate — not the current contract</summary>


Apply the [5.1 numerical contract](https://github.com/Hsenabbass/ADTG/blob/69d62aa3cfac5331a0df6cf1b45b812aabef4695/docs/models/05-1-Design-and-Development-Contract.md): two epochs; twelve ≤1h pilot fits, four ≤8h full fits, eight total full-validation selection candidates, 8h diagnostics and 12h repairs within 64h total. Enforce 8 GiB process-tree RAM / 6 GiB incremental disk, measure the initial reference cost before full execution, and revise prospectively if infeasible. The required complete 16-fit population/matrix is unchanged.

</details>

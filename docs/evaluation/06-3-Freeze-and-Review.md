# 6.3 — Freeze and review

**Milestone:** [M6 plan](../../Plan/Milestones/06-Controlled-Evaluation.md) · [Main report](../milestones/06-Controlled-Evaluation.md)

**Status:** Planned. The M5 handoff is accepted. The freeze waits for integrated readiness in 6.1 and validation selection in 6.2.

**Updated:** 26 November 2026

**Contributors:** Codex (planning); no assignments or freeze acceptance recorded.

**GitHub:** [#39](https://github.com/Hsenabbass/ADTG/issues/39) — open in [M6](https://github.com/Hsenabbass/ADTG/milestone/6).

**Depends on:** [6.1](06-1-Comparison-Readiness.md) and [6.2](06-2-Validation-Tuning-and-Selection.md).

## Goal

Establish one precise reviewed version of the comparisons and analysis before real held-out scoring. A selected checkpoint alone does not constitute a freeze.

## Planned work

- [ ] Draft the freeze schema and review questions during independent preparation, using artificial identities only.
- [ ] After selection, record exact code revision, source/data/manifest/membership identities, preprocessing, history/features, model/sampler/loss/training configurations, per-seed selected checkpoints/hashes, runtime/hardware/precision and seeds.
- [ ] Freeze the comparison list, paired contrast directions, score conventions, auxiliary eligibility, evaluation population, daily tie policy, aggregation/uncertainty settings and diagnostic/exploratory boundaries.
- [ ] Freeze evaluator/analysis code, bootstrap seed and 2,000 replicates, seven-day primary blocks, one-/fourteen-day sensitivities and 95% percentile intervals with undefined/reliability handling.
- [ ] Include the cumulative M4/M5/M6 search/checkpoint ledger, final selection rationale, actual resource costs and input/history restrictions. Verify saved results being reused match the exact selected contract.
- [ ] Record practical-usefulness criteria before final evaluation commitments and required instructor approval before its dependent work. Retain limitations if an item does not establish a deployment claim.
- [ ] Have a different reviewer check comparability, required implementation/formal evidence, artifacts, full coverage, replay/failure behavior, statistical assumptions and absence of test-guided choices.
- [ ] Record reviewer identity, date, findings, corrections and explicit freeze acceptance before 6.4; never infer acceptance from a file existing.
- [ ] Keep data-bearing artifacts local; publish only code, methods and suitable aggregate records. Provide reproducible commands and a bounded run/resource plan for final execution.

## Formal review

Review propositions/invariants for reset/frozen replay, complete membership and primary metric validity against actual code/checks. Document what the temporal bootstrap estimates, its dependence/selection/label limitations and why it is approximate; no exact finite-sample detection or coverage guarantee is asserted.

## Revision and acceptance

Before test access, necessary changes return to the affected earlier issue, repeat affected checks/selection and produce a new dated freeze. After access, retain original freeze/results; new development is exploratory and requires fresh held-out evaluation where feasible.

**Done when:** the dated freeze is explicitly accepted and identifies every artifact/analysis setting needed to execute 6.4 without a modeling or selection decision.

**Handoff:** accepted frozen run/analysis manifest and recipes for 6.4. No real-test access or freeze has occurred during planning.

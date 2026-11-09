# 5.5 — Correctness, shortcuts and taxonomy probes

**Milestone:** [M5 plan](../../Plan/Milestones/05-Model-Development.md) · [Main report](../milestones/05-Model-Development.md)

**Status:** Requirements/formal-review planning active; earlier candidate arguments archived, implementation/probes/independent review not started.

**Updated:** 9 November 2026

**Contributors:** Codex (planning); assignments outside this request.

**Review:** the previous candidate had author-checked arguments; these do not certify the replacement design. Independent review, implementation verification and acceptance have not occurred.

**GitHub:** [#35](https://github.com/Hsenabbass/ADTG/issues/35) — open, planned work.

**Depends on:** Begin definitions/proof review during [5.1](05-1-Design-and-Development-Contract.md), continue alongside [5.2](05-2-Histories-and-Contrast-Sampling.md)–[5.4](05-4-Cross-Relation-Objective-and-Controls.md); final checks need their integrated code. This is a continuous workstream, not a late testing/proof phase.

**Current planning, 9 November:** the owner approved the [design in Gate E](05-1-Design-and-Development-Contract.md#gate-e-approved). The owner approved the [Gate F preflight](05-1-Design-and-Development-Contract.md#gate-f-approved). Later run limits await measurements.

## Goal

Separate broken implementation from a correctly implemented model that does not help. Probes investigate dependency sensitivity and shortcuts; they are not incident labels or validated explanations.

## Continuous mathematical review

Follow the [project-wide standard](../DOCUMENTATION.md#mathematical-specification-and-evidence). Start with 5.1's definitions, taxonomy and proof obligations; develop arguments in each component's issue as the method takes shape. Coordinate review here without duplicating those technical records. No theorem or proof completion is claimed by this planning change.

- [ ] Check domains, assumptions, pseudocode, invariants and claim status before dependent implementation/experiments. Distinguish a definition, conditional proposition/proof, applicable cited theorem, tested implementation property, empirical result and conjecture.
- [ ] Review chronology, context isolation, eligible sampling/termination, loss derivations and checkpoint replay arguments against the real implementation and numerical assumptions. Do not postpone essential reasoning until the integrated audit.
- [ ] Formalize taxonomy criteria and inspect implications/overlaps with arguments or counterexamples. Counting 16 flag patterns establishes neither independence nor realization of every combination. Separate mathematical validity from observability, unknown flags and CERT incident labels.
- [ ] Check that probability/expectation language identifies its distribution and conditioning, and that statistical interpretation states dependence/selection limits. Desired future guarantees remain explicit unproved questions until their assumptions and bounds are justified.
- [ ] At integration, reconcile definitions, arguments, code and tests. Close core proof obligations or explicitly narrow the claim without weakening M3's required behavior; carry optional unclaimed questions forward with clear status.

## Planned correctness checks

- [ ] Cover all actions/node types, repeated pairs, missing/new nodes, oversized timestamp groups and full/pilot mismatches using existing fixture conventions.
- [ ] Future-event/entity perturbations must not change earlier scores/retrieval. Compare sequential and batched groups within written numerical tolerances.
- [ ] Hand-check losses/gradients, optimization timing and observed updates. Generated contrasts never enter observed history.
- [ ] Test whole-path context isolation, reconstructed features and common auxiliary eligibility. No changed endpoint/time keeps stale summaries, and no replacement leaves original context visible through another path.
- [ ] Verify epoch resets, checkpoint-specific frozen replay, evaluation-mode isolation and restoration. Test final-test prefix semantics using artificial fixtures only.
- [ ] Check complete predictions, finite scores, failures/timeouts, frozen training preprocessing and evaluator-only annotations. Reuse M4 metric checks rather than writing a competing evaluator.

## Planned dependency and shortcut probes

- [ ] Construct small histories with different cross-relation alignment but approximately matched marginal activity/current attributes. Include multiple historical events; missing-login detection is insufficient.
- [ ] Show both context branches can influence compatibility and receive gradients; test learning on a controlled dependency. Do not require every CERT model to show a favorable disruption response.
- [ ] Inspect identity/type, volume, length, missingness, timestamp and duplicate-contrast shortcuts; report observed/generated distribution differences and easy discrimination routes.
- [ ] Use shuffled-training and inference interventions to measure alignment sensitivity, documenting precisely what changes and remains fixed. Inference disruption remains separate from selection. Its budget follows preflight, which tracks available and failed shuffle paths.
- [ ] Define structural (S), temporal (T), contextual (C) and cross-relation (R) probes. Keep a table of all 16 combinations, including the empty combination, with tested/coupled/not-yet-supported status and reasons.
- [ ] Implement representative dimension/overlap probes with explicit preservation checks and residual coupling. Do not manufacture 16 supposedly pure categories or exclude combinations for convenience.
- [ ] Report diagnostics by relation and observed/retained context availability; distinguish availability from donor eligibility. Diagnostic detection metrics still use evaluator-only labels.

## Interpretation, acceptance and handoff

Fix correctness failures before readiness runs. Weak detection, weak learned dependence or seed instability may be valid findings after diagnosis. If a shortcut prevents the intended controlled comparison, repair sampling/design and repeat affected checks.

**Done when:** required core arguments and causal/loss/interface/replay/matching checks have recorded evidence; unresolved optional conjectures remain unclaimed; shortcuts and limitations are distinct from defects; all 16 combinations remain visible; probes document preservation and do not replace primary observed-event detection. No four-component score explanation or calibrated probability is required.

**Handoff:** reproducible checks/probes, commands, aggregate evidence and limitations for 5.6 and M6/M7. Actual tolerances, tests and findings will be recorded during implementation; none has been produced now.

## Superseded handoff and current dependency

The numerical handoff below is historical. See the current [5.1 design and preflight](05-1-Design-and-Development-Contract.md).

<details>
<summary>Historical 7 November candidate — not the current contract</summary>


The design-stage part has begun in [5.1 correctness and taxonomy specifications](https://github.com/Hsenabbass/ADTG/blob/69d62aa3cfac5331a0df6cf1b45b812aabef4695/docs/models/05-1-Design-and-Development-Contract.md): D1–D7 conditional arguments, BCE interpretation and explicit initial S/T/C/R probe references are recorded. They are author-checked design reasoning, not independent review or implementation evidence. Continue code-linked checks and the full 16-pattern status table alongside 5.2–5.4; no probe implementation has started.

</details>

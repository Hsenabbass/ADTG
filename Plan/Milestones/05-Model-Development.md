# 05 — Version 1 model and pilots

**Team reading:** [Main M5 report](../../docs/milestones/05-Model-Development.md). Detailed issue records below hold decisions and later evidence.

**Status:** Active — 5.1 design delivered for review; implementation and experiments have not started.

**Updated:** 7 November 2026

**GitHub:** [05-Model-Development](https://github.com/Hsenabbass/ADTG/milestone/5) — open; issues #31–#36 linked and verified on 7 November 2026. Implementation remains unstarted.

**Needs:** M1 research/hypothesis, M2 data findings, approved M3 protocol and completed M4 delivery.

**Assignments:** Codex prepared 5.1; human implementation/review assignments remain open. This design task starts no implementation.

## High-level goals

1. Turn the hypothesis into one concrete, feasible model and explain its distinction from closest prior work.
2. Build a trustworthy reference using both relation histories, then add explicit cross-relation learning with the same architecture and information.
3. Build matched controls and diagnostics that distinguish the proposed mechanism from extra training, shortcuts and implementation errors.
4. Establish causal correctness, repeatable checkpoints and full-data feasibility before larger comparisons.
5. Give M6 complete implementations, development findings, resource estimates and trial history, with no unresolved core correctness or feasibility work hidden in the handoff.
6. Establish a formal mathematical specification: definitions, assumptions, pseudocode, sampling/loss derivations, taxonomy logic and conditional correctness arguments linked to implementation checks.

M5 delivers a model family that can be evaluated fairly. Improved held-out detection is a question for M6, not an implementation acceptance condition.

## What we already have

The [prior-work audit](../../docs/models/05-1-Design-and-Development-Contract.md#prior-work-review) found no evidenced missing M1–M4 implementation prerequisite requiring a milestone to reopen. M3 decisions are settled; M4 is complete. Reuse prepared data/manifests, training-only preprocessing definitions, detector lifecycle/batching, evaluator, failure/provenance support and baseline artifacts. Do not regenerate data or repeat classical experiments merely to begin M5.

The neural encoder, separately replaceable relation contexts, contrast samplers, training/checkpoint controller and model-specific diagnostics are M5 work deliberately excluded from M4. Existing classical fit timing and canonical availability masks are insufficient to describe actual neural optimization or donor eligibility.

Preserve M3's two user–computer relations, four actions, strictly earlier history, complete timestamp groups, self-supervised losses, shared scalar compatibility head, score s = 1 - p, evaluator-only labels, frozen-checkpoint replay, splits and test reservation. Missing history receives an explicit mask, no fixed anomaly penalty and no removal from scoring. Keep all 16 taxonomy combinations available for investigation.

## Issues

| Issue | Deliverable | Dependencies | Done when |
|---|---|---|---|
| **5.1 — Model design and development contract** | [Detailed record](../../docs/models/05-1-Design-and-Development-Contract.md): one design, novelty/reuse check, matching table, runtime and numerical budgets; delivered locally for review. | Accepted M1–M4 findings | The design is implementable and budgets are recorded before trials. |
| **5.2 — Causal histories and contrast sampling** | [Detailed record](../../docs/models/05-2-Histories-and-Contrast-Sampling.md): separate contexts, valid event/history contrasts, feature reconstruction and eligibility records. | 5.1 | Independent fixture checks establish causal retrieval and faithful replacement. |
| **5.3 — Reference model, training and checkpoints** | [Detailed record](../../docs/models/05-3-Reference-Training-and-Checkpoints.md): reference adapter, chronological optimization, checkpoint selection/replay and actual cost records. | 5.1; 5.2 for integration | The reference learns on controlled examples and reproduces complete predictions after reload/replay. |
| **5.4 — Cross-relation objective and matched controls** | [Detailed record](../../docs/models/05-4-Cross-Relation-Objective-and-Controls.md): proposed, same-relation auxiliary, shuffled-training and inference-disruption support. | 5.2 + 5.3 | All variants run; capacity, loss, input and eligibility matching are checked. |
| **5.5 — Correctness, shortcuts and taxonomy probes** | [Detailed record](../../docs/models/05-5-Correctness-and-Dependency-Probes.md): continuous formal review, causal tests, dependency/shortcut diagnostics and taxonomy/preservation arguments. | Begins during 5.1; alongside 5.2–5.4; integrated audit after them | Required core claims are justified, checks pass and diagnostic limits are explicit. |
| **5.6 — Integrated pilots and M6 handoff** | [Detailed record](../../docs/models/05-6-Pilots-and-M6-Handoff.md): pilot/full readiness runs, measured resources, trial ledger and acceptance evidence. | 5.1–5.5 | Every exit requirement below has actual evidence. |

All six issues remain open on GitHub; 5.1 design is delivered for review, while later implementation remains planned: [5.1 / #31](https://github.com/Hsenabbass/ADTG/issues/31), [5.2 / #32](https://github.com/Hsenabbass/ADTG/issues/32), [5.3 / #33](https://github.com/Hsenabbass/ADTG/issues/33), [5.4 / #34](https://github.com/Hsenabbass/ADTG/issues/34), [5.5 / #35](https://github.com/Hsenabbass/ADTG/issues/35), [5.6 / #36](https://github.com/Hsenabbass/ADTG/issues/36). Issue creation is not verification or acceptance.

## Work order and effort boundaries

**Design → histories/samplers + reference → objective/controls → verified integration → readiness runs → M6 handoff.**

- Finish 5.1 before model-guided trials. Reference scaffolding and retrieval can develop together after their interface is written. Integrate the reference before adding auxiliary losses.
- Start 5.5 during 5.1: define notation, assumptions, pseudocode and proof obligations first; develop derivations/correctness arguments and small checks alongside 5.2–5.4. Finish with an integrated audit before 5.6 acceptance. Issue numbering does not postpone mathematical reasoning or verification.
- Use one suitable encoder and shared code. Broad architecture search, adversarial generation and a separate explanation subsystem are not required. Start with simple valid contrasts.
- The [5.1 contract](../../docs/models/05-1-Design-and-Development-Contract.md#7-runtime-reuse-and-numerical-development-budget) now records actual machine readings, a pinned starting runtime and numerical caps for epochs, evaluated checkpoints, alternatives/history policies, per-run/total elapsed time, RAM/GPU memory and storage. Its initial ceiling is 64 sequential compute-hours, 8 GiB process-tree RAM, 6 GiB incremental storage and eight full-validation selection candidates, with controls/retries/diagnostics reserved. Runtime installation and measured feasibility remain downstream gates.
- Estimate effort by those stages and measured reference costs; refine after the first mechanics run. No unsupported calendar deadline is imposed now.
- Maintain a cumulative ledger from the first trial, including failed/abandoned attempts, repairs and every checkpoint evaluated on validation. M6 accounts for M4 settings and M5 development; they are not free search.
- A core implementation change returns to its relevant issue and repeats affected checks. Keep data-bearing artifacts local and update issue records and the main report as evidence arrives.

## Planned development evidence

Apply the [project-wide mathematical standard](../../docs/DOCUMENTATION.md#mathematical-specification-and-evidence). Arguments stay with the relevant method's issue record; 5.5 checks consistency throughout. The two-relation experiment remains fixed while definitions expose what changes for a larger relation set. No new theorem or guarantee is asserted by this planning update.

| Stage | Required runs/checks | Interpretation |
|---|---|---|
| Artificial fixtures | Hand-check losses/gradients, retrieval, replacements, new/missing nodes, replay and failures. | Correctness and ability to use intended inputs. |
| Fixed M3 pilot | Four trained variants × seeds 42, 43, 44 = **12 fits**, one declared configuration per variant and fixed training schedule. | Mechanics, stability, eligibility and resources. Pilot AP/AUROC remain undefined: there are no positives. |
| Full development readiness | Four trained variants × seed 42 = **4 additional fits** on full training and complete full validation. | Full-scale feasibility and preliminary observed-event findings; not final tuned comparisons. |
| Restore/repeat/probes | Separately budgeted fresh-process checkpoint repeat, seeded inference disruption and agreed probes. | Repeatability and diagnostic evidence, not causation or deployment readiness. |

The 16 planned fits use separate full/pilot preprocessing namespaces. Extra matched-eligibility or broader-eligibility proposed runs add cost. Initially prefer one common auxiliary-eligible population for proposed/control comparisons. A broader-eligibility run is optional and reported separately.

The full readiness runs train on all 1,825,644 training events, replay the 39,008-event warmup plus training under frozen checkpoint parameters, and score all 391,196 validation events. No partial population substitutes for readiness. If resources prevent completion, resolve the design/resource problem in M5.

Full-validation pooled AP may inform predeclared development decisions through the evaluator; log every evaluated checkpoint and alternative. The pilot uses fixed schedules, not AP selection. No label-based pilot replacement, refitting on validation or real-test access is allowed. Final multi-seed full-scale comparisons, fair tuning and uncertainty runs remain M6 work.

## Done before M6

This checklist gates M6.1B integrated readiness and dependent final comparisons. [M6.1A independent preparation](06-Controlled-Evaluation.md#four-issues-and-start-conditions) may proceed alongside M5 after activation; it does not waive any M5 completion requirement.

- [ ] 5.1–5.6 have actual deliverables/evidence; planning text is not counted as completed work.
- [ ] One encoder, feature/history contract, sampler, optimizer/schedule and starting configuration are documented, with source/runtime versions and a concrete novelty comparison.
- [ ] Reference, proposed, same-relation auxiliary and shuffled-training variants share the required architecture/inputs and interface; inference disruption is separately runnable.
- [ ] Causality, label separation, context isolation, affected features, losses/eligibility, missing/new nodes, complete scoring and frozen checkpoint replay checks pass.
- [ ] Definitions, assumptions, core pseudocode, sampling/loss derivations and required conditional correctness arguments are recorded and checked against implementation. Taxonomy implications and statistical interpretations have explicit justification/limits; optional unproved guarantees remain unclaimed.
- [ ] The three-seed pilot matrix and four complete full-data readiness runs are saved; failures are investigated and remaining instability/variation is explained or bounded.
- [ ] Actual optimization/replay/validation/inference costs, memory, model-context availability and sampler eligibility are recorded. Full-scale work fits a measured resource plan.
- [ ] Shortcut/taxonomy probes document preservation and limitations. No novelty, detection or explanation claim rests only on synthetic contrasts.
- [ ] Runnable commands, configuration/checkpoint identities, cumulative development ledger, limitations and candidate search dimensions reach M6.1. No unresolved core correctness or feasibility defect remains.
- [ ] The report separates automated verification, human review and explicit milestone acceptance. Completion is recorded only after evidence, not because the report exists.

## Handoff and intentionally later work

M6.1 checks comparison readiness and declares small search spaces and fair cumulative budgets, with optional additional learned baselines if justified. M6.2 fairly tunes **EdgeBank, adapted MIDAS-R, Isolation Forest and learned comparisons**. M6.3 reviews/freezes choices; M6.4 scores real held-out test. M5 readiness settings are not that final freeze.

M7 consolidates final evidence/extensions. M8 owns independent reproduction of a frozen final main result and representative baseline on another machine. Preserve recipes/artifacts now; performing cross-machine reproduction is not an M5 gate.

M3's minimum-useful-gain decision must be recorded before M6's final evaluation commitments. Instructor constraint approval remains tracked where required; resolve it before dependent work and never infer it from implementation. Neither item reopens M4.

**Next action:** review 5.1's delivered design, then implement 5.2 histories/contrasts when requested. The design task starts no model implementation or experiment; no independent acceptance is claimed.

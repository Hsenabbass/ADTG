# 5.1 — Model design and development contract

**Milestone:** [M5 plan](../../Plan/Milestones/05-Model-Development.md) · [Main report](../milestones/05-Model-Development.md)

**Status:** Planned — implementation and experiments not started.

**Updated:** 7 November 2026

**Contributors:** Codex (planning/repository review); assignments outside this request.

**Review:** Implementation review and acceptance have not occurred.

**GitHub:** [#31](https://github.com/Hsenabbass/ADTG/issues/31) — open, planned work.

**Depends on:** Accepted M1–M4 findings.

## Goal

Choose one small implementable temporal-graph design and a bounded development contract. Make its difference from closest prior work concrete without reopening the approved M3 task, losses or evaluation.

## Prior-work review

The planning review read the instructions, all M1–M4 main reports, relevant research/data/baseline issue records, all three protocol details, M5–M8 plans, loader/features, detector and runner/experiment interfaces, supporting tests and aggregate verification. It did not rerun tests, train models, download new papers or load real held-out records.

| Evidence | Consequence for M5 |
|---|---|
| [M1 report](../milestones/01-Research-Foundations.md), [paper/source review](../research/01-1-Paper-Review.md), [hypothesis](../research/01-2-Main-Hypothesis.md) | Typed aggregation already exists. Check the concrete objective/context construction against Reha/THGNN, KAIROS, ReadGraph/ExpGraph and relevant history contrasts. CTDG code offers candidates, not a winner. FusionITD/LAN remain focused follow-up leads, not mandatory implementations. |
| [M2 report](../milestones/02-Data-Feasibility.md), [contents](../data/02-1-Contents-and-Graph-Mapping.md), [selection](../data/02-2-Access-and-Selection.md) | Keep session/device user–computer events, local use and weak/synthetic-label limits. Every device event has prior session history; only 447 users have device events. Learn more than missing login and handle expected absent device context. |
| [M3 report](../milestones/03-Study-Design.md), [task](../protocol/03-1-Task-and-Splits.md), [training/comparisons](../protocol/03-2-Evaluation-and-Comparisons.md), [interface](../protocol/03-3-Interface-Spec.md) | Preserve settled chronology, inputs, losses, score, splits, controls, metrics and all 16 taxonomy combinations. Encoder/history, sampling and training details remain M5 choices. |
| [M4 report](../milestones/04-Pipeline-and-Baselines.md), [4.1](../data/04-1-Canonical-Data-Pipeline.md), [4.2](../baselines/04-2-Baselines-and-Detector-Contract.md), [4.3](../baselines/04-3-Evaluation-and-Provenance.md), [4.4](../baselines/04-4-Integration-and-Runs.md) | Reuse prepared data/manifests, raw summaries/masks, preprocessing definitions, lifecycle, evaluator and artifacts. Low fixed-setting baseline yields do not establish neural benefit or replace fair tuning. |
| [Recorded verification](../../verification/issue44_verification.json), [setup](../../START_HERE.md) | Earlier evidence records 116 tests, 11 workers and checkpoint/fresh-process checks. Preserve those artifacts; new classical runs are not a starting prerequisite. |
| Current loader/features, base adapter, runner and experiment source | Development loading separates labels/test. Classical fit timing wraps one epoch with float64 metadata; neural checkpoint-hook wiring and actual model/sampler eligibility are not supplied. Extend these intentionally in M5. |

**Gap conclusion:** no evidenced previous implementation defect requires M1–M4 to reopen. Planning corrects two stale documentation statements: 4.1's final M4-active wording and 4.3's UTC wording. M1/M2 final review records and M3's instructor-approval/usefulness items remain visible, without changing approved findings or claiming approval.

## Planned work

- [ ] Write a formal contract before implementation: common notation, event/relation/history domains, available information, state/parameters and core preconditions/postconditions. Parameterize definitions by a finite relation set while preserving M3's initial two-relation experiment.
- [ ] Open proof obligations here and in the relevant component records: claim identifiers, assumptions, statements, derivation/proof/source, checks and status. Draft pseudocode for retrieval, contrasts, training, scoring/updates and checkpoint replay; refine it where each procedure is implemented.
- [ ] Define S/T/C/R criteria and reference behavior/assumptions, separating formal flag patterns, realizability, uncertainty and observed labels. Retain all 16 combinations without assuming independence or structural-to-contextual implication. Begin 5.5's formal review during this issue.

- [ ] Choose one suitable encoder/history design; specify endpoint types, dimensions, aggregation, retention/sampling, empty/new-node state, separate relation contexts before fusion and one shared scalar head.
- [ ] Pin reused source versions; check license, dependencies and chronology/scoring adaptations. Irreversibly mixed relation memory cannot support the required substitutions.
- [ ] Write a feature/history matching table for learned variants and corresponding Isolation Forest windows. Record all feature paths changed by each intervention; summaries cannot silently bypass a shorter declared history limit.
- [ ] Compare the actual mechanism with closest methods. Narrow the contribution if overlap exists; typed inputs alone are not novelty.
- [ ] Choose a compatible local runtime/device/precision. M4's classical Python environment does not establish neural-stack compatibility; preserve its recipe and isolate environments if needed.
- [ ] Declare numerical caps for designs/history alternatives, epochs, checkpoint evaluations, time, RAM/GPU memory and storage before trials. Reserve resources for all variants/seeds, failures/repeats, probes and reporting.
- [ ] Define the cumulative ledger: code/data/preprocessing/configuration identities, namespace, seed, every evaluated checkpoint, metric/decision, cost, failure/retry and exclusions.
- [ ] Track the minimum useful AP/review-yield gain relative to cost before M6's final commitments, and instructor constraint approval before any dependent work where required.

## Decisions, acceptance and handoff

Record the chosen design, rejected alternatives/reasons, source/runtime versions, feature matrix, gradient/memory-update policy, actual budgets and ledger schema here during implementation. None has been selected or measured by this planning update.

The governing formulas remain L = L_event + lambda * L_cross and s = 1 - p, where p is shared observed-versus-generated compatibility. Use M3's exact loss definitions; no second scoring head is introduced.

**Done when:** the design has explicit domains, assumptions, pseudocode and proof obligations with no unspecified context/input paths; concrete runtime and numerical budgets precede trials; novelty, taxonomy and comparison limits are explicit; earlier approvals are not invented. Follow the [mathematical standard](../DOCUMENTATION.md#mathematical-specification-and-evidence).

**Handoff:** implementable design and run contract for 5.2/5.3, with candidate search dimensions for M6.1. No implementation or acceptance is claimed yet.

# Milestone 5 — Version 1 model and pilots

**Updated:** 7 November 2026

**Status:** Planning only — expanded plan and six issues prepared; implementation, experiments and acceptance have not started.

**GitHub:** [M5 milestone](https://github.com/Hsenabbass/ADTG/milestone/5) — open with all six planned issues (#31–#36) linked; verified on 7 November 2026.

**Purpose:** Main team reference maintained with the [execution plan](../../Plan/Milestones/05-Model-Development.md). Assignments are outside this planning request.

## Goal and previous foundation

M5 turns the approved cross-relation hypothesis into one concrete learned model family that M6 can evaluate fairly. It establishes correct training/history/sampling, matched controls, reproducible checkpoints and practical full-data feasibility. Improved held-out detection is not required before evaluation begins.

M1 established that typed aggregation already exists; the contribution needs a concrete objective and evidence of added value. M2 verified local CERT r5.2 session/device data and labels. Every device event already has prior session history, so missing-login detection is insufficient. M3 settled the task, input boundaries, chronology, losses, score, splits and evaluation. M4 completed the checked pipeline, three classical baselines, evaluator and fixed-setting development runs.

The [5.1 audit](../models/05-1-Design-and-Development-Contract.md#prior-work-review) links detailed prior findings/interfaces/evidence. No evidenced previous implementation gap requires reopening M1–M4. Planning corrects stale M4-active and UTC wording; it does not repeat experiments or claim new implementation verification.

## Issue summaries

| Issue | Planned outcome | Evidence now |
|---|---|---|
| [5.1 — Design and development contract](../models/05-1-Design-and-Development-Contract.md) | One implementable design, concrete novelty check, runtime and budgets. | Prior-work audit recorded; design choices remain open. |
| [5.2 — Histories and contrasts](../models/05-2-Histories-and-Contrast-Sampling.md) | Separate causal contexts, faithful replacements and eligibility diagnostics. | Plan only. |
| [5.3 — Reference and checkpoints](../models/05-3-Reference-Training-and-Checkpoints.md) | Reference adapter, chronological training, selection/replay and actual cost records. | Plan only. |
| [5.4 — Objective and controls](../models/05-4-Cross-Relation-Objective-and-Controls.md) | Proposed and two trained controls plus inference disruption, with matching checks. | Plan only. |
| [5.5 — Correctness and probes](../models/05-5-Correctness-and-Dependency-Probes.md) | Causal tests, shortcut/dependency diagnostics and preservation checks. | Plan only. |
| [5.6 — Pilots and handoff](../models/05-6-Pilots-and-M6-Handoff.md) | Complete development evidence, resource feasibility and accepted M6 package. | Plan only. |

GitHub issues: [5.1 / #31](https://github.com/Hsenabbass/ADTG/issues/31), [5.2 / #32](https://github.com/Hsenabbass/ADTG/issues/32), [5.3 / #33](https://github.com/Hsenabbass/ADTG/issues/33), [5.4 / #34](https://github.com/Hsenabbass/ADTG/issues/34), [5.5 / #35](https://github.com/Hsenabbass/ADTG/issues/35), [5.6 / #36](https://github.com/Hsenabbass/ADTG/issues/36). All are open planned work.

## Method and key decisions

Mathematical rigor is a [standing project requirement](../../Plan/README.md#mathematical-foundation-and-credibility), covering correctness, probability/statistics and taxonomy. In 5.1, specify domains, assumptions, taxonomy criteria, core pseudocode and proof obligations; 5.2–5.4 develop sampling/loss derivations and conditional correctness arguments with each component. **5.5 begins during 5.1 and runs throughout**, then checks integrated consistency before 5.6 acceptance. Proofs belong with their methods in the detailed issue records, following the [documentation standard](../DOCUMENTATION.md#mathematical-specification-and-evidence). No new proof or guarantee has been established by this planning update.

Keep definitions extensible to a finite relation set without expanding the approved two-relation experiment. A count of taxonomy patterns does not prove their independence or occurrence. A compatibility output does not establish calibrated probabilities, and an approximate uncertainty interval does not establish exact coverage. State precisely what is defined, derived/proved conditionally, cited, checked in code, observed empirically or still unproved.

Use one suitable encoder and shared code across the reference, proposed and controls. Both central models receive identical event features, eligible histories, fusion and scalar head. The reference already receives both relations; only the extra cross-relation training objective distinguishes the proposed version.

Keep contexts separately accessible before fusion. Replacing history must replace every attributable input, including derived summaries/caches. Altering an endpoint/time requires reconstructed histories/features. Generated examples and labels never update observed state. All equal-time events read strictly earlier history before observed updates.

Fit only on training; warmup builds history. Evaluate each candidate in a frozen separate instance after reset and complete prefix replay. The external evaluator returns aggregate validation metrics, not per-event labels. Real test remains reserved for M6.

The same-relation auxiliary control matches generic extra training; shuffled training disrupts other-history alignment but uses original history at evaluation. Inference-only disruption reuses the proposed model and is separately reported. Match capacity, loss structure/weight, contrast counts, auxiliary eligibility, optimization steps and development opportunity.

## Important formulas

For event e and strictly earlier same/other-relation histories H_same and H_other, the shared compatibility head returns p_theta between zero and one, where theta denotes learned parameters:

```math
s_e = 1-p_\theta(e\mid H_{\mathrm{same}},H_{\mathrm{other}}).
```


Higher means more anomalous under the training task, not greater calibrated attack probability. Training uses:

```math
L = L_{\mathrm{event}} + \lambda L_{\mathrm{cross}}.
```


L_event contrasts observed/altered events; L_cross contrasts original pairings/eligible other-history replacements. Lambda weights the auxiliary objective; the reference sets it to zero. Each loss uses M3's observed term and mean over valid contrasts, averaged over eligible target events. Match the repeated observed term in auxiliary controls. See [M3's exact definitions](03-Study-Design.md#5-how-training-works).

M6's main gain is AP_proposed minus AP_reference, where AP is pooled observed-event Average Precision. M5 adds no new score or measure of success.

## Planned results and meaning

**No M5 model results exist yet.** Existing M4 checks certify earlier work only. The planned matrix is:

| Stage | Planned evidence | Meaning |
|---|---|---|
| Fixed pilot | Four trained variants × seeds 42, 43, 44 = 12 fits with fixed schedules. | Mechanics, stability, eligibility and resources; AP/AUROC undefined because no incident matches. |
| Full readiness | Four trained variants × seed 42 = 4 further fits on full training/validation. | Full-data feasibility and preliminary observed-event findings, not final comparisons. |
| Repeat/probes | Budgeted fresh-process checkpoint repeat and controlled diagnostics. | Repeatability/sensitivity, not causation or deployment readiness. |

Pilot train/validation counts are 225,251 / 96,521. Full warmup/train/validation counts are 39,008 / 1,825,644 / 391,196, with 814 validation incident observations in M4's preparation. Verify actual manifests and preserve separate full/pilot preprocessing. No partial readiness population substitutes for full execution.

Declare numerical training/checkpoint/alternative/time/memory limits in 5.1 before trials. Log all checkpoints, failed trials, repairs and alternatives; M6 accounts for M4 and M5 development when declaring fair budgets.

## Verification and reproduction

Build direct-history, loss/gradient and causal checks alongside implementation. Verify whole-path context isolation, features, eligibility, optimizer timing, missing/new nodes, failure records and checkpoint-specific replay. Reuse M4's evaluator/lifecycle; add actual neural timing/precision and model-specific eligibility.

Save complete predictions, identities, seeds/configurations and costs locally, with suitable aggregate evidence in Git. A fresh-process learned checkpoint must reproduce a complete readiness validation prediction set within written tolerances. Commands, actual results, automated verification, human review and acceptance will be recorded separately as work progresses. No such M5 verification has occurred yet.

## Limits and handoff

Encoder/history/sampler/training details and numerical caps remain 5.1–5.4 decisions. Check the eventual mechanism's novelty; do not infer it from typed inputs. All 16 S/T/C/R combinations remain available, with probe preservation/coupling documented. They are neither incident classes nor four independent explanation scores.

M5 finishes only when all six deliverables and the [exit checklist](../../Plan/Milestones/05-Model-Development.md#done-before-m6) have actual evidence, including the formal contract, core pseudocode, required derivations/conditional arguments and their implementation checks. Poor detection may be an honest finding; unresolved core correctness or full-data feasibility defects block handoff. Optional unproved future theorems remain explicitly unclaimed. No M5 acceptance is recorded.

M6.1 receives runnable variants, controls/diagnostics/tests, starting configurations, development results, resource estimates, trial history, novelty limits and candidate search dimensions. M6 owns optional additional learned baselines, fair tuning of **EdgeBank, adapted MIDAS-R and Isolation Forest alongside learned comparisons**, final full-scale seeds, reviewed freezing and real held-out evaluation.

M7 consolidates final analysis/extensions. M8 owns independent reproduction of a frozen final main result and representative baseline **on another machine**. M1/M2 final review records and M3's instructor-approval/usefulness items remain visible; none is assumed complete.

**Next action when development is requested:** carry out 5.1, then integrate histories/samplers and the reference before adding the objective. This report records a plan; the current request starts no implementation.

**M6 coordination:** [6.1A preparation](../../Plan/Milestones/06-Controlled-Evaluation.md#four-issues-and-start-conditions) can proceed independently alongside M5; accepted M5 delivery gates 6.1B integration, ordinary selection and freezing. The M5 exit requirements remain unchanged.

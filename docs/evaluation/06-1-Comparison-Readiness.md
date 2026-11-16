# 6.1 — Comparison readiness

**Milestone:** [M6 plan](../../Plan/Milestones/06-Controlled-Evaluation.md) · [Main report](../milestones/06-Controlled-Evaluation.md)

**Status:** Planned; 6.1A can start independently after activation. No implementation or runs started.

**Updated:** 17 November 2026

**Contributors:** Codex (planning). Owner/reviewer not assigned; no acceptance claimed.

**GitHub:** [#37](https://github.com/Hsenabbass/ADTG/issues/37) — open in [M6](https://github.com/Hsenabbass/ADTG/milestone/6).

## Goal and dependencies

Prepare a defensible comparison using the accepted M5 handoff. Accept 6.1A separately; close this issue only after 6.1B integrates the accepted M5 package and all required implementations are ready.

## AUB lab benchmark

**First lab task for Wednesday, 18 November 2026.** M5 optimized the main ADTG model and measured it on the Mac. This lab session measures the same model on an AUB i9 CPU so the team can budget longer runs.

1. Clone ADTG onto the lab desktop. Download and prepare CERT r5.2 locally using the [setup guide](../../START_HERE.md) and [dataset access record](../data/02-2-Access-and-Selection.md#source-access-and-credibility). Open Codex in the checkout and ask it to follow this section.
2. Run **one epoch at 10K, then 25K, then 50K training targets**, checking each result before moving up. Start with the [same 10K window and settings measured on the Mac](../models/05-7-Runtime-Optimization.md#10k-cold-and-warm-on-mac-cpu). Extend that window for larger runs, keeping whole timestamp groups and replaying the required earlier history. Use the proposed model on CPU with fixed settings. Use training observations only.
3. Record the exact CPU, Git revision, preparation manifest, target count, setup time, training time and any failures. Use the measured time to decide what fits in **5 or 10 hours**. Leave room for validation when budgeting later tuning runs.

| Training targets | Mac CPU, one epoch | AUB i9 CPU, one epoch |
|---|---:|---:|
| 10K | 17–18 min measured | 12–19 min estimated |
| 25K | 43–50 min estimated | 30–48 min estimated |
| 50K | 1.4–1.7 h estimated | 1.0–1.6 h estimated |

These are training times. Setup and validation add time. The longer runs and tuning schedule remain decisions for M6 after the lab measurements.

## Existing foundation

Planning reviewed the project instructions, M3's approved protocol, M4's completion/run record, current M5 exit requirements, M6–M8 plans and evaluation/loader interfaces. It did not execute models or inspect real held-out records.

| Existing work | Reuse and limits |
|---|---|
| [M1](../milestones/01-Research-Foundations.md) and [M2](../milestones/02-Data-Feasibility.md) | Contribution is explicit learning, not typed inputs alone. CERT label/history/local-use limits remain. |
| [M3](../milestones/03-Study-Design.md) and [comparison detail](../protocol/03-2-Evaluation-and-Comparisons.md) | Settled losses, controls, fairness, chronological replay, metrics and uncertainty; do not redesign them in M6. |
| [M4](../milestones/04-Pipeline-and-Baselines.md), [4.4](../baselines/04-4-Integration-and-Runs.md), [verification](../../verification/issue44_verification.json) | Recorded 116 tests and 11 fixed-setting development workers. Preserve their evidence; no need to repeat them merely to prepare M6. These are not tuned final comparisons. |
| [M5 plan](../../Plan/Milestones/05-Model-Development.md) and [5.6](../models/05-6-Pilots-and-M6-Handoff.md) | M5 delivered the model, causal replay, checkpoint checks and measured Mac runtime. The bounded handoff and its comparison limits are accepted. |
| Current source | src/eval/experiments.py is a fixed classical-only development plan, not a general tuning service. Reuse runner replay/failure/provenance guards, metrics, ResourceTracker and bootstrap/seed tools; load_development excludes real test and annotations. |
| [M7](../../Plan/Milestones/07-Analysis-and-Extensions.md) and [M8](../../Plan/Milestones/08-Report-and-Release.md) | Prepare claim/evidence and reproduction inputs now; final analysis and another-machine reproduction retain their later ownership. |

No evidenced missing M4 prerequisite requires reopening it. M6 preparation extends orchestration/specifications where needed; M5 core behavior remains M5 work.

## 6.1A — Independent preparation

- [ ] Inventory baseline configuration support and propose bounded search dimensions for EdgeBank retention/scores, MIDAS-R ticks/decay/sketches and Isolation Forest trees/samples/features/windows.
- [ ] Design configurable trial execution and records around existing adapters/evaluator. Specify trial/configuration/checkpoint/seed identities, caps, stop/failure rules, artifact validation and cumulative budget accounting; use artificial fixtures when implementation is later authorized.
- [ ] Draft statistics and comparison specifications: target populations, paired gain, per-seed aggregation, deterministic ties, uncertainty assumptions, undefined cases and interpretation. Reuse M3 definitions and existing bootstrap tools.
- [ ] Draft freeze/run/reproduction schemas and traceability checks for 6.3/6.4. Keep actual M5 history, checkpoints, resource caps and learned search spaces provisional.
- [ ] Check baseline source/data/checkpoint identities and retain M4's previous settings in the trial inventory. Avoid loading test data or repeating full runs.
- [ ] Record preparation findings, reusable interfaces, unresolved choices and how each depends on M5. No model or benchmark winner is chosen here.

**6.1A exit:** baseline/search and statistics specifications, shared records/interfaces and artificial-check plan are concrete. This is not full comparison readiness.

## 6.1B — Integrated readiness after M5

Use the [5.7 timing evidence](../models/05-7-Runtime-Optimization.md) to price each fit and checkpoint evaluation. Propose the training-size ladder, sample membership rules, checkpoint cadence and a total budget before search. If validation or test scoring is reduced, use shared populations, define how incident support and daily metrics will be handled, and record any needed M3 amendment before quality comparisons. Apply the accepted M5 exit criteria when reviewing the handoff. [Proposed M6 scope](../../Plan/Milestones/06-Controlled-Evaluation.md#resource-focused-scope)

- [ ] Verify the accepted M5 exit package: four trained variants, inference diagnostic, causal/context/loss/eligibility checks, required formal arguments, three-seed pilots, complete full readiness runs, checkpoints, measured costs and all development evaluations.
- [ ] Finalize the comparison/input/history matrix, including tabular window alignment, common auxiliary eligibility, training-step/capacity matching, source adaptations and exclusions.
- [ ] Declare actual small grids and equal validation-scored trial allowances/per-trial compute caps, checkpoint accounting, stopping and seed/selection rules. Reconcile M4, all M5 development and any explicitly approved early classical tranche before further search.
- [ ] Resolve practical-usefulness criteria and any instructor approval needed by dependent work. Record prior validation exposure honestly; this is not a claim of a previously unseen validation set.
- [ ] Include an optional additional learned baseline only with a reason, suitable source/license/adaptation checks and protected extra budget. It does not replace required controls or consume reporting/core comparison resources.
- [ ] Check implementations, schema, manifest, preprocessing, causal replay, complete failures and score direction on development/artificial inputs. Return core model defects to M5.
- [ ] Record dated readiness acceptance and unresolved nonblocking limitations, with an owner and different reviewer when work is activated.

## Formal contract and evidence

Specify orchestration pseudocode and claims for complete membership, frozen replay and failed-run exclusion. State assumptions, code/test links and source results under the [mathematical standard](../DOCUMENTATION.md#mathematical-specification-and-evidence). A convenience interface or valid-looking metric is not proof of comparability.

**Done when:** both packages have evidence and all required comparisons can enter 6.2 under a predeclared fair plan. Record commands, checks and actual outcomes here during work; none exist from this planning update.

**Handoff:** readiness/decision record, comparison matrix, actual budgets/search spaces, interfaces and cumulative history for 6.2.

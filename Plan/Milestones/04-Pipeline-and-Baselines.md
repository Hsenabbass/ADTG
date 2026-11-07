# 04 — Shared pipeline and baselines

**Status:** Done — implementation/development runs verified; teammate reviews approved; cross-machine reproduction assigned to M8

**Owner:** Codex (current repairs, preserving teammates' work) | **Reviewer:** Project teammates; approval reported by project owner (individual names not supplied)

**Needs:** Agreed [M3 protocol](../../docs/milestones/03-Study-Design.md) | **Updated:** 7 November 2026

**Acceptance:** Teammates reviewed the delivered work and approved it, as reported by the project owner on 7 November 2026. The owner moved reproduction on another machine to M8; it is not an M4 closure requirement.

**GitHub closure (7 November 2026):** [Milestone 4](https://github.com/Hsenabbass/ADTG/milestone/4) is closed, with all four issues completed: [4.1 / #27](https://github.com/Hsenabbass/ADTG/issues/27), [4.2 / #28](https://github.com/Hsenabbass/ADTG/issues/28), [4.3 / #29](https://github.com/Hsenabbass/ADTG/issues/29), [4.4 / #30](https://github.com/Hsenabbass/ADTG/issues/30).

**Team reading:** [Main M4 report](../../docs/milestones/04-Pipeline-and-Baselines.md) summarizes the issues, method, formulas, results and handoff. This file remains the execution plan; detailed evidence stays in the linked issue reports.

**Goal:** turn M3's agreed rules into trustworthy, repeatable fixed-configuration development results: **source records → prepared events/splits → classical baseline scores → checked results**.

## Authority and approach

M3 decides the task, information boundaries, splits, interface and evaluation rules. If an older M4 report, example or test disagrees, correct M4. Do not reopen M3 to match existing code. Implementation reports describe work performed, not proof that every current requirement has passed.

Reuse existing code and work in order: **4.1 → 4.2 → 4.3 → 4.4**. Keep changes small and reuse common checks instead of adding a new framework. A fault belongs to the issue responsible for its component even if an earlier issue exposes it. Each issue needs an implementer and a different reviewer; preserve original contributions in its report.

## Rules carried forward from M3

- Use all observed CERT r5.2 session/device actions, separate user/computer identities, December 2009 directory context and source-calendar timestamps. Exclude `file_tree`, later directory snapshots and evaluator labels from model inputs.
- Join labels by source stream and raw ID, verify timestamp/user/computer, and preserve incident/scenario memberships separately. Background is not independently verified benign activity.
- Score using strictly earlier history. Score an entire timestamp group before committing it. Preserve complete groups across splits and calls; reject backward or overlapping replay.
- Keep the fixed seven-day warmup, combined-stream 70/15/15 splits, and January 9–March 9 pilot with its own 70/30 split and training-fitted preprocessing. Version actual membership and provenance in a local manifest.
- Fit preprocessing and learned parameters on training targets only. Validation replays warmup + training under frozen fitted parameters. Final-test replay adds validation without refitting; real held-out testing belongs to M6.
- Return one scalar per target, higher meaning more anomalous. Preserve failed events and reasons; incomplete/failed runs are invalid for primary comparisons.
- Use pooled AP as primary, plus AP/AUROC by relation. Daily review uses one shared `K=50` budget with deterministic `(-score, event_idx)` selection, including incident coverage. Expected random-tie results are supporting checks. Preserve M3's peaceful-day, empty-day and undefined-metric rules.
- Implement/check three-seed summaries and paired day-block bootstrap tools: 2,000 replicates, seven-day primary blocks, one-/fourteen-day sensitivities and 95% percentile intervals. Final research comparisons using them belong to M6.
- Keep raw/prepared data, mappings and data-bearing manifests local under M2's recorded scope. No hosted data processing or test-guided development.

Full definitions remain in [M3 main report](../../docs/milestones/03-Study-Design.md) and its supporting documents. The CTDG losses, shared scalar head and matched controls are settled requirements for M5, not additional M4 implementation tasks.

## Delivered work and acceptance

| Issue | Existing work | Remaining responsibility | Evidence |
|---|---|---|---|
| **4.1 — Data pipeline** | Ingestion, joins, causal features, full/pilot splits, separate annotations, preprocessing, manifests and loaders. Repaired full-data preparation/readback passed; teammate approval reported; accepted 7 November 2026. | Complete; preserve local source/prepared artifacts and evidence. | [Preparation report](../../docs/data/04-1-Canonical-Data-Pipeline.md), `src/data/`, `tests/test_data_pipeline.py`, [verification record](../../verification/issue41_verification.json). |
| **4.2 — Detectors/baselines** | EdgeBank, adapted MIDAS-R, Isolation Forest, checked history guards, feature agreement and preserved failure rows. | Accepted; review approval reported by owner. | [Baseline report](../../docs/baselines/04-2-Baselines-and-Detector-Contract.md), `src/models/`, `tests/test_baselines_causality.py`. |
| **4.3 — Evaluation/resources** | Repaired metrics/bootstrap, shared input checks and corrected resource records; 101-test suite passed; integrated suite later passed 116 tests. | Accepted; review approval reported by owner. | [Evaluation report](../../docs/baselines/04-3-Evaluation-and-Provenance.md), `src/eval/`, `tests/test_evaluator_synthetic.py`. |
| **4.4 — Integration/reproduction** | Manifest-backed runner, failure records, pilot/full baseline runs, metric/checkpoint verification and fresh-process repeat passed. | Accepted; cross-machine reproduction moved to M8. | [Run report](../../docs/baselines/04-4-Integration-and-Runs.md), `src/eval/runner.py`, [run guide](../../START_HERE.md). |

Earlier records called 4.2/4.3 complete. Their delivered work remains credited; review found unfinished checks and M3 alignment work. Current acceptance is recorded above; earlier repair findings below remain historical evidence. The previous review ran 40 passing tests; additional small examples exposed faults outside those tests. Preserve historical evidence and record new results separately.

### 4.1 — Start here: preparation and setup

**Implementer:** Codex, building on @akrabih's delivery | **Reviewer:** Project teammates, approval reported by project owner on 7 November 2026.

- [x] Review code/report against M3 before editing; distinguish confirmed data faults from faults owned by 4.2–4.4.
- [x] Verify headers, identities, duplicate rejection, exact label joins, multiple memberships, missing directory values and excluded fields.
- [x] Check six elapsed-time features/masks and declared count windows against direct-history calculations, including simultaneous events and exact window boundaries.
- [x] Verify full/pilot membership, timestamp boundaries, stable identities, independent training-only preprocessing, missing/unknown categories and raw feature units.
- [x] Check readback, checksums, manifest provenance and development/test access separation. Audit label summaries must not guide data selection.
- [x] Make setup describe the checked-out repository, verify compatible dependencies and record the environment used. Add restrictions only where evidence requires them.
- [x] Run data tests and add focused checks for confirmed gaps. Verify local full-data preparation when sources are available; otherwise record the missing input and keep real-data acceptance pending.
- [x] Update the preparation report with changes, commands, checks, limitations and review outcome. Keep data-bearing artifacts local.

**Accepted when:** preparation follows M3, checks support that claim, actual local artifacts can be verified, and a separate reviewer records acceptance. Do not rebuild detectors/evaluation in the data package.

**Repair progress (7 November 2026):** Implemented shared partition/annotation checks for loaders and readback, count-feature validation, current protocol identity, declared count windows, narrower Git exclusions and unified dependency setup. Regression checks cover wrong paths before file access, incorrect contents despite matching checksums, custom windows, exact split boundaries and time-window edges. See the [4.1 repair record](../../docs/data/04-1-Canonical-Data-Pipeline.md#11--repair-record-7-november-2026) for results. Full-data revalidation and sampled independent feature checks passed; teammate approval was reported by the project owner. See the report and aggregate revalidation evidence. 4.1 is accepted. 4.2–4.4 repairs and current acceptance are recorded below.

### 4.2 — Detector behavior

- [x] Reject backward/repeated timestamps across state/scoring calls and warmup/training boundaries. Reset these guards with dynamic state; equal timestamps cannot be split between calls.
- [x] Verify three baselines under complete-group batching, cold starts, reset and frozen replay. Document native score directions and MIDAS-R adaptations.
- [x] Check Isolation Forest's precomputed/dynamic features against the same history, with training-only transforms and no double scaling.
- [x] Support prediction records containing failed targets/reasons while marking their runs invalid. Successful scores must be finite and aligned one-to-one.
- [x] Add regression cases for review failures and update the baseline report, preserving working implementations.

**Accepted when:** causal behavior and prediction records hold within and between calls, with review evidence recorded.

**Repair progress (7 November 2026):** guards, failure-artifact helpers and feature-parity checks implemented and verified; see the [4.2 repair record](../../docs/baselines/04-2-Baselines-and-Detector-Contract.md#5-repair-and-verification-record--7-november-2026). A small real-data mechanics run used warmup plus a training prefix, without held-out access or detection claims. Teammate review approved, as reported by the project owner on 7 November 2026; individual reviewer names were not supplied. Evaluator/integration work was subsequently verified in 4.3/4.4.

### 4.3 — Measures and resource records

- [x] Make deterministic daily selections primary in metrics, incident coverage, bootstrap and saved descriptions. Expected ties stay separate; AP/AUROC retain tied thresholds.
- [x] Require exact event/annotation/prediction membership before evaluation or bootstrap; reject missing/extra/duplicate events, failed statuses and invalid scores. Reuse checks instead of silent inner-join filtering.
- [x] Keep incidents separate from scenario templates. Verify shared-budget/by-relation totals, peaceful/empty days and undefined values with small examples.
- [x] Verify paired bootstrap/seed summaries on fixtures, including repeated sampled days, missing inputs and undefined replicates. Real final comparisons are M6 work.
- [x] Finish timing before saving records. Measure the complete causal scoring pass; separate replay, loading, evaluation and writing. State/check peak-memory measurement; do not label Python allocations as process RAM or reuse earlier GPU peaks.
- [x] Exclude the optional score-component summary helper from the M4 evaluation path and required outputs; preserve the reference below for later review.
- [x] Update examples, tests and report together. Historical expected-tie calculations may remain as supporting checks, not current primary policy.

**Accepted when:** outputs follow M3, incomplete comparisons cannot be accepted, and cost measurements have clear, checked meanings.

**Repair progress (7 November 2026):** deterministic primary metrics/bootstrap, shared input checks, sampled RSS and isolated CUDA peaks, completed timing records and removal of component summaries are implemented. See the [4.3 report](../../docs/baselines/04-3-Evaluation-and-Provenance.md) for tests and measurement limits. Teammate review approved, as reported by the project owner on 7 November 2026; individual reviewer names were not supplied. Actual manifest propagation, replay-prefix completeness, failure summaries and full runs were subsequently verified in 4.4.

### 4.4 — Connect and reproduce

- [x] Provide one simple documented entry point using existing loaders/detectors/evaluator. Require actual manifest identity/checksum, dataset variant, settings, seeds, code/protocol versions and fitted-model identity where applicable.
- [x] Validate the entire replay sequence and target membership before scoring. Separately sorted tables are insufficient; reject mixed full/pilot preparations and incomplete history.
- [x] Save failed predictions and a failure summary before stopping. Exclude failed runs from primary results and retain their causes.
- [x] Check test lifecycle on artificial fixtures, including restoring a selected model and replaying validation without fitting. Do not score/select on the real held-out test during M4.
- [x] Run the fixed pilot for correctness/resources. It has no positives: record undefined AP/AUROC, use fixed settings/schedules and make no detection-selection claim.
- [x] Record baseline settings and bounded validation trial/compute budgets before search. Run all three classical baselines on full validation; use three recorded seeds for stochastic methods and identify deterministic runs. Save complete predictions, metrics, provenance and costs locally.
- [x] Investigate suspicious results without held-out behavior. Record data/resource blockers; do not mark M4 complete while required runs are missing.
- [x] Verify fresh-process repetition, restored-checkpoint replay and complete saved records. Teammate reviews approved. Independent reproduction on another machine is explicitly deferred to [M8](08-Report-and-Release.md) by project-owner decision on 7 November 2026; it has not yet occurred. Publish only code, instructions and suitable aggregate evidence under the local-use scope.

**Accepted when:** the complete development run and saved evidence pass checks and teammate review is approved. Retain executable reproduction instructions; performing them on another machine is M8 work.

**Verification (7 November 2026):** all 116 tests and all 11 planned worker runs passed. Every saved metric dictionary recalculated identically; manual daily selections and artifact checksums passed. A restored actual Isolation Forest checkpoint matched 1,024 validation scores, and a fresh-process EdgeBank repeat matched all predictions/metrics. See [04.4 report](../../docs/baselines/04-4-Integration-and-Runs.md) and [aggregate evidence](../../verification/issue44_verification.json). Original data stayed unchanged in its folder; all generated run artifacts remain beneath its prepared-data directory. No real held-out scoring occurred. Teammate approval was reported by the project owner; M4 is accepted under the revised scope. Cross-machine reproduction remains unperformed and assigned to M8.

## Scope kept for later milestones

M4 ran one declared configuration per method to verify full-data execution, costs, saved artifacts and evaluation. It did not search for the best settings or establish performance ceilings. M6.1 declares fair search spaces/budgets for EdgeBank, adapted MIDAS-R and Isolation Forest; M6.2 selects their settings on validation alongside learned models. Keep M4 results as the starting record and account for configurations already tried.

| Existing item or planned work | M4 treatment | Later owner |
|---|---|---|
| Schema, detector lifecycle, checkpoint-selection hook and replay helpers | Keep as shared interfaces; check with fixtures. No neural implementation required now. | M5 supplies neural fitting/checkpoints; M6 uses the frozen final choice. |
| Seed-summary/bootstrap code in `src/eval/bootstrap.py` | Keep and verify as measurement tools. | M6 runs final paired comparisons, intervals and sensitivity analyses. |
| Proposed/reference CTDG, losses/samplers, matched controls, inference disruptions and taxonomy probes | Excluded from M4 implementation/completion. No trained neural detector was delivered by 4.1. | [M5](05-Model-Development.md), then observed-event evaluation in [M6](06-Controlled-Evaluation.md). |
| `summarize_decomposed_scores` / `DECOMPOSED_SCORE_COLUMNS` in `src/eval/metrics.py`, calls in `runner.py`, tests and function dictionary | Removed in the 4.3 repair. Historical code: `75e8485:src/eval/metrics.py`; preserve this reference rather than an unused archive copy. | M5 first decides whether a separate diagnostic is justified under M3's single-score rule; M6 validates any resulting claim. |
| Real held-out scoring, final model/control comparisons and research claims | Excluded from M4 runs; check final-test plumbing on artificial fixtures only. | M6 after M5 and frozen choices. |
| Fair tuning of EdgeBank, adapted MIDAS-R and Isolation Forest | Fixed configurations establish checked starting measurements, not performance ceilings. | M6.1 declares budgets/search spaces; M6.2 selects on validation; M6.3 freezes all selected methods. |
| Independent reproduction on another machine | Deferred by project-owner decision; local automated repeat/checkpoint checks already passed. | M8 names a teammate and records the final reproduction outcome. |
| Extra relations, calibrated scores, robust memory and further domains | Excluded. | M7 extension decision with its own scope/budget. |

## Completion and handoff

M4 is **Done** after all four issue acceptance checks, required fixed-configuration development runs, automated repetition/checkpoint checks and teammate approval are recorded. These requirements are satisfied. Cross-machine reproduction is an M8 acceptance task, not an M4 blocker. Good detection scores are not required. Code presence, historical passing tests and preparation counts do not establish complete experimental evidence.

Handoff to M5: checked interfaces, causal detectors, one working runner, evaluator/resource records, development baseline artifacts and known limits. Handoff to M6: reusable tools/provenance rules and starting configurations. M6 must fairly tune all three classical baselines alongside learned comparisons before final evaluation; M4 scores are not their demonstrated best performance.

**Next action:** proceed to M5. M6 owns fair validation tuning of all three baselines; M8 owns independent cross-machine reproduction with a named teammate/date/environment and recorded outcome. Instructor approval of the real-world constraint remains tracked by M3; implementation work does not grant it.

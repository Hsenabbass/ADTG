# 06 — Controlled evaluation

**Team reading.** [Main M6 report](../../docs/milestones/06-Controlled-Evaluation.md).

**Updated:** 26 November 2026

**Status.** M5 is accepted. The 6.1 runner is locally verified and the owner approved the handoff on 26 November. Independent sign-off is unrecorded. The owner authorized the initial 6.2 run of the current R-on model.

## Goal and scope

Determine whether adding the **R training exercise** improves detection on the canonical CERT session and device event stream. R teaches the graph model to distinguish genuine other-relation history from a matched replacement. Start from the accepted one-hop model and test a small set of changes before selecting the design for final tuning. The main comparison trains two versions of the selected design under one shared configuration and schedule, varying only the R loss. Both score with genuine histories. Additional controls test whether a gain is specific to other-relation alignment. Fairly tuned classical baselines put the gain in context. [Approved M3 protocol](../../docs/milestones/03-Study-Design.md) · [Accepted M5 handoff](../../docs/models/05-6-Pilots-and-M6-Handoff.md)

Deliver both a **local experiment pipeline** and a **frozen evaluation result**. One study specification expands into bounded trials and checkpoint evaluations. The pipeline owns split access, chronological replay, the evaluator, budgets and records. Model adapters supply fitting, checkpoint restoration and model-specific scoring behavior through the existing detector interface where it fits. The first runnable check exercised the one-hop pair and a deterministic baseline through that same workflow.

## Work and acceptance

| Issue | Work | Evidence required to pass |
|---|---|---|
| [6.1 — Shared experiment pipeline](../../docs/evaluation/06-1-Comparison-Readiness.md) ([#37](https://github.com/Hsenabbass/ADTG/issues/37)) | Define the comparison contract and build the shared runner. Check the paired one-hop model and EdgeBank end to end on synthetic data first. Integrate MIDAS-R, Isolation Forest and the M3 controls. Measure the cost of full validation with frozen weights and metrics withheld from selection during the preflight. | Exact coverage, matching and replay checks pass. Candidate scheduling, provenance, interruption recovery, failure accounting and split isolation are verified. The required adapters and controls have evidence and measured cost, or an explicit scope decision under M3 addresses a blocker. |
| [6.2 — Model development and fair selection](../../docs/evaluation/06-2-Validation-Tuning-and-Selection.md) ([#38](https://github.com/Hsenabbass/ADTG/issues/38)) | Use the shared runner for every trial. Screen candidates with R-on, check the finalists with both R arms, and check the selected design's pass count. Then tune on full validation with declared candidate lists and budgets. | A recorded design decision, one common setting and checkpoint schedule for the main pair, matched settings for the controls, selected baselines, and a ledger with prior exposure, every attempt, selected artifacts and costs. |
| [6.3 — Freeze and review](../../docs/evaluation/06-3-Freeze-and-Review.md) ([#39](https://github.com/Hsenabbass/ADTG/issues/39)) | Bind selected artifacts, exact populations and analysis to a reviewed manifest. Rehearse the held-out path with synthetic data and require the accepted manifest before loading real test data. | Dated independent acceptance, exact identities and execution recipe, and evidence that the held-out entry point rejects missing, altered or unaccepted freezes. |
| [6.4 — Held-out evaluation and evidence](../../docs/evaluation/06-4-Held-Out-Evaluation-and-Handoff.md) ([#40](https://github.com/Hsenabbass/ADTG/issues/40)) | Rebuild history and score the complete test split with the frozen models. Report the paired gain, uncertainty, control comparisons, practical yield, failures and cost. | Traceable results with valid paired coverage or explicit scope decisions, evidence and limits for M7, and local-artifact reproduction recipes for M8. |

The project owner handles ownership and review assignments under the arrangement recorded during M5. Record the contributor, reviewer, date and outcome at each gate. 6.1 began with a synthetic end-to-end workflow for the main pair and EdgeBank. Its issue record includes the subsequent control and baseline evidence, full-validation costs, and owner-approved handoff. Start graph trials with the existing 100,000 training targets and ten passes, validating once at pass ten on the fixed full split. After screening and comparing the finalists, check passes 5, 10 and 15 on the selected design using the same rows. [Approved trial sequence](../../docs/evaluation/06-2-Validation-Tuning-and-Selection.md#run-every-trial-through-the-shared-pipeline)

## Rules that govern the study

- Use the M3 populations, information boundaries, shared daily top 50, pooled average precision (AP) for selection and primary comparison, and paired calendar-day uncertainty for final evaluation. Training uses training observations and evaluator labels stay outside the models. Both full validation and full test are in scope. Any reduction follows the M3 amendment process before dependent work.
- Keep the primary pair matched, including training target membership, optimizer schedule, initial weights and ordinary event contrasts for each paired seed. Select a shared setting and pass from the average of the arms' pooled validation APs. The test statistic remains the paired R-on minus R-off gain. Estimated benefits versus classical baselines and auxiliary controls answer separate questions.
- Give each required method equal validation-scored configuration allowances and equal per-trial compute caps. Set checkpoint opportunities before scoring, retain three recorded seeds for stochastic methods, and report unused deterministic allowances. Charge evaluated checkpoints, failed efforts and retries. Keep historical exposures identifiable by model version, split and selection eligibility.
- Begin with finite, explicit candidate lists. Measure training, setup, replay, scoring, memory and artifact cost before committing to the search sizes. Reserve resources for all required comparisons and the final run. Select numerical caps and a practical-usefulness criterion prospectively in 6.2.
- Keep the runner local and reuse M4's data, evaluation and baseline adapters and M5's accepted one-hop model. Keep raw data and per-event artifacts local. Recheck causal history and the controls for model candidates and verify equivalence for runtime-only changes. Defer work that exceeds the agreed M6 scope or budget to [M7](07-Analysis-and-Extensions.md).

## Completion

M6 completes when the runner is verified and reviewed for this study, selection is traceable, the freeze is independently accepted, and the held-out evidence and reproduction recipes are delivered. Required failed or missing comparisons stay visible and are resolved or addressed by an explicit M3 scope decision. An unfavorable or inconclusive result can complete the study.

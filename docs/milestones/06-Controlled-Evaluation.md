# Milestone 6 — Controlled evaluation

**Updated:** 26 November 2026. **Status:** Revised plan for review. M5 is accepted. Earlier development runs are available. Implementation and review of the shared runner, formal validation selection, the freeze and held-out evaluation are pending. [Execution plan](../../Plan/Milestones/06-Controlled-Evaluation.md) · [GitHub milestone](https://github.com/Hsenabbass/ADTG/milestone/6)

## What M6 will deliver

M6 will test whether the lightweight temporal-graph detector ranks CERT incident observations better when it trains with the **R exercise**. R asks the model to distinguish a genuine other-relation history from an eligible replacement. The two main versions use the same model, training targets and ordinary exercise, and score with both genuine histories. Only the extra training loss differs.

M4 supplies the prepared event stream, evaluator and baseline adapters. M5 supplies the accepted one-hop model and bounded fit and replay evidence. M6 adds the shared experiment runner and uses it to produce a reviewed held-out result. Follow the issues in order from runner to model development and selection, freeze and final evidence. [M3 study protocol](03-Study-Design.md) · [M4 report](04-Pipeline-and-Baselines.md) · [Accepted M5 handoff](../models/05-6-Pilots-and-M6-Handoff.md)

## Issue summaries

| Issue | Deliverable | Current evidence |
|---|---|---|
| [6.1 — Shared experiment pipeline](../evaluation/06-1-Comparison-Readiness.md) | One local runner, verified model/control adapters and measured full-validation costs. | M4 and M5 components and earlier synthetic checks provide starting evidence. The new workflow is planned. |
| [6.2 — Model development and fair selection](../evaluation/06-2-Validation-Tuning-and-Selection.md) | A tested design decision, a common setting and checkpoint pass for the R pair, valid control and baseline selections, and disclosed search and costs. | Prior exposures recorded separately. Design experiments and formal selection are pending. |
| [6.3 — Freeze and review](../evaluation/06-3-Freeze-and-Review.md) | Exact, independently accepted experiment and analysis manifest. | Freeze and synthetic rehearsal are pending. |
| [6.4 — Held-out evaluation and evidence](../evaluation/06-4-Held-Out-Evaluation-and-Handoff.md) | Full test predictions, paired gain and uncertainty, practical yield, cost and reproduction artifacts. | Awaits the accepted freeze. |

## How the experiment will work

A versioned study specification will list the models, settings, seeds and checkpoint schedule. The runner will fit candidates and restore each declared checkpoint in a fresh scorer. It will replay earlier observations, validate that every target has a result record and invoke one evaluator. Each model supplies its own fitting, history and scoring behavior under those shared rules. A failed or interrupted run will leave an attempt record and any unusable predictions will be excluded from selection.

The first implementation will run the one-hop R-on/R-off pair and EdgeBank on synthetic data. This checks that a model trained over multiple passes and a deterministic memory baseline can use the same workflow. Integration then adds adapted MIDAS-R, Isolation Forest and the M3 controls. A fixed preflight measures full-validation cost before setting the number of trials. The study will use bounded candidate lists and record each fit, checkpoint evaluation, retry and cost.

Once the runner is ready, 6.2 can test changes to the proposed model, such as deeper retained history or a bounded second hop. Compare each candidate against the accepted one-hop design with both R-on and R-off. This shows whether the candidate improves the detector and how it changes the measured contribution of R. Choose the design before final tuning and include the earlier validation runs in the budget ledger. [Model-development stage](../evaluation/06-2-Validation-Tuning-and-Selection.md#develop-the-proposed-model-before-final-tuning)

The primary pair varies only R. A same-relation auxiliary control tests whether the kind of swap matters on targets where both swaps are feasible. Shuffled training tests the role of genuine alignment. Inference-time disruption measures sensitivity separately. The three classical baselines receive fair tuning on the same validation population. [Comparison details](../evaluation/06-1-Comparison-Readiness.md#comparison-contract)

The models train on observations. An external evaluator joins incident annotations to frozen predictions. Selection uses full-validation pooled average precision (AP), which summarizes the precision–recall ranking over all validation events. For the main pair, average each arm's pooled AP over the same three seeds, then average the two arm means to choose one shared setting and pass. This makes the choice symmetric between arms and keeps the schedule matched. The held-out question uses the **difference** between the arms.

## How the result will be read

For each seed, subtract R-off test AP from R-on test AP on the same test events. Average the three differences. If the paired differences are 0.02, 0.01 and 0.03, the mean gain is 0.02 AP units. These numbers illustrate the calculation. Recompute the differences over paired blocks of consecutive calendar days to estimate uncertainty conditional on the saved predictions. Report the daily top-50 yield and incident coverage alongside the gain and actual compute costs. [Selection formula](../evaluation/06-2-Validation-Tuning-and-Selection.md#select-one-common-operating-point-for-each-paired-comparison) · [Paired gain and analysis](../evaluation/06-4-Held-Out-Evaluation-and-Handoff.md#analyze-the-paired-gain)

The decision will consider the predeclared practical-usefulness criterion, the interval and the control results. Sparse labels, unequal swap coverage and donor differences limit interpretation. A valid unfavorable or inconclusive result can complete M6.

## Evidence available now

The M5 mechanics pilots verified local fit and restored scoring. On the accepted model's single-seed enriched validation diagnostics, the best measured APs among the checkpoints at passes 5, 10, 15 and 20 were 0.3400 at 10,000 training targets, 0.5798 at 50,001 and 0.5246 at 100,000. The same validation sample contained 1,000 events and 58 labeled positives. A shorter 10K fit and these three longer fits total four fits and 15 checkpoint evaluations. Training size and optimizer update count varied together. The 20-pass one-hop runs used about 56 seconds, 4 minutes 35 seconds and 9 minutes 10 seconds of training, respectively. See the timing table for setup and sample validation costs. [Version 2 timing](../evaluation/06-1-Comparison-Readiness.md#version-2-one-hop-timing) · [M5 evidence](05-Model-Development.md#checks-and-evidence) · [One-hop diagnostics archive](../../verification/m6_mac_v2_diagnostics.json)

Earlier TGAT-inspired Version 1 development comparisons had mixed results across sizes and checkpoints. In the matched 10K development comparison between model versions, Version 1 led the accepted one-hop model at every measured pass on the enriched sample. The historical report and tracked aggregate preserve those results and validation exposures. The local Version 1 outputs were retired, and current M6 runs start with the accepted one-hop model. M6 still needs the matched one-hop R-on versus R-off comparison and its held-out result. [Version 1 diagnostics](../evaluation/06-1-Comparison-Readiness.md#mac-25k-diagnostic) · [Matched 10K diagnostic](../evaluation/06-1-Comparison-Readiness.md#fixed-10k-validation-diagnostic)

## Verification and handoff

The revised workflow requires synthetic checks for replay, exact target coverage, trial recovery, comparison matching and the held-out freeze, followed by measured validation costs. Earlier implementation checks are retained with their original scope. Independent review and acceptance of the revised work will be recorded at its gates. The next task, once implementation starts, is the synthetic end-to-end workflow in 6.1. M7 receives the evidence and limitations for the research claims. M8 receives a local reproduction recipe and exact artifact identities. [Planned checks](../evaluation/06-1-Comparison-Readiness.md#first-implementation-and-exit-checks) · [Earlier checks](../evaluation/06-1-Comparison-Readiness.md#earlier-preparation-checks)

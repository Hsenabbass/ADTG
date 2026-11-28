# Milestone 6 — Controlled evaluation

**M6.2 model handoff.** At 50 alerts per day across 20 weeks, the original found 77 of 1,136 labels, context plus relation change found 221, and adding older timing found 226. The original remains the reference pending review. [Results, model specifications and reproduction commands](../evaluation/06-2-Validation-Tuning-and-Selection.md#tsc-model-handoff)

**Updated:** 28 November 2026. **Status:** The owner approved the 6.1 handoff. The M6.2 development comparisons are locally verified and ready for team review. [Execution plan](../../Plan/Milestones/06-Controlled-Evaluation.md) · [GitHub milestone](https://github.com/Hsenabbass/ADTG/milestone/6)

## What M6 will deliver

M6 will test whether the lightweight temporal-graph detector ranks CERT incident observations better when it trains with the **R exercise**. R asks the model to distinguish a genuine other-relation history from an eligible replacement. The two main versions use the same model, training targets and ordinary exercise, and score with both genuine histories. Only the extra training loss differs.

M4 supplies the prepared event stream, evaluator and baseline adapters. M5 supplies the accepted one-hop model and bounded fit and replay evidence. M6 adds the shared experiment runner and uses it to produce a reviewed held-out result. Follow the issues in order from runner to model development and selection, freeze and final evidence. [M3 study protocol](03-Study-Design.md) · [M4 report](04-Pipeline-and-Baselines.md) · [Accepted M5 handoff](../models/05-6-Pilots-and-M6-Handoff.md)

## Issue summaries

| Issue | Deliverable | Current evidence |
|---|---|---|
| [6.1 — Shared experiment pipeline](../evaluation/06-1-Comparison-Readiness.md) | One local runner, verified model/control adapters and measured full-validation costs. | Synthetic workflow, required controls and full-validation cost checks without labels. Owner-approved handoff. |
| [6.2 — Model development and fair selection](../evaluation/06-2-Validation-Tuning-and-Selection.md) | A tested design decision, a common setting and checkpoint pass for the R pair, valid control and baseline selections, and disclosed search and costs. | Two initial full-validation scores from 100K fits are prior exposure. July R-on is verified across three seeds. The three-period comparison is pending. |
| [6.3 — Freeze and review](../evaluation/06-3-Freeze-and-Review.md) | Exact, independently accepted experiment and analysis manifest. | Freeze and synthetic rehearsal are pending. |
| [6.4 — Held-out evaluation and evidence](../evaluation/06-4-Held-Out-Evaluation-and-Handoff.md) | Full test predictions, paired gain and uncertainty, practical yield, cost and reproduction artifacts. | Awaits the accepted freeze. |

## How the experiment will work

A versioned study specification lists the models, settings, seeds and checkpoint schedule. The runner fits candidates and restores each declared checkpoint in a fresh scorer. It replays earlier observations, confirms exact target coverage and invokes the evaluator when the plan permits labels. A failed or interrupted run leaves a charged attempt record and any unusable predictions stay ineligible.

The synthetic workflow exercised two passes of the proposed R-on and R-off comparison and a deterministic EdgeBank configuration. Checks covered failed and interrupted attempts, restart, checkpoint integrity and undefined AP. The fixed local preflight then exercised MIDAS-R, Isolation Forest and the M3 controls through the same runner. Its timing records cover complete validation replay and scoring. [Methods and measurements](../evaluation/06-1-Comparison-Readiness.md#first-implementation-and-exit-checks)

In 6.2, every model trial uses the shared runner. First compare the current R-on detector to EdgeBank across three time periods. Use their misses and costs to choose which changes to try, such as longer retained history. Compare each candidate to the original R-on model in the same periods. Then run both R arms on the finalists to see how the design change affects detection and the measured contribution of R. Keep all screening and finalist attempts in the budget ledger. [Model-development stage](../evaluation/06-2-Validation-Tuning-and-Selection.md#develop-the-proposed-model-before-final-tuning)

The primary pair varies only R. A same-relation auxiliary control tests whether the kind of swap matters on targets where both swaps are feasible. Shuffled training tests the role of genuine alignment. Inference-time disruption measures sensitivity separately. The three classical baselines receive fair tuning on the same validation population. [Comparison details](../evaluation/06-1-Comparison-Readiness.md#comparison-contract)

The models train on observations. An external evaluator joins incident annotations to frozen predictions. Development comparisons use pooled average precision (AP) within each fixed period. The formal selection uses the full-scale validation block. For the main pair, average each arm's pooled AP over the same three seeds, then average the two arm means to choose one shared setting and pass. This makes the choice symmetric between arms and keeps the schedule matched. The held-out question uses the **difference** between the arms.

Each development run fits 100,000 consecutive events and scores the next roughly 20,000. The July block has 24 labeled events across four incidents. Adding April and October lets the team see how performance varies across dates. The two new periods were fixed from timestamps alone. Each graph fit starts with ten passes and one final score. EdgeBank runs once per period. After screening, check passes 5, 10 and 15 on the chosen graph design with both R arms. Full-scale fits use the separate 391,196-event validation block. [Fixed windows](../evaluation/06-2-Validation-Tuning-and-Selection.md#fix-the-split-for-each-training-size) · [Budget and comparison rule](../evaluation/06-2-Validation-Tuning-and-Selection.md#first-comparison-and-budget)

## How the result will be read

For each seed, subtract R-off test AP from R-on test AP on the same test events. Average the three differences. If the paired differences are 0.02, 0.01 and 0.03, the mean gain is 0.02 AP units. These numbers illustrate the calculation. Recompute the differences over paired blocks of consecutive calendar days to estimate uncertainty conditional on the saved predictions. Report the daily top-50 yield and incident coverage alongside the gain and actual compute costs. [Selection formula](../evaluation/06-2-Validation-Tuning-and-Selection.md#select-one-common-operating-point-for-each-paired-comparison) · [Paired gain and analysis](../evaluation/06-4-Held-Out-Evaluation-and-Handoff.md#analyze-the-paired-gain)

The decision will consider the predeclared practical-usefulness criterion, the interval and the control results. Sparse labels, unequal swap coverage and donor differences limit interpretation. A valid unfavorable or inconclusive result can complete M6.

## Evidence available now

The M5 mechanics pilots verified local fit and restored scoring. On the accepted model's single-seed enriched validation diagnostics, the best measured APs among the checkpoints at passes 5, 10, 15 and 20 were 0.3400 at 10,000 training targets, 0.5798 at 50,001 and 0.5246 at 100,000. The same validation sample contained 1,000 events and 58 labeled positives. A shorter 10K fit and these three longer fits total four fits and 15 checkpoint evaluations. Training size and optimizer update count varied together. The 20-pass one-hop runs used about 56 seconds, 4 minutes 35 seconds and 9 minutes 10 seconds of training, respectively. See the timing table for setup and sample validation costs. [One-hop timing](../evaluation/06-1-Comparison-Readiness.md#one-hop-timing) · [M5 evidence](05-Model-Development.md#checks-and-evidence) · [One-hop diagnostics archive](../../verification/one_hop_mac_diagnostics.json)

The preflight completed nine fits and ten scoring runs. Each scorer processed all 391,196 validation events, with no annotations joined. The three pairs matched their required training plans and schedules. Genuine-input graph checkpoint workers took 76–79 seconds and the largest sampled process peak was 5.70 GB across all workers. The controls had much narrower device coverage than session coverage. 6.2 uses these measurements to budget experiments and review what conclusions the controls can support. The effect of R on held-out detection remains open. [Full-validation costs](../evaluation/06-1-Comparison-Readiness.md#full-validation-preflight) · [Control coverage](../evaluation/06-1-Comparison-Readiness.md#what-the-controls-covered)

The revised 100K R-on reference averaged **0.05863 AP** across seeds 42, 43 and 44, with a sample standard deviation of **0.02005**. Each checkpoint scored all 20,006 development validation events. The daily top 50 found 5–8 of 24 labeled events and covered 3–4 of four incidents across the three fits. These results supply the July part of the planned comparison, subject to artifact reconciliation. [Baseline evidence](../evaluation/06-2-Validation-Tuning-and-Selection.md#r-on-reference-on-the-100k-development-split)

## Verification and handoff

6.1 hands off the locally verified runner, comparison matrix, per-model costs and earlier exposure records. 6.2 uses these to declare budgets and candidate priorities before labeled validation. The held-out freeze and its synthetic rehearsal remain in 6.3. M7 receives the evidence and limitations for the research claims. M8 receives a local reproduction recipe and exact artifact identities. [6.1 checks](../evaluation/06-1-Comparison-Readiness.md#first-implementation-and-exit-checks) · [6.2 handoff](../evaluation/06-2-Validation-Tuning-and-Selection.md#reconcile-previous-exposure-and-hand-off)

# Milestone 1 — Research foundations and hypothesis

**Updated:** 7 November 2026

**Status:** Issues 1.1 and 1.2 approved and closed; final milestone review, including the later FusionITD addition, remains pending. Individual reviewers were not recorded.

## Goal

Before choosing data or building a model, understand what existing methods already do and state a clear idea we can test. M1 starts from the agreed project direction. It supplies the research question and comparison logic that M2 checks against available data and M3 turns into an experiment protocol.

## Issue summaries

| Issue | Method and result | Detailed reference |
|---|---|---|
| 1.1 — Literature comparison | Compared event inputs, history, training, anomaly scores, relation handling and evaluation. Checked paper versions and available code. Existing methods already combine relation information; typed inputs alone are not a new contribution. | [Paper review and source/code checks](../research/01-1-Paper-Review.md) |
| 1.2 — Main hypothesis | Proposed explicitly teaching a model whether an event fits earlier activity of another relation. Compare it with the same model using the same information without that extra objective. | [Approved hypothesis](../research/01-2-Main-Hypothesis.md) |

Team approval of both issues was reported on 25 October 2026. FusionITD was added on 26 October and still needs teammate review before final milestone closure.

## What the review established

We score an observed event using its attributes and earlier activity. Two relation types can involve many previous events and paths; the study is not limited to the immediately preceding event.

| Method family | What matters for our study |
|---|---|
| EdgeBank and MIDAS-R | Simple memory/count baselines can reveal whether a complicated model is necessary. Neither reviewed formulation explicitly models semantic relation dependencies. |
| TGN and learning-based link anomaly detection | Temporal memory and observed-versus-altered training examples offer useful building blocks. A temporal encoder is not automatically an anomaly detector. |
| Reha, THGNN, ReadGraph and ExpGraph | Already combine typed history or relation information. We cannot claim novelty merely from using multiple relations. |
| KAIROS | Predicts event type from earlier activity; this is a relevant relation-aware training task to compare with our eventual objective. |
| GADY | Offers generated-contrast ideas; the reviewed 2023 and local/2025 versions are different and their results must stay separate. |
| FusionITD | Offers CERT graph/feature ideas, but its graph/text and daily/window evaluation differs from our individual-event task. |
| AGDiff, AIT-ADS and algorithmic-learning papers | Supporting generation, data-analysis and modeling lessons; they are not interchangeable event-scoring baselines. |

The source coverage has limits: MuSK is preview-only by project decision; THGNN used author-uploaded extracted text without visual PDF-table checking. ExpGraph received full-paper/code review. Code availability does not establish a successful reproduction. Paper scores use different populations, labels, splits and scoring units, so the review does not produce a fair numerical leaderboard.

## Hypothesis and important formulas

Let an event be `e=(u,v,r,t,x)`: source, destination, relation, time and allowed attributes. Let `H_r<t` and `H_other<t` be strictly earlier activity of the same and other relation. A detector returns one score:

```math
s_e=S_\theta(e\mid H_r^{\lt t},H_{\mathrm{other}}^{\lt t}).
```


Here `θ` means learned parameters and a higher score means more unusual activity. The proposed training objective is:

```math
L=L_{\mathrm{event}}+\lambda L_{\mathrm{cross}}.
```


The event objective teaches ordinary event compatibility. The extra cross objective teaches compatibility with the other relation's earlier history; `λ` controls its weight. It favors observed event/history pairings over eligible artificial mismatches while holding the event and same-relation context fixed. Observed pairings can contain incidents; generated mismatches are not verified attacks and never enter observed history.

The intended test is:

```math
\Delta=M(S_{\mathrm{cross}})-M(S_{\mathrm{reference}})>0.
```


`M` is a preselected measure oriented so higher is better. Match inputs/history, architecture, capacity, supervision and tuning effort. Also compare with a same-relation auxiliary objective to check whether gains come from general extra training rather than cross-relation learning. M3 later fixes pooled AP as primary and specifies the loss and scalar score; M1's older open-choice wording is historical, not permission to reopen M3.

## Results, evidence and limits

M1 produced a source-linked comparison and an approved **provisional hypothesis**, not a trained detector or reproduced benchmark. No measured improvement, runtime result or proof of novelty was established. Numerical paper results remain attributed in the issue report.

The [issue 1.1 source/code section](../research/01-1-Paper-Review.md#code-and-source-checks) records inspected revisions, missing modules, evaluation concerns and reuse checks. Its linked JSON is a machine-readable source evidence log, not an additional report or experiment configuration. The original source-check notes have been consolidated into that issue file.

Success only on artificial mismatches would leave observed-event detection unresolved. Extra capacity, compute, identity shortcuts, missingness or generic regularization can also explain apparent gains. Novelty must be checked against the concrete eventual loss, context construction and score, not just broad descriptions of earlier models.

## Remaining review and handoff

The project team still needs to review the FusionITD addition and record final M1 acceptance. Individual owner/reviewer names were not recorded; this report does not invent them or change issue statuses.

M2 receives a question to test for feasibility: can available data support meaningful event/other-history relationships? M3 defines a fair experiment. M5 specifies the actual encoder/sampling details and revisits novelty against closest methods; M6 measures detection benefit on observed held-out events. Those empirical checks were intentionally deferred, not missing M1 experiments.

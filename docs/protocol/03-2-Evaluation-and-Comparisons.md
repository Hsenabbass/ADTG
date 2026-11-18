# 3.2 — Training, comparisons and evaluation

[Main M3 protocol](../milestones/03-Study-Design.md) · [Task/splits](03-1-Task-and-Splits.md) · [Interface](03-3-Interface-Spec.md)

**Status:** Protocol decisions agreed by project owner, 4 November 2026; implementation verification is separate. **Documentation updated:** 7 November 2026. Individual contributor/reviewer names are not recorded here.

## Goal and route

Specify **what the model learns, which comparisons isolate the extra objective, and how results are judged**. Read: training examples → penalties/score → controls → checkpoint selection → ranking/review → uncertainty/cost.

The [M1 hypothesis](../research/01-2-Main-Hypothesis.md) and [paper review](../research/01-1-Paper-Review.md), plus [M2 findings](../milestones/02-Data-Feasibility.md), motivate this contract. No method novelty, correct implementation or measured gain is established here.

## Step 1 — Construct two types of training contrasts

Self-supervised training creates its own observed/generated targets from unlabeled traffic; it does not use CERT incident annotations. Observed positives can contain incidents and generated negatives can be plausible. Do not select clean training with the answer key.

Use both session actions (Logon/Logoff) and device actions (Connect/Disconnect). A device Connect from Alice to PC-1 illustrates the two tasks:

| Task | What changes | What stays |
|---|---|---|
| Event contrast | Substitute eligible PC-99, change valid action, or a permitted earlier training timestamp | Valid types; both histories remain available, rebuilt as needed |
| Cross-relation contrast | Replace session history with an eligible donor context | Connect event and device history |

“Same-relation link contrast” names the event corruption; it does not restrict inputs to one stream. Corruptions do not guarantee a pure S/T/C anomaly or a real attack.

Keep relation contexts separately accessible before fusion. Whole-context replacement must preserve event, non-replaced history and observed state. A memory irreversibly mixing both streams cannot support that intervention. Encoder/dimensions/retention are M5 settings, not dataset facts; match them across graph variants.

Donors come only from eligible warmup/training records and already available entities strictly before target time. Preserve order, remap identities consistently, match availability/approximate volume and audit identity/missingness/volume shortcuts. Never inspect later activity, validation/test or labels for training contrasts. Changed endpoints require rebuilt context/features. Changed time must be inside training and no later than original time; rebuild history/calendar/elapsed strictly before that time. Synthetic inputs never update observed state.

M2 found earlier pair session history for every device event and latest Logon before every labeled device event. The mechanism must learn beyond missing login.

## Step 2 — Calculate loss and one anomaly score

Let e=(u,v,t,r,x) be user/computer/time/relation/current attributes. H comprises earlier same-relation history H_r and other-relation history H_≠r, both strictly before t. Learned parameters θ produce one shared compatibility pθ(e given H), mathematically between zero and one. It is contrast-task compatibility, not a calibrated benign probability.

For m valid altered events ẽ_j, with their permitted rebuilt histories H_j:

```math
\ell_{\mathrm{event}}(e)
=
-\log p_\theta(e\mid H)
-
\frac{1}{m}
\sum_{j=1}^{m}
\log\left[
1-p_\theta(\widetilde{e}_j\mid H_j)
\right].

```

The observed term −log(p) punishes low observed compatibility. The generated terms −log(1−p) punish high altered compatibility; divide by m to average contrasts rather than multiply their weight as m grows.

For q eligible other-history replacements, with a tilde marking the substituted context:

```math
\ell_{\mathrm{cross}}(e)
=
-\log p_\theta(e\mid H)
-
\frac{1}{q}
\sum_{j=1}^{q}
\log\left[
1-p_\theta\left(
e\mid
\mathcal{H}_{r}^{\lt t},
\widetilde{\mathcal{H}}_{\neq r,j}^{\lt t}
\right)
\right].

```

This repeats the positive term intentionally while changing only the other history in the negative. With one positive p=0.8 and one negative p=0.2, the penalty is −log(0.8)−log(0.8)≈0.446. This is a worked loss example, not a detection result.

Average each loss over eligible targets and minimize:

```math
L
=
L_{\mathrm{event}}
+
\lambda L_{\mathrm{cross}}.

```

Lambda λ weights the extra task. No eligible cross targets gives zero cross loss, with eligibility/failure counts. Empty genuine other history or missing availability-matched donors skips that loss only; continue event training and score every target using defined empty states/indicators, without fixed missing-history penalties. Record scope/retention and report context-availability strata.

For observed evaluation events, s=1−pθ(e given earlier same/other histories); e.g. p=0.9 gives s=0.1. Larger s means more anomalous. One shared head and one scalar are required. The [16-pattern taxonomy](../milestones/03-Study-Design.md#taxonomy-keep-all-16-combinations-available) is not a set of supervised classes or independent explanation scores; later exclusions need defensible scoped arguments/evidence.

Process complete timestamp groups in order, each scored before its genuine updates. Larger batches do not allow stale batch-start memory or simultaneous-event exposure. Warmup supplies history, not contrast targets or incident labels.

## Step 3 — Isolate the extra objective with controls

| Comparison | Required matching and interpretation |
|---|---|
| Reference, λ=0 | Same architecture, features, contexts/fusion/head and population as proposed; both relations are inputs. Event loss only. |
| Proposed, λ>0 | Add cross loss; no extra architecture/information advantage. |
| Same-relation auxiliary | Replace same history, keep event/other history fixed. Same targets eligible for both samplers, weight, positive/negative structure, contrast count, capacity, steps and tuning. Event training retains all targets. Broader-eligibility proposed fits are separately reported. |
| Shuffled training | Causal matched donor reassignment on every other-history training path; genuine event/same history and persistent state unchanged. Match architecture, losses, auxiliary eligibility/counts. Evaluate on genuine histories. |
| Inference disruption | Fixed seeded causal other-history reassignment of a trained proposed checkpoint, no retraining/state changes. Report separately as sensitivity, not causation/detection proof. |

Matching contrast counts does not ensure equal difficulty: log donor acceptance and discrimination diagnostics. An extra task can add supervision without parameters. Improvements over controls support this setting's hypothesis, not global novelty.

The classical comparisons use the same splits/observed targets:

| Model | Methodology | Purpose and permitted inputs |
| :--- | :--- | :--- |
| **EdgeBank** | Memory heuristic | Memorizes user/computer pairs across both streams. Record infinite/windowed memory choice. The endpoint-only baseline does not use action, role or semantic relation context. |
| **MIDAS-R** | Streaming sketch | Uses endpoints and time from both streams to test burst detection without semantic relation modeling. Record tick width, decay and sketch settings. |
| **Isolation Forest** | Flat tabular ML | Uses action, calendar features, role, department, causal counts and elapsed times from both relation histories, and availability masks. Fit on training only. |
| **Reference CTDG: lambda = 0** | Same-history temporal graph | Same architecture and both histories as the proposed model; trains only with `L_event`. |
| **Proposed CTDG: lambda > 0** | Cross-relation temporal graph | Same architecture, with the additional `L_cross` objective. |

Match graph history limits and corresponding tabular windows, and disclose intentionally reduced heuristic inputs. All methods replay eligible observations, including incident-associated ones, under the same timestamp rules. Record published-method adaptations (particularly MIDAS-R's update order). Beating Isolation Forest does not establish superiority over every tabular method. The shared tabular/graph summaries are six scoped elapsed values/masks and declared rolling counts; imputation/scaling/category fitting uses training only.

## Step 4 — Select checkpoints without feeding labels to the model

At each epoch reset/replay warmup before chronological training. For every selection candidate: use frozen evaluation-mode parameters/preprocessing in a separate instance; reset; replay warmup + training without optimization; score validation causally; external evaluator joins annotations and returns aggregate metrics. Exact equivalent checkpoint/configuration/prefix caches are allowed; carried history built under changing weights is not.

Use pooled validation AP for settings/early stopping. Validation requires positive and background observations before AP-based selection; otherwise use a declared fixed-schedule mechanics/resource pilot, not undefined selection or label-driven repartitioning. No validation state returns to training. Final test restores the selected checkpoint, resets/replays warmup+training+validation without fitting, then scores test after choices freeze. No validation refit.

Incident labels and memberships remain evaluator-only. Generated training targets are different labels. This is self-supervised training with label-informed selection; neither entirely label-free development nor guaranteed-benign training.

## Step 5 — Measure ranking over the complete split

**Average Precision (AP)** is primary. At each distinct score threshold j, precision P_j is selected matches/selected events and recall R_j is selected matches/all matches. Starting recall is zero:

```math
 \mathrm{AP}=\sum_j(R_j-R_{j-1})P_j.
```

For two positives at ranks 1 and 3 with distinct scores, AP=½×1+½×⅔≈0.833. Compute complete-split AP, never an average of batch APs. It depends on prevalence and is not exclusively a top-alert measure. Report pooled/per-relation AP and supporting **AUROC**, which summarizes positive/background ordering, with counts/prevalence. Full-collection prevalence is about 0.125%; measure each split separately.

Equal scores remain tied for ranking metrics, regardless of event order. No positives makes AP undefined; AUROC needs both classes. Save null/reason. Report each seed separately; do not average raw scores into an unplanned ensemble. Later calibration would require validation-only selection and freezing before test. Published graph/day/event metrics are not interchangeable; high AUROC can coexist with poor review yield. F1/TPR/FPR depend on thresholds/errors, not an automatic inflation from true negatives.

<a id="daily-review-budget"></a>

## Step 6 — Measure one shared daily review budget

Use K=50 per source-calendar day across both relations. With n_d events, select k_d=min(K,n_d), ordered by descending score then ascending event_idx. This is retrospective end-of-day review, not immediate alert release.

Deterministic selection is primary for daily/incident metrics and applicable bootstrap. Chronological ties can favor earlier events; uniform random-tie expectation is a separately labeled supporting sensitivity, not a replacement selected set. Its formula and exact primary aggregations are below.

Let a_d be selected matches and p_d all matches that day. Precision=a_d/k_d measures useful selections; recall=a_d/p_d measures recovered matches. Example: 5 selected matches out of 50 selections and 20 total matches gives 0.10 precision and 0.25 recall. Nonempty no-positive days give zero precision, undefined recall and k_d apparent false alerts; empty days have neither metric. Unmatched selections are not independently verified false positives.

Macro precision averages days with selections; macro recall averages positive days and reports their count. Micro precision/recall pool corresponding numerators/denominators; zero denominators mean null/reason. Report daily selected/unmatched counts. Relation-specific review uses shares of this same selected set, not another budget, while relation ranking metrics have their own rankings.

**Incident coverage:** count represented incident instances selected at least once / all instances represented by scored matches in the split. Preserve multiple memberships, report excluded incidents/split overlap, distinguish scenario templates and event recall; no full campaign reconstruction claim. Keep incident coverage descriptive.

<details>
<summary>Exact daily aggregations and random-tie expectation</summary>

The primary pooled formulas are:

```math
 \mathrm{MicroPrecision@K}=\frac{\sum_da_d}{\sum_dk_d},\qquad
 \mathrm{MicroRecall@K}=\frac{\sum_da_d}{\sum_dp_d}.
```

For random-tie sensitivity, n_>/p_> count events/matches above the cutoff, n_=/p_= those tied at it. Fill k_d−n_> slots uniformly without replacement:

```math
E[a_d]=p_{>}+(k_d-n_{>})\frac{p_{=}}{n_{=}}.

```

Example: 1 match above cutoff, 2 remaining slots among 4 tied events with 2 matches gives expected yield 1+2×2/4=2. This expectation need not equal the actual deterministic selected matches.

</details>


## Step 7 — Compare fairly and quantify limits

Predeclare equal validation-scored trial budgets, equal per-trial compute caps on the same hardware, search spaces and stopping rules. Select on pooled AP; log actual compute/failures and unused heuristic budget. Match graph capacity, steps and auxiliary counts. Use three recorded seeds for stochastic/neural methods, reporting individual values, mean/sample SD; identify deterministic methods. Seed spread is preliminary stability evidence, not a confidence interval.

**Paired moving-block bootstrap:** resample saved consecutive calendar-day blocks for both models using identical draws/seeds. Use 2,000 replicates, seven-day primary blocks, one-/fourteen-day sensitivities and 95% percentile intervals. Draw with replacement to original duration, truncating the last block; retain repeated day occurrences separately. Recompute pooled AP/AUROC rather than averaging block metrics. Within a replicate average paired seed differences. Daily metrics use deterministic selections; expected-tie analyses stay separate.

Retain no-positive blocks/undefined replicates without redraw and flag intervals unreliable below 95% valid. Record duration/available blocks. This conditions on trained models/predictions; it does not rerun history/training or capture all training uncertainty. Sparse positives, short streams, drift and long incidents limit interpretation. Incident coverage stays descriptive. A positive AP difference with interval above zero supports this setting; useful yield/cost remains a separate judgment.

**Cost:** record optimization/epoch, warmup/replay, validation and total training/tuning separately. Inference ms/1,000 events includes retrieval/features/transfers/scoring/state updates with accelerator synchronization. Report loading/checkpoint loading, replay, metrics and serialization separately. Record environment/precision/batches/whole-group handling and peak process RAM plus allocated/reserved GPU memory in decimal MB. Do not relax causality for speed or call amortized throughput per-event latency.

**Validity:** every target needs a finite score or saved failure/reason. Missing/nonfinite/failed targets invalidate primary comparisons rather than being dropped. This protocol establishes requirements, not a leakage-free implementation. The historical M4 obligation was to repair expected-tie-primary evaluation; [M4](../milestones/04-Pipeline-and-Baselines.md) now records that completed repair. No protocol choice is reopened here.

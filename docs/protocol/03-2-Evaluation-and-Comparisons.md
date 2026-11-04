# 03.2 — Supervision, Comparisons, and Evaluation Protocol

**Status:** Protocol decisions agreed by project owner
**Updated:** 4 November 2026

**Goal:** Define the self-supervised training objectives, comparison controls, anomaly score and evaluation protocol.

**Based on:** [Main Hypothesis](../research/01-2-Main-Hypothesis.md), [Paper Review](../research/01-1-Paper-Review.md), [Data Feasibility](../data/02-Data-Feasibility.md), and [Task and Splits](03-1-Task-and-Splits.md).

---

Read [03-Main.md](03-Main.md) first for the complete milestone protocol; this file supplies training and evaluation detail.

## 1. Self-Supervised Training Objectives

Following 3.1, train using generated contrasts on **unlabeled observed traffic**, which may contain incident-associated events. Observed examples are positive examples for the training task, not guaranteed benign events. Generated mismatches are artificial contrasts, not verified attacks.

Use CERT r5.2 session and device events:

- `SESSION_EVENT`: Logon / Logoff.
- `DEVICE_EVENT`: Connect / Disconnect.

Incident annotations must not select training examples or a supposedly clean training period.

### Same-Relation Link Contrast (L_event)

This is the baseline objective. Contrast observed events with artificial perturbations of their destination, timestamp or action while preserving valid node types and relation/action combinations.

Both relation families remain available as history. “Same-relation” describes the event corruption, not a restriction to one input stream.

**Example:** Observe User A → PC-1, `DEVICE_EVENT`, Connect, at 09:00. A destination corruption substitutes an eligible PC-99. An action corruption substitutes Disconnect while retaining the other fields.

These contrasts may accidentally be plausible and do not guarantee a pure structural, temporal or contextual anomaly. Their usefulness must be evaluated on observed events.

### Cross-Relation Context Mismatch (L_cross)

This is the proposed additional objective; novelty remains provisional.

Hold the target event and its same-relation context fixed, and replace only its other-relation context with a plausible mismatched context.

**Example:** For a Connect event, retain the device-history context but substitute session-history context from another eligible user/computer pair.

Match history availability and approximate activity volume. Apply consistent entity remapping and preserve temporal order. Donor identity, missingness and volume must not provide trivial shortcuts.

This objective must test more than whether a previous Logon exists: Milestone 02 found strictly earlier session activity for every device event and a latest Logon before all labeled device events.

### Separately accessible relation contexts

The architecture must expose separately constructed same-relation and other-relation context representations before combining them for scoring.

A context substitution must not change the target event, its same-relation representation or persistent observed history. A single memory that has already irreversibly mixed both streams is insufficient for this controlled substitution.

Use relation-separated historical states or an equivalent history encoder that satisfies this requirement. The reference and proposed CTDG models must use the same context construction and fusion architecture.

The particular encoder, representation dimensions, lookback and sampling limits are implementation settings to be recorded before experiments; they are not established dataset findings.

### Objective and anomaly score

Let the observed event be:

<!-- LaTeX source:
e=(u,v,t,r,x).
-->
<img src="math/equation-423a0e085001.svg" alt="Equation: e=(u,v,t,r,x).">

Here `u` and `v` are source and destination; in the initial CERT graph they are a user and computer, stored separately as `src_id` and `dst_id`. Its permitted historical context is:

<!-- LaTeX source:
H=
\left(
\mathcal{H}_{r}^{\lt t},
\mathcal{H}_{\neq r}^{\lt t}
\right).
-->
<img src="math/equation-551ebaeb12ba.svg" alt="Equation: H= \left( \mathcal{H}_{r}^{\lt t}, \mathcal{H}_{\neq r}^{\lt t} \right).">

Use one shared scalar normality head:

<!-- LaTeX source:
p_\theta(e\mid H)\in(0,1).
-->
<img src="math/equation-27dcf59ddb6a.svg" alt="Equation: p_\theta(e\mid H)\in(0,1).">

It measures compatibility under the observed-versus-generated training task. It is not a calibrated probability that an event is benign.

For an observed event and its $m$ valid event corruptions:

<!-- LaTeX source:
\ell_{\mathrm{event}}(e)
=
-\log p_\theta(e\mid H)
-
\frac{1}{m}
\sum_{j=1}^{m}
\log\left[
1-p_\theta(\widetilde{e}_j\mid H_j)
\right].
-->
<img src="math/equation-6170bcea55ff.svg" alt="Equation: \ell_{\mathrm{event}}(e) = -\log p_\theta(e\mid H) - \frac{1}{m} \sum_{j=1}^{m} \log\left[ 1-p_\theta(\widetilde{e}_j\mid H_j) \right].">

Here, $H_j$ contains only history permitted for the corrupted event. Recompute features affected by the corruption.

For an eligible observed pairing and its $q$ other-relation mismatches:

<!-- LaTeX source:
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
-->
<img src="math/equation-fe2d8490c026.svg" alt="Equation: \ell_{\mathrm{cross}}(e) = -\log p_\theta(e\mid H) - \frac{1}{q} \sum_{j=1}^{q} \log\left[ 1-p_\theta\left( e\mid \mathcal{H}_{r}^{\lt t}, \widetilde{\mathcal{H}}_{\neq r,j}^{\lt t} \right) \right].">

Average each loss over its eligible target events and optimize:

<!-- LaTeX source:
L
=
L_{\mathrm{event}}
+
\lambda L_{\mathrm{cross}}.
-->
<img src="math/equation-2abee54bd3f5.svg" alt="Equation: L = L_{\mathrm{event}} + \lambda L_{\mathrm{cross}}.">

The repeated observed-example term is intentional: the auxiliary objective adds both observed-pair and mismatched-pair supervision. Match this structure in the auxiliary controls.

If no eligible cross-relation contrasts exist in a training unit, its cross loss is zero. Record eligible-event and failed-sampling counts.

For every observed evaluation event, use:

<!-- LaTeX source:
s_e
=
1-p_\theta\left(
e\mid
\mathcal{H}_{r}^{\lt t},
\mathcal{H}_{\neq r}^{\lt t}
\right).
-->
<img src="math/equation-0d2cab790137.svg" alt="Equation: s_e = 1-p_\theta\left( e\mid \mathcal{H}_{r}^{\lt t}, \mathcal{H}_{\neq r}^{\lt t} \right).">

**Higher means more anomalous.**

The two training losses do not define four independently interpretable scores. The [full 16-combination taxonomy](03-Main.md#taxonomy-keep-all-16-combinations-available) retains every subset of S/T/C/R, including the empty subset. It neither assumes independence nor establishes that every combination occurs or can be distinguished. These are not supervised classes. Later exclusions require a defensible argument or evidence, with assumptions and scope recorded. Four-component decomposition is not required by this protocol.

### Causal sampling and temporal batching

Donor events must come from permitted training/warmup history and have timestamps strictly before the target's scoring time. Donor entities must already be available by that time. Do not inspect later activity, validation/test data or incident annotations when constructing training contrasts.

Warmup events provide history but are not training targets. Incident labels never enter warmup state, and no contrast-training objective is applied to warmup. Separately stored audit annotations do not make warmup supervised or guaranteed benign.

For a corrupted timestamp $\widetilde{t}$:

- Keep it within the training target interval and no later than the original timestamp.
- Retrieve or rebuild historical state strictly before $\widetilde{t}$.
- Recompute calendar and elapsed-time features.
- Do not reuse target-time memory containing events after $\widetilde{t}$.

Synthetic examples never update persistent observed history.

Larger batches are containers for timestamp groups. Process groups chronologically:

1. Score all events at timestamp $t$ using history strictly before $t$.
2. Commit the group's observed updates in 3.1's fixed order.
3. Process the next timestamp group.

Never split an equal-timestamp group. Any optimized implementation must match this sequential reference. Stale batch-start memory is not automatically future leakage, but does not match the agreed reference behavior.

### Missing histories

Define the context scope—user, computer or user/computer pair—in the configuration and match it across CTDG variants.

Represent empty histories using an availability mask and a defined empty-history state. Every observed target still receives a score through the same normality head. Do not add a fixed anomaly penalty for absent other-relation history.

Skip `L_cross` when the genuine other-relation context is empty or no valid availability-matched donor exists. Continue `L_event` training for those targets.

Report event counts and detection performance separately by other-history availability. Do not remove events lacking history from the primary population.

## 2. Detailed Ablation Control Strategy

The primary question is whether explicit cross-relation training improves detection beyond the same architecture with the same eligible histories.

### Same-history reference: lambda = 0

Use the same encoder, relation contexts, fusion architecture, scalar head, features and scored population as the proposed model. Train with `L_event` only.

This reference already receives both relation histories. It is not restricted to the target's own stream.

### Same-relation corruption control

Replace the auxiliary other-relation mismatch objective with an auxiliary same-relation history mismatch objective.

For example, keep a Connect event and its session context fixed while substituting its device context.

For the direct auxiliary-control comparison, restrict both the proposed model's auxiliary loss and this control's auxiliary loss to the same target events for which both samplers can produce valid contrasts. Continue `L_event` on the full training target population.

Match auxiliary weight, positive/negative loss structure, contrast count, architecture, training steps and tuning effort. Any additional proposed-model run using its larger eligible population must be reported separately.

Match donor availability and approximate volume. Equal negative difficulty cannot be guaranteed; report donor acceptance rates and contrast discrimination diagnostics.

### Shuffled-training control

Train a matched variant with event–other-history alignment disrupted by causal, availability/volume-matched donor reassignment.

Apply this reassignment consistently wherever other-relation context is supplied during training. Keep observed target events and their same-relation contexts unchanged. Never insert reassigned histories into persistent observed state.

Use the same architecture, loss structure, auxiliary target eligibility and contrast counts as the matched proposed-model run.

**Evaluate this trained control on the original observed histories**, using the same validation/test inputs as the other models. This separates the training intervention from an inference-time disruption.

### Inference-only disruption diagnostic

Separately, take the trained proposed model and disrupt only its other-relation context during evaluation using a fixed seeded causal reassignment rule.

Do not retrain the model or modify observed history. Use only donors available before each target timestamp.

Report score changes and any detection changes as diagnostics, separately from the primary comparison. They measure sensitivity to context disruption, not an independent proof of detection quality.

### Interpretation

An added loss does not necessarily add parameters. Improvements can arise from extra supervision, optimization or generic regularization.

Consistent gains over matched controls support the hypothesis in the tested setting. They do not constitute mathematical proof, establish causation or prove novelty.

## 3. Distinguishing Label Utility

### Generated contrast targets

Observed/generated binary targets supervise the self-supervised objectives. They are separate from CERT incident annotations.

Synthetic diagnostics must not be mixed into the primary observed-event evaluation population.

### Observed CERT annotations

Answer-key matches identify incident-associated observations, including preparation. They do not establish that every matched action is intrinsically malicious.

Unmatched events are unlabeled background, treated as negative under the evaluation convention.

Keep labels and incident/scenario memberships in evaluator-only annotations keyed to event identity. They must not enter model-facing features, historical states, training losses or contrast selection.

### Validation and model selection

The model emits validation scores. A separate evaluator joins validation annotations and returns aggregate metrics to the experiment controller.

Use pooled validation AP for hyperparameter selection and early stopping. The detector receives no per-event incident labels.

This is label-informed model selection of a self-supervised detector, not entirely label-free development. Test annotations remain isolated until final evaluation.

Before AP-based selection, verify that validation contains positive observations and background observations. Do not move split boundaries using labels to obtain a favorable population.

If validation lacks either class, treat the run as a pipeline/resource pilot rather than evidence for model selection or detection benefit. Use a predeclared fixed training schedule for that pilot and report the label limitation. Expand development under the predefined chronological protocol before making detection claims.

### Memory and checkpoints

At each training epoch, reset dynamic state and replay warmup before chronological training.

For **every checkpoint used in early stopping or model selection**:

1. Freeze parameters and switch to evaluation mode.
2. Reset dynamic state.
3. Replay warmup and training history without optimization.
4. Score validation chronologically, updating history only after scoring.
5. Let the external evaluator compute validation metrics.

Do not use carried training memory as the primary validation state: it was constructed while parameters changed.

An exact cached state may replace replay only when it matches the checkpoint, preprocessing, history configuration and replay prefix.

Never carry validation state into another training epoch.

For final testing, restore the selected checkpoint, reset state, replay warmup + training + validation without optimization, and then score test chronologically. No final training on validation is included in this protocol.

## 4. Baseline Comparison Matrix

All models use the same chronological splits and observed-event evaluation population.

| Model | Methodology | Purpose and permitted inputs |
| :--- | :--- | :--- |
| **EdgeBank** | Memory heuristic | Memorizes user/computer pairs across both streams. Record infinite/windowed memory choice. The endpoint-only baseline does not use action, role or semantic relation context. |
| **MIDAS-R** | Streaming sketch | Uses endpoints and time from both streams to test burst detection without semantic relation modeling. Record tick width, decay and sketch settings. |
| **Isolation Forest** | Flat tabular ML | Uses action, calendar features, role, department, causal counts and elapsed times from both relation histories, and availability masks. Fit on training only. |
| **Reference CTDG: lambda = 0** | Same-history temporal graph | Same architecture and both histories as the proposed model; trains only with `L_event`. |
| **Proposed CTDG: lambda > 0** | Cross-relation temporal graph | Same architecture, with the additional `L_cross` objective. |

The auxiliary controls in Section 2 are additional comparison runs.

### History fairness

All methods replay the same warmup and eligible preceding observed events, retain incident-associated events in history, and obey score-before-update and equal-timestamp rules.

Match CTDG history limits and corresponding tabular summary windows. EdgeBank and MIDAS-R deliberately retain less information; equal eligible event access does not imply identical representations.

Document adaptations of published methods, including MIDAS-R's count-update order under our strict prior-history policy. Do not silently describe an adapted baseline as an exact reproduction.

A win over Isolation Forest supports comparison with that tested baseline; it does not prove graph methods superior to all tabular methods.

### Shared elapsed-time features

Use named user-, computer-, and user/computer-pair elapsed times for each relation family.

Each feature measures seconds since the most recent observed event in its scope with timestamp strictly before the target time.

If no such event exists, retain a missing value and availability mask. Zero may be a numerical placeholder only when accompanied by that mask.

Equal-timestamp events cannot become one another's previous event. Record rolling-count window widths. Fit imputation, scaling and categorical preprocessing on training only.

These summaries are available to both CTDGs and Isolation Forest.

## 5. Primary Metrics Selection

Prior methods use different evaluation units and metrics. MIDAS and GADY report AUROC/AP; AGDiff reports graph-level AUROC/F1; FusionITD reports AUROC/TPR/FPR; ExpGraph reports detection AUROC and explanation fidelity. Their headline results are not one directly comparable ranking.

Our full selected stream has approximately 0.125% incident-associated observations. Actual validation/test prevalence must be measured separately.

### Primary metric: Average Precision

Use pooled event-level **Average Precision (AP)** as the primary ranking metric.

AP sums precision values weighted by recall increments across score thresholds. It is sensitive to prevalence and does not specifically measure only the top alerts.

Compute AP over the complete scored split, not an average of batch APs.

### Supporting metrics

Report AUROC, pooled and separately by relation, with event counts and label prevalence.

High AUROC can coexist with low precision and excessive review workload. F1 and TPR/FPR are not automatically inflated by true negatives; their usefulness depends on thresholds and the errors they summarize.

AP is undefined with no positive labels. AUROC requires both classes. Record undefined metrics as null with a reason.

### Score aggregation and ties

Compute metrics separately for each model and seed from one scalar score per observed event. Do not average seed predictions into an ensemble for the primary results.

Use the shared normality head across relations. Any later calibration must be selected without test access and frozen before final evaluation.

For AP/AUROC, equal scores remain tied at a shared threshold. Do not break these ties using labels or event ordering.

## 6. Operational Triage Constraints

### Daily review budget

Use a primary budget of $K=50$ events per source-calendar day, shared across both relation families.

On day $d$, with $n_d$ scored events, select:

<!-- LaTeX source:
k_d=\min(K,n_d).
-->
<img src="math/equation-30b4e969dc0b.svg" alt="Equation: k_d=\min(K,n_d).">

Rank by descending anomaly score. Break ties by ascending `event_idx`, derived from 3.1's deterministic order.

**Deterministic selection is primary**, including daily event metrics, incident coverage and their applicable daily-metric bootstrap comparisons. This gives one reproducible selected event set. With many tied scores, the chronological tie-breaker can favor earlier events; report expected random-tie yield separately as a sensitivity check, never as a replacement for the primary selection.

For that supporting check, let `n_>`/`p_>` count events/positives strictly above the cutoff and `n_=`/`p_=` those tied at it. Uniform random selection within the tie gives:

<!-- LaTeX source:
E[a_d]=p_{>}+(k_d-n_{>})\frac{p_{=}}{n_{=}}.
-->
<img src="math/equation-b0c2aac2fb4e.svg" alt="Equation: E[a_d]=p_{&gt;}+(k_d-n_{&gt;})\frac{p_{=}}{n_{=}}.">

This is expected yield, not an actual selected alert set. AP/AUROC continue to keep equal scores tied at shared thresholds.

Do not give each relation a separate additional budget. This is retrospective end-of-day triage, not an immediate online alert-selection policy.

### Event-level metrics

Let $a_d$ be selected answer-key matches and $p_d$ all answer-key matches among that day's scored events.

<!-- LaTeX source:
\mathrm{Precision@K}_d
=
\frac{a_d}{k_d},
\qquad k_d>0.
-->
<img src="math/equation-5718238b2f23.svg" alt="Equation: \mathrm{Precision@K}_d = \frac{a_d}{k_d}, \qquad k_d&gt;0.">

<!-- LaTeX source:
\mathrm{Recall@K}_d
=
\frac{a_d}{p_d},
\qquad p_d>0.
-->
<img src="math/equation-0db0e592e3ae.svg" alt="Equation: \mathrm{Recall@K}_d = \frac{a_d}{p_d}, \qquad p_d&gt;0.">

On a day with selected alerts but no positives, precision is **zero** and recall is undefined. A day with no scored events has neither metric defined.

Report:

- Macro precision over all days with selected events.
- Macro recall over days containing positives, with the day count.
- Micro precision and recall:

<!-- LaTeX source:
\mathrm{MicroPrecision@K}
=
\frac{\sum_d a_d}{\sum_d k_d}.
-->
<img src="math/equation-24bf74646726.svg" alt="Equation: \mathrm{MicroPrecision@K} = \frac{\sum_d a_d}{\sum_d k_d}.">

<!-- LaTeX source:
\mathrm{MicroRecall@K}
=
\frac{\sum_d a_d}{\sum_d p_d}.
-->
<img src="math/equation-498fd8c98b25.svg" alt="Equation: \mathrm{MicroRecall@K} = \frac{\sum_d a_d}{\sum_d p_d}.">

Use null with a reason when a denominator is zero.

Report selected unmatched-background events on no-positive days. These are apparent false alerts under the answer-key convention, not independently verified false positives.

### Incident-level coverage

Separately report the fraction of incident instances represented by at least one scored positive event in the split that have at least one such event selected under the daily budget.

Count each incident once and preserve multiple memberships. Report the limitation that incidents without observable positive events in the split are outside this denominator.

Incident coverage differs from event recall and does not imply full campaign reconstruction. Report incident overlap across training, validation and test.

By-relation AP/AUROC use separate rankings. By-relation triage results describe selections from the shared daily budget, with explicit denominators.

### Computational measurements

Record:

- **Training time:** Optimization seconds per epoch, with warmup, checkpoint replay, validation and total tuning time reported separately. Mark training not applicable for non-learning heuristics.
- **Inference processing time:** Milliseconds per 1,000 events for the complete causal scoring pass, including history retrieval, feature transforms, transfers, scoring and observed-state updates. Synchronize accelerator work before and after timing.
- **Excluded costs:** Report initial loading, checkpoint loading, prefix replay, metrics and output serialization separately.
- **Memory:** Peak process resident RAM and accelerator allocated/reserved memory separately for training and scoring, in decimal MB.
- **Environment:** Hardware, software, batch configuration, timestamp-group handling and measurement method.

Milliseconds per 1,000 events measures amortized processing cost, not individual response latency. Measure latency separately before making real-time response claims.

Do not relax temporal semantics to improve benchmark speed.

### Prediction failures

Require one finite score per evaluation target. Keep failed events in prediction artifacts with their failure reasons.

Runs with incomplete or nonfinite scores are invalid for primary comparison. Report failures rather than silently excluding events.

## 7. Budget Parity & Stability Validation

### Tuning fairness

Before comparison runs, record:

- Maximum validation-scored hyperparameter trials per model/control.
- Equal compute caps per trial on the same hardware.
- Search spaces and early-stopping rules.
- Pooled validation AP as the selection metric.

Use the same trial budget across model variants. Heuristics may have fewer meaningful configurations; report unused budget rather than creating redundant trials.

Record actual compute and unsuccessful trials. Match CTDG capacity, training steps and auxiliary contrast counts where applicable.

### Random seeds

Use three recorded seeds across neural variants and stochastic baselines where relevant.

Report individual results, mean and sample standard deviation. Identify deterministic methods.

Three seeds provide preliminary stability evidence, not strong statistical proof.

### Temporal uncertainty

Daily-metric bootstrap comparisons must use the primary deterministic selections. Bootstrap results based on expected random-tie yield are separate supporting analyses and must be labeled accordingly. Incident coverage remains descriptive.

For final paired model comparisons, use:

- 2,000 paired moving-block bootstrap replicates.
- Seven source-calendar days as the primary block length.
- 95% percentile intervals for metric differences.
- One-day and fourteen-day block lengths as predeclared sensitivity checks.

Sample consecutive day blocks with replacement until the original evaluation duration is reached, truncating the final block if needed. Use the same sampled blocks across models and seeds.

Retain all events, labels and scores. For daily metrics, treat repeated day occurrences as separate sampled days. Recompute pooled AP/AUROC rather than averaging block metrics.

Within each replicate, average paired metric differences across the three seeds. Report seed variation separately.

This conditions on fitted models and resamples saved predictions; it does not rerun memory or capture all training uncertainty.

Retain no-positive blocks. Mark undefined replicates and report their counts; do not redraw until favorable. If fewer than 95% of replicates are valid, flag the interval as unreliable.

Report evaluation duration and available blocks. Sparse positives, short streams, drift and incidents spanning blocks limit interpretation. Keep incident-level coverage descriptive rather than applying this day-block interval directly to incidents.

A positive AP difference with an interval above zero supports a gain in the tested setting. Assess practical value through daily review yield and resource costs as well.

---


Protocol completion and experimental validation are separate. Actual split counts, implementation checks and measured detection performance must come from the pipeline; no experiment or leakage-free implementation is claimed by this document.

**M4 integration obligation:** The existing evaluator makes expected random-tie yield primary. Align its primary daily/incident outputs and daily-metric bootstrap with this deterministic protocol; retain expected-tie results as supporting checks. This documents required implementation work, not an executed fix.

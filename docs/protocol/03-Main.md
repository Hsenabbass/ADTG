# Milestone 3 — Main study protocol

**Status:** Protocol decisions agreed by the project owner on 4 November 2026. Implementation and experimental verification remain separate.

## Goal and additions

**Research question:** Does explicitly learning dependencies between relation types improve event-level anomaly detection, alongside structural, temporal and contextual information?

M1 supplied the [provisional hypothesis](../research/01-2-Main-Hypothesis.md). M2 [selected and verified CERT r5.2](../data/02-Data-Feasibility.md), initially using session and removable-device events. M2 established feasibility; its compact storage example was not the final experiment dataset.

**M3 adds the experimental rules:** which events receive scores, which information is available, how training and testing are separated, what comparisons isolate our contribution, how results are measured, and how implementations exchange data.

The proposed addition to the model is an **event–other-history compatibility objective**. For example, does a device Connect fit the preceding session activity? The main comparison gives both models the same information and changes whether this extra objective is used. Existing methods can already learn across relations; our mechanism's novelty and benefit remain unverified.

**Read this document first:** it is the self-contained M3 protocol. [Task and Splits](03-1-Task-and-Splits.md), [Evaluation and Comparisons](03-2-Evaluation-and-Comparisons.md) and [Interface Specification](03-3-Interface-Spec.md) retain supporting detail and follow the same decisions. Approval of the design does not establish novelty, correct implementation or detection benefit.

## 1. What we score

**Decision:** Score individual observed actions from both selected streams.

| Relation | Source | Actions | Full-collection events | Matched incident observations |
| --- | --- | --- | ---: | ---: |
| `SESSION_EVENT` | `logon.csv` | Logon / Logoff | 1,810,070 | 848 |
| `DEVICE_EVENT` | `device.csv` | Connect / Disconnect | 836,984 | 2,452 |
| **Total** | Both | Four actions | **2,647,054** | **3,300** |

These M2 counts cover the whole collection, not particular splits. The streams represent 97 of 99 incident instances, across four scenario templates. They contain 2,000 users and 2,004 computers; only 447 users have device events. Ordinary activity and incidents are synthetic.

Use a directed temporal graph: **user → computer**. Users and computers have separate node types/namespaces. Repeated actions remain separate events. Score Logoff and Disconnect as well as Logon and Connect, including events involving newly encountered nodes. Keep background events in evaluation rather than creating an artificially balanced dataset.

### What the labels mean

Identify an event by **`(relation_id, raw_id)`**. Match the answer key using source stream and raw ID, then verify timestamp, user and computer. Preserve incident-instance and scenario-template memberships separately. One event may have several memberships but receives only one score.

- A matched event belongs to an incident observation, possibly preparation; it need not be intrinsically malicious.
- An unmatched event is background under the answer-key convention, not independently proven benign.
- Do not label every event by an insider or every event within an incident interval as an attack.
- Training and later history may contain incidents. Do not use labels to select a supposedly clean training period or remove suspicious history.

### Taxonomy: keep all 16 combinations available

**Decision:** Describe anomalies using four dimensions. Keep every combination available until we have a defensible reason to exclude one.

| Dimension | Meaning | Example to investigate |
| --- | --- | --- |
| Structural (`S`) | An unusual endpoint pairing or neighborhood pattern relative to earlier activity. | A user accesses an unexpected computer. |
| Temporal (`T`) | Unusual timing, frequency or elapsed time. | An otherwise familiar action occurs at an unexpected time. |
| Contextual (`C`) | Unusual action or attribute compatibility, given the entities and relevant context. | An action is unusual for the available role/context. |
| Cross-relation (`R`) | Unusual alignment between an event and earlier activity of another relation. | A device action does not fit preceding session behavior. |

Four flagged/unflagged dimensions give:

<!-- LaTeX source:
2^4=16\text{ combinations: one empty combination and 15 nonempty combinations.}
-->
<img src="math/equation-da969ffec774.svg" alt="Equation: 2^4=16\text{ combinations: one empty combination and 15 nonempty combinations.}">

| Number of dimensions flagged | Combinations |
| --- | --- |
| None | `∅` |
| One | `S`, `T`, `C`, `R` |
| Two | `ST`, `SC`, `SR`, `TC`, `TR`, `CR` |
| Three | `STC`, `STR`, `SCR`, `TCR` |
| Four | `STCR` |

**Why all 16?** The previous 11-group selection inherited exclusions based on structural abnormality implying contextual abnormality. We have not established that implication for CERT. An unusual user–computer pairing can still have familiar timing, action and attributes. We therefore keep `S`, `ST`, `SR` and `STR`, as well as the empty combination, instead of excluding them without justification.

This is a framework for investigation, not proof that the dimensions are independent, all combinations occur, or all can be reliably distinguished. Cross-relation abnormality may overlap with contextual abnormality. `∅` means none of these dimensions is flagged under the chosen definitions; it does not mean proven benign. CERT's incident labels do not identify these combinations.

**Later we will examine whether a defensible argument or evidence supports excluding combinations.** Any exclusion must state the definitions, assumptions, reasoning or controlled evidence, and its scope. Convenience or absence from a small sample is insufficient. M5 should operationalize probes and check that intended changes preserve the other properties as far as possible; M6 should evaluate observed-event detection separately. Response to artificial probes alone does not validate a category or prove detection quality.

The detector still returns one anomaly score. This taxonomy requires neither 16 output classes nor four independently interpretable score components.

## 2. What the model receives

Represent each event as:

<!-- LaTeX source:
e=(u,v,t,r,x).
-->
<img src="math/equation-423a0e085001.svg" alt="Equation: e=(u,v,t,r,x).">

In general, `u` and `v` are source and destination nodes. In this CERT mapping, `u` is a user (`src_id`) and `v` is a computer (`dst_id`); `t` is the timestamp, `r` the relation, and `x` the allowed current attributes. This graph direction describes an interaction, not necessarily physical network traffic. Keep both endpoints separate so shared computers, repeated pairs and neighborhoods remain available for structural learning. A pair-level feature may supplement these endpoints but does not replace them.

**Decision:** Use the current action, source-calendar time, role/department from the December 2009 directory, and strictly earlier graph activity. This can describe usual computers and neighborhoods (structure), timing and frequency (time), attributes (context), and compatibility with another relation (cross-relation information).

Exclude later directory snapshots, psychometric data and decoy metadata from the initial study. Preserve missing context. Exclude `file_tree`: M2 found that it embeds user identity and stays unchanged per device user. It does not identify a physical USB drive, so do not create USB nodes from it.

Node IDs identify entities; their spelling or numeric order must not become predictive features. New entities receive a defined initial state without access to their later behavior. Preserve source calendar times: their timezone is unknown. Assuming fields are available when an event is observed is a replay assumption, not a verified statement about collection delays.

### Six elapsed-time features

For each relation, measure seconds since the latest earlier event for the user, computer and user–computer pair:

| Scope | Session feature | Device feature |
| --- | --- | --- |
| User | `elapsed_user_session_seconds` | `elapsed_user_device_seconds` |
| Computer | `elapsed_computer_session_seconds` | `elapsed_computer_device_seconds` |
| Pair | `elapsed_pair_session_seconds` | `elapsed_pair_device_seconds` |

For scope `a` and relation `r`:

<!-- LaTeX source:
\Delta t_{a,r}=t-\max\{t' : t'\lt t,\ e'\text{ belongs to scope }a\text{ and relation }r\}.
-->
<img src="math/equation-630394fcd66b.svg" alt="Equation: \Delta t_{a,r}=t-\max\{t' : t'\lt t,\ e'\text{ belongs to scope }a\text{ and relation }r\}.">

If that set is empty, store a missing value and a false availability mask, such as `has_prior_pair_device`. A zero placeholder is allowed only alongside the mask. Record scopes and windows for count features. Fit scaling, imputation and learned category mappings on training only, with explicit missing/unknown categories.

## 3. Which history is available

Define:

<!-- LaTeX source:
H=\left(\mathcal{H}_r^{\lt t},\mathcal{H}_{\neq r}^{\lt t}\right).
-->
<img src="math/equation-ef236d4cdd4e.svg" alt="Equation: H=\left(\mathcal{H}_r^{\lt t},\mathcal{H}_{\neq r}^{\lt t}\right).">

These are the strictly earlier histories of the current relation and the other relation. They may contain many events and paths. A model may summarize or sample history, but its limits must be recorded and matched to the reference model.

**Decision:** Score before updating history. Sort using:

```text
(timestamp, relation_id, action_id, raw_id)
```

Use `SESSION_EVENT=0`, `DEVICE_EVENT=1`; `Logon=0`, `Logoff=1`, `Connect=2`, `Disconnect=3`. Compare raw IDs lexicographically using a fixed string order. Duplicate event keys, invalid timestamps and invalid relation/action combinations fail validation.

For every timestamp group:

1. Read state built only from timestamps strictly earlier than the group.
2. Score every event in the group and form applicable training losses.
3. Commit observed updates in the fixed order. Optimize parameters only during training, after the group's scores are formed.

A Logon and Connect both stamped 09:00 cannot use one another. An event at 09:01 can use both. The tie-breaker provides reproducibility, not evidence of a real order within the same timestamp.

Batches may contain several timestamp groups; process each group before advancing to the next. Do not score an entire multi-time batch from stale batch-start state. Oversized groups may be scored in chunks against one unchanged earlier state, with updates delayed until the group is complete.

Future events, final session durations, completed-day totals and incident labels are unavailable when scoring. Generated examples never enter observed history. Keep observed incident-associated events in history under the initial protocol.

**Missing history:** Use a defined empty representation and mask. Still score the event, without an automatic anomaly penalty for absent other-relation context. Skip cross-relation training when its original context or an eligible replacement is unavailable; retain event-loss training and evaluation. Report performance and training eligibility by context availability, distinguishing no observed history from history excluded by a lookback limit.

## 4. How data is divided

**Decision:** Use global chronological splits across the combined stream.

| Partition | Purpose |
| --- | --- |
| Warmup | Initialize history; no parameter fitting or training targets. |
| Training | Fit preprocessing and model parameters. |
| Validation | Choose settings and checkpoints using evaluator-returned metrics. |
| Test | Evaluate the frozen final choice. |

Warmup is **2 January 2010 00:00:00 ≤ time < 9 January 2010 00:00:00**. It provides an initial week, not a guarantee of benign activity or sufficient history for every user.

After removing warmup, let `N` be the remaining event count. Set cumulative boundary targets to:

<!-- LaTeX source:
b_1=\lceil0.70N\rceil,\qquad b_2=\lceil0.85N\rceil.
-->
<img src="math/equation-18ce8ac930ef.svg" alt="Equation: b_1=\lceil0.70N\rceil,\qquad b_2=\lceil0.85N\rceil.">

Move each boundary forward to the end of its timestamp group. This gives approximately **70% training / 15% validation / 15% testing by event count**, not days or separate user/relation splits. No timestamp group may cross a boundary, including the warmup boundary. Reject empty partitions and record exact dates and counts.

Before model-guided exploration, version a local split manifest containing input checksums, protocol/order rules, warmup and boundaries, counts and complete event membership. Development loaders exclude test events and test annotations. Schema/checksum verification must not become test-guided feature or model selection.

Fit preprocessing on training only, then freeze it. Updating historical counts or memory during replay is permitted; refitting a scaler or vocabulary on validation/test is not. M2 inspected collection-wide label coverage for dataset selection, so the holdout protects subsequent model selection rather than claiming no prior information exposure. Report users/incidents spanning splits; this evaluates later events in the same environment, not necessarily unseen people or attack families.

### Small development pilot

**Decision:** Fix pilot targets to **[9 January 2010 00:00:00, 9 March 2010 00:00:00)**: two calendar months beginning at warmup's end. Retain every observed user, computer, relation and action in that interval. It must fit wholly within global training. Divide targets approximately 70/30 into pilot training/validation by combined event count, moving the boundary forward to the end of its timestamp group. Reuse the original seven-day warmup and fit pilot preprocessing only on pilot training. Keep original event identities and separate full/pilot preprocessing and manifest namespaces.

The [M4 preparation report](../data/04-1-Canonical-Data-Pipeline.md) records 225,251 pilot training targets and 96,521 pilot validation targets, with **zero incident matches in either**. These are reported preparation results, not detection results. Use this pilot for correctness, learning mechanics and resource checks under a predeclared fixed training schedule. Its validation AP/AUROC are undefined; do not use them for model selection or detection claims. Use the designated full validation partition for later label-informed selection. Do not search annotations for a more favorable pilot. If the interval cannot fit or creates an empty partition on a different preparation, stop and record a timestamp/count-based protocol revision before comparison.

## 5. How training works

**Decision:** Train with observed/generated contrasts instead of CERT incident labels. This is self-supervised fitting. An observed example is a positive for that training task, not guaranteed benign; a generated negative may still be plausible.

Warmup also receives no incident labels and has no contrast-training objective: it builds history only. Its annotations may exist separately for audit. Never assume or select a benign warmup using labels. Validation selection is label-informed even though parameter fitting is self-supervised.

Use one shared compatibility output:

<!-- LaTeX source:
p_\theta(e\mid H)\in(0,1).
-->
<img src="math/equation-27dcf59ddb6a.svg" alt="Equation: p_\theta(e\mid H)\in(0,1).">

`θ` denotes learned parameters. Higher compatibility means the pairing fits the observed-versus-generated task better. It is not a calibrated probability of benign behavior.

### Event loss: change the event

Keep valid node types and relation/action combinations while changing a destination, action or timestamp. For example, replace PC-1 with an eligible PC-99. Both relation histories remain available.

For `m` valid altered events:

<!-- LaTeX source:
\ell_{\mathrm{event}}(e)=
-\log p_\theta(e\mid H)
-\frac{1}{m}\sum_{j=1}^{m}\log\left[1-p_\theta(\widetilde{e}_j\mid H_j)\right].
-->
<img src="math/equation-367f57b9438e.svg" alt="Equation: \ell_{\mathrm{event}}(e)= -\log p_\theta(e\mid H) -\frac{1}{m}\sum_{j=1}^{m}\log\left[1-p_\theta(\widetilde{e}_j\mid H_j)\right].">

The first term rewards compatibility with the observed event. The second penalizes compatibility with altered events `ẽ_j`. Reconstruct allowed history `H_j` and features affected by each change.

### Cross-relation loss: change the other history

Keep the event and its same-relation history fixed. Substitute only other-relation history: for a Connect, keep device context and replace session context.

For `q` eligible replacement histories:

<!-- LaTeX source:
\ell_{\mathrm{cross}}(e)=
-\log p_\theta(e\mid H)
-\frac{1}{q}\sum_{j=1}^{q}\log\left[
1-p_\theta\left(e\mid\mathcal{H}_r^{\lt t},\widetilde{\mathcal{H}}_{\neq r,j}^{\lt t}\right)
\right].
-->
<img src="math/equation-1cc99b1ec023.svg" alt="Equation: \ell_{\mathrm{cross}}(e)= -\log p_\theta(e\mid H) -\frac{1}{q}\sum_{j=1}^{q}\log\left[ 1-p_\theta\left(e\mid\mathcal{H}_r^{\lt t},\widetilde{\mathcal{H}}_{\neq r,j}^{\lt t}\right) \right].">

Average each loss over its eligible target events and minimize:

<!-- LaTeX source:
L=L_{\mathrm{event}}+\lambda L_{\mathrm{cross}}.
-->
<img src="math/equation-5d3eba2eda2e.svg" alt="Equation: L=L_{\mathrm{event}}+\lambda L_{\mathrm{cross}}.">

`λ` controls the extra objective's weight. Its repeated observed-example term is intentional and must be matched in auxiliary controls. If no eligible cross contrasts exist in a training unit, its cross loss is zero; record eligibility and sampling failures.

Keep relation contexts separately accessible before combining them. Otherwise replacing one may silently change the other. Match original/replacement availability and approximate activity volume, preserve temporal order and consistently remap entities. Check identity, volume and missingness shortcuts.

Donors must come from eligible training/warmup history strictly before the scoring time, with entities already available then. Do not use later activity, validation/test records or annotations to construct contrasts. If a timestamp is changed, keep it within training and no later than the original time; reconstruct history strictly before the new time and recompute derived features.

M2 found earlier session activity for every device event, and a latest Logon before all labeled device events. The objective must learn more than the presence of a previous login.

### Score used for detection

<!-- LaTeX source:
s_e=1-p_\theta(e\mid H).
-->
<img src="math/equation-ce5d1850b685.svg" alt="Equation: s_e=1-p_\theta(e\mid H).">

**Higher means more anomalous.** Compatibility `0.9` gives anomaly score `0.1`. Baselines retain their native scores with direction conversions recorded.

Return one scalar per event. The 16 taxonomy combinations guide investigation; they are not supervised classes. The losses do not establish four independent score components. Historical diagnostics may support inspection, but require separate validation before being called explanations.

## 6. How validation and final testing work

**Decision:** Separate learned parameters from dynamic memory. Parameters encode what the model learned; memory summarizes events already replayed.

At every training epoch, reset memory, replay warmup and train chronologically. Never carry end-of-epoch or validation memory back to the start.

For each candidate checkpoint (saved model parameters):

1. Freeze its parameters/preprocessing and put a separate evaluation instance in evaluation mode.
2. Reset all memory, historical counts and caches.
3. Replay warmup and training without optimization.
4. Score validation with normal score-before-update behavior.
5. Let a separate evaluator join annotations and return aggregate AP for settings/checkpoint selection and early stopping.

Do not reuse memory built while parameters were changing. An exact checkpoint-specific cached replay state is allowed. Validation labels guide selection but do not enter model features, loss, state or contrast selection. This is label-informed development of a self-supervised detector.

For final testing, freeze settings, preprocessing, evaluator, seeds and selected checkpoint. Reset and replay warmup + training + validation without optimization, then score test chronologically. No refitting on validation is included. Insufficient test labels must be reported, not used to move boundaries or restart tuning.

## 7. What comparisons isolate the contribution

| Model | Question it answers |
| --- | --- |
| EdgeBank | Is remembering previously seen user–computer pairs sufficient? |
| Adapted MIDAS-R | Is detecting bursts in endpoint activity sufficient? |
| Isolation Forest | Can flat ML use action, calendar/context features and causal summaries from both streams effectively? |
| Reference temporal graph, `λ=0` | What does the same architecture learn from both histories using only the event loss? |
| Proposed temporal graph, `λ>0` | Does the explicit cross-relation objective add value? |

**Both graph variants use the same architecture, features, histories and scored population.** Match history limits and corresponding tabular windows. EdgeBank/MIDAS-R deliberately use less information; disclose their limits and adaptations, including MIDAS-R's update order.

Use three additional checks:

- **Same-relation auxiliary control:** Substitute same-relation history instead of other-relation history. Match auxiliary target eligibility, loss weight/structure, contrast count, capacity, training steps and tuning effort. Keep event-loss training on all targets. Report broader-eligibility proposed runs separately and log donor acceptance/difficulty diagnostics.
- **Shuffled-training control:** Disrupt other-history alignment consistently during training using causal availability/volume-matched reassignment, with matched architecture, losses and auxiliary eligibility. Evaluate on original observed histories. Reassignments never alter persistent observed state.
- **Inference-only disruption:** Perturb only other-history inputs to the trained model with a fixed seeded causal rule. Report sensitivity separately; it does not establish detection quality or causation.

Improvement over matched controls supports the tested hypothesis. It does not prove novelty, and beating Isolation Forest does not establish superiority over all tabular models.

## 8. How success is measured

### Primary measure: event-level Average Precision

**Decision:** Use pooled AP on observed events, with AP/AUROC also reported separately by relation alongside counts and label prevalence. The full collection has about 0.125% matched observations; measure each split's prevalence separately.

AP combines precision at successive recall levels as thresholds are lowered:

<!-- LaTeX source:
AP=\sum_k(R_k-R_{k-1})P_k.
-->
<img src="math/equation-1346fd25e32c.svg" alt="Equation: AP=\sum_k(R_k-R_{k-1})P_k.">

`P_k` is precision and `R_k` recall at threshold `k`, with initial recall zero. AP assesses the full ranking and depends on prevalence. Compute it over the complete split, never as an average of batch APs. Keep equal scores tied at one threshold. AP requires positives; AUROC requires both classes. Store undefined metrics as JSON `null` with a reason.

CERT incident labels are used only by the evaluator. Artificial mismatches are excluded from primary detection evaluation.

### Daily review budget

**Decision:** Select up to **50 events per source-calendar day**, shared across both relations. This simulates retrospective end-of-day review, not immediate alert release. Rank by descending score, breaking ties by ascending `event_idx` under the written M3 protocol.

**Deterministic selection is primary**, including daily event metrics, incident coverage and their applicable daily-metric bootstrap comparisons. This gives one reproducible selected event set. With many tied scores, the chronological tie-breaker can favor earlier events; report expected random-tie yield separately as a sensitivity check, never as a replacement for the primary selection.

For that supporting check, let `n_>`/`p_>` count events/positives strictly above the cutoff and `n_=`/`p_=` those tied at it. Uniform random selection within the tie gives:

<!-- LaTeX source:
E[a_d]=p_{>}+(k_d-n_{>})\frac{p_{=}}{n_{=}}.
-->
<img src="math/equation-b0c2aac2fb4e.svg" alt="Equation: E[a_d]=p_{&gt;}+(k_d-n_{&gt;})\frac{p_{=}}{n_{=}}.">

This is expected yield, not an actual selected alert set. AP/AUROC continue to keep equal scores tied at shared thresholds.

Let `n_d` be the day's event count, `a_d` selected answer-key matches and `p_d` all answer-key matches that day:

<!-- LaTeX source:
k_d=\min(50,n_d),\qquad
\mathrm{Precision@K}_d=\frac{a_d}{k_d},\qquad
\mathrm{Recall@K}_d=\frac{a_d}{p_d}.
-->
<img src="math/equation-9bf13c86ecef.svg" alt="Equation: k_d=\min(50,n_d),\qquad \mathrm{Precision@K}_d=\frac{a_d}{k_d},\qquad \mathrm{Recall@K}_d=\frac{a_d}{p_d}.">

Precision asks how useful the selected events were; recall asks how many labeled observations were recovered. Precision needs `k_d>0`; recall needs `p_d>0`. With selected alerts but no positives, precision is zero and recall undefined. Empty days have neither defined.

Report macro precision (average over days with selections), macro recall (average over positive days, with their count), and pooled totals:

<!-- LaTeX source:
\mathrm{MicroPrecision@K}=\frac{\sum_d a_d}{\sum_d k_d},\qquad
\mathrm{MicroRecall@K}=\frac{\sum_d a_d}{\sum_d p_d}.
-->
<img src="math/equation-882cab05fa2e.svg" alt="Equation: \mathrm{MicroPrecision@K}=\frac{\sum_d a_d}{\sum_d k_d},\qquad \mathrm{MicroRecall@K}=\frac{\sum_d a_d}{\sum_d p_d}.">

Also report selected/unmatched-alert counts, including no-positive days. Unmatched selections are apparent false alerts under the answer-key convention. Relation-specific review results use the same shared selections, not another 50-event budget each.

### Incident coverage

<!-- LaTeX source:
\mathrm{IncidentCoverage}=
\frac{\text{represented incidents with at least one selected matched event}}
{\text{incidents represented by matched events in the evaluated split}}.
-->
<img src="math/equation-5a145c249488.svg" alt="Equation: \mathrm{IncidentCoverage}= \frac{\text{represented incidents with at least one selected matched event}} {\text{incidents represented by matched events in the evaluated split}}.">

Count each incident once, preserving multiple memberships. This differs from event recall and does not establish campaign reconstruction. Report excluded incidents and overlap across splits; four scenario templates are not 99 independent attack families. A zero denominator makes coverage undefined.

### Fairness, uncertainty and cost

Before comparisons, record equal validation-scored trial budgets, equal compute caps per trial, search spaces and stopping rules. Select using pooled validation AP. Log actual costs and unsuccessful trials; report unused heuristic budget rather than inventing redundant configurations.

Use **three recorded seeds** for neural variants and stochastic baselines. Report per-run metrics, mean and sample standard deviation; do not average raw scores into an unplanned ensemble.

For paired model differences, use **2,000 moving-block bootstrap replicates**, a **seven-day primary block**, **95% percentile intervals**, and **one-/fourteen-day sensitivity checks**. Resample consecutive days with replacement to the evaluation duration, truncating the final block. Use identical sampled blocks across models/seeds; keep repeated days as separate occurrences. Recompute pooled AP/AUROC and average paired differences across seeds within each replicate.

Keep no-positive blocks; record undefined replicates without redrawing. Flag intervals as unreliable below 95% valid replicates. Report duration and available blocks. These intervals resample saved predictions, not training or memory replay; incident coverage stays descriptive. Sparse positives, drift and long incidents limit interpretation.

The main gain is:

<!-- LaTeX source:
\Delta AP=AP_{\mathrm{proposed}}-AP_{\mathrm{reference}}.
-->
<img src="math/equation-410e5d0af3eb.svg" alt="Equation: \Delta AP=AP_{\mathrm{proposed}}-AP_{\mathrm{reference}}.">

A positive difference with an interval above zero supports improvement in this setting. Assess usefulness through daily yield and costs too; the minimum useful gain remains to be chosen.

Record optimization time/epoch, warmup/prefix replay, validation and total tuning time separately. Measure inference milliseconds/1,000 events including causal feature construction, retrieval, transfers, scoring and updates; synchronize accelerator timing. Report loading, metrics and writing costs separately. Record hardware/software, precision/batch settings and peak RAM/GPU allocated/reserved memory in decimal MB. Throughput does not establish per-event latency or live deployment readiness.

## 9. Shared data and software contract

**Decision:** Store one row per event in Parquet, with evaluator annotations physically separate. Types and names follow the existing interface specification.

| Observed-event field | Type | Purpose |
| --- | --- | --- |
| `event_idx` | `int64` | Unique index assigned after sorting; ties outputs to the versioned stream. |
| `raw_id` | string | Original ID, unique together with relation. |
| `timestamp` | `datetime64[ns]` | Source calendar time; timezone unspecified. |
| `src_id`, `dst_id` | `int64` each | User/computer identifiers in separate namespaces. |
| `relation_id`, `action_id` | `int8` each | Relation/action codes defined above. |
| `split` | string | `warmup`, `train`, `val` or `test`. |
| `role_id`, `dept_id` | `int32` each | Training-encoded initial directory context. |
| Six elapsed fields and masks | Nullable `float64` / boolean | Strictly earlier elapsed times and availability. |

The separate annotation table contains `event_idx` (`int64`), `label` (`int8`), `incident_ids` and `scenario_ids` (lists of strings, empty for unmatched events). Retain incident-to-scenario mapping and multiple memberships.

Labels/memberships never enter model batches. Adapter batches may carry `raw_id`, `event_idx` and `split` for ordering, joining and partition selection; the predictive feature matrix must exclude them. Endpoints remain available to graph logic, while their arbitrary numeric values are not continuous predictive features. Preserve mappings locally and associate every artifact with a stream version and manifest.

All detector adapters expose:

```python
fit(train, *, warmup, selection_hook=None) -> None
reset_state() -> None
update_state(timestamp_group) -> None
score_and_update(batch) -> np.ndarray
```

`fit` learns on training targets; warmup supplies history only. `reset_state` preserves parameters/preprocessing while clearing dynamic state. `update_state` supports replay without optimization. `score_and_update` returns one scalar per input event in order, using timestamp-group semantics. A selection hook lets an external runner evaluate frozen checkpoints and return aggregate validation metrics.

### Required outputs

`predictions_<model>_<split>_seed<S>.parquet` contains `event_idx` (`int64`), `score` (nullable `float64`), `status` (`ok`/`error`) and nullable `error_reason`. Keep one row per target; warmup and prefix replay do not create that split's predictions. Successful scores must be finite. Failures remain recorded, and incomplete/failed runs are invalid for primary comparisons; never silently drop difficult events.

`evaluation_<model>_<split>_seed<S>.json` records model/split/seed, protocol/code/data versions, manifest, checkpoint, configuration, run validity, counts/prevalence, metrics/settings, history availability/training eligibility and resources. Use `null` plus reasons for undefined values. Keep cross-seed/bootstrap comparisons and optional diagnostics in separate artifacts.

Keep raw data, processed tables, memberships and data-bearing artifacts on local PCs under M2's recorded use decision. Retain attribution and license notices; revisit terms before uploads/distribution or a change of use. No hosted data-processing service is part of this protocol.

## 10. One event from input to evaluation

Suppose User A logs on to PC-9 at 09:00, then connects a removable device there at 09:07.

For the Connect, the model receives its endpoints, relation/action, time, fixed role/department and allowed earlier summaries. The pair's session elapsed time is 420 seconds if the Logon is its latest earlier session action. Earlier device history may also be available. A simultaneous 09:07 event, later disconnect or incident label cannot enter its history.

During training, one contrast could substitute an eligible destination. A cross contrast keeps the Connect/device context fixed but substitutes eligible session history. Neither synthetic example changes observed memory.

During validation/test, suppose compatibility is `0.2`; the anomaly score is `0.8`. After all 09:07 events are scored, their observed updates enter history. The evaluator matches the exact event annotation, includes its score in full-split AP and checks whether it is selected within the shared daily budget. A selected positive contributes to event recall and its incident's coverage. This is an illustration, not a measured result.

## 11. Open choices and handoff

The protocol fixes event scoring, information boundaries, loss forms, the scalar score, comparison logic, primary metrics and interfaces. The following still require recorded decisions before dependent experiments:

| Item | What must be recorded |
| --- | --- |
| Model/history design | Encoder, dimensions, context scope, aggregation, lookback and sampling limits; preserve separately replaceable relation contexts. |
| Contrast generation | Entity remapping, availability/volume matching, contrast counts and shortcut checks. |
| Training/search settings | `λ`, optimizer/schedule, patience, actual trial/compute budgets and seeds. |
| Baseline settings | EdgeBank retention, MIDAS-R ticks/decay/sketches, tabular feature windows and disclosed adaptations. |
| Taxonomy evidence (M5–M6) | Operational probes, preservation checks and any defensible argument/evidence for later exclusions. The full 16-combination framework is settled for now. |
| Practical success | Minimum useful gain in AP/review yield relative to cost. |
| Course constraint approval | Record instructor approval of the proposed real-world constraint where required; project-owner agreement does not substitute for it. |

The taxonomy framework, endpoints, scoring unit, information/label boundaries, chronology, metric definitions, interface, deterministic primary ties and exact pilot construction are resolved M3 decisions. M4 must align the existing evaluator and daily-metric bootstrap with deterministic primary selection; expected random-tie metrics remain supporting checks. It must also propagate the real manifest and verify replay boundaries. These are implementation obligations, not open protocol choices.

The handoff to [M4](../../Plan/Milestones/04-Pipeline-and-Baselines.md) is a contract to implement and verify: exact source/label joins, split manifests, training-only preprocessing, missing-history behavior, chronological replay, complete predictions and hand-checkable metrics. Integration must reject future/overlapping prefixes and timestamp-group boundary violations. M4 evidence belongs in its implementation/run records; this document does not claim these checks have passed.

[M5](../../Plan/Milestones/05-Model-Development.md) selects and implements the concrete mechanism and development controls. [M6](../../Plan/Milestones/06-Controlled-Evaluation.md) freezes the comparisons and performs final held-out evaluation. Novelty requires comparison with the closest prior work; detection benefit requires observed-event results rather than success on generated mismatches alone.

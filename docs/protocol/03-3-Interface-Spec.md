# 3.3 — Shared event schema and interface specification

**Status:** Protocol decisions agreed by project owner | **Updated:** 4 November 2026 | **Issue:** [#24](https://github.com/Hsenabbass/ADTG/issues/24)

**Goal:** Define the canonical event stream schema, detector scoring and update interface, and output artifact formats for predictions and evaluation metrics across baselines and graph models.

**Based on:** [Data Feasibility](../data/02-Data-Feasibility.md), [Task and Splits](03-1-Task-and-Splits.md), and [Evaluation and Comparisons](03-2-Evaluation-and-Comparisons.md).

Read [03-Main.md](03-Main.md) first for the complete milestone protocol; this file supplies schema and lifecycle detail.

## 1. Scope and dataset

Use the **CERT r5.2** dataset selected in Milestone 02:

| Source | Relation | Actions | Events |
| --- | --- | --- | ---: |
| `logon.csv` | `SESSION_EVENT` | Logon / Logoff | 1,810,070 |
| `device.csv` | `DEVICE_EVENT` | Connect / Disconnect | 836,984 |

The generic event is `e=(u,v,t,r,x)`, with source `u` and destination `v`. In this CERT graph, use **user → computer** events with separate `src_id`/`dst_id` endpoints and typed namespaces. Pair-level features may supplement but do not replace the endpoints needed for structural learning. The two streams contain **2,647,054 events** and **3,300 incident-associated observations**, covering 97 of 99 incident instances.

These are full-dataset counts, not training or test counts. File, email, and web streams remain outside the initial scope.

Training uses unlabeled observed traffic; it is not guaranteed benign. Answer-key annotations are evaluator-only metadata.

## 2. Canonical stream schema

Store one row per observed action. Keep observed events, evaluator annotations and causally derived features logically separate.

### Observed-event table

| Column | Type | Meaning |
| --- | --- | --- |
| `event_idx` | int64 | Unique row index assigned after deterministic sorting. |
| `raw_id` | string | Original event ID; unique together with `relation_id`. |
| `timestamp` | datetime64[ns] | Source calendar time; timezone remains unspecified. |
| `src_id` | int64 | User node index. |
| `dst_id` | int64 | Computer node index in a separate node namespace. |
| `relation_id` | int8 | `0 = SESSION_EVENT`, `1 = DEVICE_EVENT`. |
| `action_id` | int8 | `0 = Logon`, `1 = Logoff`, `2 = Connect`, `3 = Disconnect`. |
| `split` | string | `warmup`, `train`, `val`, or `test`. |
| `role_id` | int32 | Encoded user role from the December 2009 directory. |
| `dept_id` | int32 | Encoded department from the December 2009 directory. |

Node mappings identify entities only. Their numerical values must not provide predictive information, and a node's presence in a mapping does not make its future activity available. Newly encountered nodes receive the defined cold-start state.

Role and department encodings follow train-only preprocessing in 3.1, with explicit missing and unknown categories.

Sort events by:

```text
(timestamp, relation_id, action_id, raw_id)
```

Compare raw IDs lexicographically using the fixed ordering in 3.1. Duplicate `(relation_id, raw_id)` keys, invalid timestamps and invalid relation/action combinations fail validation.

`event_idx` is a join and ordering key within the versioned stream. Store the stream version and split manifest with output artifacts so that indices cannot be joined accidentally across different preparations.

### Evaluator-only annotations

Store annotations separately from the observed-event table.

| Column | Type | Meaning |
| --- | --- | --- |
| `event_idx` | int64 | Join key to the versioned observed-event table. |
| `label` | int8 | `1 = answer-key match`, `0 = unmatched background`; zero does not mean verified benign. |
| `incident_ids` | list[string] | Incident-instance memberships; empty for unmatched events. |
| `scenario_ids` | list[string] | Scenario-template memberships; empty for unmatched events. |

Preserve identifiers from the answer key and their incident-to-scenario mapping. Do not assume scenario IDs uniquely identify incidents. Preserve multiple memberships where applicable.

Match annotations using source stream and raw ID, then verify timestamp, user and computer. Do not label all events from an insider or an entire incident interval.

Only the evaluator loads this table. Model-facing event batches contain no labels, incident IDs or scenario IDs.

### Causal features

The shared feature pipeline provides consistent definitions for the engineered features used by Isolation Forest and the CTDG models. Baselines consume the fields supported by their method, as specified in 3.2; they are not required to use identical representations.

Allowed features include:

- Action and source-calendar time features.
- Fixed initial role and department context.
- Counts and other summaries of strictly earlier activity.
- Explicitly scoped elapsed times and their availability masks.

Replace the ambiguous `time_delta` field with the following feature families:

| Feature | Meaning |
| --- | --- |
| `elapsed_user_session_seconds` | Time since the user's latest earlier session event. |
| `elapsed_user_device_seconds` | Time since the user's latest earlier device event. |
| `elapsed_computer_session_seconds` | Time since the computer's latest earlier session event. |
| `elapsed_computer_device_seconds` | Time since the computer's latest earlier device event. |
| `elapsed_pair_session_seconds` | Time since the user–computer pair's latest earlier session event. |
| `elapsed_pair_device_seconds` | Time since the user–computer pair's latest earlier device event. |

Each elapsed feature is nullable `float64` and has a corresponding boolean availability mask. For example:

```text
elapsed_user_session_seconds
has_prior_user_session
```

An earlier event must have a timestamp strictly less than the current timestamp. Simultaneous events cannot supply history for one another.

For first events, store a missing elapsed value and a false mask. If a numerical model requires a zero placeholder, retain the mask so that zero is not interpreted as an observed elapsed time.

Record the scope, relation filter and window length of each count feature. Fit transformations, scalers and imputation statistics on training only.

Derived features must be computed from the same eligible history used for scoring. They may be precomputed only when the preparation demonstrably preserves the timestamp-group rules.

**Model-facing batches exclude `label`, `incident_ids` and `scenario_ids`.** Adapter batches may retain `raw_id`, `event_idx` and `split` for ordering, alignment and partition selection, but predictive feature matrices exclude those administrative fields. Graph logic uses endpoint identities without treating their arbitrary numeric values as continuous predictive features.

Exclude `file_tree` from model inputs and do not create USB nodes. Save event and node mappings locally.

## 3. Detector interface

All baseline and neural-model adapters implement the following lifecycle:

```python
fit(train, *, warmup, selection_hook=None) -> None
reset_state() -> None
update_state(timestamp_group) -> None
score_and_update(batch) -> np.ndarray
```

Here, `train` and `warmup` expose permitted observed-event fields and replay context, without incident annotations.

- `fit` fits preprocessing and model parameters using training targets only.
- `warmup` initializes history and may supply eligible earlier context; it supplies neither training targets nor incident labels. Separately stored audit annotations never enter its state.
- `reset_state` clears dynamic memory, historical counts and temporal caches while preserving fitted parameters and preprocessing.
- `update_state` incorporates one observed timestamp group without parameter optimization. It supports warmup and frozen-checkpoint prefix replay.
- `score_and_update` returns one finite scalar anomaly score per input event, in input order, and updates observed history according to the causal rules below.
- Validation and test processing never optimize parameters.
- Artificial mismatches never enter observed history.

Training may use method-specific internal steps, but those steps must obey the same timestamp-group and score-before-update semantics.

### Validation and model selection

Validation is controlled by an external runner and evaluator rather than by giving annotation records to the detector.

For a neural checkpoint, `selection_hook` receives the candidate checkpoint and its identifier. The runner:

1. Creates an evaluation instance with the candidate's fixed parameters and preprocessing.
2. Resets its dynamic state and puts it in evaluation mode.
3. Replays warmup and training without parameter optimization.
4. Scores validation causally.
5. Passes predictions to the evaluator, which joins validation annotations.
6. Returns aggregate metrics to the model-selection controller.

The controller may use validation AP for checkpoint selection, early stopping and hyperparameter selection under 3.2. Neither labels nor per-event annotation records are returned to the model.

Adapters without intermediate checkpoints may omit the hook. The external runner evaluates each completed candidate using the same replay procedure.

Do not reuse memory accumulated under changing training parameters as the validation starting state. A cached prefix state is acceptable only when it is equivalent for the exact checkpoint, preprocessing and replay prefix.

For final testing, restore the selected checkpoint, reset state, replay warmup plus training and validation without optimization, and then score test events. No refitting on validation occurs under this protocol.

### Chronological batching

Use arrays or equivalent efficient data structures. A configured batch size, such as 200–1000 events, is an implementation setting rather than a change to the temporal protocol.

Batches contain complete timestamp groups and are processed in chronological order. Within `score_and_update`, the required behavior is:

```python
scores = []

for group in consecutive_timestamp_groups(batch):
    # History contains only events with timestamps earlier than this group.
    group_scores = score_without_state_update(group)
    scores.append(group_scores)

    # Commit observed events only after every event in the group is scored.
    update_state(group)

return concatenate(scores)
```

`score_without_state_update` is an internal scoring operation. Its feature computation and history access must not modify persistent state.

Scoring all groups in a batch against the initial batch state omits eligible within-batch history and violates the reference semantics. Updating a group before scoring it exposes current-event information.

If a timestamp group exceeds the configured batch size, allow an oversized group or compute its scores in chunks against the same unchanged state. Commit its updates only after every score in the group has been computed.

Within a group, commit updates in the deterministic order from 3.1. Faster implementations must preserve the same eligible history and match the sequential reference within documented numerical tolerances.

### Shared score and missing history

Every detector returns one primary scalar score per event, with larger values meaning more anomalous.

The CTDG models use the shared score defined in 3.2:

<!-- LaTeX source:
s_e = 1 - p_{\theta}\left(
e \mid \mathcal{H}_{r}^{\lt t},
\mathcal{H}_{\neq r}^{\lt t}
\right)
-->
<img src="math/equation-9b7a5d04a506.svg" alt="Equation: s_e = 1 - p_{\theta}\left( e \mid \mathcal{H}_{r}^{\lt t}, \mathcal{H}_{\neq r}^{\lt t} \right)">

This is an observed-versus-generated compatibility score, not a calibrated attack probability. Other baselines retain their native scores, with any direction conversion recorded.

The [16-combination taxonomy](03-Main.md#taxonomy-keep-all-16-combinations-available) is an analytical framework, not 16 supervised classes. Keep all combinations available unless a later defensible argument or evidence supports exclusions. Neither independent dimensions nor four interpretable score components are established; one scalar score remains required.

For absent cross-relation context:

- Use a defined empty representation and an explicit availability mask.
- Score the event using its available inputs and history.
- Do not add a fixed anomaly penalty solely for missing context.
- Skip the cross-relation training loss when its required original or replacement context is unavailable.
- Keep the event in event-loss training and observed-event evaluation.

Record the context scope and lookback used to determine availability. Distinguish no observed prior context from context excluded by the retention policy.

The proposed CTDG model and its `λ = 0` reference use the same architecture, eligible histories and scored population. Relation-specific contexts must remain separately accessible before fusion so the controlled substitutions in 3.2 do not alter unrelated inputs or persistent observed history.

## 4. Output artifacts

### Predictions

Filename:

```text
predictions_<model>_<split>_seed<S>.parquet
```

| Column | Type | Meaning |
| --- | --- | --- |
| `event_idx` | int64 | Join key to the versioned canonical stream. |
| `score` | nullable float64 | Primary anomaly score; higher means more anomalous. |
| `status` | string | `ok` or `error`. |
| `error_reason` | nullable string | Reason when scoring fails. |

Return exactly one row per target event in the evaluated partition. Warmup and prefix replay do not create target predictions for that partition.

Successful scores must be finite. Failed events remain in the output with a null score and an explicit reason. Missing predictions, duplicate keys or nonfinite successful scores fail output validation.

A run with failed or missing target scores is invalid for primary comparisons. Do not silently drop those events and report metrics on the easier remainder. Preserve the output and report the failure counts and reason.

The evaluator joins timestamps, relations and annotations using `event_idx`. Models do not write labels into prediction files.

Optional diagnostics may be stored in a separate artifact keyed by `event_idx`, with their definitions recorded. They must not be presented as validated structural, temporal, contextual or cross-relation score components unless such a decomposition is separately defined and evaluated.

### Evaluation summary

Filename:

```text
evaluation_<model>_<split>_seed<S>.json
```

Required fields:

| Field | Contents |
| --- | --- |
| `model`, `split`, `seed` | Run identifiers. |
| `protocol_version`, `code_commit`, `data_version` | Reproduction references. |
| `split_manifest` | Manifest identifier or checksum tying predictions to event membership. |
| `checkpoint_id` | Selected checkpoint identifier, where applicable. |
| `config` | Model, history, preprocessing, loss and sampler settings. |
| `run_status` | Validity status and reasons for an invalid or incomplete run. |
| `counts` | Expected, successfully scored, failed, matched and unmatched event counts; relation-specific counts and prevalence. |
| `metrics` | AP, AUROC, daily-budget metrics and incident coverage as defined in 3.2. |
| `evaluation_settings` | K, aggregation rules, score-tie handling and metric definitions. |
| `history_coverage` | Context-availability counts, applicable strata and cross-relation training eligibility. |
| `resources` | Training, replay, validation, inference and memory measurements. |

Use JSON `null` with an explicit reason for undefined metrics; do not write `NaN` or replace undefined values with zero.

Compute AP and AUROC over the full evaluated partition and separately by relation. Do not average mini-batch AP values. AP assesses the full ranking; it does not specifically measure only the highest-ranked alerts.

Use tied-score threshold handling for AP and AUROC. The deterministic alert-budget tie-breaker below does not artificially break ties for these metrics.

### Daily alert budget

Use the daily budget specified in 3.2:

```text
K = 50
```

For each source-calendar day, select up to 50 events from the **combined two-relation stream**, ordered by descending score and then ascending `event_idx`.

Let:

- `n_d` be the number of eligible events that day.
- `k_d = min(50, n_d)` be the number selected.
- `a_d` be the number of selected answer-key matches.
- `p_d` be the total number of answer-key matches that day.

Then:

```text
Precision@K_d = a_d / k_d, when k_d > 0.

Recall@K_d = a_d / p_d, when p_d > 0.
```

On a day with no labeled attacks but at least one selected alert, precision equals zero and recall is undefined. Include these days in precision aggregation. On days with no eligible events, both daily metrics are undefined.

Report:

- Macro precision across all days with selected alerts.
- Macro recall across days with positive labels, including the number of such days.
- Micro precision and recall using the summed numerators and denominators.
- Daily selected-alert and unmatched-alert counts.

Unmatched selected alerts are apparent false positives under the answer key, not independently verified benign activity.

Relation-specific alert-budget results use the events selected under the shared daily budget. Do not allocate an additional 50 alerts to each relation.

Daily top-K selection is retrospective end-of-day evaluation, not a claim of an online alert-release policy.

Deterministic selection is primary for daily metrics and incident coverage. Expected random-tie yield is a separately labeled sensitivity check, defined in [03.2](03-2-Evaluation-and-Comparisons.md#daily-review-budget). It must not replace the primary selected event set. AP/AUROC retain shared-threshold ties. The existing evaluator and daily-metric bootstrap need M4 alignment with this rule; documentation approval does not establish implementation compliance.

### Incident coverage

Report incident-level coverage separately from event-level Recall@K.

An incident is detected if at least one of its answer-key-matched events is selected under the shared daily budget. Count each incident once, preserving multiple event memberships.

The denominator is the set of incidents represented by matched events in the evaluated partition. Report incidents outside the selected streams separately, and record overlap with training and validation incidents.

Do not treat scenario templates as distinct incident instances or average daily incident counts as though incidents were independent across days.

### Seeds and uncertainty

Compute metrics separately for each run. Summarize the three specified seeds with their mean and standard deviation; do not average event scores into an unplanned ensemble.

Store cross-seed summaries and paired temporal block-bootstrap results in a separate comparison artifact. Record:

- Compared models and aligned seeds.
- The metric difference and its direction.
- 2,000 bootstrap replicates.
- Seven-day moving blocks, with one-day and fourteen-day sensitivity analyses.
- 95% percentile intervals and the bootstrap random seed.
- Valid and undefined replicate counts and reasons.

Follow the resampling and aggregation rules in 3.2, using deterministic primary selections for daily-metric bootstrap comparisons. Resample aligned daily blocks for both models, recompute metrics from the sampled predictions, and retain repeated day occurrences as separate sampled days.

Do not redraw undefined replicates until a desired number of valid results is obtained. Flag intervals as unreliable when fewer than 95% of replicates are valid.

These intervals are conditional on the trained runs. Three seeds provide preliminary stability evidence. Incident coverage remains descriptive rather than receiving the event/day bootstrap interval.

### Resource measurements

Record the hardware, software versions, precision mode, batch configuration and timestamp-group handling.

Measure and distinguish:

- Parameter-optimization time per epoch.
- Warmup and prefix replay time.
- Validation time.
- Total training and tuning time.
- Inference milliseconds per 1,000 target events.
- Peak process RAM and peak allocated/reserved GPU memory, in decimal MB.

The inference measurement includes causal feature construction, required transfers, scoring and observed-history updates. Synchronize GPU execution at timing boundaries.

Exclude model loading, prefix replay, metric calculation and artifact writing from the target-event inference figure, and report their costs separately.

Milliseconds per 1,000 events is an amortized processing measure, not per-event response latency. Do not describe it as a live-system latency guarantee.

Keep data-bearing artifacts local under Milestone 02's use decision.

## Fixed pilot contract

Use the original seven-day warmup and targets in `[2010-01-09 00:00:00, 2010-03-09 00:00:00)`, entirely inside global training. Split pilot targets 70/30 by event count at complete timestamp groups; fit pilot preprocessing on pilot training only and preserve separate full/pilot namespaces. The [M4 report](../data/04-1-Canonical-Data-Pipeline.md) records no pilot incident matches, so use a predeclared fixed training schedule for correctness/learning-mechanics/resource checks, not AP-based selection or detection claims. See [03.1](03-1-Task-and-Splits.md#7-small-development-pilot).

## Completion checks

- [ ] Loader and detector adapters agree on column types, relation/action values and node mappings.
- [ ] Labels, incident IDs and scenario IDs exist only in evaluator annotations.
- [ ] A synthetic example covers all four actions, new nodes, absent cross-relation history and simultaneous timestamps.
- [ ] Checks verify elapsed-time scopes and first-event masks.
- [ ] Checks verify score-before-update and equivalence between batched and sequential timestamp-group processing.
- [ ] Synthetic mismatches never modify persistent observed history.
- [ ] Checkpoint evaluation resets and rebuilds history under frozen parameters.
- [ ] Integration rejects future/overlapping replay prefixes and timestamp-group boundary violations across calls.
- [ ] Prediction coverage is complete, joins are correct and failed events invalidate primary comparisons.
- [ ] Metric checks cover peaceful days, empty days, tied scores and undefined AP/AUROC cases.
- [ ] Both CTDG models receive the same eligible histories and use the same primary scoring definition.
- [ ] A teammate can build a detector adapter independently using this contract.

**Implementation status:** This document defines the interface contract. It does not claim that the adapters, replay checks or evaluation pipeline have already been implemented or validated.

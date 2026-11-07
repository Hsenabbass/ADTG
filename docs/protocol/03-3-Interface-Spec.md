# 3.3 — Shared data, detector lifecycle and output contract

[Main M3 protocol](../milestones/03-Study-Design.md) · [Issue #24](https://github.com/Hsenabbass/ADTG/issues/24)

**Status:** Protocol decisions agreed by project owner, 4 November 2026. **Documentation updated:** 7 November 2026. Individual implementer/reviewer names are not recorded here; this contract claims no implementation verification.

## Goal and route

Let independently built loaders, detectors and evaluators communicate without changing the study rules. **Pipeline:** observed rows + separate annotations → prepared features → detector fit/replay → scores → complete prediction files → evaluator summary.

[3.1](03-1-Task-and-Splits.md) defines information and splits; [3.2](03-2-Evaluation-and-Comparisons.md) defines losses/metrics. This issue specifies their storage/API boundary. CERT r5.2 has 1,810,070 session and 836,984 device actions: 2,647,054 events and 3,300 matches covering 97/99 incident instances. These are collection totals, not split counts. Other streams are outside initial scope; training is not guaranteed benign.

## Step 1 — Identify a genuine event without attaching its label

An event e=(u,v,t,r,x) stores source user u, destination computer v, time t, relation r and permitted attributes x. Preserve typed endpoints and repeated actions; pair summaries supplement rather than replace graph identity.

**event_idx** is a unique index after canonical sorting. It joins data/results within a versioned preparation; it is not a predictive feature. The original `(relation_id, raw_id)` identifies source events. A mapping entry alone does not make future activity available. Unknown/new nodes use a defined cold-start state without predictive ID magnitude.

Keep **observed-event data** physically separate from **evaluator annotations**. Example: a Connect row reaches the detector with action/time/context; whether it matches an incident is loaded only when evaluating its returned score.

<details>
<summary>Exact observed and annotation schemas</summary>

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

### Evaluator-only annotations

| Column | Type | Meaning |
| --- | --- | --- |
| `event_idx` | int64 | Join key to the versioned observed-event table. |
| `label` | int8 | `1 = answer-key match`, `0 = unmatched background`; zero does not mean verified benign. |
| `incident_ids` | list[string] | Incident-instance memberships; empty for unmatched events. |
| `scenario_ids` | list[string] | Scenario-template memberships; empty for unmatched events. |

</details>


Role/department use December 2009 context and training-only encodings with missing/unknown categories. Sort `(timestamp, relation_id, action_id, raw_id)`, raw IDs in 3.1's fixed lexical order. Reject duplicate source keys, invalid timestamps and relation/action pairs. Retain stream version, mappings and manifest locally so event_idx cannot accidentally join another preparation.

Join annotations on stream/raw ID, verify timestamp/user/computer, and preserve incident→scenario mapping/multiple memberships. Zero label means unmatched background, not verified benign. Never label a whole insider history/interval or equate scenarios with incidents.

## Step 2 — Attach only features from permitted history

Permit action/calendar, initial context, scoped elapsed times, counts and other strictly earlier summaries. Keep model-facing batches free of label, incident_ids, scenario_ids and `file_tree`; no physical USB nodes. Administrative raw_id/event_idx/split may support ordering/partitioning but never enter predictive matrices. Endpoints support graph logic only.

Use six explicit elapsed fields (seconds), each with a boolean has_prior indicator:

| Feature | Meaning |
| --- | --- |
| `elapsed_user_session_seconds` | Time since the user's latest earlier session event. |
| `elapsed_user_device_seconds` | Time since the user's latest earlier device event. |
| `elapsed_computer_session_seconds` | Time since the computer's latest earlier session event. |
| `elapsed_computer_device_seconds` | Time since the computer's latest earlier device event. |
| `elapsed_pair_session_seconds` | Time since the user–computer pair's latest earlier session event. |
| `elapsed_pair_device_seconds` | Time since the user–computer pair's latest earlier device event. |

Store absent elapsed as nullable float64 with false indicator. A numeric zero placeholder is allowed only with that indicator. For a 09:07 action after a 09:00 pair Logon, pair-session elapsed is 420 seconds if no newer eligible session exists. A simultaneous event supplies no history.

Record count scope/relation/window. Fit transformations/scalers/imputation on training only. Precompute features only when equivalent to live timestamp-group history; all features must obey the same declared retention policy. Graph models and Isolation Forest share eligible summary definitions, not necessarily identical representations. The named indicators follow each feature, e.g. elapsed_user_session_seconds with has_prior_user_session.

## Step 3 — Fit once and manage observed state explicitly

Every adapter exposes:

```python
fit(train, *, warmup, selection_hook=None) -> None
reset_state() -> None
update_state(timestamp_group) -> None
score_and_update(batch) -> np.ndarray
```

| Operation | Meaning |
|---|---|
| fit | Learn parameters/preprocessing on training targets only; warmup supplies earlier context, not targets/annotations. |
| reset_state | Clear history/counts/caches, preserve fitted parameters/preprocessing. |
| update_state | Replay genuine timestamp groups without optimization. |
| score_and_update | Return one finite scalar per event in input order, then update genuine history group by group. |

Validation/test never optimize; generated examples never update observed state. A computational batch size, such as 200–1000, is an implementation setting. Whole groups remain chronological:

```text
for each complete timestamp group in batch:
  calculate every score without changing persistent state
  append scores in input order
  commit the group's genuine observations in deterministic order
return concatenated scores
```

This includes each earlier group before scoring the next. Scoring all groups from batch-start state omits eligible history; updating before scoring exposes current events. Oversized groups can remain intact or be scored in unchanged-state chunks, committing only at completion. Optimizations must match sequential reference semantics within documented numerical tolerances.

## Step 4 — Evaluate the selected checkpoint with rebuilt history

A **selection_hook** lets an external runner evaluate a saved candidate, rather than giving labels to the detector. The hook receives candidate/checkpoint identity; the runner makes a separate frozen evaluation-mode instance, resets history, replays warmup+training without optimization and scores validation. The evaluator alone joins annotations; only aggregate metrics return to selection/early stopping. Adapters without intermediate checkpoints can omit the hook and evaluate completed fits.

History built while weights changed is unsuitable for validation. Cache only an exactly equivalent checkpoint/preprocessing/prefix state. For final test, restore the selected checkpoint and frozen preprocessing, reset/replay warmup+training+validation without refitting, then score test.

All detectors return higher=more anomalous. Graph variants use one shared compatibility output pθ, scored as s=1−pθ(e given earlier same/other histories). Other baselines retain documented native direction conversions. The [taxonomy](../milestones/03-Study-Design.md#taxonomy-keep-all-16-combinations-available) does not establish 16 supervised outputs or four explanation components. Both graph variants share architecture, history/population and separately replaceable relation contexts.

For absent other history, use an empty state/indicator, still score with no fixed penalty, and skip only unavailable cross loss while retaining event training/evaluation. Record scope/lookback and distinguish never-observed from excluded history.

## Step 5 — Save every target, including failures

Write `predictions_<model>_<split>_seed<S>.parquet`:

| Column | Type | Meaning |
| --- | --- | --- |
| `event_idx` | int64 | Join key to the versioned canonical stream. |
| `score` | nullable float64 | Primary anomaly score; higher means more anomalous. |
| `status` | string | `ok` or `error`. |
| `error_reason` | nullable string | Reason when scoring fails. |

Exactly one row per partition target, none for prefix replay. Successful scores are finite; failed rows retain null score/reason. Missing/duplicate rows or nonfinite successful scores fail validation. A failed/incomplete run is invalid for primary comparisons; do not filter it to an easier population. The evaluator joins times/relations/labels via event_idx, never model-written labels.

Optional diagnostics use separate keyed artifacts with definitions. Do not present unvalidated diagnostics as S/T/C/R score components.

## Step 6 — Evaluate scores and save a reproducible summary

Write `evaluation_<model>_<split>_seed<S>.json`. Required metadata make it possible to identify the exact model, dataset and population rather than merely a filename:

<details>
<summary>Exact evaluation JSON fields</summary>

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

</details>


Undefined metrics are null with reasons, not NaN or invented zero. Compute pooled/per-relation AP/AUROC over full partitions; do not average batch APs. Shared score thresholds retain ties for these ranking measures.

**Daily review:** K=50 total across both relations/source-calendar day, descending score then ascending event_idx. With n_d events select k_d=min(50,n_d); a_d selected matches and p_d total matches give precision a_d/k_d and recall a_d/p_d when denominators are positive. Example: 2 matches in 50 selections out of 10 available matches gives precision 0.04 and recall 0.20. Nonempty no-positive days give zero precision, undefined recall and apparent false selections; empty days have neither metric. Macro precision uses days with selections, macro recall positive days (report count), micro uses summed numerators/denominators. Save daily selected/unmatched counts and relation shares of the same budget.

Deterministic daily/incident selections and daily bootstrap are primary; [expected random-tie yield](03-2-Evaluation-and-Comparisons.md#daily-review-budget) is supporting only. This is retrospective end-of-day review, not live alert release. Ranking ties remain unchanged.

**Incident coverage:** each represented incident counts once if any matched event is selected; denominator is incidents represented by scored matches. Preserve multi-memberships, report excluded/unobservable incidents and train/validation overlap. Scenario templates are not incident instances; do not average daily incident counts as independent incidents or imply full campaign reconstruction.

**Seeds/comparisons:** report individual runs, three-seed mean/sample SD; no undeclared score ensemble. Save comparison artifacts with models/aligned seeds, difference direction, bootstrap seed, 2,000 replicates, seven-day blocks and one/fourteen-day sensitivities, 95% percentile intervals and valid/undefined counts/reasons. Resample identical blocks, preserve repeated day occurrences and recompute metrics. Do not redraw undefined replicates; below 95% valid flag unreliable. Intervals condition on trained runs; incident coverage remains descriptive.

**Costs:** record hardware/software/precision/batches/group handling. Separate optimization/epoch, warmup/prefix, validation and total tuning; inference ms/1,000 includes causal features/transfers/scoring/observed updates, synchronized on GPU. Loading/checkpoint loading, replay, metrics and writing are separate. Report peak process RAM and allocated/reserved GPU memory in decimal MB. Amortized processing is not individual latency. Keep data-bearing artifacts local.

## Fixed pilot and implementation handoff

Use original warmup and [2010-01-09,2010-03-09) targets entirely within global training, split 70/30 at whole groups with independent pilot-training preprocessing and namespace. [M4 preparation](../data/04-1-Canonical-Data-Pipeline.md) found no matches: use fixed schedules for mechanics/resources, not AP selection. See [3.1](03-1-Task-and-Splits.md#7-small-development-pilot).

Implementation acceptance needs schema/mapping agreement; annotation separation; fixtures for all actions/new nodes/missing context/simultaneous events; feature scopes/indicators; causal sequential/batched equivalence; synthetic-state isolation; frozen checkpoint replay; invalid future/overlapping prefixes; complete failure-aware outputs; hand-checked peaceful/empty/tied/undefined metrics; matched graph inputs/score; and an independently usable adapter contract. These are requirements, not newly passed tests. [M4](../milestones/04-Pipeline-and-Baselines.md) records its later completed implementation checks; this rewrite preserves the M3 contract.

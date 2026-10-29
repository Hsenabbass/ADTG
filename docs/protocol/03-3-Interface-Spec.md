# 3.3 — Shared event schema and interface specification

**Status:** Draft for review | **Updated:** 29 October 2026 | **Issue:** [#24](https://github.com/Hsenabbass/ADTG/issues/24)

**Goal:** Define the canonical event stream schema, detector scoring and update interface, and output artifact formats for predictions and evaluation metrics across baselines and graph models.

**Based on:** [Data Feasibility](../data/02-Data-Feasibility.md), [Task and Splits](03-1-Task-and-Splits.md), and [Evaluation and Comparisons](03-2-Evaluation-and-Comparisons.md).

## 1. Scope and dataset

Use the **CERT r5.2** dataset selected in Milestone 02:

| Source | Relation | Actions | Events |
| --- | --- | --- | ---: |
| `logon.csv` | `SESSION_EVENT` | Logon / Logoff | 1,810,070 |
| `device.csv` | `DEVICE_EVENT` | Connect / Disconnect | 836,984 |

The graph uses **user → computer** events. The two streams contain **2,647,054 events** and **3,300 incident-associated observations**, covering 97 of 99 incident instances.

These are full-dataset counts, not training or test counts. File, email, and web streams remain outside the initial scope.

## 2. Canonical stream schema

Store one row per observed action.

| Column | Type | Meaning |
| --- | --- | --- |
| `event_idx` | int64 | Unique row index assigned after deterministic sorting. |
| `raw_id` | string | Original event ID; unique together with `relation_id`. |
| `timestamp` | datetime64[ns] | Source calendar time; timezone remains unspecified. |
| `src_id` | int64 | User node index. |
| `dst_id` | int64 | Computer node index, using a separate ID range. |
| `relation_id` | int8 | `0 = SESSION_EVENT`, `1 = DEVICE_EVENT`. |
| `action_id` | int8 | `0 = Logon`, `1 = Logoff`, `2 = Connect`, `3 = Disconnect`. |
| `split` | string | `warmup`, `train`, `val`, or `test`. |
| `label` | int8 | `1 = answer-key match`, `0 = unmatched background`. |
| `scenario_id` | nullable list[int8] | Scenario memberships from the answer key; null for unmatched events. |
| `role_id` | int16 | Categorical user role identifier from directory context. |
| `dept_id` | int16 | Categorical department identifier from directory context. |
| `time_delta` | float64 | Elapsed seconds ($\Delta t$) since previous observed event. |

Note: The shared data pipeline must compute these engineered features (`role_id`, `dept_id`, `time_delta`) so the non-graph baseline and graph models use identical features.

Save event and node mappings locally. Match annotations using source stream and raw ID, then verify timestamp, user, and computer. Preserve incident memberships in a separate annotation table.

**Model inputs exclude `label`, `scenario_id`, `raw_id`, and `event_idx`.** The latter two serve joining and ordering only. The runner uses `split` for partition selection.

Additional features follow 3.1: action, calendar-time features, strictly earlier activity, and initial role/department context. Exclude `file_tree` from model inputs and do not create USB nodes.

## 3. Detector interface

All baseline and neural-model adapters implement:

```python
fit(train, val) -> None
reset_state() -> None
score_and_update(batch) -> np.ndarray | dict[str, np.ndarray]
```

Processing exactly one timestamp group at a time via Pandas DataFrames takes a massive amount of time and starves the GPU. The interface must process chronological mini-batches (e.g., 200–1000 events) using NumPy arrays while strictly ensuring equal-timestamp groups are never split across batches.

- `train` and `val` expose permitted features and replay context, without incident annotations.
- `fit` fits preprocessing and model parameters on training data only.
- `reset_state` clears temporal memory while preserving fitted parameters.
- `score_and_update` accepts a chronological mini-batch and returns a 1D NumPy array of scores (for simple baselines) or a dictionary containing 'score' and optional decomposed sub-scores.
- After all scores are computed, update history in the order defined in 3.1.
- Validation and test update history without optimizing parameters.
- Synthetic mismatches never update observed history.

Warmup and checkpoint replay follow 3.1. Primary comparisons, including the `λ = 0` reference, use the same eligible history and scored population.

## 4. Output artifacts

### Predictions

Filename:

```text
predictions_<model>_<split>_seed<S>.parquet
```

| Column | Type | Meaning |
| --- | --- | --- |
| `event_idx` | int64 | Join key to the canonical stream. |
| `score` | nullable float64 | Primary ranking anomaly score (higher means more anomalous). |
| `score_struct` | optional float64 | Decomposed structural anomaly score component. |
| `score_temp` | optional float64 | Decomposed temporal anomaly score component. |
| `score_context` | optional float64 | Decomposed contextual anomaly score component. |
| `score_cross` | optional float64 | Decomposed cross-relation anomaly score component. |
| `status` | string | `ok` or `error`. |
| `error_reason` | nullable string | Reason when scoring fails. |

Return exactly one row per scored event. Successful scores must be finite. Failed events remain in the output and are counted explicitly.

The evaluator joins timestamps, relations, and annotations using `event_idx`; models do not write labels into prediction files. This decomposed schema solves the CTDG black-box limitation by mapping directly to the 11-type extended taxonomy.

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
| `config` | Model, history, preprocessing, and loss settings. |
| `counts` | Expected, scored, failed, and labeled event counts. |
| `metrics` | AP, AUROC, and daily Precision@K / Recall@K, overall and by relation. |
| `evaluation_settings` | K, aggregation rules, score-tie handling, and metric definitions. |
| `resources` | Training seconds per epoch, inference milliseconds per 1,000 events, and peak RAM/VRAM in MB. |

Use `null` with a reason for undefined metrics. Aggregate neural results across the three seeds specified in 3.2 and record the temporal block-bootstrap settings and intervals separately.

**0-Attack Math Error Handling:** Daily Precision@K must be averaged strictly over active incident days. On peaceful days (0 incidents), mathematical precision is undefined, so the script will record the daily alert volume / false alarms instead.

Keep data-bearing artifacts local under Milestone 02's use decision.

## 5. Remaining decisions

- Record history summaries, mismatch sampling, and score-combination choices as development experiments for milestones 04–05.
- Fix K, metric aggregation, and bootstrap settings before final evaluation.

## Completion checks

- [ ] Loader and detector adapters agree on column types and ID mappings.
- [ ] Label and scenario fields are hidden from model inputs.
- [ ] A synthetic example covers all four actions and simultaneous timestamps.
- [ ] Checks verify score-before-update, complete prediction coverage, and correct annotation joins.
- [ ] A teammate can build a detector adapter independently using this contract.

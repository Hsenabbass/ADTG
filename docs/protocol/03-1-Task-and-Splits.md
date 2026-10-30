# Issue 3.1 — Task definition, stream semantics, and chronological splits

**Status:** Draft for team review | **Owner:** @akrabih | **Reviewer:** Unassigned  
**Updated:** 27 October 2026 | **Issue:** [#22](https://github.com/Hsenabbass/ADTG/issues/22)

**Goal:** define which events receive anomaly scores, what information each score may use, and how we separate training, validation and testing.

**Based on:** [Main Hypothesis](../research/01-2-Main-Hypothesis.md), [Paper Review](../research/01-1-Paper-Review.md), and [Data Feasibility](../data/02-Data-Feasibility.md). Dataset findings below come from Milestone 02. The warmup, split construction and pilot rules are proposed decisions in this draft; they have not yet been run on the raw logs.

## 1. Task and normality assumptions

Use **CERT r5.2**, starting with `logon.csv` and `device.csv`. Both ordinary activity and incidents are synthetic. Score each observed action using its current fields and strictly earlier graph history. A higher score means more unusual; it is not a calibrated probability of an attack.

The [approved hypothesis](../research/01-2-Main-Hypothesis.md) asks whether explicitly learning compatibility across relation types improves detection beyond a model that already receives the same history. This protocol gives those models the same event population and information boundary. It does not establish novelty or select the final loss.

Our assumptions are:

- Common behavior provides a useful learning signal, but training and historical context may contain incidents. Unmatched events are **unlabeled background**, not verified benign examples.
- Answer-key matches identify incident observations, including preparation. Do not label every event from an insider or an entire incident interval as anomalous.
- Labels are evaluation metadata. They do not enter event features, graph memory, the self-supervised loss or training-example selection.
- Missing Logon/Logoff or Connect/Disconnect partners do not prove an anomaly. Unlocks can appear as logons, some logons are missing, and shutdown can omit a disconnect.

Milestone 02 found that every device event has a strictly earlier session event for the same user/computer. All 2,452 labeled device events follow a latest session action of Logon. Therefore, a missing-login rule does not test our intended contribution. Any gain must go beyond this near-universal pattern.

### 1.1 Extended Anomaly Taxonomy (Literature & Interpretability)

Continuous-Time Dynamic Graph (CTDG) literature (e.g., Poštuvan et al.) utilizes taxonomies to group anomalies into structural, temporal, and contextual dimensions. In our setting, Pure Structural ($S$) and Temporal-Structural ($T\text{-}S$) anomalies are excluded because an unseen structural edge inherently has no contextual history (meaning $S$ implies $C$). This leaves 5 base anomaly types:
* $T$ (Temporal)
* $C$ (Contextual)
* $T\text{-}C$ (Temporal-Contextual)
* $S\text{-}C$ (Structural-Contextual)
* $T\text{-}S\text{-}C$ (Temporal-Structural-Contextual)

We expand this literature taxonomy by explicitly learning cross-relation dependencies. By introducing a Cross-Relation ($R$) dimension, we create 6 new mismatch types ($R$, $T\text{-}R$, $C\text{-}R$, $T\text{-}C\text{-}R$, $S\text{-}C\text{-}R$, and $T\text{-}S\text{-}C\text{-}R$), totaling 11 anomaly types.

While CTDG literature usually outputs a single scalar anomaly score, our architecture will return a decomposed summation of scores across these constituent dimensions. For Security Operations Center (SOC) analysts, understanding exactly from where an anomaly originated—whether a structural shift, temporal deviation, contextual mismatch, or cross-relation incompatibility—is crucial for rapid interpretability and operational triage.

## 2. Graph and scored population

Use a directed temporal multigraph: **user → computer**. Repeated actions between the same endpoints remain separate events. User and computer identifiers belong to separate node types.

| Relation family | Source | Action attribute | Full-stream events | Answer-key matches |
|---|---|---|---:|---:|
| `SESSION_EVENT` | `logon.csv` | Logon / Logoff | 1,810,070 | 848 |
| `DEVICE_EVENT` | `device.csv` | Connect / Disconnect | 836,984 | 2,452 |
| **Total** | Both streams | Four actions | **2,647,054** | **3,300** |

These are whole-collection counts from [Milestone 02](../data/02-Data-Feasibility.md#contents-and-event-counts), not split counts. The selected streams cover 2,000 users and 2,004 computers; only 447 users have device events.

**Score both relation families.** Every event after warmup is a scoring target, including Logoff, Disconnect and events involving newly encountered nodes. Training scores support the loss; reported detection results use validation or test events. Warmup events only initialize history. Do not balance the evaluation set by dropping background events.

Report metrics over the combined event population and separately for each relation, with event counts and label prevalence. Select exact metrics, score-combination rules and uncertainty methods in the remaining Milestone 03 work. If a subset has no positive labels, report that limitation and mark metrics requiring positives as undefined.

### Event fields and context

Preserve `raw_id`, timestamp, user, computer, relation and action. Identify an event by **`(relation, raw_id)`**; IDs need not be unique across streams. Match labels using log type and raw ID, verify timestamp/user/computer, and keep incident/scenario membership in a separate evaluation table.

For the first protocol:

- Use action, source-calendar time features and strictly earlier activity as model inputs. Examples include prior counts, elapsed time since an earlier event and previously used computers.
- Use role and department from the **December 2009 directory** as fixed initial context. Preserve missing values. Later directory snapshots, psychometric data and decoy metadata are excluded from this initial setup.
- Preserve `file_tree` in the local source record but exclude it from initial model inputs. Milestone 02 found that it embeds user identity and stays unchanged for each device user. It is neither changing file content nor a stable physical-drive identifier; do not create USB nodes from it.
- Raw event IDs serve joining and ordering only. Node IDs identify entities; do not extract predictive meaning from their spelling or numeric order. New entities receive the model's defined cold-start state, without looking ahead to their later activity.

Preserve the source calendar timestamps; the timezone is unknown. Assume the recorded fields are available when the log event is observed. This is an event-time replay assumption, not a verified claim about collection delays in a deployed system.

## 3. Event order and simultaneous timestamps

Parse timestamps before sorting. Use this ascending key:

```text
(timestamp, relation_id, action_id, raw_id)
```

| Relation | relation_id | action_id |
|---|---:|---|
| `SESSION_EVENT` | 0 | Logon = 0; Logoff = 1 |
| `DEVICE_EVENT` | 1 | Connect = 2; Disconnect = 3 |

Compare original raw IDs lexicographically with a fixed, locale-independent string order. Duplicate `(relation, raw_id)` keys, invalid timestamps or unexpected actions fail validation; do not silently discard rows.

**The tie-breaker makes replay reproducible; it does not reveal the real order of simultaneous actions.** All events sharing a timestamp are scored against the same history from earlier timestamps. Commit their memory updates only after all scores at that timestamp have been computed, using the fixed order above.

For example, a Logon and Connect both stamped `09:00:00` cannot use one another as historical evidence. An event stamped `09:00:01` may use both. Never split a timestamp group across warmup/train/validation/test boundaries. If batching is used, it must preserve these rules and the sequential reference behavior.

## 4. Information boundary and memory updates

Define the notation before using it:

| Symbol | Meaning |
|---|---|
| $e=(u,v,r,t,x)$ | An observed event: user $u$, computer $v$, relation $r$, timestamp $t$, and allowed current attributes $x$. |
| $\mathcal{H}^{<t}$ | Observed events with timestamps strictly earlier than $t$. |
| $\mathcal{H}^{<t}_r$ | Earlier history of the current event's relation family. |
| $\mathcal{H}^{<t}_{\ne r}$ | Earlier history of the other relation family. |
| $\theta$ | Model parameters learned during training. |
| $s_e$ | The event's anomaly score; larger means more unusual. |

The permitted scoring form is:

```math
s_e = S_{\theta}\left(e \mid \mathcal{H}_{r}^{\lt t},\, \mathcal{H}_{\ne r}^{\lt t}\right)
```

The model may summarize or sample this history; it need not store every event. History length and sampling limits must be recorded and matched between the proposed model and its same-history reference.

**Score before updating persistent history.** Current-event fields may enter the scoring function, but the event must not already appear in its own neighbor history, counts or persistent memory. Future events, later session durations, completed-day totals and labels are unavailable. For each timestamp group:

1. Read the state built from strictly earlier events.
2. Compute all current scores and, during training only, the applicable training losses.
3. Add the observed events to history in the fixed order. Apply parameter optimization only during training, after the group's scores have been formed.

Historical memory and parameter learning are different:

| Operation | Warmup | Training | Validation / test |
|---|---|---|---|
| Add observed events to historical state | Yes | Yes | Yes, after scoring |
| Optimize model parameters | No | Yes | No |
| Use answer-key labels in inputs or state | No | No | No |
| Use labels to select a model | No | No | Validation only |

Include all observed events in subsequent history, even if later matched to an incident. Do not use labels or scores to remove suspicious history in the initial protocol. Artificial training mismatches must obey the hypothesis's timestamp/type constraints and **never update observed history**.

At each training epoch, reset dynamic state and replay warmup before processing training chronologically. Never carry end-of-epoch state back to the beginning. Training learns offline from the training partition; training scores are not an unbiased deployment evaluation.

### Memory Management & Replay Protocol (The Training Loop)

For i in range epochs: 1) Warmup: Replay initial data to build baseline memory. 2) Train: Train on training split (gradients ON) and save/carry memory forward. 3) Validate: Turn OFF gradients. Run the evaluation script on the validation split to compute metrics against the answer key for Early Stopping (halting if the model stops learning and overfits). 4) End of Epoch: Reset memory to zero and loop.

Outside the Loop (Final Testing): The memory will be reset after the final epoch. We then: 1) Warmup, 2) Get history of Train+Val (gradients OFF) to causally rebuild memory, 3) Test using best hyperparameters on the held-out test split.

## 5. Global chronological splits

**Proposed warmup:** the first seven calendar days, starting at midnight on the first observed date: **2 January 2010 00:00:00 ≤ time < 9 January 2010 00:00:00**. One week supplies initial weekday/weekend history without choosing a period from incident labels. It does not guarantee sufficient history for every user or a benign prefix.

Remove warmup from the target population, then divide the remaining **combined stream** into approximately **70% training, 15% validation and 15% test by event count**, preserving chronology. These percentages refer to events, not elapsed days, and are not calculated independently per user or relation.

Let $N$ be the number of events after warmup. Construct the boundaries as follows:

1. Set target cumulative positions to $\lceil0.70N\rceil$ and $\lceil0.85N\rceil$, where $\lceil\cdot\rceil$ rounds upward to an integer.
2. Move each position forward to the end of its timestamp group.
3. Assign events through the first boundary to training, the next events through the second boundary to validation, and the remainder to test.

This keeps equal timestamps together, so actual fractions can differ slightly. Fail the split check if any partition is empty. Record the actual counts and dates; do not invent them from whole-stream totals.

Fit scalers, imputation statistics and learned categorical vocabularies **on training only**, then freeze them. Use explicit missing/unknown categories. Warmup, validation and test do not contribute fitted preprocessing statistics. Historical counts and node memory may still update causally during replay; they are not a refitted scaler or vocabulary. Fixed preprocessing learned from the training period is available at validation/test time.

Do not select a supposedly clean training interval using the answer key. Milestone 02 already found 12 labeled session events in January–May, so a first-150-days-benign assumption is unsupported.

## 6. Reserve the test set

Create and version the split manifest before model-guided exploration. It must record input checksums, protocol version, ordering rules, warmup range, boundary timestamps, exact partition counts and event membership. Keep raw data, membership files and label tables local under the [agreed data-use scope](../data/02-Data-Feasibility.md#source-access-and-credibility).

Development scripts load only warmup, training and validation. Separate test events and test labels from normal development inputs. A preparation check may validate test schema, membership and checksums; it must not guide feature or model choices from test behavior or labels.

Use validation for architecture, preprocessing options, early stopping, history limits, loss weights and any thresholds. Before final testing, freeze these choices, evaluation code, selected checkpoints, seeds and score direction. Do not move boundaries to obtain more favorable labels or results.

Prior exposure must be recorded: Milestone 02 inspected full-collection labels and aggregate coverage to choose the dataset and relations. The holdout is reserved against **subsequent model selection**; it is not a claim that nobody has seen any information about that period.

Users and incident instances may span boundaries. This evaluates later events in the same environment, not automatically unseen users or unseen attack families. At final evaluation, report incident overlap and label coverage. If test labels prove insufficient, report the limitation; do not retune on test or silently choose another holdout.

## 7. Small development pilot

**Proposed pilot:** A contiguous 2-month time slice of the full graph retaining all 2,000 users. Selecting 32 random users destroys the shared-computer graph topology (deleting 98% of users) and carries a massive risk of including zero ground-truth anomalies.

Retain **both relation families and every action** across all 2,000 users within this contiguous 2-month time slice. Fit pilot preprocessing on pilot training only. No test events are used for pilot development.

Use this development slice consistently across pilot models and label its results as development evidence, not full-population performance.

Record pilot counts and runtime/memory before expanding the development scale. The primary study remains the full two-relation population defined above.

## 8. Review and handoff

The remaining Milestone 03 work defines the loss and artificial examples, metrics, uncertainty, comparison budgets and implementation interface. Preserve the [hypothesis's controls](../research/01-2-Main-Hypothesis.md#what-would-test-it): the same-history reference without the added cross-relation objective, and a comparable same-relation corruption control. Synthetic probes remain separate from observed-event evaluation.

Before reusing code, check the [source notes](../research/01-1-Code-and-Source-Checks.md), especially update order and test-based model selection. Published methods may need documented adaptations to meet this protocol.

- [ ] Reviewer accepts or revises the seven-day warmup, timestamp-group policy, split construction and 2-month time-slice pilot.
- [ ] Preparation records exact boundaries/counts and confirms disjoint, complete event membership with no timestamp group crossing a boundary.
- [ ] Implementation checks confirm strict earlier-history access, score-before-update, train-only preprocessing and frozen evaluation parameters.
- [ ] Model development cannot load held-out test labels; the test reservation and prior data exposure are recorded.
- [ ] Owner and reviewer record the decision and link the resulting manifest/checks before dependent experiments.

**Current evidence:** this draft defines the protocol. No raw-data split, pilot run or leakage check has been executed for issue 3.1. Review and implementation checks must support completion; a written rule alone does not prove a leakage-free pipeline.

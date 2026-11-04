# Issue 3.1 — Task definition, stream semantics, and chronological splits

**Status:** Protocol decisions agreed by project owner | **Owner:** @akrabih | **Reviewer:** Project owner
**Updated:** 4 November 2026 | **Issue:** [#22](https://github.com/Hsenabbass/ADTG/issues/22)

**Goal:** define which events receive anomaly scores, what information each score may use, and how we separate training, validation and testing.

**Based on:** [Main Hypothesis](../research/01-2-Main-Hypothesis.md), [Paper Review](../research/01-1-Paper-Review.md), and [Data Feasibility](../data/02-Data-Feasibility.md). Dataset findings below come from Milestone 02. The warmup, split and exact pilot rules are agreed protocol decisions. The [M4 report](../data/04-1-Canonical-Data-Pipeline.md) records preparation results; this document defines the rules rather than certifying implementation.

The scoring, supervision and evaluation choices are defined in [Section 3.2](03-2-Evaluation-and-Comparisons.md). Section 3.3 must implement the information boundary and replay rules defined here.

Read [03-Main.md](03-Main.md) first for the complete milestone protocol; this file supplies task and split detail.

## 1. Task and normality assumptions

Use **CERT r5.2**, starting with `logon.csv` and `device.csv`. Both ordinary activity and incidents are synthetic. Score each observed action using its current fields and strictly earlier graph history. A higher score means more unusual; it is not a calibrated probability of an attack.

The [approved hypothesis](../research/01-2-Main-Hypothesis.md) asks whether explicitly learning compatibility across relation types improves detection beyond a model that already receives the same history. This protocol gives those models the same event population and information boundary. It does not establish novelty. Section 3.2 specifies the training objectives and shared scalar anomaly score.

Our assumptions are:

- Common behavior provides a useful learning signal, but training and historical context may contain incidents. Unmatched events are **unlabeled background**, not verified benign examples.
- Answer-key matches identify incident observations, including preparation. Do not label every event from an insider or an entire incident interval as anomalous.
- Labels are evaluation metadata. They do not enter event features, graph memory, the self-supervised loss or training-example selection. A separate evaluator may use validation labels for model selection, as specified in Section 3.2.
- Missing Logon/Logoff or Connect/Disconnect partners do not prove an anomaly. Unlocks can appear as logons, some logons are missing, and shutdown can omit a disconnect.

Milestone 02 found that every device event has a strictly earlier session event for the same user/computer. All 2,452 labeled device events follow a latest session action of Logon. Therefore, a missing-login rule does not test our intended contribution. Any gain must go beyond this near-universal pattern.

### 1.1 Full 16-combination taxonomy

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


## 2. Graph and scored population

In the generic event `e=(u,v,t,r,x)`, `u` and `v` mean source and destination. For this CERT mapping, use a directed temporal multigraph: **user → computer**, stored as `src_id` and `dst_id`. Keep these endpoints separate to preserve shared-computer and neighborhood structure; this is graph direction, not a physical network-flow claim. Repeated actions between the same endpoints remain separate events. User and computer identifiers belong to separate node types.

| Relation family | Source | Action attribute | Full-stream events | Answer-key matches |
|---|---|---|---:|---:|
| `SESSION_EVENT` | `logon.csv` | Logon / Logoff | 1,810,070 | 848 |
| `DEVICE_EVENT` | `device.csv` | Connect / Disconnect | 836,984 | 2,452 |
| **Total** | Both streams | Four actions | **2,647,054** | **3,300** |

These are whole-collection counts from [Milestone 02](../data/02-Data-Feasibility.md#contents-and-event-counts), not split counts. The selected streams cover 2,000 users and 2,004 computers; only 447 users have device events.

**Score both relation families.** Every event after warmup is a scoring target, including Logoff, Disconnect and events involving newly encountered nodes. Training scores support the loss; reported detection results use validation or test events. Warmup events only initialize history. Do not balance the evaluation set by dropping background events.

Report metrics over the combined event population and separately for each relation, with event counts and label prevalence. Section 3.2 defines the shared scalar score, AP as the primary metric, supporting metrics, daily alert budget and uncertainty methods.

Undefined metrics must be handled individually. AP and recall require positive labels; AUROC requires both classes. Daily Precision@K remains defined when alerts are selected on a day with no labeled attacks and equals zero. Such days remain in precision evaluation. If no alerts are selected because the day has no eligible events, daily precision is undefined.

### Event fields and context

Preserve `raw_id`, timestamp, user, computer, relation and action. Identify an event by **`(relation, raw_id)`**; IDs need not be unique across streams.

Maintain two separate records:

- **Observed-event record:** event identity, timestamp, endpoints, relation, action and permitted source attributes.
- **Evaluator-only annotation record:** event identity, answer-key match indicator and incident/scenario memberships.

Match labels using log type and raw ID, verify timestamp/user/computer, and keep incident/scenario membership in the separate evaluation table. Preserve multiple memberships if an event belongs to more than one incident. The model-facing interface must not include label or scenario fields, even as unused columns.

For the first protocol:

- Use action, source-calendar time features and strictly earlier activity as model inputs. Examples include prior counts, explicitly scoped elapsed times and previously used computers.
- Use role and department from the **December 2009 directory** as fixed initial context. Preserve missing values. Later directory snapshots, psychometric data and decoy metadata are excluded from this initial setup.
- Preserve `file_tree` in the local source record but exclude it from initial model inputs. Milestone 02 found that it embeds user identity and stays unchanged for each device user. It is neither changing file content nor a stable physical-drive identifier; do not create USB nodes from it.
- Raw event IDs serve joining and ordering only. Node IDs identify entities; do not extract predictive meaning from their spelling or numeric order. New entities receive the model's defined cold-start state, without looking ahead to their later activity.

Preserve the source calendar timestamps; the timezone is unknown. Assume the recorded fields are available when the log event is observed. This is an event-time replay assumption, not a verified claim about collection delays in a deployed system.

### Elapsed-time features

Do not use an ambiguous field named only `time_delta`. For each relation family, define elapsed time separately for:

- The current user.
- The current computer.
- The current user–computer pair.

Each value is the number of seconds since the most recent observed event in that scope and relation with a timestamp **strictly earlier** than the current event.

For example, `elapsed_user_session_seconds` uses the user's latest earlier session event on any computer, whereas `elapsed_pair_device_seconds` uses the latest earlier device event for the current user–computer pair.

If no such event exists, record a missing value and an explicit availability mask. A numerical zero may be used as a storage placeholder only when accompanied by that mask; it must not imply a previous event occurred at the current timestamp. Simultaneous events do not supply elapsed-time history for one another.

Fit any transformations or normalization statistics on training only. Record the scopes and window lengths of count features separately; do not infer them from an unspecified “previous event.”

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

For example, a Logon and Connect both stamped `09:00:00` cannot use one another as historical evidence. An event stamped `09:00:01` may use both. Never split a timestamp group across warmup/train/validation/test boundaries.

A computational batch may contain several timestamp groups, but it does not change the information boundary. Process groups chronologically: score one group, commit its observed-event updates, then score the next group.

Scoring a whole multi-timestamp batch from its initial memory omits eligible within-batch history and does not implement the reference protocol. Updating memory with a group before scoring it leaks current-event information. A faster batched implementation is acceptable only if it preserves the defined history access and sequential reference behavior.

If a timestamp group exceeds a configured batch size, its scores may be computed in chunks against the same unchanged earlier state. No updates from that group may become visible until all its scores have been computed.

## 4. Information boundary and memory updates

Define the notation before using it:

| Symbol | Meaning |
|---|---|
| $e=(u,v,t,r,x)$ | An observed event: user $u$, computer $v$, relation $r$, timestamp $t$, and allowed current attributes $x$. |
| $\mathcal{H}^{\lt t}$ | Observed events with timestamps strictly earlier than $t$. |
| $\mathcal{H}^{\lt t}_r$ | Earlier history of the current event's relation family. |
| $\mathcal{H}^{\lt t}_{\ne r}$ | Earlier history of the other relation family. |
| $\theta$ | Model parameters learned during training. |
| $s_e$ | The event's anomaly score; larger means more unusual. |

The permitted scoring form is:

<!-- LaTeX source:
s_e = S_{\theta}\left(e \mid \mathcal{H}_{r}^{\lt t},\, \mathcal{H}_{\neq r}^{\lt t}\right)
-->
<img src="math/equation-aafa16a9ca5d.svg" alt="Equation: s_e = S_{\theta}\left(e \mid \mathcal{H}_{r}^{\lt t},\, \mathcal{H}_{\neq r}^{\lt t}\right)">

For the CTDG models in Section 3.2, this is implemented through the shared compatibility output:

<!-- LaTeX source:
s_e = 1 - p_{\theta}\left(e \mid \mathcal{H}_{r}^{\lt t},\, \mathcal{H}_{\neq r}^{\lt t}\right)
-->
<img src="math/equation-96fd60a672e2.svg" alt="Equation: s_e = 1 - p_{\theta}\left(e \mid \mathcal{H}_{r}^{\lt t},\, \mathcal{H}_{\neq r}^{\lt t}\right)">

Here, $p_{\theta}$ is trained to distinguish observed events and contexts from generated mismatches. It is not a calibrated probability that an event is benign.

The model may summarize or sample history; it need not store every event. History length and sampling limits must be recorded and matched between the proposed model and its same-history reference.

To support the controlled history substitutions in Section 3.2, the architecture must retain separately accessible relation-specific contexts before their fusion. Replacing the other-relation context must not silently alter the current event, its same-relation context or persistent observed history. The proposed model and its same-history reference use the same architecture and available histories.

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
| Use labels to select a model | No | No | Validation only, through the evaluator |

Include all observed events in subsequent history, even if later matched to an incident. Do not use labels or scores to remove suspicious history in the initial protocol.

Artificial training mismatches must obey Section 3.2's timestamp, type and context-availability constraints and **never update observed history**. Donor histories and entities must be eligible at the target time. If a corruption changes the target timestamp, its history and derived features must be reconstructed for that timestamp; do not reuse a later state.

Warmup events may supply eligible historical context but are not training targets. They receive no incident labels and no contrast-training objective. Any annotations remain evaluator/audit-only; never select or assume a benign warmup using labels.

### Missing cross-relation history

Only 447 users have device events, so an absent other-relation history is an expected condition, especially when scoring session events.

For the context scope and lookback used by the model:

- Represent an empty other-relation context with a defined empty state and an explicit availability mask.
- Still produce the event's scalar score using the available inputs and history.
- Do not add a fixed anomaly penalty solely because the other-relation context is absent.
- Skip the cross-relation loss for targets without the required original context or an eligible replacement context. Keep these targets in event-loss training and observed-event evaluation.
- Record cross-relation training eligibility and report detection results by context availability, as specified in Section 3.2.

Distinguish no observed earlier history from no retained history within a configured lookback. Record the context scope and retention policy so that availability has a reproducible meaning.

### Memory Management & Replay Protocol (The Training Loop)

At each training epoch, reset dynamic state and replay warmup before processing training chronologically. Never carry end-of-epoch state back to the beginning. Training learns offline from the training partition; training scores are not an unbiased deployment evaluation.

For every checkpoint evaluated for model selection:

1. Save the candidate model parameters.
2. Create a separate evaluation state with those parameters fixed and the model in evaluation mode.
3. Reset all dynamic memory, temporal caches and historical counts.
4. Replay warmup and the training partition chronologically without parameter optimization to reconstruct history under that checkpoint.
5. Score validation chronologically, updating observed history only after each timestamp group.
6. Let the separate evaluator join validation scores to annotations and return aggregate metrics to the model-selection controller.

Do not validate directly from memory accumulated while parameters were changing during training. Turning gradients off alone does not rebuild that memory under the selected checkpoint. Cached replay state is permitted only when it is equivalent for the exact checkpoint, preprocessing and history prefix.

Validation labels guide checkpoint and hyperparameter selection through evaluator results, including the AP-based selection rule in Section 3.2. Labels and per-event annotation records do not enter the model, its loss or its memory. If validation lacks the classes required for a metric, follow Section 3.2's predefined limitation and pilot rules rather than selecting on an undefined metric.

For final testing:

1. Restore the selected checkpoint and frozen preprocessing.
2. Reset dynamic state.
3. Replay warmup, training and validation chronologically without parameter optimization.
4. Score the held-out test stream using the same score-before-update rules.
5. Evaluate test predictions only after model-selection choices have been frozen.

Replaying validation builds historical state; it does not refit parameters on validation. Do not substitute the last epoch for the selected checkpoint or refit on training plus validation under this protocol.

## 5. Global chronological splits

**Agreed warmup:** the first seven calendar days, starting at midnight on the first observed date: **2 January 2010 00:00:00 ≤ time < 9 January 2010 00:00:00**. One week supplies initial weekday/weekend history without choosing a period from incident labels. It does not guarantee sufficient history for every user or a benign prefix.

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

Development scripts load only warmup, training and validation events. The validation evaluator accesses their separate annotation table. Separate test events and test labels from normal development inputs. A preparation check may validate test schema, membership and checksums; it must not guide feature or model choices from test behavior or labels.

Use validation for architecture, preprocessing options, early stopping, history limits, loss weights and any thresholds. Validation labels remain accessible only to the evaluator; the selection controller receives aggregate evaluation results. Before final testing, freeze these choices, evaluation code, selected checkpoints, seeds and score direction. Do not move boundaries to obtain more favorable labels or results.

Prior exposure must be recorded: Milestone 02 inspected full-collection labels and aggregate coverage to choose the dataset and relations. The holdout is reserved against **subsequent model selection**; it is not a claim that nobody has seen any information about that period.

Users and incident instances may span boundaries. This evaluates later events in the same environment, not automatically unseen users or unseen attack families. At final evaluation, report incident overlap and label coverage. If test labels prove insufficient, report the limitation; do not retune on test or silently choose another holdout.

## 7. Small development pilot

**Decision:** Fix pilot targets to **[9 January 2010 00:00:00, 9 March 2010 00:00:00)**: two calendar months beginning at warmup's end. Retain every observed user, computer, relation and action in that interval. It must fit wholly within global training. Divide targets approximately 70/30 into pilot training/validation by combined event count, moving the boundary forward to the end of its timestamp group. Reuse the original seven-day warmup and fit pilot preprocessing only on pilot training. Keep original event identities and separate full/pilot preprocessing and manifest namespaces.

The [M4 preparation report](../data/04-1-Canonical-Data-Pipeline.md) records 225,251 pilot training targets and 96,521 pilot validation targets, with **zero incident matches in either**. These are reported preparation results, not detection results. Use this pilot for correctness, learning mechanics and resource checks under a predeclared fixed training schedule. Its validation AP/AUROC are undefined; do not use them for model selection or detection claims. Use the designated full validation partition for later label-informed selection. Do not search annotations for a more favorable pilot. If the interval cannot fit or creates an empty partition on a different preparation, stop and record a timestamp/count-based protocol revision before comparison.


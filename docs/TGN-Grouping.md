# Scoring-only graph grouping

Test whether group context improves case coverage beyond the relative-count Temporal Graph Network (TGN) at 10 alerts per day. This comparison uses the same file targets, graph, split, and chronological history as the saved control.

Role-compatible peers preserved all 31 cases the control found and increased rule-negative coverage from eight to nine cases and from 27 to 41 events. All other candidates lost cases the control found. Start with the design to see how the group features are computed, then use the validation and runtime tables to compare the five candidates.

## Matched design

Use the CERT r5.2 file, logon, and device streams as typed, timestamped user–computer edges. Score observed file events. The warm-up, fitting, tuning, and validation boundaries follow the [relative-count comparison](Typed-TGN.md#raw-and-relative-history-counts). There are 488,604 fitting rows, 123,466 tuning rows, and 130,787 validation rows. Validation contains 842 annotated events from 33 cases. Each model fills 770 review slots across 77 days at 10 per day, using the original event-ID tie-break.

The control is the saved relative-count TGN. Each new arm retains its 90 count and coverage inputs and adds 36 group-derived inputs to the score decoder. All five start with the control's initialization scheme at seed 42, with the extra decoder projection initialized to zero. They use the same TGN messages, memory architecture, edge order, fitting budget of 10 epochs, and earliest maximum tuning average precision for checkpoint selection. Each candidate fits its own weights and fitting-period scalers. Group features enter the scoring layer and can influence learned memory parameters through the training loss. Every model reads the same chronological edge history.

### How the groups are built

Divide the stream into weeks starting at midnight on the first fitting date. At each weekly cutoff $`b`$, build a snapshot from the prior four weeks, including events in $`[b-28\,\mathrm{days}, b)`$. Let $`A_r`$ be its user-by-computer interaction count matrix for action $`r`$, including the action's source. The multilayer arm also keeps separate matrices for each of the four weeks. For every target in the next week, reuse these memberships and compute its recent counts strictly before its own arrival. The same rule refreshes group memberships from already observed edges during tuning and validation. The supervised weights, scalers, and chosen checkpoint are fixed for validation. Grouping uses timestamps, endpoints, and actions.

A membership row $`q_i`$ describes an endpoint's distribution over groups on its side of the graph. A hard assignment has a single 1. A soft assignment can spread weight over several groups. Endpoints without a snapshot edge have an all-zero row. The four clustering arms use up to eight groups per endpoint role. Connected components sets its own group count. All clustering arms use seed 42 and the same group limit, stopping rules, and numerical treatment when roles are swapped within a procedure.

| Candidate | Grouping procedure |
| --- | --- |
| Role-compatible peers | Cluster each role's endpoints by standardized log activity, log distinct partner counts, and activity presence for every action. Use three seeded K-means starts. |
| Connected components | Pool actions and find undirected connected components in the bipartite snapshot. Within a role, endpoints belong to the same group if a path connects them. |
| Degree-corrected typed blocks | Initialize each role by spectral clustering of the sum of degree-normalized, unit-Frobenius-norm action matrices. Estimate smoothed block lift over the degree-product null for each action. Reassign both sides synchronously to maximize each node's sum of Poisson scores weighted by inverse action volume, for up to six sweeps. |
| Multilayer communities | For each role, concatenate its degree-normalized, unit-Frobenius-norm matrices across action and historical week. Use a rank-eight randomized singular-value decomposition with five power iterations, normalize nonzero row embeddings, and cluster them with K-means. |
| Mixed membership | Estimate conditional partner-group frequencies from typed block prototypes and opposite-side degree margins, with smoothing. Infer soft memberships separately for each role in 12 responsibility updates. Each observed action contributes its normalized partner-group frequencies. Each update adds 0.1 times the uniform prior over occupied groups. |

The block arm uses an approximate local assignment procedure. For action $`r`$, define degree vectors $`d_r=A_r\mathbf{1}`$ and $`e_r=A_r^\top\mathbf{1}`$ and volume $`N_r=\mathbf{1}^\top d_r`$. With membership matrices $`P,Q`$, the observed group counts are $`O_r=P^\top A_r Q`$. The degree-product null counts are $`E_r=(P^\top d_r)(Q^\top e_r)^\top/N_r`$ when $`N_r>0`$. The smoothed lift is $`B_r=(O_r+1)/(E_r+1)`$, element by element. For left endpoint $`i`$ and proposed group $`g`$, add the following score for each populated action.

```math
\frac{\sum_h (A_r Q)_{ih}\log B_{r,gh}
- \frac{d_{r,i}}{N_r}\sum_h B_{r,gh}(Q^\top e_r)_h}{N_r}.
```

Swap roles and transpose the matrices for the other endpoint. The mixed-membership version starts with a uniform prior over occupied groups. For each group $`g`$ and action $`r`$, the probability of an opposite-side group $`h`$ is proportional to $`B_{r,gh}((Q^\top e_r)_h+1)`$. The method mirrors this procedure for the other role.

### What reaches the score decoder

For each role and action, use two fields per endpoint. The first is the signed difference between the log-transformed past-day count $`\log(1+c)`$ and the log-transformed average daily rate of its peers $`\log(1+\bar c)`$. Two endpoints $`i,j`$ of the same role share peer weight $`q_i^\top q_j`$. Exclude $`i`$ from its own peer average. The second field is $`\log(1+s)`$, where $`s=\sum_{j\ne i}q_i^\top q_j`$ is peer support. Rates divide each peer's snapshot count by the source's observed days within the snapshot. Both fields are zero when support or exposure is insufficient. For example, a past-day count of seven against a peer rate of three yields $`\log 8-\log 4=\log 2`$.

For each action, add two pair features. Compute observed and null group masses $`o=q_u^\top O_r q_v`$ and $`e=q_u^\top E_r q_v`$ for the target endpoints $`u,v`$. The fields are $`\log(1+o)-\log(1+e)`$ and $`\log(1+e)`$. An affinity of zero indicates equal observed and degree-based expected group mass. The null mass supplies support information so the decoder can distinguish no evidence from strong evidence near the null. Pair statistics include earlier observations of this pair. For absent action layers and ungrouped endpoints both fields are zero.

With six actions, there are 24 peer fields and 12 pair fields. The same feature equations apply to every action and endpoint role. Permuting group IDs leaves the inputs unchanged because memberships and group statistics permute together. The setting has two endpoint roles. Applying the idea to additional roles would require specifying which endpoint populations and action matrices share reference groups.

## Validation results

| Model | AP | Event hits / 842 | Cases / 33 | Rule-negative hits / 91 | Rule-negative cases / 11 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Relative-count TGN (control) | 0.9693 | 448 | 31 | 27 | 8 |
| Role-compatible peers | 0.9716 | 441 | 31 | 41 | 9 |
| Connected components | 0.9799 | 449 | 30 | 21 | 7 |
| Degree-corrected typed blocks | 0.9852 | 451 | 29 | 19 | 6 |
| Multilayer communities | 0.9777 | 448 | 30 | 25 | 7 |
| Mixed membership | 0.9892 | 450 | 28 | 20 | 5 |
| Saved logistic (reference) | 0.9783 | 447 | 28 | 15 | 5 |

Rule-negative events are annotated file events that the fixed rule leaves unflagged. Count their hits and cases inside each full daily queue. A case loss means the last qualifying hit left the queue. The tables use aliases such as F1-C01, where F1 is the scenario family. The alias mapping is in the local run directory.

| Candidate | Cases gained / lost | Rule-negative cases gained / lost | Events gained / lost | Rule-negative events gained / lost |
| --- | --- | --- | ---: | ---: |
| Role-compatible peers | — / — | F4-C08 / — | 93 / 100 | 15 / 1 |
| Connected components | — / F3-C01 | — / F3-C01 | 12 / 11 | 0 / 6 |
| Degree-corrected typed blocks | — / F1-C05, F1-C07 | — / F1-C05, F1-C07 | 19 / 16 | 1 / 9 |
| Multilayer communities | — / F3-C01 | — / F3-C01 | 21 / 21 | 5 / 7 |
| Mixed membership | — / F1-C05, F1-C07, F3-C01 | — / F1-C05, F1-C07, F3-C01 | 30 / 28 | 4 / 11 |

### Where the queues changed

- **Role-compatible peers** kept the control's 31 cases, including all eight it reached through a rule-negative event. It added four rule-negative hits for case F4-C08, which the control had reached through rule-positive events. The overall queue gained 93 annotated events and displaced 100. The net change was 10 more family 1 hits and 17 fewer family 4 hits.
- **Connected components and multilayer communities** both lost the only family 3 case. Multilayer communities had the closer rule-negative event yield, with 25 versus the control's 27 and components' 21. Both retained all control cases in family 1 and family 4.
- **Typed blocks and mixed membership** shifted review slots toward family 4. Typed blocks gained 11 family 4 hits and had eight fewer rule-negative hits overall. Mixed membership gained nine family 4 hits, lost seven net rule-negative hits, and lost three cases. Mixed membership had the highest overall average precision, and typed blocks had the most annotated event hits at 10/day. Both had lower rule-negative case coverage than the control.

All five candidates improved pooled average precision. Four lost distinct cases at the daily budget, so pooled average precision alone would favor a different candidate than the review objective. Role-compatible peers gave the clearest signal for coverage beyond the fixed rule. Its grouping relies on activity and partner breadth, so this comparison shows where peer references helped on this validation period. Each of the four topology-defined grouping arms reduced rule-negative case coverage under the tested snapshot schedule and feature interface. This was a single-seed comparison. The study cannot isolate which of the 36 extra columns caused a particular queue exchange.

## Runtime

| Candidate | Selected epoch | Group features (s) | Fit and tuning (s) | Validation scoring (s) | Total worker time (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Role-compatible peers | 10 | 1.85 | 182.3 | 1.09 | 187.1 |
| Connected components | 8 | 0.76 | 182.6 | 1.10 | 186.4 |
| Degree-corrected typed blocks | 8 | 3.56 | 181.8 | 1.08 | 188.5 |
| Multilayer communities | 10 | 7.51 | 180.9 | 0.92 | 191.1 |
| Mixed membership | 8 | 4.33 | 181.3 | 1.07 | 188.6 |

The 62 weekly snapshots, past-day endpoint counts, and supporting indices shared across the five arms took 3.29 s to build within 30.6 s of total preparation. All five workers ran concurrently with one Torch thread each and completed in 191.2 s of elapsed time. Per-candidate group time includes membership fitting and feature construction. Fit time includes all ten epochs and their tuning replays. Validation scoring starts with the selected checkpoint, preprocessed inputs, and prefix memory ready. Total worker time includes input scaling and setup.

The fit wall time is the span from the earliest worker log creation to the last completed trace. A separate verification pass took 45.5 s, including repeated shared preparation and 13.1 s of concurrent checkpoint verification. The first evaluator restored the control scaler with the wrong floating-point precision. After using the original scaler implementation, the archived control and all five fitted checkpoints reproduced their validation scores exactly. The completed fits were reused.

The saved relative-count control took 140.9 s to fit and tune in its earlier run. Its restored checkpoint reproduced every score and took 1.34 s for validation scoring while the checkpoint workers ran. Fit times from the two runs reflect different CPU contention.

## Reproduction and checks

Install [the TGN requirements](../requirements-tgn.txt), then run the [comparison entry point](../tools/file_context_tgn_groups.py).

```sh
python3 -B tools/file_context_tgn_groups.py \
  --data Data/CERT \
  --reference-run runs/file-context-sources \
  --baselines baselines/file-context-v2 \
  --relative-run runs/file-context-tgn-counts \
  --output runs/file-context-tgn-groups
```

The local output includes validation scores, learned weights and scalers, snapshot diagnostics, per-epoch logs, provenance checksums, and exact case and event gains and losses in `results.json`. The run verifies source hashes, replays the saved control, and independently checks daily queues. Synthetic checks cover future and same-timestamp exclusion, deterministic feature generation, weighted peer exclusion, and score-feature invariance under group relabeling and transposing the endpoint roles. Independent research review is pending.

## Group-guided history retrieval

Test whether group memberships help the TGN choose useful past interactions for the same file targets. Connected components improved on its scoring-only checkpoint, but its fitted checkpoint produced the same annotated hits with recency alone. Role-compatible peers with scoring features alone remained the strongest model for rule-negative coverage.

### Matched retrieval design

Keep the 3,023,293-edge replay, 488,604 fitting rows, 123,466 tuning rows, and 130,787 validation rows from the scoring-only study. Keep 10 daily alerts across 77 days and checkpoint selection by tuning average precision. Each of the six fits uses seed 42 and 10 epochs. The five guided arms retain the corresponding scoring-only inputs. The unguided model adds recent-history features to the relative-count TGN. Train each model end to end with its extra decoder weights initialized to zero. Every TGN processes the original event stream in the original order.

For target edge $`(u,v,t)`$, build the same candidate pool for each policy. At each endpoint, take up to the 64 most recent incident events from $`[t-7\,\mathrm{days},t)`$. The unguided policy takes the eight newest from each pool, or all available events if there are fewer than eight. Candidate events are ordered by descending timestamp and descending raw event ID for timestamp ties. Events at $`t`$ cannot enter either pool.

For a lookup anchored at $`u`$, let $`w`$ be the other endpoint of a past event. Rank that event by $`q_v^\top q_w`$, where the membership rows come from the most recent weekly snapshot. Reverse the endpoint roles to anchor at $`v`$. Break equal affinities by the same order as the unguided policy. Hard groups put same-group past partners first. Mixed membership uses the dot product of the two membership vectors. An ungrouped target partner gives every past event zero affinity, so this search returns the recent history. This procedure changes which past incident events supply decoder evidence. The TGN's ordinary message and memory updates still process all events.

For each endpoint and action, summarize the retrieved events with their count and their mean $`\log(1+a)`$, where $`a`$ is age in hours. A count of zero pairs with an age field of zero. These 24 fields have the same definitions for all six models. For example, if the eight newest events include two file opens but group guidance selects four, the file-open fields describe the four selected events and their ages. The two policies draw the same number of events from the same pool. A shared past event can appear in both endpoint summaries, preserving the separate roles of the two lookups.

### How to read the comparisons

Compare each guided fit with the matching scoring-only checkpoint. The shared unguided fit compares with the saved relative-count control. Both comparisons measure the end-to-end change in ranking from adding a lookup. Comparing a guided fit to the shared unguided fit also changes the group-scoring features. To check the selection policy within each guided checkpoint, replay that checkpoint a second time using the eight newest events. Keep its group-scoring fields, weights, fitted scaler, and TGN memory fixed. This recency swap measures the effect of changing the lookup at prediction time with a model trained on guided retrieval.

Use exact changes in annotated event hits and distinct cases in the full daily queues. A rule-negative case needs at least one queued annotated event that the fixed rule leaves unflagged. This is a single-seed comparison on the same development validation period.

### Validation results

| Lookup | Event hits / 842 | Cases / 33 | Rule-negative hits / 91 | Rule-negative cases / 11 |
| --- | ---: | ---: | ---: | ---: |
| Unguided recency | 448 → 451 | 31 → 29 | 27 → 19 | 8 → 6 |
| Role-compatible peers | 441 → 446 | 31 → 30 | 41 → 32 | 9 → 8 |
| Connected components | 449 → 451 | 30 → 31 | 21 → 29 | 7 → 8 |
| Degree-corrected typed blocks | 451 → 452 | 29 → 29 | 19 → 19 | 6 → 6 |
| Multilayer communities | 448 → 451 | 30 → 29 | 25 → 19 | 7 → 6 |
| Mixed membership | 450 → 450 | 28 → 29 | 20 → 18 | 5 → 6 |

Each cell gives the paired scoring-only result and the new lookup result. The next table uses the same case aliases.

| Lookup | Cases gained / lost | Rule-negative cases gained / lost | Events gained / lost | Rule-negative events gained / lost |
| --- | --- | --- | ---: | ---: |
| Unguided recency | — / F1-C05, F3-C01 | — / F1-C05, F3-C01 | 25 / 22 | 2 / 10 |
| Role-compatible peers | — / F3-C01 | — / F3-C01 | 92 / 87 | 2 / 11 |
| Connected components | F3-C01 / — | F3-C01 / — | 19 / 17 | 11 / 3 |
| Degree-corrected typed blocks | — / — | — / — | 5 / 4 | 2 / 2 |
| Multilayer communities | F3-C01 / F1-C05, F1-C07 | F3-C01 / F1-C05, F1-C07 | 16 / 13 | 1 / 7 |
| Mixed membership | F1-C05 / — | F1-C05 / — | 18 / 18 | 3 / 5 |

### Guidance and the recency control

| Guided lookup | Age in hours, user / computer | Slots replaced, user / computer | Rule-negative hits vs. shared recency | Rule-negative cases vs. shared recency | Rule-negative hits, recency swap → guided | Rule-negative cases, recency swap → guided |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Role-compatible peers | 5.9 / 6.2 | 1.9% / 1.3% | +13 | +2 | 32 → 32 | 8 → 8 |
| Connected components | 5.4 / 5.9 | 0.1% / 0.0% | +10 | +2 | 29 → 29 | 8 → 8 |
| Degree-corrected typed blocks | 5.8 / 6.1 | 1.7% / 1.0% | +0 | +0 | 19 → 19 | 6 → 6 |
| Multilayer communities | 5.8 / 6.1 | 1.7% / 1.0% | +0 | +0 | 18 → 19 | 5 → 6 |
| Mixed membership | 6.7 / 6.6 | 3.4% / 1.9% | -1 | +0 | 18 → 18 | 6 → 6 |

The shared recency lookup averaged 5.4 hours old on the user side and 5.8 hours on the computer side. All six arms retrieved 1,046,293 user-side and 1,046,292 computer-side historical event slots over validation. The replacement rates count slots filled by events outside the eight newest available. The run records exact case exchanges for the shared and frozen recency comparisons.

### Interpretation

Connected components gave the clearest gain over its own scoring-only checkpoint. It added the family 3 case F3-C01 and raised rule-negative hits from 21 to 29. Its overall and rule-negative case sets matched the saved relative-count control. It surfaced two more rule-negative events than that control. With its fitted weights frozen, replacing guidance with recency preserved every annotated hit in the queue.

Role-compatible peers had the best rule-negative yield among the retrieval arms, with 32 hits from eight cases. Its scoring-only version still led across both studies, with 41 hits from nine cases. The retrieval arm lost F3-C01 and retained F4-C08 through a single rule-negative hit. Mixed membership recovered case F1-C05 and had two fewer rule-negative hits overall. Typed blocks kept the same case sets. Multilayer communities picked up F3-C01 and displaced two family 1 cases.

The shared unguided lookup increased total annotated hits from 448 to 451 while losing two cases and eight rule-negative hits. Connected components and role-compatible peers each reached two more rule-negative cases than this shared fit. At a fixed fitted checkpoint, the recency swap preserved the case sets of four of the five guided models. In multilayer communities, guidance recovered F3-C01 through one unflagged event. Overall, guidance changed at most 3.4% of retrieved slots on either endpoint role. This shows how little the tested incident-event policy changed the evidence used at prediction time. Measuring the training effect would require fitting a recency version with the matching group-scoring inputs for each arm.

### Runtime

| Lookup | Selected epoch | Group scoring prep (s) | Lookup prep (s) | Fit and tune (s) | Validation scoring (s) | Worker total (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unguided recency | 9 | 0.00 | 0.46 | 187.7 | 1.29 | 197.1 |
| Role-compatible peers | 9 | 2.20 | 2.66 | 187.0 | 1.29 | 204.0 |
| Connected components | 10 | 1.05 | 1.41 | 187.4 | 1.31 | 201.8 |
| Degree-corrected typed blocks | 9 | 4.12 | 4.29 | 186.6 | 1.14 | 206.6 |
| Multilayer communities | 9 | 8.47 | 7.97 | 185.7 | 1.40 | 213.2 |
| Mixed membership | 10 | 4.98 | 5.55 | 185.9 | 1.22 | 208.3 |

The 37.1 s of shared preparation included 3.31 s for the group snapshots, 5.74 s for the shared lookup index, and 0.46 s for common recent-history summaries. The six concurrent workers took 213.4 s, and the comparison through evaluation took 255.1 s. Guided lookup time includes rebuilding the snapshot memberships used for selection. The unguided worker uses the shared recent-history summaries. Worker totals include fitting, checkpoint verification, and the recency swap for each guided model. The validation scoring column measures replay with inputs and prefix memory ready. All workers used one Torch thread each and shared the local CPU.

### Reproduction and checks

Use the [retrieval comparison runner](../tools/file_context_tgn_retrieval.py) after installing the same TGN requirements and recreating the saved count and grouping runs.

```sh
python3 -B tools/file_context_tgn_retrieval.py \
  --data Data/CERT \
  --reference-run runs/file-context-sources \
  --baselines baselines/file-context-v2 \
  --relative-run runs/file-context-tgn-counts \
  --grouping-run runs/file-context-tgn-groups \
  --output runs/file-context-tgn-retrieval
```

The local run records weights and scalers, per-epoch traces, lookup budgets and replacement counts by role, validation scores, and exact event and case exchanges for each comparison. Input checksums and the archived scoring-only queues are verified. The run also checks the reference model replay, the five original scoring-feature hashes, fixed lookup budgets, strict timestamps, and exact validation replay from the six fitted checkpoints. Synthetic cases test group preference, fallback order, full timestamp exclusions, and invariance to changing group column IDs. Direct enumeration verified 4,316 candidate events across 72 endpoint queries on 36 file targets. It excluded all 74 simultaneous event occurrences in those queries. The local lookup audit records the sample and verification result. Independent research review is pending.

## Two-hop role-peer retrieval

Compare recency and role-compatible peer guidance when both lookups reach beyond the target endpoints. The guided fit covered 32 cases, including 10 reached through events the fixed rule leaves unflagged. It added one case to the scoring-only reference without losing any. A frozen replay with recent paths preserved that case gain and every rule-negative hit.

### Matched two-hop design

The two fits use the same relative counts, role-compatible peer scoring fields, 16-dimensional TGN memory, and 3,023,293 graph edges as the saved scoring-only role-peer model. Both use seed 42, train for 10 epochs, and select the earliest checkpoint with the highest tuning average precision. Validation contains 130,787 file targets and 842 annotations across 33 cases. Each model fills 10 alert slots per day for 77 days. The rule-negative subset contains 91 annotated events from 11 cases.

For an endpoint $`x`$ of a target at time $`t`$, a two-hop path consists of a prior edge from $`x`$ to a bridge $`b`$ at time $`s_1`$ and an earlier edge from $`b`$ to a same-role endpoint $`z`$ at time $`s_2`$. Both edges must satisfy $`t-7\,\mathrm{days}\le s_2\lt s_1\lt t`$. The same procedure applies from each target endpoint. Exclude the other target endpoint as a bridge so that the second edge lies outside both target endpoints' incident histories. Exclude $`z=x`$ to prevent a return to the anchor. For example, from the user side we follow a previously used computer other than the target computer, then look at an earlier interaction on that computer by another user.

Both policies use this bounded candidate pool.

1. Inspect the 64 newest eligible incident events from the anchor in the seven-day window. Keep up to eight distinct eligible bridge endpoints, ordered by their most recent incident event with the anchor. Use that event as the first edge for the bridge.
2. Keep up to eight newest eligible second edges from each bridge, after screening for the time order and excluding a return to the anchor. The pool has at most 64 distinct second edges per endpoint. Each second edge has one bridge, and the first step keeps each bridge once.
3. In the unguided arm, rank by the second edge's timestamp, newest first. Break ties by bridge order, then second-edge order. Incident events with the same timestamp are ordered by descending raw event ID. The guided arm puts paths to endpoints in the anchor's role-compatible cohort first, then uses the same recency order. An unassigned anchor uses recency. Both policies select up to eight paths per endpoint and return the selected paths in recency order.

The two fit arms have the same score decoder. Each slot preserves the first and second action as an ordered categorical pair and the gaps $`t-s_1`$ and $`s_1-s_2`$. Convert each gap in hours $`g`$ to $`\log(1+g)/\log(169)`$. Use a learned four-dimensional embedding of the action pair, shared across slots and endpoint roles. Empty slots contribute zeros. Flatten the slot embeddings and gaps and project them into the original decoder's hidden layer with weights initialized to zero. The ordinary TGN still processes every edge in chronological order. The two-hop path features reach the decoder through this new projection.

Compare both fits with the saved scoring-only role-peer checkpoint, and compare the guided and unguided fits directly to estimate the effect of ranking the same pool differently. A second check rescored the fitted guided checkpoint with unguided paths and retained its learned weights, scoring fields, and input scaling. This measures the effect of replacing paths at prediction time. All comparisons use one seed and the existing development validation period.

### Validation results

| Model | Average precision | Event hits / 842 | Cases / 33 | Rule-negative hits / 91 | Rule-negative cases / 11 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Saved scoring-only role peers | 0.9716 | 441 | 31 | 41 | 9 |
| Unguided two-hop | 0.9813 | 449 | 31 | 33 | 9 |
| Guided two-hop | 0.9798 | 450 | 32 | 37 | 10 |
| Guided checkpoint with recency | 0.9802 | 449 | 32 | 37 | 10 |

The same case aliases appear below. Gains and losses use the same full daily queues as the preceding table.

| Comparison | Cases gained / lost | Rule-negative cases gained / lost | Events gained / lost | Rule-negative events gained / lost |
| --- | --- | --- | ---: | ---: |
| Scoring-only → unguided | F1-C02 / F3-C01 | F1-C02 / F3-C01 | 63 / 55 | 4 / 12 |
| Scoring-only → guided | F1-C02 / — | F1-C02 / — | 72 / 63 | 7 / 11 |
| Unguided → guided | F3-C01 / — | F3-C01 / — | 44 / 43 | 7 / 3 |
| Frozen recency → guided | — / — | — / — | 1 / 0 | 0 / 0 |

### How much the lookup changed

| Targets | Anchor role | Queries | With a path | With eight paths | Slots replaced by guidance | Queries with a replacement |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| All validation targets | User | 130,787 | 23.3% | 22.3% | 4.4% | 2.2% |
| All validation targets | Computer | 130,787 | 29.3% | 26.9% | 1.8% | 1.5% |
| Annotated validation targets | User | 842 | 78.9% | 41.1% | 2.2% | 3.7% |
| Annotated validation targets | Computer | 842 | 50.7% | 38.8% | 4.9% | 6.4% |

The replacement rate counts guided slots occupied by a second edge outside the unguided eight. Both policies use exactly the same number of nonempty slots at every target and endpoint.

### Interpretation

The guided two-hop fit covered the most distinct cases in this comparison. It added F1-C02 and kept every case the scoring-only role-peer model found. It gained nine total annotated event hits and had four fewer rule-negative hits. Both two-hop fits found F1-C02 through a rule-negative event. The unguided fit lost F3-C01, so its overall and rule-negative case totals held steady while its case composition changed.

The guided fit reached F3-C01 and four more rule-negative events than the independently trained unguided fit. When the guided checkpoint was evaluated with recent paths, it kept the same 32 overall cases, 10 rule-negative cases, and every one of its 37 rule-negative hits. Guidance at prediction time added one rule-positive annotated event. The independently fitted comparison measures the combined effect of lookup selection during fitting and scoring. The frozen replay shows that the case gain persisted when only the scoring-time selection was switched to recency.

Eligible paths were available for 23.3% of user-side and 29.3% of computer-side queries. Among the annotated targets, those rates rose to 78.9% and 50.7%. Guidance replaced at most 4.9% of the filled slots per reported role and target cohort. The new case gives evidence that the two-hop inputs can broaden case coverage under this setup. The evidence for a benefit from group ranking at prediction time is limited. These are single-seed comparisons on the same development validation period.

### Runtime

| Model | Selected epoch | Fit and tune (s) | Validation scoring (s) | Checkpoint verification and swap (s) | Worker total (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unguided two-hop | 10 | 175.3 | 1.17 | 4.23 | 181.5 |
| Guided two-hop | 10 | 175.3 | 1.17 | 5.39 | 182.6 |

Shared preparation took 54.3 s, including 4.84 s for the original group features and snapshots, 6.18 s for the two-hop index, and 8.27 s to build the common pools and both lookup inputs. The two workers took 182.7 s running concurrently with one Torch thread each. The comparison took 238.4 s through evaluation and score export. Scoring time starts with inputs and TGN memory ready. The guided worker total includes the frozen recency replay.

### Reproduction and checks

Run the [two-hop comparison](../tools/file_context_tgn_two_hop.py) after recreating the archived count and scoring-only grouping runs.

```sh
python3 -B tools/file_context_tgn_two_hop.py \
  --data Data/CERT \
  --reference-run runs/file-context-sources \
  --baselines baselines/file-context-v2 \
  --count-run runs/file-context-tgn-counts \
  --grouping-run runs/file-context-tgn-groups \
  --output runs/file-context-tgn-two-hop
```

The local result bundle stores selected weights, input scaling, validation arrays, epoch traces, path coverage, and exact event and case exchanges. The runner checks the graph, original group feature hashes, old queues, and checkpoint scores. Synthetic path checks cover simultaneous edges, events outside the seven-day window, return edges, and grouping preference. Direct enumeration matched all 356 candidate paths on 36 sampled file targets and confirmed 42 empty pools across the 72 endpoint queries. The sample included 12 annotated validation targets. Independent research review is pending.

## Two-hop extension to four grouping methods

Compare guided and unguided two-hop lookup for the remaining grouping methods. Guided multilayer communities produced the largest increase in rule-negative case coverage, from seven cases with scoring alone to nine. In all four guided checkpoints, switching path selection back to recency preserved exactly the same case sets.

### Matched extension

Repeat the same two-hop experiment for connected components, degree-corrected typed blocks, multilayer communities, and mixed membership. Reuse the two-hop path construction, action-pair embedding, gap representation, 16-dimensional TGN memory, and validation contract described above. Hold the seven-day window, eight slots per endpoint, 10 alerts per day, chronological split, and 10 epochs at seed 42 fixed. Both fits for a grouping method start from the same initialization and retain that method's original scoring fields. Select each checkpoint by its highest tuning average precision, breaking ties by the earlier epoch.

The unguided fit ranks the common pool by the second edge's time. For hard groups, the guided fit gives priority to paths whose distant endpoint shares the anchor's group and uses the same recency order for ties. For mixed membership, rank by the overlap $`q_x^\top q_z`$ between the anchor's and distant endpoint's membership weights, using the same recency tie-break. An unassigned anchor has zero overlap with every candidate. The action pairs and gaps enter the same decoder, with selected slots kept in recency order. The runner builds the candidate pool once and verifies that its validation sizes match the earlier role-peer run.

Each unguided fit retains its own grouping method's 36 scoring fields. That makes the comparison with the corresponding guided fit a test of path selection during fitting and prediction. As an additional check, replay each fitted guided checkpoint with the unguided paths and the same scoring fields, weights, scaler, and TGN memory. The frozen replay measures the effect of switching path selection at prediction time.

### Validation results

| Grouping | Lookup | Average precision | Event hits / 842 | Cases / 33 | Rule-negative hits / 91 | Rule-negative cases / 11 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Connected components | Scoring only | 0.9799 | 449 | 30 | 21 | 7 |
| Connected components | Unguided | 0.9857 | 448 | 30 | 32 | 8 |
| Connected components | Guided | 0.9846 | 448 | 29 | 24 | 6 |
| Connected components | Frozen recency | 0.9846 | 448 | 29 | 24 | 6 |
| Degree-corrected typed blocks | Scoring only | 0.9852 | 451 | 29 | 19 | 6 |
| Degree-corrected typed blocks | Unguided | 0.9845 | 449 | 28 | 15 | 5 |
| Degree-corrected typed blocks | Guided | 0.9881 | 451 | 30 | 26 | 7 |
| Degree-corrected typed blocks | Frozen recency | 0.9883 | 452 | 30 | 26 | 7 |
| Multilayer communities | Scoring only | 0.9777 | 448 | 30 | 25 | 7 |
| Multilayer communities | Unguided | 0.9794 | 449 | 29 | 23 | 6 |
| Multilayer communities | Guided | 0.9840 | 450 | 30 | 32 | 9 |
| Multilayer communities | Frozen recency | 0.9843 | 450 | 30 | 32 | 9 |
| Mixed membership | Scoring only | 0.9892 | 450 | 28 | 20 | 5 |
| Mixed membership | Unguided | 0.9892 | 450 | 28 | 23 | 6 |
| Mixed membership | Guided | 0.9857 | 450 | 29 | 22 | 6 |
| Mixed membership | Frozen recency | 0.9862 | 450 | 29 | 21 | 6 |

The same case aliases appear below. Case and event coverage use the full queues at 10 alerts per day.

| Grouping | Comparison | Cases gained / lost | Rule-negative cases gained / lost | Events gained / lost | Rule-negative events gained / lost |
| --- | --- | --- | --- | ---: | ---: |
| Connected components | Scoring only → unguided | — / — | F4-C08 / — | 17 / 18 | 11 / 0 |
| Connected components | Scoring only → guided | — / F1-C07 | — / F1-C07 | 11 / 12 | 4 / 1 |
| Connected components | Unguided → guided | — / F1-C07 | — / F1-C07, F4-C08 | 13 / 13 | 0 / 8 |
| Connected components | Frozen recency → guided | — / — | — / — | 0 / 0 | 0 / 0 |
| Degree-corrected typed blocks | Scoring only → unguided | — / F3-C01 | — / F3-C01 | 25 / 27 | 0 / 4 |
| Degree-corrected typed blocks | Scoring only → guided | F1-C05, F1-C07 / F3-C01 | F1-C05, F1-C07 / F3-C01 | 27 / 27 | 8 / 1 |
| Degree-corrected typed blocks | Unguided → guided | F1-C05, F1-C07 / — | F1-C05, F1-C07 / — | 32 / 30 | 11 / 0 |
| Degree-corrected typed blocks | Frozen recency → guided | — / — | — / — | 1 / 2 | 0 / 0 |
| Multilayer communities | Scoring only → unguided | — / F1-C07 | — / F1-C07 | 21 / 20 | 3 / 5 |
| Multilayer communities | Scoring only → guided | F3-C01 / F4-C06 | F3-C01, F4-C08 / — | 34 / 32 | 12 / 5 |
| Multilayer communities | Unguided → guided | F1-C07, F3-C01 / F4-C06 | F1-C07, F3-C01, F4-C08 / — | 34 / 33 | 12 / 3 |
| Multilayer communities | Frozen recency → guided | — / — | — / — | 0 / 0 | 0 / 0 |
| Mixed membership | Scoring only → unguided | — / — | F4-C08 / — | 25 / 25 | 6 / 3 |
| Mixed membership | Scoring only → guided | F1-C05 / — | F1-C05 / — | 23 / 23 | 4 / 2 |
| Mixed membership | Unguided → guided | F1-C05 / — | F1-C05 / F4-C08 | 27 / 27 | 6 / 7 |
| Mixed membership | Frozen recency → guided | — / — | — / — | 4 / 4 | 1 / 0 |

### How often guidance changed a slot

| Grouping | All user slots | All computer slots | Rule-negative user slots | Rule-negative computer slots |
| --- | ---: | ---: | ---: | ---: |
| Connected components | 1.26% | 0.91% | 0.00% | 0.00% |
| Degree-corrected typed blocks | 11.95% | 3.37% | 8.70% | 6.12% |
| Multilayer communities | 12.47% | 3.48% | 4.35% | 4.08% |
| Mixed membership | 19.81% | 9.34% | 17.39% | 13.27% |

The rates count guided slots filled by second edges outside the recency selection, divided by filled slots. The rule-negative columns cover the 91 annotated events the fixed rule leaves unflagged.

### Interpretation

- **Connected components.** Unguided retrieval added 11 rule-negative hits and reached F4-C08 through an unflagged event, while keeping the same 30 overall cases. The guided fit lost F1-C07 and reached two fewer rule-negative cases than the unguided fit.
- **Degree-corrected typed blocks.** The guided fit gained F1-C05 and F1-C07 and lost F3-C01 relative to scoring alone. It reached one more overall case, one more rule-negative case, and seven more rule-negative events. It recovered both family 1 cases relative to its separately fitted unguided arm.
- **Multilayer communities.** The guided fit reached nine rule-negative cases, up from seven with scoring alone and six with unguided retrieval. It found F3-C01 and surfaced F4-C08 through a rule-negative event. Overall coverage stayed at 30 cases relative to scoring alone because F4-C06 dropped out.
- **Mixed membership.** The guided fit recovered F1-C05 and kept every scoring-only case. Both retrieval fits reached six rule-negative cases, with a one-case exchange between them. Guidance produced the most different path selections, replacing nearly a fifth of filled user-side slots across validation.

The frozen recency replay kept the same overall and rule-negative case sets for all four guided fits. Mixed membership was the only fit whose rule-negative hit count changed in this replay, by one event. The paired fits can capture an effect of training with different paths. For these checkpoints, the case-coverage differences between fitted models persisted at prediction time with recency selection. The highest case coverage across the five grouping methods remains the earlier role-compatible peer two-hop fit, with 32 overall cases and 10 reached through rule-negative events. These results use one seed on the existing development validation period.

### Runtime

| Grouping | Lookup | Selected epoch | Fit and tune (s) | Validation scoring (s) | Checkpoint verification and swap (s) | Worker total (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Connected components | Unguided | 5 | 230.8 | 1.34 | 4.67 | 237.8 |
| Connected components | Guided | 6 | 230.5 | 1.38 | 6.04 | 238.7 |
| Degree-corrected typed blocks | Unguided | 10 | 231.3 | 1.33 | 4.66 | 238.2 |
| Degree-corrected typed blocks | Guided | 7 | 231.1 | 1.34 | 5.99 | 239.2 |
| Multilayer communities | Unguided | 6 | 192.1 | 1.25 | 4.60 | 198.4 |
| Multilayer communities | Guided | 9 | 192.1 | 1.25 | 5.79 | 199.4 |
| Mixed membership | Unguided | 8 | 192.1 | 1.25 | 4.58 | 198.4 |
| Mixed membership | Guided | 10 | 192.1 | 1.25 | 5.71 | 199.3 |

Shared preparation took 74.9 s, including 3.53 s to prepare snapshots, 5.74 s to build the index, and 20.68 s to build the shared pools and all lookup inputs. Preparing the scoring inputs took 1.79 s for connected components, 3.65 s for typed blocks, 6.82 s for multilayer communities, and 4.31 s for mixed membership. Eight fits ran with up to 4 concurrent workers, one Torch thread each, and completed in 438.5 s. The full comparison took 518.6 s through evaluation and score export. Validation scoring begins with the inputs and prefix memory ready. Guided worker totals include the frozen recency replay.

### Reproduction and checks

Use the [extension runner](../tools/file_context_tgn_two_hop_groups.py) after recreating the original count, scoring-only grouping, and role-peer two-hop runs.

```sh
python3 -B tools/file_context_tgn_two_hop_groups.py \
  --data Data/CERT \
  --reference-run runs/file-context-sources \
  --baselines baselines/file-context-v2 \
  --count-run runs/file-context-tgn-counts \
  --grouping-run runs/file-context-tgn-groups \
  --role-peer-run runs/file-context-tgn-two-hop \
  --output runs/file-context-tgn-two-hop-groups
```

The runner verifies source and archive hashes, the original scoring-feature hashes, scoring-only checkpoint replays, strict path timing, common per-target slot budgets, and the eight new checkpoint replays. A synthetic check verifies that soft overlap can replace more recent paths and that zero overlap uses recency. The local output includes selected weights, scalers, validation scores, learning traces, exact case and event exchanges, and runtime and replacement diagnostics. Independent research review is pending.

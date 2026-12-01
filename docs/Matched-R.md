# Typed evidence and matched R training

This study implements one reusable evidence interface and a paired training path for the file-event pilot. Temporal, structural, and contextual evidence forms the common T–S–C input. R-on adds a training comparison that changes the alignment between relations. Both models score the same observed file rows from the same genuine histories. The prospectus defines the separation between preprocessing, fitting, evidence validation, and experimental evaluation. [Research direction](../Research%20Prospectus/paper.pdf)

## Evidence available at arrival

An event has a source-qualified raw ID, timestamp, relation, action, two typed endpoints, and available current marks. User and computer keys occupy separate namespaces. The index orders each namespace by first observed timestamp and uses lexical identity to break ties in assigned keys. Numeric keys locate the correct history. Equality of typed identities is the relevant information. Pair lookup uses both typed endpoint keys.

A query supplies the endpoint pair and cutoff $`t`$. Index views return the earlier records of each relation for the user, computer, or exact pair. Record keys can be recovered for an audit. All history excludes the entire timestamp group at $`t`$. The focal view provides current file action, two recorded media flags, and time-of-day and calendar fields. Historical blocks provide earlier observations and the following features.

| Evidence | Value and support |
| --- | --- |
| Temporal | Cumulative action and relation volume, elapsed time since the most recent observation, and the original relative counts. |
| Structural | Whether prior observations exist for each relation and scope, including exact-pair familiarity, plus the count of distinct prior partners for each endpoint. |
| Contextual | Current file action and media marks, and labeled historical action categories within the typed histories. |
| Support | Relation, action, scope, and window metadata, the query cutoff, first observed source timestamp, coverage fraction, reference-window count, and history-presence fields. |

For window width $`w`$ in 1 hour, 24 hours, or 7 days, $`C`$ counts events in $`[t-w,t)`$. Let $`a_r`$ be the first observed timestamp of the source. Use up to four fully observed non-overlapping windows of width $`w`$ immediately before the recent window. Their number is $`k=\min(4,\max(0,\lfloor(t-a_r)/w\rfloor-1))`$. The reference $`\bar C`$ is their average when $`k>0`$. The relative count equals $`\log(1+C)-\log(1+\bar C)`$ when supported. For example, seven recent events against an average of three give $`\log 2`$. With $`k=0`$, the relative-count value is zero and the support field is zero. Coverage of the recent window and presence of history are separately available. The 90 legacy count and support fields retain their definitions and values. [Original count construction](Typed-TGN.md#count-construction)

The [evidence module](../tools/typed_evidence.py) returns named relation blocks with their query and feature specifications. Pass explicit row positions from each source to inspect the underlying observations. The model reads numeric evidence alongside the relation-local learned states. A downstream validator can use the same evidence descriptors and cutoffs.

## Matched training and replay

Keep one 16-dimensional recurrent state for each node and relation. A shared GRU updates the state for the observed relation using the two endpoints' earlier states in that relation, a relation-local elapsed time, and the observed action. Mean-aggregate messages by recipient and relation within a timestamp group. The score head reads the current event and concatenates the separate relation blocks. Each block contains the two corresponding node states and the evidence summaries for that relation.

Construct the training plan once with seed 42. Both arms use the same ordinary event contrast. The first version substitutes an eligible previously observed endpoint on one side or an earlier observed action and media-mark tuple. The endpoint substitution keeps the original clock and current marks and recomputes all history blocks at the target cutoff. Temporal fields enter as conditioning evidence for both arms. An action-and-mark substitution keeps both endpoints and the cutoff. The planner selects both contrast types with one seeded policy and records coverage.

For the R contrast, assign one other relation per focal event. Draw candidates from the strictly earlier file-event prefix, including recent activity of either endpoint and seeded prefix draws. A candidate comes from a different observed pair. Read its selected relation at the original cutoff, with compatible evidence support. Match $`\lfloor\log_2(1+n)\rfloor`$ in each endpoint and pair scope, with $`n`$ the strictly earlier count in that relation. This matches occupancy and bins past volume. Keep the first volume-matched candidate if the numeric relation evidence differs. The R contrast replaces its selected relation's evidence and the two relation-local states. The focal event, own relation and any remaining relation use their genuine inputs. The planner records support, matching and acceptance by relation. Coarse volume matching allows individual action and gap differences to remain.

For a genuine compatibility logit $`g`$ and contrast logit $`c`$, the pair loss is $`\log(1+\exp(-g))+\log(1+\exp(c))`$. Both arms average the ordinary pair loss over eligible examples in each optimizer block. R-on adds $`0.5`$ times the mean R pair loss over accepted R replacements. A target with an R replacement also has an ordinary pair, so enabling the R term preserves the optimizer-step schedule. Both arms start from the same weights, train with the same observed-event tape, and share the same evidence and score code. High anomaly scores correspond to low compatibility logits.

~~~text
build genuine evidence and a fixed training contrast plan
for each timestamp group:
    read all genuine states and earlier evidence needed by the group
    score genuine events and eligible ordinary alternatives
    if R is enabled, score eligible single-relation replacements
    update the live histories and states from genuine observations
apply the shared ordinary loss and the declared weight on the R loss
restore checkpoints and rescore genuine tuning and validation rows
~~~

For batched replay, put each full timestamp group after all earlier groups that touched any of its update or read endpoints. Groups sharing a processing wave have disjoint endpoint sets. Together with the read-before-commit rule, this ensures a read sees all earlier updates to that endpoint and excludes same-time and later updates. The fit tape includes donor and ordinary alternative read dependencies. Persistent states consume genuine observations only.

The file targets, tuning and validation cutoffs follow the established ADHTG pilot. Verification uses a fixed epoch count in both arms. The pipeline writes raw scores for a separate evaluator. It has no label-informed checkpoint selection or effectiveness claim at this stage. The 10-alert review budget belongs to the downstream evaluation of those scores. The original held-forward test period is outside the development replay. [Established pilot split and scoring](Typed-TGN.md#fitting-and-evaluation)

## Verification

Local verification includes a two-epoch bounded run inside the original fit period and a one-epoch run through the complete saved development split. The bounded run fitted 4,096 observed file targets with 3,657 accepted R replacements in each epoch. The complete replay used the original 3,023,293 observed edges and 488,604 fitting, 123,466 tuning, and 130,787 validation file targets.

| Complete development check | R-off | R-on |
| --- | ---: | ---: |
| Fit targets processed | 488,604 | 488,604 |
| Ordinary T–S–C contrast pairs | 488,602 | 488,602 |
| Optimizer steps | 481 | 481 |
| R pairs in loss | 0 | 439,156 |
| Validation scores reproduced exactly after reload | 130,787 | 130,787 |

All 90 legacy count and support fields matched exactly on 755,892 file rows from warm-up through validation. The shared ordinary contrast plan comprised 16,816 endpoint substitutions and 471,786 action-and-mark substitutions. Of the 488,604 fit targets, 439,156 (89.9%) had an accepted R replacement, including 225,976 logon and 213,180 device replacements. The full run and checkpoint replays took 306.8 seconds on one local CPU thread.

The synthetic fixtures verified strict cutoffs, distinct partner counts, prefix-stable typed keys, relation-local state isolation, and equivalence between timestamp-wave and serial replay, including donor reads. A device update at the current timestamp did not change a tied file score. In a balanced alignment probe with identical marginal history inputs, R-on ordered all four genuine alignments above their swaps. R-off ordered two. These checks verify implementation and learning capability on the controlled examples. Evaluation of detection gain on held-forward annotations is a separate study. Independent research review is pending.

## Reproduction

Install the existing TGN requirements, recreate the count comparison, and run the synthetic checks and full-size mechanics verification.

```sh
python3 -B tools/check_matched_r.py

python3 -B tools/file_context_matched_r.py \
  --data Data/CERT \
  --reference-run runs/file-context-sources \
  --baselines baselines/file-context-v2 \
  --count-run runs/file-context-tgn-counts \
  --epochs 1 \
  --output runs/file-context-matched-r
```

The same runner supports a smaller check with the `--preflight` flag. That check uses complete timestamp groups within the original fitting period. The unmodified development entry point uses the archived split. The local bundle contains the shared evidence and replay digests, contrast-plan digests and audit counts, checkpoints, and score arrays with event IDs.

## Label-free checkpoint training and detection evaluation

Fit each arm continuously for ten epochs at seed 42 using the same genuine replay and ordinary contrasts. Export paired checkpoints at epochs 1, 5, and 10. These epoch numbers were fixed before evaluating the pair. The training driver receives no annotation targets or detection metrics. The evaluator joins CERT annotations after loading frozen score arrays. Neither an annotation-based stopping rule nor label-informed configuration selection enters this comparison.

The training driver verified the shared evidence and replay hashes against the one-epoch implementation run. Both newly fitted epoch-1 checkpoints reproduced the earlier tuning and validation scores exactly. Every exported checkpoint also reproduced its own scores exactly after reload.

The saved validation period contains 130,787 file targets, 842 annotated events, and 33 annotated cases. The queue allocates 10 reviews per day over 77 days. Rule-negative results count annotated events the fixed rule leaves unflagged within each model's full queue. The rule-negative population contains 91 annotated events across 11 cases.

| Epoch | Arm | Pooled AP | Event hits / 842 | Precision / 770 | Cases / 33 | Rule-negative hits / 91 | Rule-negative cases / 11 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | R-off | 0.0040 | 11 | 1.43% | 6 | 11 | 6 |
| 1 | R-on | 0.0135 | 25 | 3.25% | 12 | 6 | 4 |
| 5 | R-off | 0.0034 | 0 | 0.00% | 0 | 0 | 0 |
| 5 | R-on | 0.0497 | 85 | 11.04% | 21 | 7 | 5 |
| 10 | R-off | 0.0034 | 0 | 0.00% | 0 | 0 | 0 |
| 10 | R-on | 0.1440 | 152 | 19.74% | 22 | 7 | 2 |
| — | Fixed rule | 0.8529 | 423 | 54.94% | 23 | 0 | 0 |

The next table compares each R-on checkpoint with the corresponding R-off checkpoint. The tables use aliases such as F1-C01, where F1 is the scenario family. The alias mapping and exact IDs are in the local run directory.

| Epoch | Cases gained / lost | Rule-negative cases gained / lost | Events gained / lost | Rule-negative events gained / lost |
| ---: | --- | --- | ---: | ---: |
| 1 | F4-C04, F4-C05, F4-C07, F4-C10, F4-C12, F4-C16, F4-C18, F4-C19 / F1-C03, F1-C07 | — / F1-C03, F1-C07 | 19 / 5 | 0 / 5 |
| 5 | F1-C01, F1-C02, F1-C04, F1-C06, F1-C08, F4-C01, F4-C02, F4-C03, F4-C04, F4-C05, F4-C07, F4-C08, F4-C09, F4-C10, F4-C12, F4-C13, F4-C16, F4-C18, F4-C19, F4-C20, F4-C22 / — | F1-C01, F1-C02, F1-C04, F1-C06, F1-C08 / — | 85 / 0 | 7 / 0 |
| 10 | F1-C01, F4-C01, F4-C02, F4-C03, F4-C04, F4-C05, F4-C07, F4-C08, F4-C09, F4-C10, F4-C11, F4-C12, F4-C13, F4-C14, F4-C15, F4-C16, F4-C17, F4-C18, F4-C19, F4-C20, F4-C21, F4-C22 / — | F1-C01, F4-C08 / — | 152 / 0 | 7 / 0 |

### Interpretation

R-on's event hits rose from 25 to 85 to 152 as the fixed schedule progressed. Pooled average precision increased from 0.0135 to 0.1440. R-off filled its daily queue at every checkpoint and had zero annotated hits at epochs 5 and 10. The fixed rule surfaced 423 annotated events across 23 cases at the same review budget.

The net gain of 67 hits from epoch 5 to epoch 10 came from events flagged by the rule. Each checkpoint caught seven rule-negative events, and the number of cases reached through those events fell from five to two. The epoch-10 rule-negative hits covered F1-C01 and F4-C08. The fixed rule already surfaced F4-C08 through different events. These results show a benefit from the additional R training loss in this paired run, with limited detection yield at the fixed budget and less coverage beyond the rule at epoch 10 than epoch 5.

At epoch 10, R-on placed the genuine example above its replacement on 78.5% of accepted training pairs as the fit progressed. That measures discrimination of generated contrasts. The validation outcome measures prioritized annotated incidents. The two metrics answer different questions.

### Fixed checkpoint runtime

The two arms ran concurrently with one Torch thread each. Shared preparation took 91.7 seconds and the paired fit and checkpoint replays took 993.3 seconds end to end. The separate validation evaluator took 13.1 seconds.

### Reproduction

Run the matched training driver, then score the exported checkpoints with the separate evaluator. The epoch-one argument supplies the verified reference from the preceding implementation check.

```sh
python3 -B tools/run_matched_r_checkpoints.py \
  --data Data/CERT \
  --reference-run runs/file-context-sources \
  --baselines baselines/file-context-v2 \
  --count-run runs/file-context-tgn-counts \
  --epoch-one runs/file-context-matched-r \
  --output runs/file-context-matched-r-checkpoints

python3 -B tools/evaluate_matched_r_checkpoints.py \
  --data Data/CERT \
  --reference-run runs/file-context-sources \
  --baselines baselines/file-context-v2 \
  --epoch-one runs/file-context-matched-r \
  --training-run runs/file-context-matched-r-checkpoints \
  --output runs/file-context-matched-r-checkpoints/evaluation.json
```

The local bundle preserves six frozen checkpoints, score arrays, target IDs, shared evidence and contrast hashes, epoch traces, and exact event and case exchanges. It uses one seed and the development validation split. The original test period remains reserved for a later evaluation after design choices are frozen. Independent research review is pending.

## R-on continuation to epoch 20

Continue the original R-on trajectory for ten more epochs with the same seed, evidence, observed replay, and training contrasts. The epoch-10 archive contained weights and scores. Repeating its deterministic fit recovered the optimizer state and reproduced the archived weights exactly at epochs 1, 5, and 10. The run then reloaded the recovered Adam state and trained through the fixed epoch-20 checkpoint. Both the epoch-20 scores and the full optimizer checkpoint reproduced exactly after reload.

The evaluator used the same 130,787 file targets and 770 review slots across 77 days. CERT annotations were opened for evaluation after the checkpoint was frozen. They supplied no training targets or stopping criterion.

| R-on epoch | Pooled AP | Event hits / 842 | Precision at 10/day | Cases / 33 | Rule-negative hits / 91 | Rule-negative cases / 11 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0135 | 25 | 3.25% | 12 | 6 | 4 |
| 5 | 0.0497 | 85 | 11.04% | 21 | 7 | 5 |
| 10 | 0.1440 | 152 | 19.74% | 22 | 7 | 2 |
| 20 | 0.1239 | 122 | 15.84% | 21 | 8 | 1 |

From epoch 10 to epoch 20, R-on gained 32 annotated events and lost 62. It gained case F4-C06 and lost F1-C01 and F4-C21. It gained two rule-negative events and lost one, leaving all eight rule-negative hits in case F4-C08. The fixed rule already reaches that case through other events. Epoch 20 reached 21 of the 23 cases in the fixed rule queue and found no additional case outside it. The frozen epoch-20 score had lower pooled AP, event yield, and distinct case coverage than the frozen epoch-10 score.

Replay and the continuation took 1563.8 seconds end to end, including 75.0 seconds of preparation and 22.6 seconds for score export and reload checks. The ten new epochs took 742.3 seconds of that time. The separate evaluator took 11.7 seconds.

### Reproduction

The continuation uses the original fixed-checkpoint run as its reference. The training command rebuilds the optimizer through epoch 10, checks the archived weights, and saves a full checkpoint at epoch 20. The evaluation command reads the frozen scores and joins CERT annotations in a separate process.

```sh
python3 -B tools/continue_r_on.py \
  --data Data/CERT \
  --reference-run runs/file-context-sources \
  --baselines baselines/file-context-v2 \
  --count-run runs/file-context-tgn-counts \
  --previous-run runs/file-context-matched-r-checkpoints \
  --output runs/file-context-r-on-20

python3 -B tools/evaluate_r_on_20.py \
  --data Data/CERT \
  --reference-run runs/file-context-sources \
  --baselines baselines/file-context-v2 \
  --epoch-one runs/file-context-matched-r \
  --previous-run runs/file-context-matched-r-checkpoints \
  --extension runs/file-context-r-on-20 \
  --output runs/file-context-r-on-20/evaluation.json
```

The local run contains the reconstructed epoch-10 training state, the epoch-20 weights, Adam state and scores, optimizer traces, and exact event and case changes. It continues the seed-42 development trajectory. The original held-forward test period remains outside this comparison. Independent research review is pending.

## Structural negative search and loss weighting

Test whether the 97/3 ordinary negative mix reflects limited candidate search and whether reweighting structural examples changes the result. The full earlier prefix recovered many eligible swaps. At the fixed ten-epoch checkpoint, the improved search increased R-on hits from 152 to 182. Setting structural loss to 25% on the same repaired examples increased R-off yield and reduced R-on yield relative to the natural mixture.

### Search and loss design

Audit whether a file target has a strictly earlier observed pair that shares exactly one endpoint. Measure this for both anchor roles on every fitting row. Reproduce the original sampler's bounded pair search, structural preference, and mark choices, then compare it with a search over the full admitted file prefix. The target timestamp, including the whole tied group, is excluded.

For a fixed anchor, find its latest strictly earlier incident file event. If that event has the focal partner, jump over the final contiguous run of that partner. The previous event is the newest observation with a different partner if it is still on the anchor. An exhausted anchor prefix has no alternative. The procedure applies the same rule on the user and computer sides. Independent enumeration of the sampled histories checks the index, including the raw-ID tie-break among simultaneous earlier observations.

The repaired plan preserves all original accepted endpoint swaps. A repair is made when the original seeded decision requested structure, the bounded search failed, the original target had an ordinary pair, and the full prefix contains an eligible partner. Use the most recent distinct partner of an eligible anchor. If both anchors have an eligible candidate, choose the anchor with a fixed uniformly seeded draw. The repair keeps the genuine action, media marks, and timestamp and recomputes each relation's earlier history at the same cutoff with the alternative pair. All other ordinary examples remain the same. The original R-replacement plan and genuine evidence and replay retain their exact hashes.

The three comparisons use the saved original models, a natural mixture of the repaired examples, and the same repaired examples with 25% of the ordinary objective allocated to structural negatives. Use the same held-fixed example set inside each repaired R-on/R-off pair. In the weighting comparison, let $`N=N_S+N_C`$ be the ordinary example count and let $`N_S,N_C`$ count structural and contextual alternatives. Multiply structural pair losses by $`0.25 N/N_S`$ and mark pair losses by $`0.75 N/N_C`$ before the block mean. At fixed parameters, the example-weighted empirical loss over all examples equals $`0.25`$ times the mean structural loss plus $`0.75`$ times the mean mark-loss. This formulation requires both types to be represented across the fit population and still uses an ordinary block mean when a block happens to contain just one family. The R loss retains its weight of 0.5 and its own normalization.

Train four new models for exactly ten epochs with seed 42, identical incoming training populations, and a shared initialization. The original ten-epoch checkpoints supply the two controls on the 97/3 mix. The new conditions change ordinary examples or their loss weight. No training labels or annotation-based checkpoint selection enter the fit. A separate validation pass compares the frozen scores on the same file targets with the existing 10-per-day review budget.

### Label-free search audit

The original bounded search found a structural alternative for 33,472 of 488,604 fitting targets (6.9%). The full earlier prefix contained an alternative for 356,734 targets (73.0%). The bounded search missed 323,262 eligible targets. The full prefix had no suitable alternative for 131,870 targets. Direct enumeration matched the index on all 192 sampled anchor queries.

| Eligibility by fixed anchor | Bounded search | Full earlier prefix |
| --- | ---: | ---: |
| User | 24,744 | 25,223 |
| Computer | 26,568 | 349,910 |

| Ordinary sampler | Structural examples | Mark examples | Swap user | Swap computer | Distinct focal users | Distinct focal computers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 16,816 | 471,786 | 8,951 | 7,865 | 405 | 1,736 |
| Improved search | 178,554 | 310,048 | 170,556 | 7,998 | 405 | 1,736 |

The repair raised the structural share from 3.4% to 36.5%. The weighted condition used the same examples and multiplied the structural and mark pair losses by 0.6841 and 1.1819, respectively. This moves structural emphasis from 36.5% to 25% in the empirical objective. 95.5% of the improved structural examples replaced the user.

### Validation at the fixed epoch-10 checkpoint

| Setting | Arm | Pooled AP | Event hits / 842 | Precision / 770 | Cases / 33 | Rule-negative hits / 91 | Rule-negative cases / 11 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original sampler | R-off | 0.0034 | 0 | 0.00% | 0 | 0 | 0 |
| Original sampler | R-on | 0.1440 | 152 | 19.74% | 22 | 7 | 2 |
| Improved search | R-off | 0.0274 | 9 | 1.17% | 4 | 1 | 1 |
| Improved search | R-on | 0.2840 | 182 | 23.64% | 23 | 3 | 2 |
| Improved search + 25% structural loss | R-off | 0.0397 | 41 | 5.32% | 11 | 0 | 0 |
| Improved search + 25% structural loss | R-on | 0.1610 | 139 | 18.05% | 18 | 1 | 1 |
| Fixed rule | — | 0.8529 | 423 | 54.94% | 23 | 0 | 0 |

The queue contains 10 reviews per day over 77 days. Rule-negative events are the annotations the fixed rule leaves unflagged inside each model's full queue. The table uses the same case aliases.

| Paired change | Overall cases gained / lost | Rule-negative cases gained / lost | Hits gained / lost | Rule-negative hits gained / lost |
| --- | --- | --- | ---: | ---: |
| original_r_off → search_r_off | F3-C01, F4-C13, F4-C16, F4-C20 / — | F3-C01 / — | 9 / 0 | 1 / 0 |
| search_r_off → weighted_r_off | F4-C02, F4-C05, F4-C07, F4-C10, F4-C11, F4-C12, F4-C14, F4-C19, F4-C22 / F3-C01, F4-C16 | — / F3-C01 | 41 / 9 | 0 / 1 |
| original_r_off → weighted_r_off | F4-C02, F4-C05, F4-C07, F4-C10, F4-C11, F4-C12, F4-C13, F4-C14, F4-C19, F4-C20, F4-C22 / — | — / — | 41 / 0 | 0 / 0 |
| original_r_on → search_r_on | F1-C06 / — | F1-C06 / F4-C08 | 58 / 28 | 2 / 6 |
| search_r_on → weighted_r_on | — / F1-C06, F4-C09, F4-C15, F4-C17, F4-C21 | — / F1-C06 | 35 / 78 | 0 / 2 |
| original_r_on → weighted_r_on | — / F4-C09, F4-C15, F4-C17, F4-C21 | — / F4-C08 | 52 / 65 | 1 / 7 |
| original_r_off → original_r_on | F1-C01, F4-C01, F4-C02, F4-C03, F4-C04, F4-C05, F4-C07, F4-C08, F4-C09, F4-C10, F4-C11, F4-C12, F4-C13, F4-C14, F4-C15, F4-C16, F4-C17, F4-C18, F4-C19, F4-C20, F4-C21, F4-C22 / — | F1-C01, F4-C08 / — | 152 / 0 | 7 / 0 |
| search_r_off → search_r_on | F1-C01, F1-C06, F4-C01, F4-C02, F4-C03, F4-C04, F4-C05, F4-C07, F4-C08, F4-C09, F4-C10, F4-C11, F4-C12, F4-C14, F4-C15, F4-C17, F4-C18, F4-C19, F4-C21, F4-C22 / F3-C01 | F1-C01, F1-C06 / F3-C01 | 174 / 1 | 3 / 1 |
| weighted_r_off → weighted_r_on | F1-C01, F4-C01, F4-C03, F4-C04, F4-C08, F4-C16, F4-C18 / — | F1-C01 / — | 128 / 30 | 1 / 0 |

### Interpretation

Most of the original skew came from candidate search. The improved index uncovered many older distinct partners on the computer side, raising coverage without increasing the number of distinct focal users or computers supplying structural examples. This concentrated the extra structural examples in user replacements. The index applies the same rules to both roles. The observed candidate distributions differ substantially by role.

Keeping the improved examples at their natural mix increased R-on average precision from 0.1440 to 0.2840 and event hits from 152 to 182. R-on kept all 22 original cases and added F1-C06. Rule-negative hits fell from seven to three. Those hits still covered two cases, with F1-C06 replacing F4-C08 in the rule-negative subset. Both cases reached through rule-negative hits in the improved-search fit were absent from the fixed rule's overall queue.

Switching to the 25% structural objective on exactly the same examples increased R-off yield from nine to 41 hits. It increased R-off overall coverage from four to 11 cases while displacing the one rule-negative case. The same weighting moved R-on from 182 to 139 hits and from 23 to 18 cases. The improved-search R-on fit tied the fixed rule at 23 distinct cases, with different case membership and many fewer annotated event hits. These single-seed results distinguish the effect of finding additional structural examples from adjusting their loss weight.

### Runtime

| Setting | Arm | Fit time (s) | Checkpoint replay (s) |
| --- | --- | ---: | ---: |
| Improved search | r_off | 620.3 | 12.9 |
| Improved search | r_on | 871.1 | 11.7 |
| Improved search + 25% structural loss | r_off | 620.3 | 12.9 |
| Improved search + 25% structural loss | r_on | 871.1 | 11.7 |

The audit and repair took 8.6 seconds. Shared preparation took 100.6 seconds. The four new fits and replay checks completed in 984.1 seconds end to end with up to 4 concurrent workers. The separate validation evaluator took 12.0 seconds.

### Reproduction

The training driver takes the earlier one-epoch verification and ten-epoch comparison as references. It verifies shared hashes and writes the label-free audit before launching the four fits. The evaluator reads the frozen scores and computes paired validation metrics.

```sh
python3 -B tools/run_structural_rebalance.py \
  --data Data/CERT \
  --reference-run runs/file-context-sources \
  --baselines baselines/file-context-v2 \
  --count-run runs/file-context-tgn-counts \
  --epoch-one runs/file-context-matched-r \
  --previous-run runs/file-context-matched-r-checkpoints \
  --output runs/file-context-structural-rebalance

python3 -B tools/evaluate_structural_rebalance.py \
  --data Data/CERT \
  --reference-run runs/file-context-sources \
  --baselines baselines/file-context-v2 \
  --epoch-one runs/file-context-matched-r \
  --previous-run runs/file-context-matched-r-checkpoints \
  --trial runs/file-context-structural-rebalance \
  --output runs/file-context-structural-rebalance/evaluation.json
```

The local bundle includes the availability audit, per-epoch traces, four frozen checkpoint and optimizer states, full tuning and validation score arrays, and exact gained and lost events and cases. These are single-seed development comparisons. Independent research review is pending.

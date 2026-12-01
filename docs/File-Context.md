# File event ranking with logon and device history

This pilot asks whether strictly earlier logon and device events help rank annotated CERT r5.2 file events at arrival. Start with the comparison and evaluation below, then use the reproduction command to inspect the recorded outputs.

## Comparison

Score observed file opens and writes. Use logon and device as candidate context. The source audit matched 5,304 distinct events to the three raw streams across 97 of 99 cases. Within that population, 2,004 matched file events represent 69 cases in scenario families 1, 3, and 4. A case may have several annotated events. The answer key defines benchmark matches. It may be incomplete, and some matches are preparatory activity.

Each event has a source, raw ID, timestamp, user, computer, and action. Use the source timestamp as a local clock without an inferred time zone. A scope is the user, computer, or exact user–computer pair. For each source and scope, use the count in the prior hour and day and time since the most recent prior event. For an event at time t, the one-hour window includes t minus one hour and excludes t itself. Use a separate indicator for whether prior history exists. At 09:02, a connection at 09:01 can contribute. A connection also stamped 09:02 is excluded.

| Pass | File history | File, logon and device history |
| --- | --- | --- |
| Additive | Current file action, two media-direction flags, time of day, weekend, and file-history features | Same inputs plus history from both context sources and indicators for a logon or device connect in the past hour on the exact pair |
| Interactions | Add after-hours × file open and after-hours × recent pair file count | Same terms plus after-hours × recent pair logon, after-hours × recent pair device connect, and file open × recent pair device connect |

After-hours means before 08:00 or from 18:00 onward on the source clock. Use sine and cosine of the time of day, elapsed seconds and counts transformed with log(1 + value), a zero elapsed placeholder with the history indicator, and L2-regularized logistic regression. The additive arms also use the after-hours indicator. Raw IDs identify records, supply joins, and break queue ties. The features use no case labels or raw identity values.

## Chronological evaluation

Reserve the first seven calendar days from the first eligible file day to warm history. Find the 70% and 85% points by cumulative file targets after warmup. Assign the whole day containing each point to the later period. These cutoffs use observations alone. All arms see the same targets and use earlier available history across boundaries. Case IDs can cross cutoffs, so the comparison estimates forward performance on this stream.

Fit each arm on training events alone, with training-only standardization. Use labels through the join on source and raw ID, verifying timestamp, user and computer. Use the same three inverse regularization strengths (0.01, 0.1, 1) and select by validation average precision, breaking exact ties in favor of stronger regularization. An unmatched file event is benchmark background. Test labels are joined after model selection and test scoring.

The pilot uses a retrospective top 10 per source day to represent a small review queue. Sort by descending score, then ascending raw file ID. Report pooled average precision, event hits and recall, queue precision, distinct case hits and recall, and opens and writes where supported. Compare gained and lost cases and annotated events for each context arm against the matching file-only arm. Average precision summarizes precision across recall steps. At budget 10, a day with 2 matching events in its queue contributes 2 hits and 10 reviewed rows. Compare observed differences on this single chronological test period.

### Replay and evaluation

```text
read observations and assign whole-day chronological periods
for each file event at time t:
    for each enabled source and scope:
        derive counts and most recent observation from timestamps < t
    make the additive features and the fixed interaction terms
join development labels
for each of the four feature sets:
    fit three models on training rows
    select the model by validation average precision
    score the file test targets
join test labels and measure the same top-10 queue for each arm
```

For each source and scope, let `N(t)` count records with timestamps strictly before `t`. The count over a window of length `w` is `N(t) - N(t - w)`. The as-of lookup for each count and latest event excludes its lookup timestamp. This admits the left edge of the window and excludes the current group. The run checks this with an independent fixture that includes a tie, an exact window edge, missing history, and multiple scopes.

## Results

The held-out period ran from 15 March to 1 June 2011. It contained 131,729 file events, 510 distinct answer-key matches, and 23 represented cases. Each model ranked the same events and filled 790 review slots across 79 days.

| Model | Average precision | Matched events in queue | Queue precision | Cases in queue |
| --- | ---: | ---: | ---: | ---: |
| Additive, file history | 0.2961 | 160 of 510 | 20.25% | 18 of 23 |
| Additive, with logon and device context | 0.9827 | 326 of 510 | 41.27% | 17 of 23 |
| Interactions, file history | 0.2987 | 160 of 510 | 20.25% | 18 of 23 |
| Interactions, with logon and device context | 0.9844 | 327 of 510 | 41.39% | 17 of 23 |

Adding context in the additive pass brought 219 matched events into the queue and displaced 53. The interaction pass brought in 218 and displaced 51 relative to its own file-only baseline. In both passes, context removed the same family 4 case from the queue, and no new cases entered. Adding interactions to the context model changed three event hits into the queue and two out, a net increase of one, and preserved the same case set.

Family 4 supplied 492 of 510 matched test events. Sixteen of the 23 test cases also had annotated file events during development, including three in the training period. The test has 507 matched file opens and three matched writes. Every queued match was a file open. The observed gain concerns event ranking in this forward period, with limited evidence for unseen cases, other scenario families, or writes.

The additive context model is the simpler candidate for follow-up. A validation-only check can separate logon history from device history and compare a simple recent-device rule. If case coverage is the operational goal, a later comparison can test queue diversification at the same budget.

## Validation follow-up by context source

This comparison asks which history source accounts for the pilot gain and how much of it a fixed rule captures. The rule came from a descriptive inspection of the original test period. This follow-up is exploratory because the original pilot also used the validation period for model selection.

Compare four additive logistic models on the original validation file targets. All models use the same file inputs. Add logon history, device history, or both in the other three arms. Split the original training period at its 80% file-event point, assigning the entire boundary day to tuning. Fit and standardize on the earlier portion. Select regularization on the later portion using the original three settings and tie rule. Score the original validation period with the selected fit. The original test period supplies no features, scores, or metrics for this follow-up.

The rule scores 1 for a file open with `from_removable_media` false, at least one strictly earlier exact-pair logon in the prior hour, and zero recorded exact-pair device connects in that hour. The score is 0 otherwise. All five arms use the same fixed daily top 10 and raw-ID tie-break. Rule scores can tie. If fewer than 10 events trigger on a day, the remaining slots take score-zero rows using the same tie-break. Also count the total and matched triggers before applying the review budget.

```sh
python3 -B tools/file_context_sources.py --data Data/CERT --output runs/file-context-sources
```

The run saves validation scores, matching-event and case changes, family breakdowns, and checksums in the ignored output directory.

### Findings

Validation ran from 28 December 2010 to 14 March 2011. It included 130,787 file events, 842 distinct answer-key matches, and 33 cases. Each arm used 770 review slots across 77 days. Seven validation cases also appeared in fitting or tuning.

| Inputs | Average precision | Matched events in queue | Queue precision | Cases in queue |
| --- | ---: | ---: | ---: | ---: |
| File history | 0.3511 | 240 of 842 | 31.2% | 26 of 33 |
| File and logon history | 0.7363 | 377 of 842 | 49.0% | 24 of 33 |
| File and device history | 0.9740 | 448 of 842 | 58.2% | 28 of 33 |
| File, logon and device history | 0.9783 | 447 of 842 | 58.1% | 28 of 33 |
| Fixed rule | 0.8529 | 423 of 842 | 54.9% | 23 of 33 |

Device history supplied most of the improvement at this budget. Relative to file history alone, the device arm gained 279 event hits and lost 71, gained three cases and lost one. Adding logon history to that arm gained 10 event hits and lost 11, preserved exactly the same 28 cases, and slightly improved pooled average precision.

The rule matched 751 of its 786 triggers before the cap. The daily queue retained 423 matched triggers, all in scenario family 4. The device model surfaced 432 matches in family 4 and 16 in family 1. Its 28 cases included all 23 family 4 cases and five of nine family 1 cases. One family 3 case supplied two annotated events, and all arms missed both. The only annotated write was missed by all arms. Family 4 supplied 787 of the 842 matches.

The project owner selected the additive model with all three histories on 30 November 2026. At the pilot budget it surfaced the same 28 cases as the device arm and one fewer matched event, with slightly higher pooled average precision. The fixed rule remains a separate comparator. Broader scenario coverage and additional benefit from joint context remain open.

A separate daily sort and queue calculation agreed with the recorded event hits and queue sizes for all five arms. The [pilot study](#results) and this validation diagnostic have separate evidence bundles.

## Saved baselines

The active bundle in `baselines/file-context-v2` contains the fitted file + logon + device logistic model and the fixed file-context rule. The earlier device-only context fit remains in `baselines/file-context-v1` for reproducing the classical comparison. The logistic JSON preserves the selected regularization, ordered feature names, standardization means and scales, coefficients, and intercept. To score a feature row, subtract each saved mean, divide by its saved scale, multiply by its saved coefficient, sum the terms, and add the intercept. The rule JSON stores the four conditions used in the validation follow-up. Both can score replayed features without fitting again.

Export from the source-comparison evidence with the following command.

```sh
python3 -B tools/file_context_baselines.py \
  --data Data/CERT \
  --comparison runs/file-context-sources \
  --output baselines/file-context-v2
```

The export verifies the observation and replay code checksums, reloads both artifacts, and checks their scores and daily queues against the original 130,787 validation targets. The manifest binds the saved artifacts to their inputs and verification. Use `--logistic-arm device` to re-export the historical fit.

## Classical baseline comparison

This comparison used EdgeBank, MIDAS-R, and Isolation Forest at the same 10 reviews per day as the v1 baselines. Keep the source follow-up's fitting, tuning, and validation periods, event rows, plus the score and raw-ID tie-break. Fit the forests on the earlier fitting period and choose one of three configurations for each baseline by tuning average precision. Keep the first listed setting if tuning scores tie. The validation results below use the chosen settings. The original test period supplies no predictions or evaluation labels.

| Baseline | Inputs and score | Settings tried in order |
| --- | --- | --- |
| EdgeBank | Earlier file events on the directed user–computer pair. Binary novelty assigns 1 to unseen pairs. The inverse-count score is 1 divided by one plus the earlier count. | Infinite binary, seven-day binary, seven-day inverse count |
| MIDAS-R | Earlier file events on the pair, user, and computer. Use the maximum positive burst statistic across those scopes. This port uses exact counts for this small key space. | 60, 300, and 3,600 second ticks. Decay of 0.5 per tick throughout. |
| Isolation Forest | Negated scikit-learn sample score, using the existing causal summaries. Run one file-only forest and one file-plus-device forest to match the logistic inputs. | 256, 1,024, and 4,096 training samples per tree. 150 trees and seed 42 throughout. |

For MIDAS-R, the tick number `k` is one plus the number of whole ticks since the first file event. For each scope, decay prior recent mass by 0.5 for every tick elapsed and add one hypothetical focal observation to both the recent count `a` and cumulative count `c`. When `k > 1` and `a > c/k`, the score is `(a - c/k)^2 * k^2 / (c * (k - 1))`. Otherwise the score is zero. Commit all genuine observations only after computing scores for their timestamp. For instance, two file rows at the same time on a pair use the same earlier pair count and contribute two together after scoring. An independent prefix calculation checks the recurrence including tied timestamps and skipped ticks. [MIDAS paper](../Reading%20Library/Bhatia-et-al-MIDAS.pdf) · [Temporal link anomaly benchmark](../Reading%20Library/Postuvan-et-al-Temporal-Link-Anomalies-v2.pdf)

```sh
python3 -B tools/file_context_classical.py \
  --data Data/CERT \
  --followup runs/file-context-sources \
  --baselines baselines/file-context-v1 \
  --output runs/file-context-classical
```

### Classical results

All arms scored the same 130,787 validation file events, with 842 distinct answer-key matches and 33 represented cases. The queue used 770 reviews across 77 days.

| Baseline | Selected setting | Average precision | Event hits | Queue precision | Cases surfaced |
| --- | --- | ---: | ---: | ---: | ---: |
| EdgeBank | Seven-day inverse count | 0.0622 | 50 | 6.5% | 20 |
| MIDAS-R | One-hour ticks | 0.2137 | 94 | 12.2% | 17 |
| Isolation Forest, file | 4,096 samples per tree | 0.0637 | 141 | 18.3% | 30 |
| Isolation Forest, file plus device | 4,096 samples per tree | 0.7768 | 382 | 49.6% | 28 |
| Saved logistic, file plus device | C = 1 | 0.9740 | 448 | 58.2% | 28 |
| Saved rule | Fixed | 0.8529 | 423 | 54.9% | 23 |

Device history increased Isolation Forest's event hits from 141 to 382 and changed case coverage from 30 to 28. The forest with file history alone surfaced every case in the saved logistic queue plus two others, one each in scenario families 1 and 3. EdgeBank also surfaced the family 3 case. These are separately capped queues. The overlap identifies a candidate for a combined queue, whose performance at the same budget remains unmeasured.

The device logistic model leads on individual event ranking in this comparison. The file-only forest leads on distinct cases. The rule is a compact benchmark for the dominant scenario family. The classical detectors fit without labels. Tuning used an earlier labeled period, and the logistic fit used training labels directly. The two forests use one seed and a small sample-size grid. Family 4 supplies 787 of 842 validation labels, and the family 3 result concerns a single case.

The next candidate question is whether a small, fixed share of the review budget reserved for the file-only forest adds distinct cases to the active logistic baseline on an independent evaluation. Define the queue, overlap handling and event-retention criterion before evaluating it.

The run independently checked MIDAS-R against the exact strict prefix on a fixture, verified queue hits with a second sort, and reproduced the saved logistic and rule scores without refitting. Local results and score vectors are in `runs/file-context-classical`. Owner review of this comparison is pending.

## Typed versus pooled histories

This comparison asks whether preserving relation types improves file-event ranking given the same source observations. Both arms use the same seven focal file features and all strictly earlier file, logon, and device rows. Only the history representation changes. For each user, computer, and exact user–computer pair, compute whether earlier history exists, the gap to the latest earlier event, and counts in the previous hour and day. The pooled arm computes one set per scope. The typed arm computes each set separately by source. The pooled counts equal the sum of typed counts, and the pooled gap is the smallest available typed gap. The run verifies these equalities across all feature rows.

Both arms use additive logistic regression, training-only standardization, and the same regularization search from the source comparison. They use the same fitting and tuning periods and score the original validation period. The two extra recent-action indicators from the active baseline are excluded from the matched pair. That baseline and the fixed rule are evaluated from their saved artifacts. The typed design has 43 predictors and the pooled design has 19. The comparison estimates the value of retaining types in these summary representations, including the resulting difference in feature count.

Use the original 10-review daily queue for each arm. For the rule-negative analysis, an event is eligible when it fails the rule predicate, before any review cap. Report average precision among those rows and count how many of their annotated events and cases appear in each model's original full queue. A separate comparison records gains and losses against the rule's actual capped queue, including matching events that triggered the rule and fell beyond its daily cap. This is exploratory evidence on the existing validation population.

```sh
python3 -B tools/file_context_typing.py \
  --data Data/CERT \
  --reference-run runs/file-context-sources \
  --baselines baselines/file-context-v2 \
  --output runs/file-context-typing
```

### Results

All four arms scored the same 130,787 validation targets, including 842 annotated events across 33 cases, and used 770 review slots over 77 days. The rule-negative subset contains 130,001 targets, including 91 annotated events across 11 cases.

| Model | Overall average precision | Total hits / 842 | Cases / 33 | Rule-negative average precision | Rule-negative hits / 91 | Rule-negative hit cases / 11 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pooled history | 0.4645 | 306 | 27 | 0.0070 | 6 | 4 |
| Typed history | 0.9788 | 446 | 28 | 0.8129 | 14 | 5 |
| Saved three-history logistic | 0.9783 | 447 | 28 | 0.8128 | 15 | 5 |
| Fixed rule | 0.8529 | 423 | 23 | 0.0007 | 0 | 0 |

Both matched models retained all 23 cases from the rule queue. Pooled history added four family 1 cases. Typed history retained those four and added one more family 1 case. Relative to pooled history, typing brought in 219 matched events and displaced 79. Of the net gain of 140 events, 132 came from rule-positive events and eight from rule-negative events.

On rule-negative events the typed model improved ranking substantially, and the full queue still surfaced only 14 of the 91 matches. All rule-negative hits from the models came from family 1. No arm surfaced the two rule-negative family 3 matches or the 36 rule-negative family 4 matches. The saved model and the matched typed model surfaced the same cases, with 15 and 14 rule-negative hits respectively.

The raw case and event identifiers, paired gains and losses, and family breakdowns are in `runs/file-context-typing/results.json`. The stored validation scores and checksums support reproduction. A separate sort reproduced the queue sizes and annotated hits for all four arms. Both saved references reproduced their earlier scores exactly.

## Set versus chronological history

This comparison asks whether the order of the observed events improves case coverage beyond a set of the same events and the saved typed summaries. It uses the original fitting, tuning, and validation file targets, the same fixed rule, and 10 review slots per day.

For a focal file event at time t, take up to the 16 latest distinct timestamps in the prior 24 hours on the exact user–computer pair, excluding t. Each timestamp group stores six counts, one per action across file, logon, and device. A group with a file open and a device connect at the same prior timestamp contains both counts without assigning an order within the group. Retain counts using log(1 + count), and pad missing groups with all-zero vectors on the left. Both arms also get the active baseline's 45 shared focal and typed summary features, which include user and computer scopes beyond the exact pair. Standardize those shared features on the fitting period alone.

The chronological arm presents groups from oldest to newest. The set arm orders the same group vectors lexicographically by their counts, so every permutation of the input groups yields the same set representation. The resulting matrices differ only in the positions of those group vectors. The group vectors carry no timestamp values. Both arms retain the same time-gap summaries in the shared features. The comparison measures the value of relative order among the selected timestamp groups.

Use the same shared feature preparation and a 24-unit, one-hidden-layer ReLU network on the flattened group slots plus the summary features. Train with Adam, learning rate 0.003, batch size 2,048, L2 parameter 0.0001, and a weight of 16 on annotated fitting rows and 1 on the remaining fitting rows. Run eight passes for each of seeds 42, 43, and 44 in both arms. Choose the first checkpoint with the best average precision on the earlier tuning period. Average the three selected models' logits per arm for the main result. Record each seed pair separately to see whether the effect repeats.

Measure overall event and case hits and their paired changes. The primary question is how many distinct cases each full queue surfaces through an annotated event for which the rule never fires. Before the run, require one net additional such case in the ensemble and in at least two of three paired seeds, with no more than a 5% relative loss of total annotated event hits against the set ensemble, to justify following up on order. The saved logistic scores and the fixed rule provide the existing reference. This is exploratory evidence on the original validation population.

```sh
python3 -B tools/file_context_order.py \
  --data Data/CERT \
  --reference-run runs/file-context-sources \
  --baselines baselines/file-context-v2 \
  --output runs/file-context-order
```

### Results

All arms scored the same 130,787 validation file events. There were 842 annotated events across 33 cases, including 91 annotated events across 11 cases for which the rule never fired. Each queue had 770 slots over 77 days.

| Model | Overall average precision | Event hits / 842 | Cases / 33 | Rule-negative average precision | Rule-negative hits / 91 | Rule-negative cases / 11 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Set ensemble | 0.9938 | 451 | 28 | 0.7263 | 16 | 5 |
| Chronological ensemble | 0.9948 | 451 | 28 | 0.7745 | 16 | 5 |
| Saved three-history logistic | 0.9783 | 447 | 28 | 0.8128 | 15 | 5 |
| Fixed rule | 0.8529 | 423 | 23 | 0.0007 | 0 | 0 |

The two matched ensembles surfaced the same 28 cases and the same 16 rule-negative events across five family 1 cases. Chronology brought 38 annotated events into the overall queue and displaced 38. All three paired seeds found the same five rule-negative cases. Chronology's per-seed changes in rule-negative event hits were +2, +1, and 0. The study did not meet the predeclared case-gain criterion. The difference in rule-negative average precision measures ranking across the subset, and each full queue contained the same rule-negative positives.

Both models had 3,433 fitted parameters. Sixty percent of the fitting, tuning, and validation targets filled all 16 history slots. These results concern order within the bounded exact-pair window and the shared typed summaries. A strict-prefix fixture covers simultaneous timestamps and the 24-hour window boundary. A raw-event calculation independently verified selected histories across fitting, tuning, and validation, and a separate daily sort reproduced annotated hits for every arm. Both saved comparators reproduced their scores exactly.

The local evidence in `runs/file-context-order` includes all scores, checkpoints, the decision criterion, and exact case and event changes.

## Reproduction and evidence

Run from the repository root with Python and the dependencies in [requirements.txt](../requirements.txt).

```sh
python3 -B tools/file_context.py --data Data/CERT --output runs/file-context
```

The run writes selected settings, period sizes, data and code hashes, metrics, and case and event changes to the ignored output directory. The local review record is `runs/file-context/results.json`. Keep raw identifiers and answer-key content in local evidence.

Implementation verification is complete. The rerun reproduced every test score. A separate calculation reproduced the chronological cutoff, annotation counts, daily queues, case hits, and average precision. Owner review of the findings is pending.

### Evidence inventory

Each local run directory contains `results.json` with the exact population, metrics, and settings, and a compressed score array. Study sections describe the aggregate findings. The result records also retain the case and event identifiers for queue comparisons.

| Study | Scored period | Local run |
| --- | --- | --- |
| [File-context pilot](#results) | Original test | `runs/file-context` |
| [Source comparison](#validation-follow-up-by-context-source) | Original validation | `runs/file-context-sources` |
| [Classical detectors](#classical-results) | Original validation | `runs/file-context-classical` |
| [Typed and pooled summaries](#typed-versus-pooled-histories) | Original validation | `runs/file-context-typing` |
| [Set and chronological histories](#set-versus-chronological-history) | Original validation | `runs/file-context-order` |

The evidence review checked score array lengths and finiteness, case and event numerators, review budgets, and both baseline manifests against the saved source comparison. The original baseline exporter for the classical run is archived alongside its evidence as `runs/file-context-classical/file_context_baselines.py`. Its checksum matches the recorded run. The active exporter remains in `tools/`. The [saved-baselines section](#saved-baselines) identifies the model and rule to carry into the graph study.

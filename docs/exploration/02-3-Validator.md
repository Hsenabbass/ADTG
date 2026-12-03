# 2.3 — Validator

Use the standalone **32-neighbor validator** as the CERT default and the comparison baseline for each new dataset. It reads the temporal and context fields from the fixed M2.1 history. It scores each event at arrival without a TGN checkpoint or a second review pass. [M2.1 history contract](02-1-Preprocessing.md#evidence-at-arrival) · [Validator implementation](../../tools/m2_validator_arrival.py)

## M3 handoff

The neighbor is the sole M2.3 selection. Retire the other validators and review policies from the candidate list, including forest promotions, Gaussian or centroid transition reviews, endpoint voting and TGN score blends or restart fallbacks. The earlier tests found tradeoffs that depended on the dataset, the period or the review objective. Future validator exploration starts with new ideas evaluated against this baseline.

At 50 alerts per source day on the three standard CERT weeks, the neighbor hit 101 of 268 labeled events and reached 13 of 22 distinct cases. Across 203 additional development dates it hit 582 of 2,123 labeled events and reached 27 of 48 distinct cases. For comparison, forest promotions on those 203 dates increased hits to 599 at the same case count. A ten-slot transition review reached 32 cases with 561 hits. These are development results. The baseline designation for new datasets makes no claim about which model will win there.

## Fit, score and queue

1. Build a temporal and context feature row from the event’s marks and strictly earlier source, target and pair history. Use the dataset’s declared observation start, clock and fixed windows. Call `neighbor_inputs` on M2.1 preprocessing in both fitting and scoring.
2. On CERT, fit on four earlier days, calibrate on the next three, then score the following week. Keep timestamp ties together at split boundaries. A relation gets its own reference bank with at least 128 fitting rows. Otherwise it uses the pooled bank. The fitted transform uses the ranks of supported, varying features and records availability when it varies.
3. For each event, take its mean Euclidean distance to the 32 nearest fitting examples, using all available examples if the bank is smaller. Score that distance by its upper-tail frequency on the calibration rows. A relation uses its own calibration distribution with at least 30 rows and the pooled distribution otherwise. Larger scores receive higher priority.
4. At source-day close, take the top 50 across relations using the existing evaluator’s deterministic event-key tie order. Annotations enter only after the ranking is frozen. [Daily queue implementation](../../tools/file_context_baselines.py)

## Verification

Run `python -B tools/check_m2_neighbor.py` in the M1 environment to check the fixed-history input, sparse relations, chronological boundaries and arrival scoring. With the local development artifacts, add `--runs runs` to verify the evidence and score hashes and replay the three frozen CERT score vectors. The standalone implementation matched all 50,219 August, 49,086 October and 47,548 December scores exactly. [Verification script](../../tools/check_m2_neighbor.py)

## Hybrid Chow–Liu validator with 32 shared neighbors

The hybrid asks whether a joint timing-and-context neighborhood improves the four-cue validator. For each arrival, it selects **one set of 32 earlier events of the same relation**. Those events supply the reference for time (T), structure (S), context (C) and, with the R switch on, cross-relation compatibility (R). The implementation is ready for its first run. Its runtime behavior and detection performance are unverified. [Shared-neighbor implementation](../../tools/m2_shared_neighbor_graph.py) · [Earlier comparison of joint and separate neighborhoods](#choosing-cues-for-a-chowliu-graph)

### How one event is scored

Consider a file write at night. A search by time alone might find nighttime reads, and a search by context alone might find daytime writes. A single joint search requires each neighbor to resemble the event on both dimensions. Using those same examples, the validator can then ask whether an unfamiliar workstation or an unexpected device history is unusual *among comparable file events*.

1. **Build a bank before fitting the graph.** Split by focal event type. Take its timing and context columns from fixed M2.1 preprocessing. Use the focal relation’s columns only. Pooled history, previous-relation fields, structural familiarity and TGN output have no role in retrieval. Fit the existing rank-to-normal transform on bank rows. It includes a coordinate for availability when availability varies.
2. **Find the 32 neighbors once.** Rank eligible rows by Euclidean distance over the transformed T and C coordinates together. Bank and query rows each need an observed input among the retained coordinates in both families. A bank with fewer than 32 eligible rows abstains. A tie at the cutoff goes to the earlier bank row in stable replay order. The bank stays frozen through graph fitting, calibration and evaluation.
3. **Read the four cues from the same indices.** T and C explain the joint distance. S and R measure how unusual the event’s value is relative to those neighbors. Missing S or R values reduce support within the original 32. They never trigger another search.

| Cue | Measurement |
| --- | --- |
| T and C | For each neighbor, let its total distance be $d$. Divide each family’s sum of squared coordinate differences by $d$. An exact match contributes zero to both families. Average each contribution over the same 32 rows. T + C reconstructs the mean joint distance before calibration, up to floating-point rounding. |
| S | Compute the [four-cue model’s two-sided pair unfamiliarity](#cue-definitions) for the arrival and bank events. Count how often a neighbor has at least as large a value as the arrival. |
| R | Use the frozen TGN’s genuine-event incompatibility for the arrival and each bank event, each computed from history available at its own arrival. Count how often a neighbor has at least as large an incompatibility. |

For S and R, add one to the exceedance count and to the number of neighbors with an available value. Take the negative natural logarithm of that fraction. For example, if 2 of 24 supported neighbors have at least as unfamiliar a pair, the local tail fraction is 3/25. An unavailable focal value or fewer than eight supported neighbors makes that cue unavailable. Eight is an initial design choice. The maximum support is 32, so extreme local scores can tie even when the underlying values differ.

### Training, switches and controls

The candidate reuses the four-cue model’s TGN training, donor matching and chronological stage boundaries. The shared neighbors operate in validator fitting and scoring. In R-off mode, the TGN trains on the ordinary objective and the validator fits T/S/C. In R-on mode, the same switch adds the auxiliary compatibility loss, produces arrival-time R logits for bank and query events, and enables the R leaf. Keeping the training recipe fixed isolates the change to the validator. [Training and graph rules](#matched-training-and-scoring)

Fit the T/S/C Chow–Liu forest on a later interval than the neighbor bank. Fit the optional R leaf using the same stable-parent rule as the four-cue candidate. Calibrate final priorities on a third interval, then score the evaluation interval. Unsupported R falls back to the core priority. A relation without enough reference data receives neutral priority.

Each run saves the per-event cue matrix in T/S/C order with optional R, and the number of supported neighbors for S and optional R. The score archive includes the graph core, final priority, ordinary TGN score and a joint-neighbor control calibrated directly on T + C. R-on adds the raw incompatibility and an independent-R control. The joint-neighbor control uses the hybrid’s restricted inputs and bank; the historical standalone neighbor has a broader input schema. For later evaluation, compare those controls at the same budget and inspect which cases enter or leave the queue.

### Running the candidate

The fixed CERT runner accepts the existing August, October and December folds. The following commands illustrate the single R switch. They require the M1 environment, prepared observations and fresh output paths.

```sh
python -B tools/run_m2_tscr.py --shared-neighbors --pair october --no-use-r --output runs/m2-hybrid-off/october
python -B tools/run_m2_tscr.py --shared-neighbors --pair october --use-r --output runs/m2-hybrid-on/october
```

For a comparison on the four samples from the previous four-cue run, use the native sample runner. It reads the local study adapter and saved contracts under `runs/m1-four-cue-validator-v1` and the companion preprocessing and dataset adapters under `runs/m1-fixed-preprocessing-comparison-v1`. It checks the sample, stage boundaries and accepted swap counts against the saved study. It fits the requested TGN mode and saves scores in the original evaluation order. The supported dataset names are `cert`, `spedia`, `theia` and `atlas`. The native CERT sample uses the shortened October training history from that comparison. [Fixed CERT runner](../../tools/run_m2_tscr.py) · [Native sample runner](../../tools/run_m2_shared_neighbor_samples.py)

```sh
python -B tools/run_m2_shared_neighbor_samples.py --dataset spedia --no-use-r --output runs/m2-hybrid-native-off/spedia
python -B tools/run_m2_shared_neighbor_samples.py --dataset spedia --use-r --output runs/m2-hybrid-native-on/spedia
```

## Four-cue TGN and graph validator candidate

The candidate tests whether an event’s action is incompatible with its history in other relations, after accounting for unusual timing, structure and context. A single switch enables the cross-relation training loss and the validator’s relation cue together. The implementation targets the fixed CERT file, logon and device development folds. Implementation testing, training and evaluation are pending. The standalone neighbor remains the comparison baseline. [CERT runner](../../tools/run_m2_tscr.py) · [Cue construction and graph](../../tools/m2_tscr_graph.py)

### Cue definitions

Each event supplies at most one number for each question. The core uses the fixed M2.1 preprocessing interface. Each question uses strictly earlier observations and any marks visible at arrival.

| Cue | Question | Measurement |
| --- | --- | --- |
| Time (T) | Is the timing unusual for this type of event? | Mean distance to up to 32 earlier same-type examples in the focal relation’s temporal columns, using the existing neighbor coordinate transform. These include endpoint and pair recurrence and hour-of-day history. |
| Structure (S) | How familiar is this user–computer pairing from both sides? | Compute the pair’s fraction of the user’s earlier events and its fraction of the computer’s earlier events, both within the focal relation. Subtract the geometric mean of those shares from one. An endpoint with no reference makes S unavailable. A new pair between two known endpoints scores one. |
| Context (C) | How unusual is the observed action or mark on this pair? | Take the largest pair-level categorical mark surprisal from M2.1. File events include activity and both removable-media flags. The pair estimate borrows from user and computer estimates, which borrow from the relation. |
| Relation (R) | How compatible are the current action and marks with genuine history from another relation on this pair? | For each supported nonfocal relation, apply its trained compatibility head to the current marks, both endpoint memories for that relation and the relation’s prior evidence. Use the negative of the lowest supported compatibility logit. |

For example, a file write to removable media can have high C because the pair rarely performs that action. An earlier device connection on the same pair gives R evidence with which to judge the write. Whether that evidence raises or lowers its priority depends on what the head learned. An absent device history contributes no device logit. A different supported relation, such as logon, can still contribute.

### Matched training and scoring

Both modes construct the same ordinary contrasts, donor plan, replay schedule and initial network. Only genuine events update memory. R-off trains the ordinary TGN. R-on adds the existing binary contrast loss at weight 0.5 through a separate compatibility head for each nonfocal relation and the shared TGN memory. A positive example pairs focal marks with genuine earlier history. Its negative replaces that relation’s history and endpoint memories with the donor’s. The standard sampler matches coarse prior volumes. The candidate also requires earlier exact-pair history on both sides and matching base-two bins of one plus the elapsed seconds since the pair’s last event of the replaced type. Inference uses a focal/nonfocal type combination only if it supplied at least 30 accepted training swaps.

On each fold, the TGN fit ends seven source days before the registered validation boundary. Keep the final checkpoint after ten epochs. Of the seven reserved days, use the first three for the timing bank, the next two for cue calibration and graph fitting, and the last two for final priority calibration. The validation week follows. All boundaries keep equal timestamps together. Each event type needs 30 observations per reference stage to produce a fitted validator. An unsupported type receives neutral priority.

1. **Calibrate each cue.** Within the event type, count how many available reference values are at least as large as the new value. Add one to the count and reference size and take their ratio. Convert that upper-tail fraction to a normal score clipped to ±6. Constant cues and cues with fewer than 30 reference values abstain.
2. **Fit the core.** Estimate pairwise correlations of the T, S and C normal scores on jointly observed rows. For a pair with at least 30 observations, multiply its correlation by the sample size divided by the sample size plus five. Cap its magnitude at 0.995. Retain up to two strongest links with Gaussian mutual information of at least 0.02. For each active root, sum the negative log upper tails of its own score and each child’s score conditional on its parent. Average over active roots within each connected component, then add the components. A missing intermediate cue connects the available endpoints using the product of the intervening correlations.
3. **Attach R.** The core links stay fixed. Select the strongest R-to-core link that passes the same support and information thresholds on the full graph-fitting period and both chronological halves, with consistent correlation sign. Without a qualifying link, use R’s own upper tail. With a link, use the one-sided residual of R given its parent. If that parent is unavailable at arrival, use R’s marginal tail.
4. **Produce comparable priorities.** Convert the core statistic to a negative log empirical tail on the final calibration interval. Calibrate core-plus-R separately for each pattern of available core cues among R-supported events. With fewer than 30 such calibration rows or unavailable R, emit the core priority exactly. A separate independent-R diagnostic uses the same events and its own calibration. These scores express rarity. Incident labels enter only in a subsequent evaluation.

### Candidate entry point and evaluation

From the repository root in the M1 environment, the following commands would fit the two modes for August. Use fresh output directories under ignored local storage. October and December use the corresponding fold names.

```sh
python -B tools/run_m2_tscr.py --pair august --no-use-r --output runs/m2-tscr-off/august
python -B tools/run_m2_tscr.py --pair august --use-r --output runs/m2-tscr-on/august
```

Each fit writes a TGN checkpoint, fitted relation validators, training trace, contract and scores in the original validation-export order. The contract records the switch, boundaries, accepted swap counts, fitted links and artifact hashes. Both modes return the ordinary TGN ranking, core ranking and final priority. R-on also records the raw R cue and an independently added R ranking. Compare the core arrays across modes, inspect how often R was available by relation, and compare independent and linked R at the same 50 alerts per source day. Report distinct cases, event hits, fold case recall and average precision against the standalone neighbor. The reference lengths, thresholds and choice of strongest supported R logit are initial design settings. No four-cue performance result has been measured.

## Choosing cues for a Chow–Liu graph

Does a graph gain more from better input cues or from learning which cues depend on each other? Two development comparisons used the same 146,853 events on the three standard CERT weeks, with 50 alerts per source day across file, logon and device. Each run froze all three weeks of scores before evaluation. The weeks had prior exposure. The second comparison followed inspection of the first.

The first comparison used three questions about the current event type. Is the hour unusual for this user? Is the time since the last event unusual for this user–computer pair? Is the action unusual for the pair? An expanded version added one question for each other event type about how far the elapsed time since that type last occurred on the pair departs from the pair’s usual interval. The cue for the current type is unavailable. The scorer calibrated each available cue against four earlier days of same-type events and pulled low-support estimates toward neutral with prior strength five. It used the next three days to calibrate each combined score by event type.

The second comparison used two broader questions. How far is the event from its 32 closest earlier examples when comparing only timing? How far is it when comparing only context? Each bank used the same four-day reference as the standalone validator. The next three days supplied distances for calibration and tree fitting. Both comparisons used Fisher’s independent-cue combination as a control. The symmetric Chow–Liu model used the same calibrated cues, learned a separate tree per event type and omitted links below 0.02 mutual information. This threshold measures how much observing one cue tells us about another under the fitted model. [Comparison runner](../../tools/m2_validator_cue_comparison.py)

| Cues and scoring rule | Distinct cases / 22 | Event hits / 268 | Mean fold average precision |
| --- | ---: | ---: | ---: |
| Three direct cues, Fisher | 3 | 3 | 0.19% |
| Three direct cues, Chow–Liu | 3 | 3 | 0.18% |
| Expanded direct cues, Fisher | 4 | 4 | 0.20% |
| Expanded direct cues, Chow–Liu | 3 | 3 | 0.19% |
| Timing distance alone | 12 | 88 | 10.89% |
| Context distance alone | 11 | 54 | 3.22% |
| Separate timing and context distances, Fisher | 13 | 89 | 19.48% |
| Separate timing and context distances, Chow–Liu | 13 | 84 | 12.16% |
| Recorded standalone neighbor on joint timing and context | 13 | 101 | 12.71% |

On file events, the expanded graph linked the gap since the last device event to the file recurrence gap in all three weeks. This repeatable link yielded little case coverage. With the two neighborhood cues, the tree linked timing and context for file events on two weeks, logons on two and device events on none. The independent combination had higher mean average precision and five more hits at the daily budget. The joint neighbor found the most events. The two experiments used different calibration sequences, so the change across cue designs includes the calibration change. The comparison of combiners within each design holds the inputs and calibration fixed. These results support testing individual cues and their incremental value before promoting a learned dependency.

Reproduce in the M1 environment using the frozen evidence cache and pinned validator sources from the [earlier comparison](#evidence-and-controls). Use new output paths. The measured runs are `runs/m2-validator-cue-comparison-v2` and `runs/m2-validator-cue-neighborhood-v1`. Each records the fitted edges in `progress.json`, score hashes for each week and evaluation in `results.json`.

```sh
python -B tools/m2_validator_cue_comparison.py --output runs/m2-validator-cue-repeat
python -B tools/m2_validator_cue_comparison.py --neighborhoods --output runs/m2-validator-cue-neighborhood-repeat
```

## Earlier exploration

Define a common input for each piece of evidence, including its scope, reference, availability, confidence or support where defined, and earliest usable time. Consider an additive score, a flat learned combiner, and a graph or another dependency model. In the validator graph, nodes represent evidence questions and edges represent dependencies to test. For example, novelty and component crossing may describe the same unusual pairing. A combiner should be able to account for the overlap if the evidence supports it.

Use the same evidence, scoring rows, decision deadline, and review budget across the compared validators. If a delayed review is explored, give its comparison arms the same later observations and report the effect of the later deadline separately. Define behavior when evidence is missing or duplicated.

## Isolation Forest on frozen TGN memory

Test whether ADTG Temporal Graph Network (TGN) memory improves the feature-only Isolation Forest. The design supports a fresh TGN with R-on or R-off. In a later run, fit the chosen variant on the selected CERT training window, freeze its weights, and replay events in timestamp order. Read the endpoint memories immediately before scoring. Append the 16 memory values for each endpoint and each of the three relations to the existing focal and history features. Use matching fresh forests on the augmented and original inputs. [ADTG model definitions](../Three-Relation-Study.md#models) · [Fixed CERT comparison](../milestones/01-Competitor-Reproduction.md#cert-results)

Compare the augmented forest with the feature-only forest and the new TGN's compatibility head on one fixed CERT validation split. Use the same rows and the 50-alert daily budget. Check that replay reproduces the new TGN's validation scores before fitting the augmented forest. The two forests test whether the added memory improves ranking under the same scoring method.

The configuration defaults to R-on and accepts `r_on=False` for the ordinary objective. Both modes expose the same feature-only and memory-augmented heads. Each forest uses 320 trees and 2,048 rows per tree. The structure creates fresh estimators and exposes a memory capture step for a supplied frozen encoder. [Candidate structure](../../tools/m2_tgn_forest_head.py)

### December CERT result

Both memory-augmented forests used 96 added memory features from fresh TGN fits. The replay reproduced each fitted TGN's validation scores exactly before the forest was fitted. Compared with the typed-only forest, R-off memory lowered AUROC by 4.58 percentage points and standard R-on memory lowered it by 11.81 points. Average precision also fell in both comparisons. All three forests reached zero of seven cases at 50 alerts per day. This result applies to direct concatenation of the memory with the existing features on this fold. [Pilot results](../milestones/02-Component-Exploration.md#results)

## Calibrated forest and TGN score blend

The December pilot motivates combining the two anomaly scores. The standalone forest led the full ranking and the standard R-on TGN reached a case at the alert budget. Fit fresh models on the earlier part of the selected CERT training period and reserve its final seven source-clock days for unlabeled calibration. Keep the original validation week. The TGN updates its memory as calibration events arrive, before it scores validation events. [Score blend runner](../../tools/run_m2_score_fusion.py)

Map each score to its percentile among the earlier scores from that model. Use the fraction below it plus half the fraction tied. For example, with calibration scores 0.2, 0.4, 0.4, and 0.8, a score of 0.4 maps to 0.50. Scores outside the calibration range map to zero or one. Average the two percentiles with fixed equal weights. Report AUROC and average precision for the blend and the two raw component scores, plus event hits and case recall at 50 alerts per day. Record the number of validation scores outside each calibration range.

On the December split, the reserved week contains 48,035 calibration events, leaving 255,789 fitting events and the original 47,548 validation events. Compare the three arms within this run. The runner defaults to the standard R-on TGN and accepts `--r-off`. It freezes scores before opening validation annotations. A two-epoch synthetic check with each R setting verified ties and tails, score alignment, the blend, and the alert budget.

### December CERT blend result

The blend roughly doubled average precision relative to either standalone score and reached eight events in two cases at 50 alerts per day. It surfaced six file events, one logon event, and one device event. It retained the standalone TGN's case and reached one additional case. The standalone typed forest had the highest AUROC. All validation scores were within their respective calibration ranges. This one-seed pilot used the standard R-on TGN. [Follow-up results](../milestones/02-Component-Exploration.md#calibrated-score-blend)

The ignored `runs/m2-score-fusion-v1/december/` directory holds the contract, fitted components, calibration and validation scores, and `results.json`. Verification independently rebuilt the blend from the saved calibration scores and checked the rankings and alert counts. To reproduce in the M1 environment, use a fresh output directory.

```sh
python3 tools/run_m2_score_fusion.py --pair december --output runs/m2-score-fusion-repeat/december
```

## Validators on the four preprocessing families

Can an arrival score or a later review improve case coverage over the recorded R-on TGN at 50 alerts per source day? Use the three fixed M1 CERT r5.2 development folds. August, October and December contain 8, 9 and 7 annotated cases, respectively. The 146,853 validation events contain 268 labeled events. The shared queues admit 1,050 alerts. Compare case recall by giving each fold equal weight. Average precision (AP) uses the full ranking within each fold. All fits use observational data, and each comparison freezes all three score arrays before joining annotations. [Fixed folds](../milestones/01-Competitor-Reproduction.md#fixed-cert-development-splits)

### Evidence and controls

Reuse the 543 M2.1 columns for structural, temporal, context and graph evidence. The adapter reads each event's marks and strictly earlier histories at the source, target and exact pair. Missing comparisons retain their availability masks. A supported count of zero remains a measurement. For example, two synthetic file arrivals had one earlier logon each at their respective pairs, with ages of eight and three seconds. A third file arrival had no earlier logon or supported component comparison. The four preprocessing regression fixtures passed. Row-level checks against the August export reproduced the pair counts and elapsed-time availability for a file, logon and device arrival. The restored TGN reproduced all three original validation score arrays exactly. [Evidence extraction](../../tools/m2_validator_evidence.py) · [Preprocessing checks](../../tools/check_m2_preprocessing.py)

Husein's separate branch tested eight hand-built clues on the original 81-day CERT validation population. Its strongest individual clue used a department directory. The current inputs include historical interaction groups and their affinity. These give a different reference population. For the matched short-fold comparison, reuse the branch's calibration and combiners at commit `7c8cd30` on ten common inputs. They cover the TGN logit, relation-specific and pooled pair shares, source burst and hour, pair recurrence, action rarity, group affinity, weak-component crossing and source peer activity. The public branch's six synthetic probes passed locally, including checks for duplicated clues, missing evidence and support shrinkage. [Branch issue and controls](https://github.com/Hsenabbass/ADTG/blob/7c8cd30df9524963f46d52ec61de1ef503397544/docs/exploration/02-3-Validator.md) · [Matched scoring runner](../../tools/m2_validator_study.py)

The ten-input comparison uses the last seven days of the upstream training interval as an unlabeled reference. The full-feature forest comparison fits 256 isolation trees on the first four of those days with 1,024 rows per tree and seed 42. On the standard folds, calibration starts three days before the first observed validation timestamp. On the complete-date replications it starts three days before the first scoring date at midnight. For each score, count reference scores of the same relation at least as high, add one, and divide by the reference population plus one. Take the negative natural logarithm so a small upper-tail fraction gives a high priority. For fewer than 30 same-relation references, use the pooled reference. The joint score averages the forest and TGN log tail scores. The initial short-fold reference was included in upstream TGN training. The longer replay below uses an entirely subsequent reference. [Forest and calibration comparison](../../tools/m2_validator_review.py)

| Method | August / October / December cases | Mean case recall | Mean AP | Event hits / 268 |
| --- | --- | ---: | ---: | ---: |
| Frozen R-on TGN | 2 / 6 / 0 | 30.56% | 1.208% | 26 |
| TGN, calibrated within relation on three days | 3 / 7 / 1 | 43.19% | 2.355% | 43 |
| Forest on the four M2.1 families | 1 / 2 / 2 | 21.10% | 1.230% | 14 |
| Joint TGN and four-family forest | 3 / 7 / 1 | 43.19% | 4.399% | 53 |
| Forest on ten calibrated clues | 1 / 5 / 2 | 32.21% | 2.226% | 26 |
| Per-relation symmetric Chow–Liu graph on ten clues | 2 / 3 / 1 | 24.21% | 0.875% | 22 |

The joint score added ten event hits to the calibrated TGN at equal case counts by fold. Its 1,050 alerts comprised 244 file, 653 logon and 153 device events. Those queues reached 50 labeled file events, three logon events and zero device events. The ten-clue calibrated mean and Fisher controls reached zero cases. The covariance-adjusted Fisher control reached two fold-level cases, and Cauchy combination reached six. The conditional TGN model, which estimated median and upper-quantile logits from the preprocessing features, reached four fold-level cases. Full arm-level results, allocations and timing are in the ignored `runs/m2-validator-ladder-v1/` and `runs/m2-validator-review-v1/` directories.

### Review passes

A same-deadline second pass can promote a row when an earlier event of another relation at the same source or exact pair also has a high score. Look back one hour and exclude equal timestamps. A delayed version can also use the nearest later event per other relation, up to one hour or source-day close, whichever comes first. Every validation row can move. The two-pass version reads neighbors' arrival-only priorities, which bounds information at the same review deadline. All variants used the same daily workload. On the short folds they retained the calibrated TGN's 3 / 7 / 1 case counts and found 40–43 labeled events versus 43 for the unrevised priority. A separate pass discounted repeated high-priority events at one source. At arrival it reached 33 events, and at day close it reached 21. Both reached 3 / 6 / 1 cases. The frozen arrival ranking was the same-information control available at either review deadline. [Event review implementation and timing probes](../../tools/m2_validator_event_review.py)

### Longer chronological comparison

Use the earlier three-relation study's recorded frozen R-on and R-off rankings on its previously scored 81-day validation population. Align every row by relation, original event ID, timestamp and action. For M2.1 initialize the observation clock 35 full source days before the original validation start date and allow cumulative history to grow from there. The original TGN retains its recorded longer history. Reserve the first partial validation day and seven full days before opening the comparison. The remaining 73 source dates contain 491,005 events, 1,602 annotations and 38 cases. Score all 3,650 alert slots, including the partial final day. This comparison measures performance over a longer, previously examined development population. [Original split](../Three-Relation-Study.md#chronological-split) · [Population construction](../../tools/m2_validator_longitudinal.py) · [Walk-forward scoring](../../tools/m2_validator_walk_forward.py)

| Method | Cases / 38 | Hits / 1,602 | AP |
| --- | ---: | ---: | ---: |
| Frozen R-on TGN | 21 | 111 | 1.52% |
| Fixed relation-calibrated R-on TGN | 27 | 232 | 2.64% |
| Fixed joint TGN and forest | 27 | 330 | 5.58% |
| Weekly relation-calibrated R-on TGN | 27 | 203 | 2.32% |
| Weekly four-family forest | 24 | 406 | 9.39% |
| Weekly joint TGN and forest | 29 | 444 | 11.60% |
| Daily joint TGN and forest | 29 | 451 | 10.65% |
| Weekly ten-clue Chow–Liu graph | 13 | 49 | 0.51% |

Weekly refresh fits the forest on four earlier complete dates and calibrates on the next three complete dates, then scores up to seven following dates. Daily refresh uses the same seven-day reference and advances it one day. Fixed scoring keeps the first reference throughout. Weekly joint scoring reached 426 file, 15 logon and three device annotations. Daily refresh added seven event hits at the same case count and lower AP. Absolute case counts give credit once per case across all 73 dates. The run also preserves results per seven-day block, by relation, and for R-off in `runs/m2-validator-walk-v1/results.json`.

### SPEDIA development comparison

Apply the same ten evidence questions and scoring methods to SPEDIA v2's six relations. Use the recorded R-on checkpoint's original validation scores as the unlabeled reference and rank all 10,836 test rows. The reference interval was previously used to select the checkpoint. SPEDIA's established endpoints are full-test AUROC and AUROC on 2,471 events from agents seen in training. The frozen TGN scored 72.00% and 60.84%, the joint full-feature forest and TGN scored 83.54% and 57.90%, and the ten-clue forest scored 70.74% and 72.33%, respectively. The joint score's full-population gain accompanied a loss on seen agents. SPEDIA has event labels and supplies no equivalent CERT case-recall comparison. All test events fell on one source date. Raw R-on, the neighbor, the joint forest and TGN, and the ten-slot profile review each hit 50 of 50 alerts. Uniform selection on this date would yield 47.27 labeled events in expectation. Only one of the neighbor alerts came from an agent seen in training. [Transfer runner](../../tools/m2_validator_transfer.py) · [SPEDIA protocol](../milestones/01-Competitor-Reproduction.md#spedia-v2-development-split)

### Neighbors and separate evidence families

The strongest initial CERT queue used the mean distance to 32 earlier events of the same relation. Fit on four days and calibrate on the next three. For each temporal or context column, map an observed value to its midrank among earlier observed values, then to a standard normal quantile clipped to ±4. Leave a missing coordinate at zero and add a separate indicator when availability varies in the reference. A column needs at least 30 observations. With fewer than 128 fitting events of the current relation, use the pooled fit. When the pooled fit also has fewer than 32 rows, the scorer uses all available rows. The final score is the relation-calibrated upper tail of the mean Euclidean distance. Its units are comparable to the calibrated TGN priority. [Neighbor implementation](../../tools/m2_validator_neighbors.py) · [Matched finalists](../../tools/m2_validator_finalists.py)

| Arrival score | August / October / December cases | Event hits / 268 | Mean fold AP |
| --- | --- | ---: | ---: |
| Strongest mark surprisal across endpoint roles | 1 / 3 / 0 | 4 | 0.33% |
| Context-only forest | 4 / 8 / 3 | 64 | 6.74% |
| Temporal-only forest | 3 / 8 / 2 | 67 | 12.98% |
| Mean of separate temporal and context forest scores | 4 / 8 / 3 | 68 | 16.82% |
| Temporal and context neighbors | 4 / 8 / 3 | 101 | 12.71% |
| Mean of neighbor and calibrated R-on scores | 4 / 8 / 3 | 68 | 9.44% |

The neighbor queue used 308 file, 438 logon and 304 device slots across the three folds. Its 15 of 24 fold-level case memberships correspond to 60.58% mean case recall. Against the same inputs, reserving a neighborhood for the scoring source gave 3 / 1 / 1 cases. Excluding that source from the comparison gave 4 / 8 / 3 and 102 hits. Two directly learned alternatives also fell short. A second relation TGN fitted on the final seven training days with the recorded ordinary contrasts reached 1 / 1 / 0 cases and eight hits. Its flat readout control reached 3 / 2 / 0 and 15. A graph based on the joint empirical tails of family scores passed the duplicate, missing and complementary input probes. On the short folds it preserved the two-family additive control's 4 / 8 / 3 cases, with 71 versus 68 hits and lower AP. [Source-conditioned comparison](../../tools/m2_validator_peers.py) · [Recurrent validator](../../tools/m2_validator_recurrent.py) · [Dependency probes](../../tools/m2_validator_dependency.py)

### Exact comparison with Husein's branch

A second replay restored the original frozen TGN from the beginning of the archive and exactly reproduced all 522,399 original validation logits for both R settings. This supplied 35 prior dates of logits for the first review block. The M2.1 evidence starts at the same observation origin as the 73-date analysis above. It includes the first partial validation date here. Each weekly update uses four complete prior dates to fit and the next three complete prior dates to calibrate. The first reference comes from the upstream fitting interval. Only original validation rows enter the queues. The 81 dates contain 40 annotated cases, 1,666 labeled events and 4,050 alert slots. [Checkpoint replay](../../tools/m2_validator_archive.py) · [Evidence and evaluation](../../tools/m2_validator_longitudinal.py)

| Method | Cases / 40 | Event hits / 1,666 | AP |
| --- | ---: | ---: | ---: |
| Frozen R-on TGN | 21 | 115 | 1.44% |
| Weekly relation-calibrated R-on | 27 | 204 | 2.34% |
| Weekly context forest | 31 | 534 | 10.14% |
| Weekly temporal forest | 26 | 684 | 22.52% |
| Mean of separate temporal and context forest scores | 29 | 688 | 27.99% |
| Weekly temporal and context neighbors | 33 | 562 | 10.46% |
| Branch department–destination clue | 32 | 880 | 25.82% |
| Branch Cauchy combination | 28 | 246 | 3.93% |
| Branch covariance-adjusted Fisher combination | 30 | 244 | 5.40% |
| Branch per-relation Chow–Liu graph | 29 | 534 | 23.38% |

The branch comparison restored its eight original clues, static December 2009 directory, float32 evidence cache precision and support shrinkage of five. All compared scores used the same daily ordering for ties. Using the branch's original event-index tiebreak instead reproduces its 879 department-clue hits and 32 cases. The neighbor queue included all 32 of those cases and one more. Only 812 alerts were identical across the two 4,050-slot queues. The one-case difference gives little basis for preferring a method on case coverage alone. The directory clue reached 318 more annotated events under matched ties. This comparison changes the evidence available to each method. [Pinned branch replay](../../tools/m2_validator_branch_controls.py) · [Independent queue audit](../../tools/m2_validator_audit.py)

The neighbor queue selected 1,347 file, 1,023 logon and 1,680 device events, reaching 409, 109 and 44 annotations respectively. All 426 annotations from the seven missed cases were device events. Their best daily ranks ranged from 507 to 4,176. Budgets of 25, 50 and 100 still reached 33 cases, with 343, 562 and 764 event hits. Uniform random resolution of every cutoff tie gives an expectation of 33.00 cases and 563.1 hits at 50. The independent check reconstructed AP with entire tied-score groups and rebuilt every shortlist queue separately from the research evaluator.

### A graph review at day close

Fit eight diagonal Gaussian profiles to each relation's temporal and context coordinates on the same four fitting days as the neighbor validator. For each endpoint role, learn how often the current profile follows the previous profile at that endpoint, given the current relation and elapsed time. The gap boundaries are five minutes, one hour and one day. Equal-time events see only the preceding distinct timestamp. A conflicting group at that timestamp has its own state. Shrink each conditional distribution toward the current relation's profile frequencies with 32 reference observations. Calibrate source and target surprise separately on the following three days, then average them. The control scores the identical profile assignments by their marginal frequencies. [Graph and timestamp probes](../../tools/m2_validator_transitions.py)

Both priorities use information available when the event arrives. At day close reserve ten slots for the highest graph priorities, then fill the rest of the 50 by neighbor priority, skipping duplicates. Every eligible event can enter. Compare with holding the original neighbor priorities until the same close. In the archive the reviewer replaced 748 of 4,050 alerts. Its deepest promotion had ranked 8,885th that day. AP for a daily rank orders events across dates by their position within their own queue. On the archive it fell from 8.92% for the original daily order to 6.39% after review. The continuous arrival score had 10.46% AP. [Review policy](../../tools/m2_validator_graph_review.py)

| Day-close method, seed 42 | Standard cases by fold / hits | Archive cases / hits | Earlier 21-day periods, cases by fold / hits |
| --- | --- | --- | --- |
| Neighbor alone | 4 / 8 / 3 · 101 | 33 / 40 · 562 | 6 / 5 / 6 · 198 |
| Reserve ten by marginal profile frequency | 4 / 7 / 3 · 93 | 33 / 40 · 497 | 5 / 5 / 6 · 187 |
| Reserve ten by conditional profile transition | 5 / 7 / 3 · 93 | 35 / 40 · 488 | 5 / 7 / 8 · 197 |
| Reserve ten by transition between observed marks | 4 / 7 / 3 · 92 | 34 / 40 · 480 | 6 / 7 / 8 · 194 |
| Reserve ten by gap alone | 4 / 7 / 3 · 96 | 33 / 40 · 494 | 5 / 5 / 6 · 194 |

Conditioning on the source alone or the target alone reached 34 archive cases, with 494 and 492 hits respectively. Averaging both role priorities reached 35. The full graph found two additional archive cases, both with only device annotations. The 748 entrants included five labeled events, while the displaced alerts included 79. The reviewed queue allocated 1,332 file, 1,142 logon and 1,576 device alerts, hitting 339, 104 and 45 labeled events respectively. Including 8,712 additional, strictly earlier state updates from the first partial archive date changed the two endpoint priorities on 1,736 and 1,745 rows but preserved the 35 cases and 488 hits. [Boundary replay](../../tools/m2_validator_boundary.py) Reserving five or 25 graph slots reached 34 or 36 cases, with 528 or 365 hits. At ten slots, two additional mixture initializations reached 36 cases each with 487 and 491 hits. Shuffling previous profiles within the same fitting relation and gap bucket reached 34 at seed 42. On the earlier 21-day periods, the shuffled arm returned 5 / 5 / 6 cases. The observed-mark control uses the same transition tables and tie rules with the event's available categorical marks as states. [Edge ablations](../../tools/m2_validator_graph_ablation.py) · [Independent queue audit](../../tools/m2_validator_graph_audit.py)

Keeping all temporal and context inputs while changing the graph's predecessor distinguishes cross-relation features from explicit cross-relation edges. At seed 42, looking up the previous event **of the same relation** at each endpoint reached 6 / 7 / 4 cases and 97 hits on the standard weeks, 37 cases and 490 hits on the archive, and 5 / 8 / 9 cases and 205 hits on the 63 dates. Looking up only the last *other* relation reached 4 / 7 / 4, 35 and 5 / 6 / 7 cases respectively. Restricting the neighbor coordinates to the focal relation reduced event hits from 101 to 58 on the standard weeks and from 562 to 500 on the archive. The combined evidence can help even when a same-relation predecessor gives the better review. [Feature and predecessor ablations](../../tools/m2_validator_cross_relation.py)

The 21-day periods are the last 21 complete dates before each original M1 validation start date. They contain 426,230 observations, 1,061 labeled events and 10 / 11 / 13 case memberships in the three periods. All 3,150 alerts count. The original study used these dates in training. This replication fitted fresh recorded R-on and R-off models before the seven-day reference preceding the first reviewed week. It locked the ten-slot rule, eight profiles and seeds 42–44, and froze all nine weekly comparisons before reading annotations. Raw R-on reached 2 / 3 / 5 cases and 24 hits, calibrated R-on reached 2 / 4 / 8 and 45, and MIDAS-R reached 2 / 4 / 5 and 85. The neighbor queue reached 147 file, 38 logon and 13 device events. The seed-42 graph reviewer reached 141, 37 and 19. Seeds 43 and 44 reached 20 and 21 fold-level case memberships. [Population, recordings and evaluation](../../tools/m2_validator_replication.py)

Across the standard weeks, earlier 21-day periods and original archive, some cases recur. Independent reconstruction found 72 distinct annotated cases among these populations. The neighbor reached 49 and the seed-42 graph review reached 55, gaining seven and losing one. The marginal-frequency reserve reached 48 and the observed-mark transition reached 54. On the three standard weeks alone, both primary queues reached 13 of 22 distinct cases. Under 256 paired random tie orders, the archive graph reached 35 cases every time versus 33 for the neighbor. On the 63 dates the graph reached 16–17 distinct cases versus 14 every time. On the standard weeks both reached 13 every time. [Frozen tie permutations](../../tools/m2_validator_review_ties.py)

The weekly refresh date can change the graph fit. Repeating the archive comparison at all seven weekly start offsets kept the neighbor at 33 cases, with 562–638 event hits. The ten-slot graph reached 35–38 cases and the marginal control reached 33 at every offset. Daily refresh gave 33 cases and 604 hits for the neighbor and 38 and 554 for the graph. One of 261 mixture fits reached the 80-iteration limit. It converged after another 24 iterations, changing 504 of 11,878 subsequent profile assignments for that relation. The reported comparisons use the original iteration limit. Ties broken by the neighbor priority and deferring the graph reserve when its fitted context was absent both preserved the original archive result of 35 cases and 488 hits. [Refresh schedules and convergence check](../../tools/m2_validator_refresh_phase.py) · [Graph support controls](../../tools/m2_validator_supported_review.py)

These are descriptive development comparisons. Repeated model design on the standard weeks and archive limits inference about a new population.

A second locked comparison used eight complete weeks from April 27 through June 21, 2010, ending before the earliest M1 warmup. Fit the two recorded TGN objectives on March 9 through April 19 after seven warmup days. Reserve April 20–26 for initial validator preparation and refresh the validator weekly. All 399,611 scoring rows and both checkpoints were frozen before opening annotations. Over 2,800 alerts, both primary queues and the directory clue reached the two annotated cases. The neighbor hit 65 of 80 labeled events, the ten-slot graph review hit 64, the department clue hit 11, raw R-on hit 29 and calibrated R-on hit 39. The neighbor's continuous-score AP was 27.31%. The small case denominator limits what these 56 dates add to case-coverage evidence. [Earlier-period locked comparison](../../tools/m2_validator_earlier_period.py)

A delayed reviewer can use the next endpoint profile observed within one hour, limited by the source-day close and the end of the observation phase. Fit its transition tables only on successors available before the fitting cutoff. The comparison arms use the identical day-close population and may read the same later observations. On the archive the future-profile reviewer reached 37 cases with 490, 488 and 492 hits at seeds 42–44. At seed 42, using only the presence and timing of the next event reached 33 cases and 507 hits. Five minutes of later history reached 33 cases and 508 hits. On the 63 dates a one-hour profile review reached 20, 20 and 24 fold-level cases. The five-minute review reached 16 at seed 42. Establishing both endpoint successors or their absence took the full hour at the median on each standard fold. The day-close comparison gave every arm the complete eligible queue. Early irrevocable delivery is measured separately below. [Successor definitions and deadline test](../../tools/m2_validator_delayed_graph.py)

A separate confirmation covered July 6–19, September 4–17 and November 3–16, 2010. These 42 dates immediately precede the three 21-day periods. All six weekly comparisons, the three graph seeds and both checkpoint recipes were registered and frozen before the annotation join. The 289,299 events included 487 annotated events and 7 / 14 / 8 case memberships. At 2,100 alerts, the neighbor reached 7 / 6 / 6 memberships and hit 170 events. Its mean fold AP was 6.23%. Raw and calibrated R-on reached seven and eight memberships with 33 and 35 hits respectively. The unrestricted predecessor graph reached 19, 20 and 22 memberships at seeds 42–44, with 159, 160 and 163 hits. The same-relation graph reached 18, 19 and 19. The one-hour successor reached 19, 18 and 18. Among 27 distinct cases, both the neighbor and seed-42 unrestricted graph reached 17, with one case gained and one lost. The three-seed vote reached 18. This confirmation supports retaining the neighbor as the default and the immediate graph as an optional case-coverage experiment. [Locked periods](../../tools/m2_validator_earlier_period.py) · [Independent confirmation and vote audit](../../tools/m2_validator_confirmation_audit.py)

A further 42 complete dates immediately preceded those three periods. The two TGN checkpoints used for each period predate its reference week. Extending their replay reproduced each earlier frozen logit before scoring the new dates. The 289,920 events contained 495 labeled events and 23 fold-level case memberships. At 2,100 alerts, the neighbor reached 14 memberships and hit 149 events. The graph reached 15 and hit 141. A reviewer that nominated an event only when both endpoint tail probabilities were at most ten divided by that day's event count filled 216 of 420 possible reserved slots. It reached 15 memberships and hit 145 events. Keeping the same count of nominations on each date and taking the original graph order reached 15 and hit 146. The evidence favors retaining the fixed rule as the main graph comparison. [Checkpoint replay and nomination controls](../../tools/m2_validator_earlier_period.py)

### Distinct cases across the locked dates

The four additional comparisons span 203 disjoint dates, 1,405,060 arrivals, 2,123 labeled events and 10,150 alerts per method. Count each case once across all periods. For the timing columns, order a case's annotated timestamps within those dates and treat simultaneous annotations as one opportunity. Daily-rank AP pools equal queue positions across dates. The score arrays are frozen before the official annotation join. [Independent chronology audit](../../tools/m2_validator_graph_audit.py)

| Method | Cases out of 48 | Labeled events hit | Daily-rank AP | Cases reached at first annotated timestamp | Cases reached within first five |
| --- | ---: | ---: | ---: | ---: | ---: |
| Recorded R-on TGN | 19 | 120 | 0.34% | 3 | 12 |
| Relation-calibrated R-on TGN | 23 | 185 | 0.45% | 2 | 11 |
| Mean of temporal and context forests | 18 | 428 | 3.21% | 0 | 18 |
| Neighbor | 27 | 582 | 3.43% | 9 | 26 |
| Neighbor with ten marginal-profile slots | 26 | 546 | 1.96% | 8 | 26 |
| Neighbor with ten endpoint-transition slots | 32 | 561 | 2.06% | 8 | 26 |

The six distinct cases gained by the graph had only device annotations. The one lost case had device, file and logon annotations. Both queues reached 26 cases within the first five observed annotation times. For every case they both reached, their first associated alerts fell on the same source date. Six graph-reached cases first appeared in its queue after their fifth observed annotation time, compared with one for the neighbor. The two queues shared 8,293 of 10,150 alerts. Holding scores fixed and omitting each of the ten constituent periods in turn left the graph ahead by three to five distinct cases. Across the 203 dates it had more event hits than the neighbor on nine, tied on 171 and had fewer on 23.

All ten periods use the same CERT release, and some cases span periods. Their 203 source dates are disjoint from the 21 standard-fold and 81 archive dates.

Swapping the daily allocation and the within-relation ordering separates two ways the graph can change the queue. On the 203 dates, retaining the graph's file, logon and device quotas but choosing the highest neighbor scores inside each relation reached 27 cases and hit 584 events. Keeping the neighbor's quotas and choosing the graph order reached 33 and hit 534. The original graph reached 32 and hit 561. In the archive, the corresponding crossed controls reached 33 and 35 cases, respectively. When the control also matched the graph's daily quotas for each source and relation, choosing by neighbor score reached 32 cases and hit 560 events, of which 551 were also graph hits. Matching each target and relation gave the same counts. Matching each hour and relation reached 27 and hit 557. These results locate much of the case gain in the choice of endpoints receiving attention within each relation. The source- and target-matched totals leave the individual roles unresolved. [Exact allocation controls](../../tools/m2_validator_allocation.py)

A separate candidate gave each source at most one of its graph nominations and returned the unused slots to the neighbor queue. Choosing the highest-neighbor event among that source's graph nominations preserved 32 cases on the locked dates with 565 hits, and 35 archive cases with 501 hits. Choosing the highest-neighbor event from any relation at each nominated source lowered coverage to 29 and 33 cases. Preserving the nominated source and relation restored 32 and 35. This is a retrospective refinement of review composition. [Nomination controls](../../tools/m2_validator_allocation.py)

### How much profile structure does the reviewer need?

Keep the four-day fit, three-day calibration, endpoint transition table, gap buckets, smoothing and ten-slot budget fixed. An eight-centroid k-means fit uses distances to cluster centers on the same rank-transformed coordinates. A one-dimensional comparison assigns each event to one of eight fitting quantiles of its mean squared coordinate value. Each has a matched marginal-frequency control. Replaying the original Gaussian fits reproduced every original conditional and marginal daily rank in the four locked comparisons. The alternative encodings were designed after the original results were available. [Profile comparisons and replay guards](../../tools/m2_validator_graph_ablation.py)

| Fixed seed 42, all 203 dates | Distinct cases / 48 | Event hits / 2,123 | Daily-rank AP |
| --- | ---: | ---: | ---: |
| Neighbor | 27 | 582 | 3.43% |
| Gaussian transition | 32 | 561 | 2.06% |
| Centroid transition | 34 | 559 | 2.08% |
| Centroid marginal frequency | 26 | 545 | 1.95% |
| One-dimensional transition | 32 | 554 | 2.00% |

Relative to the neighbor, the centroid transition added eight device-only cases and lost one case spanning all three relations. Both methods reached 26 cases within the first five observed annotation timestamps. The centroid reached eight at the first.

The centroid review used 3,282 device, 3,339 file and 3,529 logon alerts, compared with 3,339, 3,337 and 3,474 for the neighbor. Its device-only case gains therefore occurred with 57 fewer device alerts. Omitting any one of the ten periods left it ahead of the neighbor by five to seven distinct cases.

Across all 203 dates, centroid seeds 42, 43 and 44 reached 34, 31 and 34 cases, with 559, 554 and 559 hits. Daily-rank AP was 2.08%, 2.05% and 2.08%. Each seed reached 26 cases within the first five annotated timestamps. Its matched marginal-frequency review reached 26 cases at each seed and hit 545, 545 and 552 events. Holding scores fixed and omitting each period in turn left the centroid review ahead of the neighbor by at least two distinct cases at every seed.

On the 81-date archive it reached 37, 36 and 38 cases at seeds 42–44 with 501, 491 and 492 event hits. On the 63-date replication the corresponding counts were 21, 19 and 23 fold-level memberships. Carry the centroid encoding as a simpler challenger inside the same graph review. Keep the Gaussian encoding as the originally locked reference. [Independent full-population audit](../../tools/m2_validator_graph_audit.py)

A relation with only one observed fitting profile supplies no competing transition outcomes. In a constant, entirely missing-feature fixture, the recorded smoothing still produced three different calibrated priorities as endpoint contexts changed. The serving interface exposes the number of occupied fitting profiles and can defer nominations for relations with fewer than two. The neighbor then fills the available slots. The CERT fits used all eight profiles in every relation on the standard folds and the archive. Four default ATLAS test rows lacked competing fitting profiles. Deferring them preserved the measured case and node counts. On the extended THEIA fit, all eight relations occupied all eight profiles. [Availability interface](../../tools/m2_validator_graph_stream.py) · [Constant-evidence and small-reference regressions](../../tools/check_m2_validator.py)

### History, metadata and delivery

Husein's department clue depends on how much earlier history the observer retained. The original branch and directory start gave 32 archive cases and 880 event hits. Starting the same count at the M2.1 observation origin, 35 days before the archive, gave 27 and 362. On the standard weeks the clue reached 4 / 7 / 2 cases and 33 hits from the M1 warmup origin. Using the original archive history to reserve ten department slots in the neighbor queue retained 33 cases and raised event hits from 562 to 662. The same policy on the 63 earlier dates reached 16 fold-level cases and 187 hits, against 17 and 198 for the neighbor. The directory is a December 2009 snapshot available before the scored events. [Matched history and metadata controls](../../tools/m2_validator_directory.py)

The group and mask definitions were checked at 188 real focal events spanning all three relations and 21 standard dates, including 157 events with a timestamp sibling. Rebuilding each event from its own observed fields and only strictly earlier raw observations reproduced all 543 values and their finite masks exactly. Three separate raw CSV traces verified the endpoint identities, pair counts, ages and activity surprise. The preprocessing adapter also passed regression fixtures for sparse pair addresses and a declared relation with zero historical observations. [Prefix reconstruction](../../tools/check_m2_validator_prefixes.py) · [Raw trace checks](../../tools/m2_validator_traces.py) · [Regression fixtures](../../tools/check_m2_validator.py)

A missing-history stress test kept every focal event eligible and suppressed only writes to history. Silencing one rotating relation for one hour out of each six during validation reduced the neighbor's 101 hits to 95 and cost one October case. Suppressing that relation for all six hours gave 53 hits and 4 / 8 / 1 cases. Under the same longer outage during both reference and scoring, the clean fit reached 39 events and refitting on the impaired evidence recovered 77. Duplicating the context columns four times kept the short-fold case counts but reduced hits from 101 to 89. Collapsing identical training columns made the score invariant to duplication while losing an October case. [History-loss experiment](../../tools/m2_validator_availability.py) · [Duplication controls](../../tools/m2_validator_redundancy.py)

An irrevocable dispatch comparison measured the cost of waiting. On the archive, issuing high-confidence neighbor alerts immediately at an empirical upper-tail probability of 0.001 or less, up to ten a day, and filling remaining slots at close reached the same 33 cases and 562 hits as the day-close neighbor. It issued 329 alerts early and identified 14 cases earlier than holding those same alerts until close, saving 198 case-hours in total. Issuing up to ten early hourly alerts instead reached 33 cases and 538 hits. The corresponding graph policy reached 34 cases and 489 hits against 35 cases and 488 hits with the full-day graph review. [Dispatch deadlines and identical-selection timing control](../../tools/m2_validator_dispatch.py)

The same early-neighbor threshold on the 203 locked dates dispatched 269 alerts before day close. Filling remaining slots by either the neighbor or the fixed graph review preserved all 10,150 selections in each corresponding day-close queue. Six cases were identified earlier, saving 86 case-hours relative to holding those same alerts until close. Both policies keep every early alert irrevocable. [Locked delivery schedules](../../tools/m2_validator_dispatch.py)

The start of observed history materially changed the queue. Keep the original TGN scores and all four fitting, three calibration and seven scoring days fixed. Rebuild both the validator reference and the queries from raw CERT observations with a different capture origin. With no earlier history before the four fitting days, the neighbor reached 0 / 2 / 1 cases and eight events. With 14 prior days it reached 4 / 7 / 2 and 75. With 90 days it reached 4 / 8 / 3 and 103, close to 101 hits from the original origins. The relation-calibrated TGN remained at 3 / 7 / 1 and 43 hits throughout. This tests an interrupted or newly started preprocessing feed with an existing upstream checkpoint. Recording capture start and reference maturity is necessary to interpret the queue. [Matched observation origins](../../tools/m2_validator_capture.py)

Restarting both the preprocessing feed and the TGN observer at the beginning of the reference week tests a separate deployment condition. Each checkpoint was fitted before that week. Clearing all endpoint memories, elapsed-time state and input histories gave the neighbor three case memberships and eight hits on the standard folds. At seeds 42–44, the relation-calibrated R-on reached six, four and nine memberships with 20, nine and 22 hits. Averaging it with the neighbor gave seven, five and four memberships with 27, 14 and 14 hits. With 14 days of earlier observations, the neighbor alone recovered to 13 memberships and 75 hits. All 18 original-origin checkpoint replays matched their archived reference and validation logits exactly. [Matched cold and restored observers](../../tools/m2_validator_capture.py)

Three four-week trajectories then followed 578,460 events after a full observer restart. Each used the same earlier-trained R-on and R-off checkpoints for the warm and cold arms, with identical replay boundaries from the common reference start onward. The 84 dates overlap the locked comparisons. In the first scoring week, the warm neighbor reached ten weekly case memberships and hit 75 labeled events. The restarted neighbor reached four and hit 18. Blending the cold neighbor and calibrated R-on reached five and hit 44. By the fourth scoring week, the restarted neighbor reached 11 and hit 85, against 12 and 98 for the warm neighbor. Using the blend only during the first scoring week raised the four-week total from 23 to 24 fold-level case memberships and from 185 to 211 hits. The warm neighbor reached 28 and hit 351. The comparison exposes a dependence on observation history and supports testing a temporary fallback after a restart. [Four-week observer recovery](../../tools/m2_validator_observer_recovery.py)

The original preprocessing reference participates in the standard TGN fit. A matched sensitivity study fitted ordinary and R-on checkpoints on the earlier training rows, held out the complete seven-day validator reference and repeated initialization at seeds 42–44 on all three folds. The December seed-42 replay reproduced the previously recorded pilot's calibration and validation scores exactly. Averaging the R-on and neighbor priorities reached 4 / 8 / 2 cases at each seed, with 64–71 event hits. [Held-out backbone fits](../../tools/m2_validator_backbones.py)

M2.2 supplied three seeds each for its mark-confidence and anchored conditional R checkpoints. Their seven-day reference scores participated in upstream fitting. At seeds 42–44, averaging the calibrated mark head with the neighbor reached 14, 14 and 15 fold-level memberships, with 71, 68 and 76 hits. The anchored R blends reached 15, 14 and 15 with 76, 66 and 76 hits. The standalone neighbor reached 15 and hit 101. The completed M3 training index supplied all 36 full-fit checkpoint and reference bundles for four objectives, three seeds and three folds. Paired R blends reached 13, 15 and 12 memberships with 67, 80 and 60 hits at the three seeds. The ordinary R-off blends hit 56–60 events and the original binary R-on blends hit 60–70. Across the twelve objective and seed settings the largest blended count was 80, against 101 for the standalone neighbor. [Checkpoint and reference verification](../../tools/m2_validator_replicates.py)

M2.2 then supplied independent seven-day references for all four seed-42 training objectives. All twelve checkpoint and score bundles passed the hash checks, and all three original R reference and validation vectors exactly matched the earlier held-out backbone study. With the same calibration and equal-weight blend, original R, paired R and mark-confidence R each reached 4 / 8 / 2 cases, with 70, 74 and 61 event hits. Anchored R reached 4 / 8 / 3 and hit 76 events at 10.73% mean fold AP. The standalone neighbor reached the same fold counts and hit 101 events at 12.71%. [Held-reference training design](../../tools/export_m2_training_reference.py) · [Score freeze and evaluator](../../tools/m2_validator_replicates.py)

The second standalone TGN and controlled altered-event readouts also failed to improve coverage. Using the 256 nearest R-on memory vectors to select reference events before measuring the 32-neighbor evidence distance reached 4 / 6 / 3 and 61 hits. Permuting the correspondence of memory and evidence on fitting rows reached 4 / 8 / 2 and 69. The standalone evidence distance reached 4 / 8 / 3 and 101. [Memory-conditioned reference search](../../tools/m2_validator_memory_neighbors.py) The altered-event controls also use the recorded compatibility head. [Altered-event readouts](../../tools/m2_validator_counterfactual.py)

### Cross-dataset results at the native endpoints

The SPEDIA reference contains the recorded validation rows from the R-on checkpoint. On all 10,836 test events and the 2,471 seen-agent events, the context and temporal neighbor scored 55.15% and 31.99% AUROC. The frozen R-on score reached 72.00% and 60.84%. On THEIA, use the eight directed system-call relations and endpoint types. The final 400,000 or more pre-test observations cover warmup, fitting and calibration, with timestamp ties kept intact. The 1,345,013 test events include 104 labeled events. The R-on, temporal forest and neighbor priorities each reached zero in 100 alerts. Their AUROC values were 74.30%, 72.75% and 58.08%. [SPEDIA implementation](../../tools/m2_validator_transfer.py) · [Provenance adapters and metrics](../../tools/m2_validator_provenance.py)

ATLAS has a node-level target. Score each test edge, then use the largest incident edge score for each node. On 752,581 test edges, 168,361 incident nodes and 48 labeled nodes from ten cases, the temporal forest reached three cases and five labeled nodes in 100 alerts. The R-on score reached one case and one labeled node. The context forest reached two cases and two labeled nodes. The neighbor score reached zero. These development outcomes limit the scope of the CERT result. The provenance projections use millisecond timestamps, separate source and destination role namespaces, declared operations and endpoint-type marks. Sparse address coding in M2.1 preserved the feature outputs on a dense-versus-sparse regression fixture and allowed both real graphs to run. [Adapter regression test](../../tools/check_m2_validator.py)

The original native neighbor queue spent all 100 ATLAS alerts on one of 20 operations and all 100 THEIA alerts on one of eight system-call types. A day-close control ranks events within each operation and takes one from each in turn, using the original score to decide among operations at equal within-operation ranks. On THEIA this lifted the raw TGN from zero to six of 104 labeled events and left the neighbor at zero. On ATLAS it lifted the temporal forest from three to four of ten cases, with six labeled nodes, and the neighbor from zero to three cases and four labeled nodes. Reallocating alerts can supply part of the apparent model improvement. Uniform selection within the neighbor's new operation and date allocations would reach 2.47 ATLAS cases in expectation. Compare allocation policies on the same base scores. [Operation allocations and conditional random baseline](../../tools/m2_validator_allocation.py) · [Independent native audit](../../tools/m2_validator_native_audit.py)

Starting the ATLAS observer 529,020 rows before test covers almost 24 hours. With the original fitting and calibration rows and the longer history, the temporal forest reached three cases and four nodes. Extending the fitting span while keeping its sample size at 32,768 and retaining the calibration rows gave three cases and six nodes. The corresponding neighbor reached zero and two cases. On THEIA, extending the observed history to 800,000 rows covered 16.28 hours. The neighbor and temporal forest still reached zero events in the original queues. These comparisons use the native millisecond clocks. [Reference boundaries](../../tools/m2_validator_provenance.py)

On the default ATLAS preparation, reserving ten slots by marginal profile frequency on top of the temporal forest reached five of ten cases and eight labeled nodes. The same-relation predecessor reached four cases and seven nodes, while the unrestricted predecessor retained three and five. On the 400,000-row THEIA preparation, every tested reserve returned zero hits with either base. With the 800,000-row observation history and extended fit, using only a predecessor of a different relation reached five of 104 labeled events with both bases at seed 42. Both independent profile initializations returned zero hits, as did matching its seed-42 operation quotas with the original temporal ranking. On default ATLAS, matching the marginal reviewer’s operation quotas with the temporal forest already reached five cases and seven nodes. Repeating the marginal profile fit at seeds 43 and 44 gave three cases and five nodes at both seeds. On the extended ATLAS fit, the marginal review reached three, five and three cases at seeds 42–44. Extending only the THEIA observation history while retaining its original fitting rows also left the cross-relation reviewer at zero. These comparisons retained the native source-clock units, endpoint namespaces and full eligible populations. [Native graph controls](../../tools/m2_validator_native_profiles.py)

### Serving cost and delivery deadlines

With the features available, a single CPU worker scored the 146,853 standard events individually at 405 events per second overall. The fold-level 95th-percentile call times ranged from 4.25 to 4.88 ms. On the 522,399-row archive it scored 376 events per second individually, 614 in timestamp groups and 1,216 in one-minute groups. Every individual and grouped neighbor priority matched the corresponding frozen batch score exactly. A separate chronological implementation of the directed graph kept a current and preceding timestamp per endpoint role. It reproduced both role scores on every individual arrival in the standard folds and full archive. The centroid graph matched both batch role scores on every one of the same 669,252 arrivals, and its reconstructed daily ranks matched the frozen ranks. With individual calls, the centroid graph alone scored 1,154 standard and 1,189 archive events per second. Archive calls in groups of 257 rows reached 35,014 per second. The measurements used the local machine under concurrent research load and exclude upstream evidence construction. [Arrival interface](../../tools/m2_validator_arrival.py) · [Neighbor service measurements](../../tools/m2_validator_stream.py) · [Stateful graph replay](../../tools/m2_validator_graph_stream.py)

The ten-slot review can keep its daily memory bounded. Retain the best 50 neighbor events and ten graph nominees as scores arrive. At close, emit the nominees in neighbor order and fill the remaining places from the retained neighbor list, skipping duplicates. Every original event remains eligible to displace a retained entry. At most 60 entries suffice because any unretained neighbor already has 50 events ahead of it. This reproduced all 5,100 ordered alerts on the standard folds and archive, including lexical ties. Updating the two lists from existing scores took about 1.3 million archive events per second on the local machine. A separate replay ran the neighbor, the graph and the bounded queue together on individual preprocessed arrivals. Both Gaussian and centroid versions reproduced all 1,050 ordered alerts on the standard folds. Each processed 380 events per second. The fold-level 95th-percentile score-and-insert times were 2.49–4.68 ms. [Bounded queue and exact replay](../../tools/m2_validator_graph_review.py)

Rebuilding the full preprocessor on every admitted observation prefix tests availability and delivery together. At one-hour and 15-minute intervals it reproduced all 543 fields and all three neighbor and graph role scores for every standard-fold event. The hourly replay rebuilt 494 prefixes and took 1,476 seconds of service. Its 95th-percentile source-to-score delays were 3,483–3,488 seconds, and 3,019 rows missed one hour. The 15-minute replay rebuilt 1,889 prefixes and took 5,001 seconds. Its 95th-percentile delays were 902–903 seconds, and every row finished within one hour.

On December alone, 1,739 five-minute prefixes exactly reproduced all 543 fields and all three scores for 47,548 arrivals. Total service was 4,148 seconds, of which 3,997 went to prefix construction and indexing. The 95th-percentile delay was 302.4 seconds. All rows finished within 304 seconds, although 5,126 exceeded five minutes. Nine rows finished after source-day close. All 350 selected rows in each queue were ready at close. These measurements include raw prefix indexing and evidence construction. [End-to-end prefix replay](../../tools/m2_validator_end_to_end.py)

With fixed native evidence, a single worker served all 752,581 ATLAS and 1,345,013 THEIA test events. Grouping only identical timestamps gave 95th-percentile service delays of 566 ms and 1,894 ms respectively. One-second grouping gave 1,041 ms and 1,027 ms. All scores were ready within one minute. THEIA reproduced every batch score. ATLAS differed on 45 rows with timestamp grouping and 30 with one-second grouping, by at most 0.000029 calibrated units. An independent deadline audit found zero changes to either 100-alert queue. At one-second grouping, 47 ATLAS and four THEIA events became ready after their source date closed. [Service replay](../../tools/m2_validator_service_times.py) · [Deadline and queue reconstruction](../../tools/m2_validator_native_audit.py)

## Reproduction

Use the M1 Python environment and the recorded CERT observation exports and checkpoints. Run commands from the repository root. The runners verify local hashes and write scores before evaluation. The paths below are the canonical inputs used by downstream runners. For a clean reproduction use a separate checkout or fresh run tree. Raw traces, annotations, scores and case identifiers stay under ignored local paths.

```sh
python tools/m2_validator_evidence.py --output runs/m2-validator-evidence-v1
python tools/m2_validator_finalists.py short --output runs/m2-validator-finalists-short-v1
python tools/m2_validator_transitions.py short --output runs/m2-validator-transitions-short-v1
python tools/m2_validator_graph_review.py short --absolute --graph runs/m2-validator-transitions-short-v1 --output runs/m2-validator-graph-absolute-short-v1
python tools/m2_validator_evidence.py --reference-days 35 --families temporal context --output runs/m2-validator-history-v1
python tools/m2_validator_archive.py --output runs/m2-validator-archive-v1
python tools/m2_validator_longitudinal.py cache --archive runs/m2-validator-archive-v1 --cache runs/m2-validator-archive-cache-v1
python tools/m2_validator_finalists.py archive --output runs/m2-validator-finalists-archive-v1
python tools/m2_validator_transitions.py archive --output runs/m2-validator-transitions-archive-v1
python tools/m2_validator_graph_review.py archive --absolute --graph runs/m2-validator-transitions-archive-v1 --output runs/m2-validator-graph-absolute-archive-v1
python tools/m2_validator_replication.py freeze --output runs/m2-validator-replication-v1
python tools/m2_validator_replication.py evaluate --output runs/m2-validator-replication-v1
python tools/m2_validator_earlier_period.py freeze --output runs/m2-validator-earlier-period-v1
python tools/m2_validator_earlier_period.py evaluate --output runs/m2-validator-earlier-period-v1
python tools/m2_validator_earlier_period.py confirm-freeze --output runs/m2-validator-endpoint-confirmation-v1
python tools/m2_validator_earlier_period.py confirm-evaluate --output runs/m2-validator-endpoint-confirmation-v1
python tools/m2_validator_earlier_period.py reserve-freeze --output runs/m2-validator-reserve-confirmation-v1
python tools/m2_validator_earlier_period.py reserve-evaluate --output runs/m2-validator-reserve-confirmation-v1
python tools/m2_validator_graph_audit.py --locked-chronology --output runs/m2-validator-locked-chronology-v2
for population in short archive replication confirmation early56; do
  python tools/m2_validator_graph_ablation.py "$population" --profile-controls --output "runs/m2-validator-profile-controls-$population-v1"
done
for seed in 43 44; do
  for population in replication early56 confirmation; do
    python tools/m2_validator_graph_ablation.py "$population" --profile-controls --centroid-repeat --seed "$seed" --output "runs/m2-validator-centroid-$population-$seed-v1"
  done
done
python tools/m2_validator_graph_audit.py --locked-chronology --profile-encodings --centroid-repeats --output runs/m2-validator-profile-chronology-repeats-v1
```

To reproduce the raw-prefix and serving checks, run the following after creating the standard-fold evidence, profile controls and review scores above.

```sh
python tools/m2_validator_end_to_end.py --pair december --width 300 --output runs/m2-validator-five-minute-prefix-v1
for profile in mixture centroid; do
  python tools/m2_validator_stream.py short --queue-profile "$profile" --output "runs/m2-validator-live-queue-$profile-v1"
done
```

To reproduce the held-reference crossing, use the twelve seed-42 bundles in the M2.2 held-reference index and the three seed-42 original R vectors from the earlier held-out backbone run. For the full-fit comparison, use the corresponding 36-bundle M3 training index. The validator checks all checkpoint and score hashes and records a digest for every full validation vector before opening the annotations.

```sh
python tools/m2_validator_replicates.py --held-suite runs/m2-training-validator-held-v1/seed42 --finalists runs/m2-validator-finalists-short-v1 --output runs/m2-validator-held-objectives-v2
python tools/m2_validator_replicates.py --full-fit-index runs/m2-objective-reviews/m3-training-handoff.json --finalists runs/m2-validator-finalists-short-v1 --output runs/m2-validator-m3-backbone-crossing-v1
```

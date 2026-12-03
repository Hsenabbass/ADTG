# 2.3 — Validator

Use the standalone **32-neighbor validator** as the CERT default and the comparison baseline for each new dataset. It reads the temporal and context fields from the fixed M2.1 history. It scores each event at arrival without a TGN checkpoint or a second review pass. [M2.1 history contract](02-1-Preprocessing.md#evidence-at-arrival) · [Validator implementation](../../tools/m2_validator_arrival.py)

## M3 handoff

The standalone neighbor is the sole M2.3 selection. Keep it as the common comparison while evaluating the four-cue TGN, shared-neighbor Chow–Liu, and joint neighbor with optional R and structural evidence. The first two have frozen native development results. The current joint-neighbor revision needs a matched run and queue comparison. At the same budget, explain which events enter or leave the baseline queue and which cases those changes affect. [Open candidates](#open-candidates) · [Earlier decisions](#earlier-exploration)

At 50 alerts per source day on the three standard CERT weeks, the neighbor hit 101 of 268 labeled events and reached 13 of 22 distinct cases. Across 203 additional development dates it hit 582 of 2,123 labeled events and reached 27 of 48 distinct cases. For comparison, forest promotions on those 203 dates increased hits to 599 at the same case count. A ten-slot transition review reached 32 cases with 561 hits. These are development results. The baseline designation for new datasets makes no claim about which model will win there.

## Fit, score and queue

1. Build a temporal and context feature row from the event’s marks and strictly earlier source, target and pair history. Use the dataset’s declared observation start, clock and fixed windows. Call `neighbor_inputs` on M2.1 preprocessing in both fitting and scoring.
2. On CERT, fit on four earlier days, calibrate on the next three, then score the following week. Keep timestamp ties together at split boundaries. A relation gets its own reference bank with at least 128 fitting rows. Otherwise it uses the pooled bank. The fitted transform uses the ranks of supported, varying features and records availability when it varies.
3. For each event, take its mean Euclidean distance to the 32 nearest fitting examples, using all available examples if the bank is smaller. Score that distance by its upper-tail frequency on the calibration rows. A relation uses its own calibration distribution with at least 30 rows and the pooled distribution otherwise. Larger scores receive higher priority.
4. At source-day close, take the top 50 across relations using the existing evaluator’s deterministic event-key tie order. Annotations enter only after the ranking is frozen. [Daily queue implementation](../../tools/file_context_baselines.py)

## Verification

Run `python -B tools/check_m2_neighbor.py` in the M1 environment to check the fixed-history input, sparse relations, chronological boundaries and arrival scoring. With the local development artifacts, add `--runs runs` to verify the evidence and score hashes and replay the three frozen CERT score vectors. The standalone implementation matched all 50,219 August, 49,086 October and 47,548 December scores exactly. [Verification script](../../tools/check_m2_neighbor.py)

## Open candidates

The first two native pilots used the same capped samples and alert budgets as the TGN preprocessing comparisons. Compare their frozen rankings at the shared alert budget. The standard CERT fold path and the native path use different reference schedules. Keep their results labeled by population. [Frozen sample manifest](../../manifests/m1-native-development-v1.json)

| Candidate | Current evidence and next check |
| --- | --- |
| [Four-cue TGN](#four-cue-tgn-and-graph-validator-candidate) | Matched native R-on and R-off scores on all four datasets are frozen under `runs/m1-four-cue-validator-v1`. Check the fixed CERT fold path separately. |
| [Shared-neighbor Chow–Liu](#hybrid-chowliu-validator-with-32-shared-neighbors) | Native results are frozen under `runs/m2-shared32-native-v1`. Compare the graph with its joint-distance control and the standalone neighbor. |
| [Joint neighbor with R and S](#joint-neighbor-score-with-optional-r-and-s-evidence) | Run both arms of the current revision and verify identical N-only scores before interpreting the optional adjustments. The earlier anchored native pilot under `runs/m2-anchored32-native-v1` uses its own recorded contract. |

### Native pilot results

Each arrow shows R off to R on on identical evaluation rows. Hits count labeled events for CERT, SPEDIA and THEIA, and distinct labeled nodes for ATLAS. The quota is 50 event alerts per source day. AUROC uses the full event ranking or, for ATLAS, the maximum incident event score per node.

| Dataset | Positives / ranked units | Four-cue AUROC | Four-cue hits | Shared-neighbor AUROC | Shared-neighbor hits | Standalone neighbor AUROC / hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CERT | 81 / 49,086 events | 86.48% → 82.23% | 8 → 5 | 86.06% → 84.06% | 7 → 6 | 95.68% / 55 |
| SPEDIA | 10,244 / 10,836 events | 68.08% → 67.60% | 50 → 47 | 64.82% → 58.38% | 50 → 50 | 73.29% / 50 |
| THEIA | 104 / 150,002 events | 73.61% → 73.61% | 0 → 0 | 47.23% → 47.23% | 0 → 0 | 61.44% / 0 |
| ATLAS | 37 / 35,756 nodes | 78.76% → 78.76% | 2 → 2 | 88.23% → 89.28% | 2 → 2 | 91.43% / 6 |

On the shortened October CERT sample, the four-cue and shared-neighbor variants lost two and one cases respectively with R enabled. The shared-neighbor joint-distance control hit 18 events and reached six of nine cases. The standalone neighbor hit 55 events and reached eight cases. Preserve the joint-distance control to estimate the effect of the graph under the same retrieval inputs. The pilots used previously examined development populations.

### Joint neighbor score with optional R and S evidence

This candidate asks whether explicit cross-relation incompatibility (R) or structural unfamiliarity (S) can raise priority for events the broad 32-neighbor score (N) overlooks. All three variants start from the same N for each event. The current revision awaits a matched evaluation. [Validator implementation](../../tools/m2_anchored_neighbor_graph.py)

| Exported priority | Ordinary TGN training (R off) | TGN with auxiliary R training (R on) |
| --- | --- | --- |
| `n_only` | N | N |
| `n_r` | N | N + R adjustment |
| `n_r_s` | N + S adjustment | N + R adjustment + S adjustment |

Each column uses one TGN checkpoint for all three variants and exports its ordinary TGN score. The N-only ranking should agree across columns because its inputs and reference periods are independent of TGN weights. The two N–R–S columns can learn different S adjustments because R is a possible parent of S only in the R-on column.

#### Fitting and scoring an arrival

1. **Retrieve comparable events.** After TGN training, freeze a bank of earlier events using the standalone neighbor's full M2.1 timing and context schema, including pooled and other-relation history. Use a relation-specific bank at 128 fitting events and the pooled bank otherwise. Use both feature families together when the arrival and at least 32 bank events have observations in both. Otherwise use a supported single family, trying timing first. Resolve ties at the 32nd distance by bank order.
2. **Measure N, S and optional R.** N starts as the mean Euclidean distance to those 32 events. For S, compare the arrival's two-sided pair unfamiliarity with the values of the same neighbors. For R, do the same with the trained TGN's genuine-event incompatibility. Each local cue uses the negative log of its add-one upper-tail frequency and requires at least eight neighbors with a usable value and the same focal relation. Missing evidence never changes which neighbors were selected.
3. **Fit the dependency graph.** Use the next interval, separately for each focal relation and retrieval mode (joint, timing or context). Convert raw cues to normal scores using their earlier empirical ranks. Fit a constrained Chow–Liu forest in the order N, R, S. R can attach to N. S can attach to N or R. Select the strongest eligible parent using the existing shrunk Gaussian mutual-information estimate. An edge needs at least 30 paired values, information of at least 0.02, and the same correlation sign in the full interval and both chronological halves. A cue with no eligible edge uses its own distribution.
4. **Calibrate N and the extra evidence.** On the following interval, calibrate the joint or single-family distance by relation and retrieval mode. With fewer than 30 such arrivals, use the pooled distance reference for that mode. N is the negative log upper-tail frequency. For each extra cue with a parent, measure how far it lies above the value predicted by its parent, in residual standard deviations. An absent parent uses the child's marginal value, calibrated on earlier rows with the same parent availability. Apply an adjustment only with at least 30 calibration values for that route. An unsupported anchor receives zero priority.
5. **Add only unusually large residuals.** Let $p$ be the add-one upper-tail frequency of the extra cue's residual, or of its marginal value on an independent route. The adjustment is $\max(0,\log(0.05/p))$. For example, a residual with $p=0.01$ adds about 1.61 to N. One with $p=0.20$ adds zero. The 5% cutoff is a fixed design choice. Missing or unsupported extra cues contribute zero. Evaluation arrivals must follow the calibration period.

The historical standalone neighbor has a separate reference schedule and sparse-data rules. Keep it as an external comparison when evaluating the three variants.

#### Running all six configurations

The native runner uses the saved four-cue samples for `cert`, `spedia`, `theia` and `atlas`. Each invocation fits one TGN and exports three priorities in original evaluation order, along with the ordinary TGN score, raw validator cues, S/R adjustments, support counts and retrieval mode (0 unavailable, 1 timing, 2 context, 3 joint). The fitted model and its parent choices are saved beside the scores. The fixed CERT fold runner also accepts `--anchored` with either R setting. [Native sample runner](../../tools/run_m2_shared_neighbor_samples.py) · [Fixed CERT runner](../../tools/run_m2_tscr.py)

```sh
python -B tools/run_m2_shared_neighbor_samples.py --anchored --dataset cert --no-use-r --output runs/m2-anchored32-off/cert
python -B tools/run_m2_shared_neighbor_samples.py --anchored --dataset cert --use-r --output runs/m2-anchored32-on/cert
```

### Hybrid Chow–Liu validator with 32 shared neighbors

The hybrid asks whether a joint timing-and-context neighborhood improves the four-cue validator. For each arrival, it selects **one set of 32 earlier events of the same relation**. Those events supply the reference for time (T), structure (S), context (C) and, with the R switch on, cross-relation compatibility (R). The native pilot supplies the first development result. The fixed-fold setup needs its own check. [Shared-neighbor implementation](../../tools/m2_shared_neighbor_graph.py) · [Earlier comparison of joint and separate neighborhoods](#choosing-cues-for-a-chowliu-graph)

#### How one event is scored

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

#### Training, switches and controls

The candidate reuses the four-cue model’s TGN training, donor matching and chronological stage boundaries. The shared neighbors operate in validator fitting and scoring. In R-off mode, the TGN trains on the ordinary objective and the validator fits T/S/C. In R-on mode, the same switch adds the auxiliary compatibility loss, produces arrival-time R logits for bank and query events, and enables the R leaf. Keeping the training recipe fixed isolates the change to the validator. [Training and graph rules](#matched-training-and-scoring)

Fit the T/S/C Chow–Liu forest on a later interval than the neighbor bank. Fit the optional R leaf using the same stable-parent rule as the four-cue candidate. Calibrate final priorities on a third interval, then score the evaluation interval. Unsupported R falls back to the core priority. A relation without enough reference data receives neutral priority.

Each run saves the per-event cue matrix in T/S/C order with optional R, and the number of supported neighbors for S and optional R. The score archive includes the graph core, final priority, ordinary TGN score and a joint-neighbor control calibrated directly on T + C. R-on adds the raw incompatibility and an independent-R control. The joint-neighbor control uses the hybrid’s restricted inputs and bank; the historical standalone neighbor has a broader input schema. For later evaluation, compare those controls at the same budget and inspect which cases enter or leave the queue.

#### Running the candidate

The fixed CERT runner accepts the existing August, October and December folds. The following commands illustrate the single R switch. They require the M1 environment, prepared observations and fresh output paths.

```sh
python -B tools/run_m2_tscr.py --shared-neighbors --pair october --no-use-r --output runs/m2-hybrid-off/october
python -B tools/run_m2_tscr.py --shared-neighbors --pair october --use-r --output runs/m2-hybrid-on/october
```

For a comparison on the four samples from the previous four-cue run, use the native sample runner. It rebuilds the sample using the tracked adapters and manifest. It checks the sample, stage boundaries and accepted swap counts against the saved study. It fits the requested TGN mode and saves scores in the original evaluation order. The supported dataset names are `cert`, `spedia`, `theia` and `atlas`. The native CERT sample uses the shortened October training history from that comparison. [Fixed CERT runner](../../tools/run_m2_tscr.py) · [Native sample runner](../../tools/run_m2_shared_neighbor_samples.py)

```sh
python -B tools/run_m2_shared_neighbor_samples.py --dataset spedia --no-use-r --output runs/m2-hybrid-native-off/spedia
python -B tools/run_m2_shared_neighbor_samples.py --dataset spedia --use-r --output runs/m2-hybrid-native-on/spedia
```

### Four-cue TGN and graph validator candidate

The candidate tests whether an event’s action is incompatible with its history in other relations, after accounting for unusual timing, structure and context. A single switch enables the cross-relation training loss and the validator’s relation cue together. The implementation targets the fixed CERT file, logon and device development folds. The native pilot supplies matched development results. Evaluation of the standard CERT fold setup is pending. The standalone neighbor remains the comparison baseline. [CERT runner](../../tools/run_m2_tscr.py) · [Cue construction and graph](../../tools/m2_tscr_graph.py)

#### Cue definitions

Each event supplies at most one number for each question. The core uses the fixed M2.1 preprocessing interface. Each question uses strictly earlier observations and any marks visible at arrival.

| Cue | Question | Measurement |
| --- | --- | --- |
| Time (T) | Is the timing unusual for this type of event? | Mean distance to up to 32 earlier same-type examples in the focal relation’s temporal columns, using the existing neighbor coordinate transform. These include endpoint and pair recurrence and hour-of-day history. |
| Structure (S) | How familiar is this user–computer pairing from both sides? | Compute the pair’s fraction of the user’s earlier events and its fraction of the computer’s earlier events, both within the focal relation. Subtract the geometric mean of those shares from one. An endpoint with no reference makes S unavailable. A new pair between two known endpoints scores one. |
| Context (C) | How unusual is the observed action or mark on this pair? | Take the largest pair-level categorical mark surprisal from M2.1. File events include activity and both removable-media flags. The pair estimate borrows from user and computer estimates, which borrow from the relation. |
| Relation (R) | How compatible are the current action and marks with genuine history from another relation on this pair? | For each supported nonfocal relation, apply its trained compatibility head to the current marks, both endpoint memories for that relation and the relation’s prior evidence. Use the negative of the lowest supported compatibility logit. |

For example, a file write to removable media can have high C because the pair rarely performs that action. An earlier device connection on the same pair gives R evidence with which to judge the write. Whether that evidence raises or lowers its priority depends on what the head learned. An absent device history contributes no device logit. A different supported relation, such as logon, can still contribute.

#### Matched training and scoring

Both modes construct the same ordinary contrasts, donor plan, replay schedule and initial network. Only genuine events update memory. R-off trains the ordinary TGN. R-on adds the existing binary contrast loss at weight 0.5 through a separate compatibility head for each nonfocal relation and the shared TGN memory. A positive example pairs focal marks with genuine earlier history. Its negative replaces that relation’s history and endpoint memories with the donor’s. The standard sampler matches coarse prior volumes. The candidate also requires earlier exact-pair history on both sides and matching base-two bins of one plus the elapsed seconds since the pair’s last event of the replaced type. Inference uses a focal/nonfocal type combination only if it supplied at least 30 accepted training swaps.

On each fold, the TGN fit ends seven source days before the registered validation boundary. Keep the final checkpoint after ten epochs. Of the seven reserved days, use the first three for the timing bank, the next two for cue calibration and graph fitting, and the last two for final priority calibration. The validation week follows. All boundaries keep equal timestamps together. Each event type needs 30 observations per reference stage to produce a fitted validator. An unsupported type receives neutral priority.

1. **Calibrate each cue.** Within the event type, count how many available reference values are at least as large as the new value. Add one to the count and reference size and take their ratio. Convert that upper-tail fraction to a normal score clipped to ±6. Constant cues and cues with fewer than 30 reference values abstain.
2. **Fit the core.** Estimate pairwise correlations of the T, S and C normal scores on jointly observed rows. For a pair with at least 30 observations, multiply its correlation by the sample size divided by the sample size plus five. Cap its magnitude at 0.995. Retain up to two strongest links with Gaussian mutual information of at least 0.02. For each active root, sum the negative log upper tails of its own score and each child’s score conditional on its parent. Average over active roots within each connected component, then add the components. A missing intermediate cue connects the available endpoints using the product of the intervening correlations.
3. **Attach R.** The core links stay fixed. Select the strongest R-to-core link that passes the same support and information thresholds on the full graph-fitting period and both chronological halves, with consistent correlation sign. Without a qualifying link, use R’s own upper tail. With a link, use the one-sided residual of R given its parent. If that parent is unavailable at arrival, use R’s marginal tail.
4. **Produce comparable priorities.** Convert the core statistic to a negative log empirical tail on the final calibration interval. Calibrate core-plus-R separately for each pattern of available core cues among R-supported events. With fewer than 30 such calibration rows or unavailable R, emit the core priority exactly. A separate independent-R diagnostic uses the same events and its own calibration. These scores express rarity. Incident labels enter only in a subsequent evaluation.

#### Candidate entry point and evaluation

From the repository root in the M1 environment, the following commands would fit the two modes for August. Use fresh output directories under ignored local storage. October and December use the corresponding fold names.

```sh
python -B tools/run_m2_tscr.py --pair august --no-use-r --output runs/m2-tscr-off/august
python -B tools/run_m2_tscr.py --pair august --use-r --output runs/m2-tscr-on/august
```

Each fit writes a TGN checkpoint, fitted relation validators, training trace, contract and scores in the original validation-export order. The contract records the switch, boundaries, accepted swap counts, fitted links and artifact hashes. Both modes return the ordinary TGN ranking, core ranking and final priority. R-on also records the raw R cue and an independently added R ranking. Compare the core arrays across modes, inspect how often R was available by relation, and compare independent and linked R at the same 50 alerts per source day. Report distinct cases, event hits, fold case recall and average precision against the standalone neighbor. The reference lengths, thresholds and choice of strongest supported R logit are initial design settings. For the measured native protocol, use the tracked four-cue runner with a fresh ignored output path. [Native four-cue runner](../../tools/run_m1_four_cue_samples.py)

```sh
python -B tools/run_m1_four_cue_samples.py cert --output runs/m1-four-cue-repeat/cert
```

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

Reproduce in the M1 environment using the frozen evidence cache and pinned validator sources in [earlier comparison](#reproduction). Use new output paths. The measured runs are `runs/m2-validator-cue-comparison-v2` and `runs/m2-validator-cue-neighborhood-v1`. Each records the fitted edges in `progress.json`, score hashes for each week and evaluation in `results.json`.

```sh
python -B tools/m2_validator_cue_comparison.py --output runs/m2-validator-cue-repeat
python -B tools/m2_validator_cue_comparison.py --neighborhoods --output runs/m2-validator-cue-neighborhood-repeat
```

## Earlier exploration

All figures below describe development comparisons. Retain the evidence that motivated the standalone choice and the control for each observed tradeoff. The pinned issue record preserves the full settings, results and commands for the branches removed from the active tree. [Archived M2.3 record](https://github.com/Hsenabbass/ADTG/blob/7b2ba732db8c4d78c4ddf6a2edd51ce4fcf54bb2/docs/exploration/02-3-Validator.md#earlier-exploration)

| Question | Result and decision |
| --- | --- |
| Can a frozen forest or calibrated score blend improve the TGN? | The memory-augmented forest missed the labeled events in the December budget. The calibrated blend reached one extra case on the same week. Both remain historical single-fold comparisons. [Forest and blend evidence](https://github.com/Hsenabbass/ADTG/blob/7b2ba732db8c4d78c4ddf6a2edd51ce4fcf54bb2/docs/exploration/02-3-Validator.md#isolation-forest-on-frozen-tgn-memory) |
| Should transition votes replace ten neighbor alerts? | On 203 additional development dates, the reserve reached 32 of 48 cases and hit 561 events. The neighbor reached 27 and hit 582. Centroid repeats reached 34, 31 and 34 cases. Keep this as evidence of the allocation tradeoff. [Distinct-case comparison](https://github.com/Hsenabbass/ADTG/blob/7b2ba732db8c4d78c4ddf6a2edd51ce4fcf54bb2/docs/exploration/02-3-Validator.md#distinct-cases-across-the-locked-dates) |
| How sensitive is ranking to a loss of history or duplicated cues? | A full rotating-relation outage during the six-hour stress interval cut the standard-fold neighbor from 101 to 53 labeled hits. Four copies of the context columns cut hits to 89. Keep these controls as evidence about input support. [History and redundancy controls](https://github.com/Hsenabbass/ADTG/blob/7b2ba732db8c4d78c4ddf6a2edd51ce4fcf54bb2/docs/exploration/02-3-Validator.md#history-metadata-and-delivery) |
| Should R enter the queue after an observer restart? | The cold standalone observer hit eight labeled events. Blending the R-on score with the neighbor gave 27, 14 and 14 hits at seeds 42–44. With two weeks of history, the neighbor alone recovered to 75 hits. Keep restart as a scoped diagnostic. [Matched cold and restored observers](https://github.com/Hsenabbass/ADTG/blob/7b2ba732db8c4d78c4ddf6a2edd51ce4fcf54bb2/docs/exploration/02-3-Validator.md#history-metadata-and-delivery) · [M3 restart comparison](../milestones/03-Model-Development.md) |
| Do these reserve policies transfer across datasets? | Some ATLAS gains were reproduced by an operation-allocation control. THEIA gains also depended on history length and initialization. Keep the native subset comparisons and the matched allocation check. [Native endpoint controls](https://github.com/Hsenabbass/ADTG/blob/7b2ba732db8c4d78c4ddf6a2edd51ce4fcf54bb2/docs/exploration/02-3-Validator.md#cross-dataset-results-at-the-native-endpoints) · [M3 native subset results](../milestones/03-Model-Development.md#native-dataset-subsets) |
| Does scoring on arrival preserve the day-close queue? | Bounded replay reproduced all 5,100 ordered alerts for the standard and archive CERT windows. Keep the exact replay and chronological tie control. [Serving checks](https://github.com/Hsenabbass/ADTG/blob/7b2ba732db8c4d78c4ddf6a2edd51ce4fcf54bb2/docs/exploration/02-3-Validator.md#serving-cost-and-delivery-deadlines) |

## Reproduction

Use the [M1 environment](../milestones/01-Competitor-Reproduction.md#development-benchmark-setup) and the prepared CERT observations and frozen checkpoints. The standalone replay uses `runs/m2-validator-evidence-v1` and `runs/m2-validator-finalists-short-v1`. Generate those references in a clean run tree with the evidence and finalist tools. [Standalone replay](#verification) · [Evidence builder](../../tools/m2_validator_evidence.py) · [Finalist cache builder](../../tools/m2_validator_finalists.py)

```sh
python -B tools/m2_validator_evidence.py --output runs/m2-validator-evidence-v1
python -B tools/m2_validator_finalists.py short --output runs/m2-validator-finalists-short-v1
python -B tools/check_m2_neighbor.py --runs runs
```

For the M3 combination replays, also supply the recorded profile-control and centroid-repeat bundles, the held and full-fit TGN reference bundles, and the observer-recovery or March bundles for those modes. The runner selects the exact inputs for each population, and the archived record supplies the builders and reproduction sequence. The M3 native subset runner rebuilds directly from the pinned observations. [M3 combination inputs](../../tools/m3_component_combinations.py) · [Original cache builders and commands](https://github.com/Hsenabbass/ADTG/blob/7b2ba732db8c4d78c4ddf6a2edd51ce4fcf54bb2/docs/exploration/02-3-Validator.md#reproduction) · [M3 commands](../milestones/03-Model-Development.md#reproduction)

The cue comparison also uses three files from the pinned validator source. With the branch's commit in your clone, extract the files into an ignored run directory. The loader checks their bytes against the commit. If the clone is shallow or single-branch, fetch `feat/issue-2-3-validator` first. [Pinned validator source](https://github.com/Hsenabbass/ADTG/tree/7c8cd30df9524963f46d52ec61de1ef503397544/tools) · [Reference check](../../tools/m2_validator_study.py)

```sh
mkdir -p runs/m2-validator-reference-v1
git archive 7c8cd30df9524963f46d52ec61de1ef503397544 \
  tools/validator_contract.py tools/validator_calibration.py tools/validator_models.py \
  | tar -xf - -C runs/m2-validator-reference-v1
```

Raw score arrays, checkpoints, event identifiers and annotation keys belong in authorized local storage.

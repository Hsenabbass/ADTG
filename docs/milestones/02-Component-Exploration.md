# M2 — Component exploration

Updated December 4, 2026. M2 selected the following components for M3. The training and validator choices answer separate questions. Compare each improved Temporal Graph Network (TGN) against the standalone preprocessing neighbor on fresh data at the same budget of 50 alerts per source day.

## M3 shortlist

| Issue | Keep for M3 | Drop from active experiments |
| --- | --- | --- |
| [2.1 — Preprocessing](../exploration/02-1-Preprocessing.md) | Fixed structural, temporal and context history with availability and support. Automatic windows and graph-based peer groups are later candidates. Temporal and context evidence feed the leading CERT validator. | The learned four-family correction to the frozen TGN score. It lowered mean case recall from 30.56% to 12.04% on the three standard CERT weeks. |
| [2.2 — Self-supervised training](../exploration/02-2-Self-Supervised-Training.md#m3-training-handoff) | Use default TGN R as the reference, paired R for case reach and anchored conditional R for event yield. Isolation Graph has single-seed CERT results and awaits replication. | — |
| [2.3 — Validator](../exploration/02-3-Validator.md#m3-handoff) | Standalone 32-neighbor validator as the CERT default and baseline for new datasets. | Earlier forest, transition, and blend policies. Four-cue and joint-neighbor candidates remain open. |

On the three CERT development weeks and three initializations, mean case recall was 24.23% for binary R-on, 34.35% for paired R and 31.22% for anchored conditional R. Transfer varied across datasets. The historical experiments below document why each comparison was run. [Training results](../exploration/02-2-Self-Supervised-Training.md#m3-training-handoff) · [CERT validator results](#cert-validator-comparison)

At seed 42, Isolation Graph with cross-relation questions reached the same 15 of 24 cases as the 32-neighbor validator, with 75 versus 101 labeled event hits. Isolation Graph with same-relation questions alone reached six cases. The next comparison covers additional seeds and the separate March period. [Isolation Graph evidence](../exploration/02-2-Self-Supervised-Training.md#isolation-graph)

## CERT preprocessing comparison

Fit a bounded correction on the existing ordinary contrasts from each fixed CERT development fold. Freeze the standard R-on TGN weights and score each observed validation event with earlier structural, temporal, context, and graph evidence. The correction kept the August and December case counts and lost five of six October cases. Mean average precision across folds fell from 1.208% to 0.606%. Masking added context gave the largest recovery, reaching 23.15% mean case recall. The masks remove one input family from the fitted correction during scoring. All four masks trailed the frozen baseline on mean case recall and mean average precision. [Protocol, full results, and reproduction](../exploration/02-1-Preprocessing.md#frozen-tgn-comparison)

The full correction also lowered AUROC and average precision on both frozen forest-guided December checkpoints. Masking added temporal evidence raised the R-only checkpoint from 53.93% to 54.37% AUROC and from 0.2388% to 0.3379% average precision, with one case reached in both arms. On SPEDIA v2, the full correction reduced test AUROC from 72.00% to 44.34% and seen-agent AUROC from 60.84% to 36.58%. [Guided checkpoint results](../exploration/02-1-Preprocessing.md#forest-guided-cert-checkpoints) · [SPEDIA results](../exploration/02-1-Preprocessing.md#spedia-v2-development-results)

The first donor probe matched 24-hour activity bins before ranking candidates by forest rarity. A three-fold review then tested a rule that accepts partial matches within a per-row rarity budget. It improved recent-activity distance on 1,306 of 14,864 admitted R targets and retained the forest selection on the remaining rows. A classifier could still distinguish genuine and swapped history using the replaced block alone on 67.62% of later synthetic pairs.

The subsequent matched training comparison used one set each from CERT, SPEDIA, and THEIA. Adaptive matching lowered test AUROC from 58.24% to 50.22% on CERT, from 72.89% to 35.67% on SPEDIA, and from 72.80% to 72.30% on THEIA. CERT case hits fell from four to two out of 21 at 50 alerts per day. Current forest guidance remains the reference. The three sets have prior exposure and the result uses one seed.

## CERT validator comparison

At 50 alerts per source day, the temporal and context neighbor reached 4 / 8 / 3 cases and hit 101 of 268 labeled events on the three M1 weeks. The recorded R-on TGN hit 26. Across 203 additional disjoint development dates, the neighbor reached 27 of 48 distinct cases and hit 582 events. Reserving ten slots for endpoint-profile transitions reached 32 cases and hit 561. A subsequent centroid version reached 34, 31 and 34 cases at three initializations on the same dates, with 559, 554 and 559 event hits. The originally locked graph also reached two additional device-only cases in the archive. M2.3 selected only the standalone neighbor. The earlier graph review traded event hits for broader case coverage. SPEDIA, THEIA and ATLAS showed different model and allocation behavior. [Validator comparison and controls](../exploration/02-3-Validator.md#earlier-exploration)

## December CERT pilot

Use the fixed December CERT r5.2 split from M1. It contains 49,309 warmup events, 303,824 training events, and 47,548 validation events over the next source-clock week. Validation has 83 labeled events in seven cases. All fits start fresh. The Temporal Graph Network (TGN) uses seed 42, ten epochs, learning rate 0.003, and the final checkpoint. Use R loss weight 0.5 for R-on and zero for R-off. Open the validation annotations after freezing all scores. [Fixed CERT protocol](01-Competitor-Reproduction.md#cert-results) · [Runner](../../tools/run_m2_forest_hybrids.py)

The sampler compares two R-on TGNs with identical initialization, ordinary contrasts, eligible training rows, and replay schedules. The first-admitted donor arm also supplies the R-on memory for the forest head. The head compares a forest on the existing features with forests augmented by either the R-off or the first-admitted R-on TGN's memory. Each forest uses the same settings and rows. The R-off TGN uses its ordinary training objective and ordinary replay dependencies. [Head design](https://github.com/Hsenabbass/ADTG/blob/7b2ba732db8c4d78c4ddf6a2edd51ce4fcf54bb2/docs/exploration/02-3-Validator.md#isolation-forest-on-frozen-tgn-memory)

Report area under the receiver operating characteristic curve (AUROC) and average precision on the full validation ranking. Count labeled events and cases reached at 50 alerts per source day, or 350 alerts over the week. This is a development comparison on a previously used fold. It uses one seed and one validation week.

### Results

| Method | Full-validation AUROC | Average precision | Event hits out of 83 | Cases reached out of 7 |
| --- | ---: | ---: | ---: | ---: |
| Isolation Forest, typed features | 68.55% | 0.4467% | 0 | 0 |
| Isolation Forest, typed features and R-off memory | 63.97% | 0.4204% | 0 | 0 |
| Isolation Forest, typed features and standard R-on memory | 56.74% | 0.2465% | 0 | 0 |
| ADTG TGN, standard R-on donors | 55.72% | 0.2898% | 1 | 1 |
| ADTG TGN, forest-guided R-on donors | 53.93% | 0.2388% | 2 | 1 |
| ADTG TGN, R-off | 34.96% | 0.1243% | 0 | 0 |

Both augmented forests ranked the labeled events worse than the typed-feature forest. All three forest variants missed the labeled events at the alert budget. Forest guidance preserved R swap coverage and reduced the rarity gap. It found one device event and one logon event from a single case. The standard donor arm found a file event from a different case. [Forest head results](https://github.com/Hsenabbass/ADTG/blob/7b2ba732db8c4d78c4ddf6a2edd51ce4fcf54bb2/docs/exploration/02-3-Validator.md#december-cert-result)

The sampler also supports forest guidance for ordinary endpoint and context contrasts. A bounded check verified that implementation on the December training prefix. Two follow-on designs add a fixed mix of standard and guided replacements and a fixed blend of calibrated forest and TGN scores. The table reports the original R-only pilot. [Score blend](https://github.com/Hsenabbass/ADTG/blob/7b2ba732db8c4d78c4ddf6a2edd51ce4fcf54bb2/docs/exploration/02-3-Validator.md#calibrated-forest-and-tgn-score-blend)

The ignored `runs/m2-forest-hybrids-v1/december/` directory contains the contract, donor audit, fit traces, checkpoints, frozen scores, and `results.json`. Verification reproduced AUROC and average precision for all six rankings and rebuilt the alert queues to check hit and case counts. It also checked checkpoint and score hashes, matched initialization, ordinary examples, and the two R-on replay schedules.

To reproduce on the same fold, use the M1 environment and a fresh output directory.

```sh
python3 tools/run_m2_forest_hybrids.py --pair december --output runs/m2-forest-hybrids-repeat/december
```

## December CERT follow-up

The mixed sampler and calibrated score blend use the same December validation week and 50-alert daily budget as the first pilot. Each comparison starts from fresh models and uses seed 42. The blend reserves part of the original training period for unlabeled calibration, so assess the changes against the controls fitted within each comparison.

### Calibrated score blend

The blend averages percentiles from the typed forest and standard R-on TGN, using the 48,035 events in the week before validation as the calibration reference. Both components fit on the preceding 255,789 training events. [Calibration policy](https://github.com/Hsenabbass/ADTG/blob/7b2ba732db8c4d78c4ddf6a2edd51ce4fcf54bb2/docs/exploration/02-3-Validator.md#calibrated-forest-and-tgn-score-blend)

| Method | Full-validation AUROC | Average precision | Event hits out of 83 | Cases reached out of 7 |
| --- | ---: | ---: | ---: | ---: |
| Isolation Forest, typed features | 63.56% | 0.3608% | 0 | 0 |
| ADTG TGN, standard R-on | 58.03% | 0.3863% | 1 | 1 |
| Equal-weight score blend | 61.01% | 0.7432% | 8 | 2 |

The blend led average precision, event hits, and case recall. It retained the standard TGN's case and reached one additional case. The typed forest led AUROC. [Evidence and reproduction](https://github.com/Hsenabbass/ADTG/blob/7b2ba732db8c4d78c4ddf6a2edd51ce4fcf54bb2/docs/exploration/02-3-Validator.md#december-cert-blend-result)

### Mixed sampler

Use the original 303,824 training events. Assign a 50% probability of guidance in the enabled contrast families. With R-off, only ordinary contrasts can use guidance. With R-on, both ordinary and R contrasts can use guidance. Each setting compares against fresh standard sampling on the same replay schedule.

| Method | Full-validation AUROC | Average precision | Event hits out of 83 | Cases reached out of 7 |
| --- | ---: | ---: | ---: | ---: |
| ADTG TGN, standard R-off | 37.83% | 0.1399% | 0 | 0 |
| ADTG TGN, R-off with mixed ordinary guidance | 41.98% | 0.1952% | 0 | 0 |
| ADTG TGN, standard R-on | 54.49% | 0.2432% | 0 | 0 |
| ADTG TGN, R-on with mixed ordinary and R guidance | 52.69% | 0.2243% | 1 | 1 |

Guidance improved both ranking measures with R-off, where neither arm reached a labeled event. Joint guidance lowered both ranking measures with R-on and reached one file event from one case. The 50% assignment changed 47,784 of the 164,635 admitted R donors because a change also required an eligible alternative.

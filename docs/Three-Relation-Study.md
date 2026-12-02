# CERT r5.2 three-relation comparison

This study tests whether a Temporal Graph Network (TGN) improves anomaly ranking over Isolation Forest and whether an explicit cross-relation training objective, R, improves the TGN. Every observed file, logon, and device event can be a training and validation target. At the default 50-alert budget, R-on found the most annotated events and cases. The split and model definitions explain what the three arms compare.

## Chronological split

Use every eligible row from the three CERT r5.2 streams, in source-calendar order. The action vocabulary is file open, file write, logon, logoff, device connect, and device disconnect. The graph has separate user and computer node namespaces, and each event is a typed user–computer edge. The first seven source-calendar days warm the history. Of the remaining rows, the first 70% fit the models, the next 15% form validation, and the last 15% are held back. Round up both cumulative counts and complete each boundary's timestamp group. This preserves the natural event mix, volume, and seasonal ordering. The split is fixed from timestamps and row counts before opening validation annotations.

For a target at time t, read history strictly earlier than t. Score every target in the timestamp group before adding its genuine edges to the history. For example, a file open can use a device connect a second earlier. Two rows with the same second cannot use each other. Validation replays genuine observations in the same way with frozen parameters.

| Period | File | Logon | Device | Total |
| --- | ---: | ---: | ---: | ---: |
| Warmup | 13,035 | 26,723 | 12,285 | 52,043 |
| Training | 606,283 | 1,251,641 | 579,920 | 2,437,844 |
| Validation | 133,746 | 266,474 | 122,179 | 522,399 |

Training observations run from January 9 through December 21, 2010. Validation starts at 19:20:36 on December 21, 2010 and ends at 18:55:00 on March 11, 2011. The final 522,389 rows are reserved outside this comparison.

## Models

All three models use the focal action, time of day, weekend and after-hours indicators, and file-only media marks where available. Each history block contains relative and cumulative action counts, elapsed times, availability, and distinct prior partners. The history uses each endpoint and the exact user–computer pair. Past counts use 1-hour, 24-hour, and 7-day windows. Each supported relative count compares the recent log count with the log of one plus the mean count in up to four earlier, fully observed windows of the same width. The time, structure, and context inputs and the scored populations are shared.

| Experiment | Fit | Anomaly score |
| --- | --- | --- |
| Isolation Forest | Fit one forest on the observed tabular inputs. Add 32 trees at each of 10 stages, with 2,048 fitting rows sampled per tree. | Negative forest sample score. |
| R-off TGN | Use a 16-dimensional state per node and relation with shared recurrent update weights. Fit on genuine events and ordinary contrasts for 10 epochs. | Negative event compatibility logit. |
| R-on TGN | Use the same model, seed, ordinary examples, and optimizer schedule. Add the loss from replacements of another relation's earlier evidence and memory for 10 epochs. | Negative genuine event compatibility logit. |

The forest is an unsupervised estimator. Its 10 additive tree stages end at 320 trees. The two TGNs use self-supervised contrasts and take the fixed epoch-10 checkpoint. Both use seed 42, Adam at learning rate 0.003, gradient norm capped at 1, and blocks of 4,096 events extended through the last timestamp group. The recurrent state carries across blocks. Gradients trace through updates within a block. The two TGN arms share genuine features and predictions are made with genuine history.

### Contrast construction

1. For each focal relation, search both endpoint roles for the latest strictly earlier event of that relation that changes just the opposing endpoint. If both roles qualify, choose a role by a seeded coin flip. Independently search for a prior event of the same relation whose action or allowed mark tuple differs. Draw up to 16 rows from the earlier prefix and use the first match. Fall back to the earliest earlier differing mark tuple when needed.
2. Choose the endpoint or mark substitution with equal probability when both exist, or use the available kind. Recompute history for substituted endpoints at the original cutoff. The observed event and its contrast contribute one ordinary pair. The same plan is reused in every epoch of both arms.
3. For R, select one of the two other relations uniformly. Generate candidate endpoint pairs from recent same-focal-relation activity at both endpoints and seeded draws from that relation's earlier stream. Require a different endpoint pair and supported other-relation history. Match the logarithmic prefix-count bins of the user, computer, and exact pair separately. A bin is the integer part of the base-2 logarithm of one plus the count. Accept the first volume-matched candidate if its evidence differs visibly. Replace that relation's history fields and recurrent endpoint states while keeping the focal event and its remaining histories.
4. Score both members of each pair with the shared compatibility head. Let g be the genuine event logit and c the replacement logit. The pair loss penalizes low g and high c.

```math
\ell(g,c)=\log(1+\exp(-g))+\log(1+\exp(c)).
```

Each block averages ordinary pair losses. R-on adds 0.5 times the block average of eligible R pair losses. An R pair requires an ordinary pair so the additional loss preserves the optimizer-step schedule. Update persistent graph state from genuine events.

| Focal relation | Endpoint substitutions | Mark substitutions | Accepted R replacements |
| --- | ---: | ---: | ---: |
| File | 236,024 | 370,259 | 544,496 / 606,283 |
| Logon | 619,309 | 632,332 | 555,651 / 1,251,641 |
| Device | 255,542 | 324,378 | 521,517 / 579,920 |

Every training target has an ordinary pair. Direct enumeration confirmed 96 earlier-partner queries across the focal relations and endpoint roles. R replacements are available for about 44% of logon targets and 90% of file and device targets under the same eligibility rule.

## Evaluation

After all three checkpoints are frozen and their scores reproduce after reload, join validation annotations separately by relation and raw event ID, verifying date, user, and computer. Pooled average precision (AP) measures the global ranking. Per-relation AP measures ranking within each relation. Macro AP gives equal weight to each relation with a positive annotation.

Use **50 alerts per source day** as the default. The budget is shared across file, logon, and device events. Sort each day's events by descending anomaly score and break ties by relation name and raw event ID. The 25- and 100-alert budgets apply to the same frozen rankings.

A hit is a reviewed event matched to the answer key. Precision divides hits by reviewed events. Event recall divides hits by all annotated validation events. Case recall divides distinct cases reached by all annotated cases. The same case can contain events from multiple relations.

## Validation results

The 522,399 validation events contain 1,666 annotated events across 40 distinct cases. All validation-period annotation keys matched source events. Each model fills 2,025, 4,050, or 8,100 review slots across 81 days at the respective 25-, 50-, and 100-alert budgets.

| Alerts/day | Model | Hits | Event recall | Precision | Cases / 40 | File / Logon / Device hits |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 25 | Isolation Forest | 48 | 2.88% | 2.37% | 6 | 20 / 10 / 18 |
| 25 | R-off TGN | 15 | 0.90% | 0.74% | 9 | 2 / 13 / 0 |
| 25 | R-on TGN | 65 | 3.90% | 3.21% | 11 | 58 / 5 / 2 |
| **50** | Isolation Forest | 71 | 4.26% | 1.75% | 8 | 35 / 16 / 20 |
| **50** | R-off TGN | 37 | 2.22% | 0.91% | 13 | 19 / 17 / 1 |
| **50** | R-on TGN | 115 | 6.90% | 2.84% | 21 | 104 / 9 / 2 |
| 100 | Isolation Forest | 133 | 7.98% | 1.64% | 18 | 75 / 29 / 29 |
| 100 | R-off TGN | 58 | 3.48% | 0.72% | 19 | 38 / 19 / 1 |
| 100 | R-on TGN | 190 | 11.40% | 2.35% | 28 | 174 / 14 / 2 |

### Average across budgets

Take the arithmetic mean of each metric across the three budgets. Each budget has the same weight.

| Model | Average event recall | Average precision | Average case recall |
| --- | ---: | ---: | ---: |
| Isolation Forest | 5.04% | 1.92% | 26.67% |
| R-off TGN | 2.20% | 0.79% | 34.17% |
| R-on TGN | 7.40% | 2.80% | 50.00% |

### Full-ranking metrics

AP uses the full ranking for the indicated population.

| Population | Annotated events | Isolation Forest AP | R-off TGN AP | R-on TGN AP |
| --- | ---: | ---: | ---: | ---: |
| Pooled | 1,666 | 0.01580 | 0.00378 | 0.01442 |
| File | 848 | 0.04064 | 0.00733 | 0.13156 |
| Logon | 342 | 0.00944 | 0.00213 | 0.00456 |
| Device | 476 | 0.00400 | 0.00353 | 0.00597 |
| Macro across relations | — | 0.01803 | 0.00433 | 0.04736 |

### What changed at 50 alerts per day

R-on scored more annotated events and reached more cases than the other models at all three budgets. At 50 alerts per day, R-on gained 112 annotated events and lost 34 relative to R-off. It reached 13 additional cases and lost five. A case gain adds at least one hit from a previously uncovered case. A case loss removes all hits from a previously covered case. Compared with Isolation Forest at the same budget, R-on gained 17 cases and lost four.

The R-on gain concentrated in file events. At the default budget, it found 104 file hits in 564 file alerts. It spent 2,760 alerts on logon and found nine hits, while R-off found 17 logon hits. Isolation Forest found 20 device hits, compared with two for R-on. R-on improved AP within each relation relative to R-off, while Isolation Forest had the highest pooled AP. The comparison uses one seed and one validation period. Validation contains one annotated write, so the file results chiefly reflect opens.

### Runtime

| Experiment | Fit time | Scoring and checkpoint reload |
| --- | ---: | ---: |
| Isolation Forest | 3.1 s | 9.8 s |
| R-off TGN | 1175.7 s | 11.8 s |
| R-on TGN | 1887.1 s | 11.2 s |

Shared preparation took 288.4 seconds. The three concurrent fits and checkpoint checks took 2187.5 seconds including preparation.

## Reproduction

From the repository root, choose a fresh output directory for fitting. Run the evaluator with the default budget, then specify the other budgets explicitly.

```sh
python3.13 -B tools/three_relation_study.py \
  --data Data/CERT --output runs/three-relation-reproduction

python3.13 -B tools/evaluate_three_relation.py \
  --data Data/CERT --run runs/three-relation-reproduction

python3.13 -B tools/evaluate_three_relation.py \
  --data Data/CERT --run runs/three-relation-reproduction --daily-budget 25

python3.13 -B tools/evaluate_three_relation.py \
  --data Data/CERT --run runs/three-relation-reproduction --daily-budget 100
```

The local run directory stores the split and input digests, model and optimizer checkpoints, per-stage and per-epoch traces, the shared validation target list, scores, and exact event and case exchanges. The results above are backed by the three `validation-budget-*.json` reports in `runs/three-relation-study-2026-12-02/`. Independent research review is pending.

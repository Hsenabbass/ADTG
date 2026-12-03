# 2.2 — Self-supervised training

## M3 training handoff

M2.2 keeps three training recipes for the Temporal Graph Network (TGN). Each teaches the TGN to recognize mismatched history across relation types (R), with the same ordinary training examples, chronological replay and scoring head. A fourth candidate, Isolation Graph, learns from tree branches. Its first CERT comparison matched the standalone validator on case reach at one seed. Replication across seeds and confirmation on the separate March period remain open. [Isolation Graph](#isolation-graph)

### Default TGN R

Use the recorded binary R-on recipe (`standard-r`) as the reference. Alongside the ordinary training exercise, the TGN learns to distinguish a genuine event history from one in which a history block from another relation has been replaced. Only genuine observations update memory.

### Paired R

For the same event, train the TGN to score its genuine history as more compatible than its substituted history (`r-rank`). Among the three TGN training recipes, paired R reached the most cases on average. Across three CERT development weeks and three initializations, mean case recall at 50 alerts per source day rose from 24.23% with default TGN R to 34.35%.

### Anchored conditional R

Keep 75% of the default binary R loss. Give the remaining 25% to a paired comparison that adjusts for how much the substituted history stands out on its own (`anchored-r-interaction`). This candidate improved labeled event hits and mean average precision over the default at each of the three initializations. Mean case recall was 31.22%. Neither this method nor paired R consistently reached more cases on the separate March CERT period.

The local evidence index `runs/m2-objective-reviews/m3-training-handoff.json` records the checkpoints, scores and replay hashes for these comparisons. The [M2.3 validator](02-3-Validator.md#m3-handoff) supplies the standalone review baseline.

## Isolation Graph

Isolation Graph tests whether a TGN can recognize an unusual relationship between event histories. For a file access, a tree might ask whether the time since the same user last logged on to the same machine exceeds a cutoff. The tree supplies the answer from earlier observations. The TGN predicts the answer with the logon history block hidden. An event scores higher when its actual branches are less likely under the model. [Isolation Forest](https://doi.org/10.1109/ICDM.2008.17) · [M2.1 history design](02-1-Preprocessing.md#evidence-at-arrival)

### Training and scoring

1. **Fit the trees.** After warmup, fit 64 random isolation trees per event relation on unlabeled training observations, with up to 256 events per tree and maximum depth eight. Each split compares a history feature for a source, target or endpoint pair with a random cutoff. Exclude pooled features. For R-off (`F_ord`), every question uses the current event’s relation. For R-on (`F_ord_r`), each node selects ordinary or cross-relation questions with equal probability when both pools exist. A cross-relation question draws from one other relation’s structural or temporal history. The cutoff is uniform between the minimum and maximum available values of the selected feature. A node becomes a leaf if its chosen pool has no varying feature with at least two observations.
2. **Predict each branch.** Both arms use the same current attributes, pre-event endpoint memories and M2.1 history. Hide the queried relation’s entire feature block, including its availability indicators and predecessor lags. Score events before updating memory with genuine observations at that timestamp. Train for five epochs with the same seed, Adam learning rate of 0.003 and block size of 4,096. R-off minimizes mean binary cross-entropy on ordinary branches. R-on gives equal weight to the mean losses on ordinary and cross-relation branches. A group with no available targets contributes zero loss.
3. **Rank events by surprise.** Follow each tree until a leaf or the first unavailable split. For each observed branch, let $`p`$ be its predicted probability clipped to $`[10^{-6}, 1-10^{-6}]`$, and $`d`$ its depth, starting at zero. Average $`-\log p`$ over the available branches with weight $`1/(d+1)`$, so earlier decisions count more. Compute the ordinary and cross-relation averages separately. The combined score is called `S_surprise`. R-off uses the ordinary score. R-on averages both scores equally when cross-relation questions are available and otherwise uses the ordinary score. An empty ordinary group scores zero.
4. **Compare controls.** Direct trees score short observed paths as unusual, adjusting the terminal depth for the number of training events left at that node. The learned depth control (`S_depth`) uses the TGN’s branch probabilities to compute the expected path length through the same trees. Scoring the R-on model on ordinary questions alone tests how much the cross-relation questions contribute at scoring time. [Implementation](../../tools/m2_isolation_graph.py)

### Synthetic checks

The five implementation checks cover feature selection, withholding the queried history, chronological replay, missing history and a worked timing example. The example contains 161 warmup events, 1,519 training events and 11 probes. After five epochs with blocks of 128, R-on predicted 80.9% of ordinary training branches and 81.4% of cross-relation branches correctly in the final epoch. For users who usually access a file within 2–10 minutes of logon, R-on scored a 14-hour gap higher than a four-minute gap. A 14-hour gap is common among other users in this synthetic stream. [Verification suite](../../tools/check_m2_isolation_graph.py)

| Probe case | Direct Trees (`F_ord_r`) | `R-off` (`S_surprise`) | `R-on` (`S_surprise`) | Notes |
| :--- | ---: | ---: | ---: | :--- |
| **Example 1 (`4 min` lag, habitual tight user)** | 0.6016 | 1.3765 | 0.7511 | `S_R = 0.6371` |
| **Example 2 (`14 h` lag, habitual tight user)** | 0.6020 | 1.4034 | **1.0130** | `S_R = 1.0067`. The combined score rises by 0.2619. |
| Boundary (a): absent `logon` history | — | — | 0.3105 | `previous/logon/pair/age` unavailable (`NaN`); `S_ord = 0.4076`, `S_R = 0.2133` |
| Boundary (b): uncoupled timing (`4 min` / `14 h`) | — | — | 0.4978 / 0.6529 | High-variance user history |
| Boundary (c): simultaneous ($`t_{\mathrm{file}} = t_{\mathrm{logon}}`$) | — | — | 0.8078 | `previous/logon/pair/age = 139,077 s` (reads prior cycle only) |

### CERT development results

The recorded run used seed 42, five epochs, two threads, 401 history features across the three relations and 40 focal attributes. The August, October and December CERT r5.2 validation weeks contain 24 case appearances and 268 labeled events. The daily queue takes 50 alerts across file, logon and device events, for 350 alerts per week. Area under the receiver operating characteristic curve (AUROC) and average precision (AP) describe the full ranking. Case and event hits count what reached the daily queue. [CERT split and budget](../milestones/01-Competitor-Reproduction.md#cert-results) · [Evaluation runner](../../tools/run_m2_isolation_graph.py)

#### Incident detection comparison

| Fold | Arm | AUROC | AP | Cases @ 50/d | Hits @ 50/d | `File` (hits · AP) | `Logon` (hits · AP) | `Device` (hits · AP) |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- | :--- |
| **August** | Direct Trees (`F_ord`) | 61.45% | 0.32% | 0/8 (0.00%) | 0/104 (0.00%) | 0/16 · 1.37% | 0/8 · 0.13% | 0/80 · 0.68% |
| | Direct Trees (`F_ord_r`) | 64.02% | 0.32% | 0/8 (0.00%) | 0/104 (0.00%) | 0/16 · 1.62% | 0/8 · 0.10% | 0/80 · 0.63% |
| | Isolation Graph `R-off` (`S_surprise`) | 62.36% | 0.40% | 2/8 (25.00%) | 4/104 (3.85%) | 2/16 · 7.23% | 2/8 · 0.33% | 0/80 · 1.17% |
| | Isolation Graph `R-off` (`S_depth`) | 62.10% | 0.32% | 0/8 (0.00%) | 0/104 (0.00%) | 0/16 · 1.38% | 0/8 · 0.17% | 0/80 · 0.66% |
| | **Isolation Graph `R-on` (`S_surprise`)** | **83.71%** | **12.55%** | **4/8 (50.00%)** | 21/104 (20.19%) | 15/16 · **77.93%** | 4/8 · **25.64%** | **2/80 · 2.94%** |
| | *`R-on` ord-only (`S_surprise_ord`)* | 69.68% | 1.14% | 3/8 (37.50%) | 12/104 (11.54%) | 10/16 · 78.10% | 0/8 · 0.24% | 2/80 · 1.36% |
| | Isolation Graph `R-on` (`S_depth`) | 65.30% | 0.30% | 0/8 (0.00%) | 0/104 (0.00%) | 0/16 · 1.24% | 0/8 · 0.15% | 0/80 · 0.57% |
| | M2.3 32-Neighbor | 58.93% | 5.81% | **4/8 (50.00%)** | **23/104 (22.12%)** | **16/16** · 75.84% | **5/8** · 3.86% | **2/80** · 0.76% |
| **October** | Direct Trees (`F_ord`) | 89.64% | 1.35% | 1/9 (11.11%) | 1/81 (1.23%) | 0/39 · 6.23% | 0/22 · 0.55% | 1/20 · 2.09% |
| | Direct Trees (`F_ord_r`) | 89.53% | 2.22% | 4/9 (44.44%) | 8/81 (9.88%) | 1/39 · 7.23% | 7/22 · 1.84% | 0/20 · 0.95% |
| | Isolation Graph `R-off` (`S_surprise`) | 92.32% | 1.53% | 4/9 (44.44%) | 7/81 (8.64%) | 0/39 · 4.72% | 3/22 · 0.99% | 4/20 · 15.48% |
| | Isolation Graph `R-off` (`S_depth`) | 89.02% | 1.14% | 0/9 (0.00%) | 0/81 (0.00%) | 0/39 · 4.04% | 0/22 · 0.75% | 0/20 · 1.35% |
| | **Isolation Graph `R-on` (`S_surprise`)** | **98.17%** | **32.98%** | **8/9 (88.89%)** | 46/81 (56.79%) | 25/39 · **50.02%** | **14/22 · 31.99%** | 7/20 · **24.62%** |
| | *`R-on` ord-only (`S_surprise_ord`)* | 94.85% | 3.70% | 5/9 (55.56%) | 12/81 (14.81%) | 1/39 · 23.16% | 6/22 · 1.73% | 5/20 · 20.97% |
| | Isolation Graph `R-on` (`S_depth`) | 85.43% | 1.06% | 2/9 (22.22%) | 4/81 (4.94%) | 0/39 · 3.46% | 4/22 · 1.12% | 0/20 · 0.61% |
| | M2.3 32-Neighbor | 96.35% | 28.14% | **8/9 (88.89%)** | **60/81 (74.07%)** | **36/39** · 45.67% | **14/22** · 15.75% | **10/20** · 13.83% |
| **December** | Direct Trees (`F_ord`) | 66.02% | 0.30% | 0/7 (0.00%) | 0/83 (0.00%) | 0/17 · 4.42% | 0/6 · 0.09% | 0/60 · 0.60% |
| | Direct Trees (`F_ord_r`) | 57.61% | 0.31% | 0/7 (0.00%) | 0/83 (0.00%) | 0/17 · 6.33% | 0/6 · 0.14% | 0/60 · 0.44% |
| | Isolation Graph `R-off` (`S_surprise`) | **80.02%** | 0.45% | 0/7 (0.00%) | 0/83 (0.00%) | 0/17 · 15.87% | 0/6 · 0.18% | 0/60 · **2.18%** |
| | Isolation Graph `R-off` (`S_depth`) | 64.78% | 0.29% | 0/7 (0.00%) | 0/83 (0.00%) | 0/17 · 3.02% | 0/6 · 0.24% | 0/60 · 0.48% |
| | **Isolation Graph `R-on` (`S_surprise`)** | 76.55% | 1.05% | **3/7 (42.86%)** | 8/83 (9.64%) | 5/17 · 9.01% | **3/6** · 1.53% | 0/60 · 0.99% |
| | *`R-on` ord-only (`S_surprise_ord`)* | 67.27% | 0.33% | 1/7 (14.29%) | 1/83 (1.20%) | 1/17 · 5.46% | 0/6 · 0.20% | 0/60 · 1.09% |
| | Isolation Graph `R-on` (`S_depth`) | 50.91% | 0.25% | 0/7 (0.00%) | 0/83 (0.00%) | 0/17 · 1.93% | 0/6 · 0.18% | 0/60 · 0.42% |
| | M2.3 32-Neighbor | 53.60% | **4.18%** | **3/7 (42.86%)** | **18/83 (21.69%)** | **13/17 · 50.49%** | **3/6 · 2.59%** | **2/60** · 0.47% |

#### 3-fold mean summary and case exchanges (`seed=42`)

Percentages are unweighted means across the three weeks. Fractions sum the weekly counts. R-on and the standalone 32-neighbor validator found the same cases in every week. The validator found more labeled events in all three.

| Model | Mean AUROC | Mean AP | Mean Case Recall | Mean Event Recall | Mean Prec @ 50/d |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Isolation Graph `R-on` (`S_surprise`)** | **86.14%** | **15.52%** | **60.58% (`15/24`)** | 28.87% (`75/268`) | 7.14% |
| M2.3 32-Neighbor | 69.63% | 12.71% | **60.58% (`15/24`)** | **39.29% (`101/268`)** | **9.62%** |
| *`R-on` ord-only (`S_surprise_ord`)* | 77.26% | 1.72% | 35.78% (`9/24`) | 9.19% (`25/268`) | 2.38% |
| Isolation Graph `R-off` (`S_surprise`) | 78.23% | 0.79% | 23.15% (`6/24`) | 4.16% (`11/268`) | 1.05% |
| Direct Trees (`F_ord_r`) | 70.38% | 0.95% | 14.81% (`4/24`) | 3.29% (`8/268`) | 0.76% |
| Direct Trees (`F_ord`) | 72.37% | 0.66% | 3.70% (`1/24`) | 0.41% (`1/268`) | 0.10% |
| Isolation Graph `R-on` (`S_depth`) | 67.21% | 0.53% | 7.41% (`2/24`) | 1.65% (`4/268`) | 0.38% |
| Isolation Graph `R-off` (`S_depth`) | 71.97% | 0.58% | 0.00% (`0/24`) | 0.00% (`0/268`) | 0.00% |

R-on retained every case found by R-off and added nine across the three weeks (two in August, four in October and three in December). It also retained every case found by the direct trees, adding 14 over ordinary trees and 11 over trees with cross-relation questions.

For reference, M1 reported `30.56%` mean case recall and `1.21%` mean AP for `ADTG TGN R-on` (`32.67%` / `1.17%` for `MIDAS-R`), and M2.2 reported `34.35%` 3-seed mean case recall for `r-rank`. [M1 report](../milestones/01-Competitor-Reproduction.md#cert-results)

#### Branch prediction during training and validation

Binary cross-entropy (`bce`) and accuracy (`acc`) measure how well the model predicts tree branches. The columns give the ordinary (`ord`) and cross-relation (`r`) results for the final training epoch and validation.

| Fold | Arm | Train ep 5 `ord_bce` | Train ep 5 `ord_acc` | Train ep 5 `r_bce` | Train ep 5 `r_acc` | Val `ord_bce` | Val `ord_acc` | Val `r_bce` | Val `r_acc` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **August** | `R-off` | 0.2594 | 0.8853 | — | — | 0.2342 | 0.8972 | — | — |
| | `R-on` | 0.2320 | 0.8973 | 0.1947 | 0.9136 | 0.2022 | 0.9122 | 0.1779 | 0.9213 |
| **October** | `R-off` | 0.2707 | 0.8811 | — | — | 0.2384 | 0.8966 | — | — |
| | `R-on` | 0.2218 | 0.9046 | 0.1986 | 0.9120 | 0.1959 | 0.9158 | 0.1817 | 0.9186 |
| **December** | `R-off` | 0.2477 | 0.8923 | — | — | 0.2220 | 0.9033 | — | — |
| | `R-on` | 0.2207 | 0.9052 | 0.1991 | 0.9128 | 0.1993 | 0.9141 | 0.1841 | 0.9197 |

#### Runtime and limits

With two threads, the complete comparison took 26.7 minutes in August, 21.0 minutes in October and 26.6 minutes in December. These times include both training arms and the baselines. The standalone validator took 17–26 seconds per fold. The Windows memory probe returned zero, so peak memory use is unknown.

The evidence covers three previously used development weeks and one initialization. Before advancing Isolation Graph as a detector, compare it with the direct trees, existing TGN and standalone validator at the same budget across seeds 42, 43 and 44, and confirm case reach on the separate March period. The standalone validator remains the CERT default. [M2.3 handoff](02-3-Validator.md#m3-handoff)

### AUROC on the four native development samples

On December 4, 2026, the Isolation Graph R-on model ran on the same shortened October CERT, SPEDIA v2, THEIA E3 and ATLASv2 EDR samples as the recent validator comparisons. The sample hashes, fit cutoffs, evaluation order and daily alert budgets matched the saved contracts. This comparison used seed 42. The separate March CERT confirmation and multi-seed comparison remain open. [Sample definitions](../01-1-Crossed-History.md) · [Native validator comparison](02-3-Validator.md)

For each sample, the trees and TGN trained on the earlier unlabeled fit rows. On the subsequent pre-evaluation rows, the run selected the epoch (1, 3 or 5) and the weight on cross-relation surprise (0, 0.25, 0.5, 0.75 or 1) that maximized AUROC. All candidates used cross-relation questions during training. A scoring weight of zero uses only ordinary branch surprise. The default uses epoch 5 and weight 0.5. ATLAS ranks nodes by their maximum incident event score. The other datasets rank events.

| Dataset | Positive / evaluated units | Selected epoch | Cross-relation score weight | Tuned AUROC | Default AUROC | Standalone 32-neighbor AUROC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CERT | 81 / 49,086 events | 3 | 1 | 95.53% | 97.41% | 95.68% |
| SPEDIA | 10,244 / 10,836 events | 1 | 0 | 94.48% | 81.07% | 73.29% |
| THEIA | 104 / 150,002 events | 3 | 0 | 63.77% | 70.88% | 61.44% |
| ATLAS | 37 / 35,756 nodes | 1 | 0 | 99.13% | 95.75% | 91.43% |

Tuning improved later AUROC on SPEDIA and ATLAS. The ATLAS tuning window contained one positive among 14,266 nodes. The evaluation window covered 167,583 events and its 37 positive nodes were distinct from that tuning positive. At 50 alerts per source day, tuned ATLAS reached 22 of those nodes and all four scenarios. On CERT, tuning lowered AUROC but increased case reach from 7/9 to 8/9. On THEIA, both scores missed all 104 positives in the 50-alert queue. These are single-seed results on previously examined development samples.

The local evidence directory `runs/m2-isolation-graph-native-auroc-v1/` contains the selection grids, checkpoints, frozen scores and verified comparison. The tracked runner uses the same frozen sample manifest as the validators. Use a fresh run directory to refit, or replay the saved scores to reconstruct the selected and default results. The commands also accept `spedia`, `theia` and `atlas`. [Native Isolation Graph runner](../../tools/run_m2_isolation_native.py)

```sh
python -B tools/run_m2_isolation_native.py cert --output runs/m2-isolation-graph-native-repeat/cert
python -B tools/run_m2_isolation_native.py cert --replay runs/m2-isolation-graph-native-auroc-v1/cert
```

### Reproduction commands and local artifacts

From the repository root, use the [project Python environment and CERT layout](../../README.md#run-the-experiments). To repeat the recorded comparison in a fresh output directory, run the synthetic checks and the three development folds.

```sh
python -B tools/check_m2_isolation_graph.py
python -B -u tools/run_m2_isolation_graph.py --data-dir Data/CERT \
  --folds august,october,december --seeds 42 --epochs 5 --trees 64 --psi 256 \
  --threads 2 --out-dir runs/m2-isolation-graph-repeat
```

Each fold writes a `seed-42/summary.json` file with detection metrics and case exchanges. The `r_off/` and `r_on/` subdirectories hold learned score arrays, checkpoints and training traces. The original runs used separate ignored output directories under `runs/m2-isolation-graph/` named `gate-august`, `gate-october` and `gate-december`. Keep per-event outputs and case evidence in ignored local storage.

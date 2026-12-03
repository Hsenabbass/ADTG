# 2.2 — Self-supervised training

## M3 training handoff

M2.2 keeps the default TGN R, two tested variations on its training objective, and one proposed objective. R is the exercise that teaches the Temporal Graph Network (TGN) to recognize mismatched history across relation types. The three tested methods use the same ordinary training examples, chronological replay and scoring head.

### Default TGN R

Use the recorded binary R-on recipe (`standard-r`) as the reference. Alongside the ordinary training exercise, the TGN learns to distinguish a genuine event history from one in which a history block from another relation has been replaced. Only genuine observations update memory.

### Paired R

For the same event, train the TGN to score its genuine history as more compatible than its substituted history (`r-rank`). This was the strongest candidate for reaching distinct cases. Across three CERT development weeks and three initializations, mean case recall at 50 alerts per source day rose from 24.23% with default TGN R to 34.35%.

### Anchored conditional R

Keep 75% of the default binary R loss. Give the remaining 25% to a paired comparison that adjusts for how much the substituted history stands out on its own (`anchored-r-interaction`). This candidate improved labeled event hits and mean average precision over the default at each of the three initializations. Mean case recall was 31.22%. Neither this method nor paired R consistently reached more cases on the separate March CERT period.

The local evidence index `runs/m2-objective-reviews/m3-training-handoff.json` records the checkpoints, scores and replay hashes for these comparisons. The [M2.3 validator](02-3-Validator.md#m3-handoff) supplies the standalone review baseline.

## Isolation Graph

Can a Temporal Graph Network (TGN) learn which event histories are easy to isolate, and does learning across relation types help it find more cases? Fit random isolation trees on earlier, unlabeled events using strictly causal per-relation history features. Use each tree's internal branch decisions as self-supervised routing targets for the TGN while withholding the queried relation's history block, then score new events by their depth-weighted branch-routing surprise. [Isolation Forest](https://doi.org/10.1109/ICDM.2008.17) · [M2.1 history design](02-1-Preprocessing.md#evidence-at-arrival) · [M2.3 validator](02-3-Validator.md#m3-handoff)

### Formal 5-step specification

1. **Schema-agnostic questions and per-focal-relation forests.**
   Express every internal split node $`j`$ as a 5-tuple $`(\mathrm{scope}, \mathrm{rel\_role}, \mathrm{family}, \mathrm{feature\_idx}, \tau_j)`$ over endpoint roles (`source`, `target`, `pair`), dataset relations $`R = \{0, \dots, K-1\}`$, and M2.1 per-relation $`\lt t`$ history features (`structural`, `temporal`, `context`). Exclude all `pooled` (all-relation) features so `R-off` and `R-on` remain cleanly separated without proxy leakage. Fit random forests separately per focal relation $`r`$ strictly on unlabeled training events after warmup replay:
   - **`F_ord` (`R-off`):** splits drawn uniformly from available varying features in the ordinary pool $`Q_{\mathrm{ord}}(r)`$ ($`\mathrm{rel\_role} = r`$).
   - **`F_ord_r` (`R-on`):** at each internal node, sample $`Q_{\mathrm{ord}}(r)`$ with probability $`0.5`$ and the cross-relation pool $`Q_R(r)`$ with probability $`0.5`$ (uniformly over $`r' \neq r`$, then uniformly over available varying features in $`Q_R(r, r')`$).
   - Default forest hyperparameters: $`T = 64`$ trees per focal relation, subsample size $`\psi = 256`$, maximum depth $`H_{\max} = \lceil \log_2 \psi \rceil = 8`$, and threshold $`\tau_j \sim \mathrm{Uniform}(\min_{\mathrm{avail}}, \max_{\mathrm{avail}})`$.

2. **Arrival inputs, relation-block withholding, and matched budget.**
   Both `R-off` and `R-on` consume identical arrival inputs: current event relation and attributes, persistent node memories $`m_u(t^-), m_v(t^-)`$, and per-relation M2.1 $`\lt t`$ history blocks $`\{x_{r'}(t^-)\}_{r'=0}^{K-1}`$ with `pooled` features excluded. Only genuine observed events update persistent node memories under a strict score-before-update pass over timestamp groups. To prevent the readout from reading the split answer directly:
   - When evaluating `Q_ord` nodes (focal relation $`r`$), zero out the entire focal history block $`x_r(t^-)`$ and its availability masks.
   - When evaluating `Q_R` nodes querying non-focal relation $`r' \neq r`$, zero out the entire $`x_{r'}(t^-)`$ block, its availability masks, and all cross-relation predecessor lag features referencing $`r'`$.
   - Both arms share the same TGN encoder, `Adam` optimizer ($`\mathrm{lr} = 0.003`$), block size (`4,096`), initialization seed, and epoch count (`5`). `R-off` minimizes mean masked binary cross-entropy $`\mathcal{L}_{\mathrm{ord}}`$ over available `Q_ord` nodes; `R-on` minimizes:

```math
\mathcal{L} = (1 - \lambda)\mathcal{L}_{\mathrm{ord}} + \lambda\mathcal{L}_R, \qquad \lambda = 0.5
```

   where $`\mathcal{L}_R`$ is the mean masked BCE over available `Q_R` nodes (with $`\mathcal{L}_R = 0`$ if a block has zero available `Q_R` nodes).

3. **Missing-history rules.**
   Thresholds $`\tau_j`$ are sampled strictly across available training rows at node $`j`$; if fewer than two available rows remain or $`\min = \max`$, node $`j`$ becomes an external leaf storing subsample count $`n_j`$. During training, traversal halts at the first unavailable split node and masks that node and all descendants out of the loss (events with empty cross-relation history incur zero $`\mathcal{L}_R`$ loss). Direct-tree scoring adds the unbiased BST adjustment $`c(n_j) = 2H(n_j - 1) - 2(n_j - 1)/n_j`$ for $`n_j \gt 2`$ ($`H(i) = \ln i + \gamma`$, $`c(2) = 1`$, $`c(1) = 0`$) and scores $`2^{-\bar{h} / c(\psi)}`$.

4. **Scoring rules (`S_surprise` primary and `S_depth` control).**
   At arrival time $`t`$, apply train-consistent relation-block withholding along each event's traced path. Let $`d_j \ge 0`$ be node depth, $`w(d_j) = 1 / (d_j + 1)`$, and $`p_{\theta}(b_j \mid \mathrm{masked\_context})`$ be the TGN's predicted probability for the event's actual branch $`b_j \in \{0, 1\}`$ clipped to $`[10^{-6}, 1 - 10^{-6}]`$. Depth-weighted branch-routing surprise is:

```math
S_{\mathrm{surprise}}(e) = \frac{\sum_{(j, b_j) \in \mathrm{avail}(e)} w(d_j)\bigl(-\log p_{\theta}(b_j \mid \mathrm{masked\_context})\bigr)}{\sum_{(j, b_j) \in \mathrm{avail}(e)} w(d_j)}
```

   computed separately over `Q_ord` nodes ($`S_{\mathrm{surprise,ord}}`$) and `Q_R` nodes ($`S_{\mathrm{surprise},R}`$). `R-off` scores $`S_{\mathrm{surprise,ord}}`$ (or `0.0` if no splits are available). `R-on` scores $`(1 - \lambda)S_{\mathrm{surprise,ord}} + \lambda S_{\mathrm{surprise},R}`$ when `Q_R` has available splits and falls back to $`S_{\mathrm{surprise,ord}}`$ when `Q_R` is empty (zero cold-start penalty). As an ablation control, `S_depth` computes exact analytical expected path length $`\mathbb{E}_{p_{\theta}}[h_t(e)]`$ down the fitted trees and scores $`2^{-\bar{\mathbb{E}}[h_t(e)] / c(\psi)}`$. `S_depth` is ceiling-limited to imitating the global trees, whereas `S_surprise` captures entity-specific cross-relation violations inside dense global leaves.

5. **Worked timing examples and insufficiency boundaries.**
   Consider equal-frequency users where a tight-lag group habitually triggers `file` within `2–10 min` after `logon`, while background users trigger `file` `14 h` after `logon` (so `14 h` sits in a normal dense leaf of global direct trees). For a tight-lag user with identical `file` history, `R-on` (`S_surprise`) scores a `14 h` lag (`Example 2`) strictly higher than a `4 min` lag (`Example 1`), while direct trees and `R-off` nearly tie. Evidence is insufficient to distinguish them under three explicit boundaries: (a) absent `logon` history (falls back cleanly to `S_surprise_ord` when `Q_R` is unavailable), (b) uncoupled/random `logon -> file` timing, and (c) simultaneous events ($`t_{\mathrm{file}} = t_{\mathrm{logon}}`$), which are excluded by the strict $`\lt t`$ causal barrier.

### Implementation summary

- [m2_isolation_graph.py](../../tools/m2_isolation_graph.py): implements `RelationFeatureCatalog` (wrapping M2.1 `TypedPreprocessing.summarize_history` with `pooled` excluded), `IsolationTreeForest` (per-relation `F_ord` / `F_ord_r` with vectorized path tracing and analytical `expected_depth_scores`), and `IsolationGraphTGN` (single genuine-event recurrent memory pass per block followed by vectorized relation-block masked readout heads).
- [check_m2_isolation_graph.py](../../tools/check_m2_isolation_graph.py): standalone 5-test verification suite covering schema/no-pool guards, bit-for-bit (`atol=0`) relation-block withholding invariance, strict $`\lt t`$ causality and genuine-only memory, missing-history masking/fallback, and the two worked timing examples plus all three insufficiency boundaries.
- [run_m2_isolation_graph.py](../../tools/run_m2_isolation_graph.py): CERT fold runner evaluating Direct Trees (`F_ord`, `F_ord_r`), Isolation Graph `R-off` and `R-on` (`S_surprise` and `S_depth`), and the standalone M2.3 32-neighbor validator on identical splits at 50 alerts per source day.

### Phase 1 — Mechanism verification

`check_m2_isolation_graph.py` passed all 5 checks, alongside `check_m2_preprocessing.py` (4/4 tests) and `check_m2_neighbor.py`. On Test 5 (`1,691` synthetic events: `161` warmup, `1,519` train, `11` probe, `5` epochs, `block_size=128`; `R-on` end-of-training pretext `ord_acc = 0.809`, `r_acc = 0.814`):

| Probe case | Direct Trees (`F_ord_r`) | `R-off` (`S_surprise`) | `R-on` (`S_surprise`) | Notes |
| :--- | ---: | ---: | ---: | :--- |
| **Example 1 (`4 min` lag, habitual tight user)** | 0.6016 | 1.3765 | 0.7511 | `S_R = 0.6371` |
| **Example 2 (`14 h` lag, habitual tight user)** | 0.6020 | 1.4034 | **1.0130** | `S_R = 1.0067` (`+0.2619` vs. Ex. 1) |
| Boundary (a): absent `logon` history | — | — | 0.3105 | `previous/logon/pair/age` unavailable (`NaN`); `S_ord = 0.4076`, `S_R = 0.2133` |
| Boundary (b): uncoupled timing (`4 min` / `14 h`) | — | — | 0.4978 / 0.6529 | High-variance user history |
| Boundary (c): simultaneous ($`t_{\mathrm{file}} = t_{\mathrm{logon}}`$) | — | — | 0.8078 | `previous/logon/pair/age = 139,077 s` (reads prior cycle only) |

### Phase 2 — 3-fold CERT development results (`seed=42`, `5` epochs)

All runs used `T = 64`, `psi = 256`, `lambda = 0.5`, `lr = 0.003`, `threads = 2`, `401` non-pooled M2.1 history features, `40` focal attributes, and 50 alerts per source day (`350` alerts per 7-day validation fold; `24` total cases and `268` labeled events across August, October, and December).

#### Incident detection comparison

| Fold | Arm | AUROC | Mean AP | Cases @ 50/d | Hits @ 50/d | `File` (hits · AP) | `Logon` (hits · AP) | `Device` (hits · AP) |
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

Case exchanges for `Isolation Graph R-on (S_surprise)` (`gained / lost`):
- vs. `Direct Trees (F_ord)`: **`+14 / -0`** (`+4/-0` Aug, `+7/-0` Oct, `+3/-0` Dec)
- vs. `Direct Trees (F_ord_r)`: **`+11 / -0`** (`+4/-0` Aug, `+4/-0` Oct, `+3/-0` Dec)
- vs. `Isolation Graph R-off (S_surprise)`: **`+9 / -0`** (`+2/-0` Aug, `+4/-0` Oct, `+3/-0` Dec)
- vs. `M2.3 32-Neighbor`: **`+0 / -0`** (identical case sets on every fold: `4/8`, `8/9`, `3/7`)

For reference, M1 reported `30.56%` mean case recall and `1.21%` mean AP for `ADTG TGN R-on` (`32.67%` / `1.17%` for `MIDAS-R`), and M2.2 reported `34.35%` 3-seed mean case recall for `r-rank`. [M1 report](../milestones/01-Competitor-Reproduction.md#cert-results)

#### Pretext learning metrics (separate from detection)

| Fold | Arm | Train ep 5 `ord_bce` | Train ep 5 `ord_acc` | Train ep 5 `r_bce` | Train ep 5 `r_acc` | Val `ord_bce` | Val `ord_acc` | Val `r_bce` | Val `r_acc` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **August** | `R-off` | 0.2594 | 0.8853 | — | — | 0.2342 | 0.8972 | — | — |
| | `R-on` | 0.2320 | 0.8973 | 0.1947 | 0.9136 | 0.2022 | 0.9122 | 0.1779 | 0.9213 |
| **October** | `R-off` | 0.2707 | 0.8811 | — | — | 0.2384 | 0.8966 | — | — |
| | `R-on` | 0.2218 | 0.9046 | 0.1986 | 0.9120 | 0.1959 | 0.9158 | 0.1817 | 0.9186 |
| **December** | `R-off` | 0.2477 | 0.8923 | — | — | 0.2220 | 0.9033 | — | — |
| | `R-on` | 0.2207 | 0.9052 | 0.1991 | 0.9128 | 0.1993 | 0.9141 | 0.1841 | 0.9197 |

#### Compute cost, limitations, and next gate

- **Wall-clock cost (`threads=2`, both arms + baselines):** August `1,603.57 s` (`R-off` train `615.78 s`, `R-on` train `638.97 s`), October `1,262.51 s` (`R-off` train `491.28 s`, `R-on` train `498.10 s`), December `1,595.93 s` (`R-off` train `629.93 s`, `R-on` train `631.68 s`). `peak_rss_mb()` recorded `0.0` due to a missing `ctypes` `GetCurrentProcess.restype = ctypes.c_void_p` annotation on 64-bit Windows.
- **Limitations & next gate:** Current CERT results cover **one seed (`42`) and `5` epochs** on the three development weeks. Full M2.2 advancement requires multi-seed (`42, 43, 44`) runs and confirmation on the separate March CERT period. Compared to the M2.3 32-neighbor validator (`17.45–26.17 s` per fold), Isolation Graph `R-on` achieved higher 3-fold Mean AUROC (`86.14%` vs. `69.63%`) and Mean AP (`15.52%` vs. `12.71%`) at identical case recall (`15/24`), with fewer total event hits (`75/268` vs. `101/268`) and ~21–27 min runtime per fold.

### Reproduction commands and local artifacts

```sh
python -B -u tools/check_m2_isolation_graph.py
python -B -u tools/run_m2_isolation_graph.py --folds august --seeds 42 --epochs 5 --trees 64 --psi 256 --threads 2 --out-dir runs/m2-isolation-graph/gate-august
python -B -u tools/run_m2_isolation_graph.py --folds october --seeds 42 --epochs 5 --trees 64 --psi 256 --threads 2 --out-dir runs/m2-isolation-graph/gate-october
python -B -u tools/run_m2_isolation_graph.py --folds december --seeds 42 --epochs 5 --trees 64 --psi 256 --threads 2 --out-dir runs/m2-isolation-graph/gate-december
```

Local ignored run directories store the full frozen score arrays, checkpoints, pretext traces, and per-fold `summary.json` files under `runs/m2-isolation-graph/gate-august/`, `runs/m2-isolation-graph/gate-october/`, and `runs/m2-isolation-graph/gate-december/`.

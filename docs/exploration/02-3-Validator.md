# 2.3 — Validator

Updated December 3, 2026. Implementation and development evaluation complete (M3 handoff ready). This issue tests how a detector should combine causal, heterogeneous evidence clues with different availability, support, and statistical dependencies into a single anomaly priority. [M2 report](../milestones/02-Component-Exploration.md) · [Prospectus](../../Research%20Prospectus/paper.pdf)

## Common Evidence Contract and Stage A Calibration

Every validator operates on a shared, label-free `EvidenceBundle` (`tools/validator_contract.py`) with per-node metadata (`evidence_id`, `scope`, `reference`) and per-event aligned arrays (`raw_value`, `availability`, `support`, `earliest_usable_time`). The contract rejects `NaN`/`Inf` on active entries (`availability == 1`), rejects forbidden ground-truth columns (`label`, `incident_id`, `scenario_id`), and enforces online causal compliance (`earliest_usable_time <= timestamp`).

Stage A (`EvidenceCalibrator` in `tools/validator_calibration.py`) fits strictly on unlabeled `train` data and freezes all parameters before scoring `val`:

1. **Per-relation upper-tail ECDF:** For each relation $`r`$ and node $`i`$, map active raw value $`v`$ via binary search to:

```math
\hat{p}_i = \frac{1 + \#\{v_{\mathrm{train}, r, i} \ge v\}}{1 + N_{\mathrm{train}, r, i}} \in (0, 1].
```

2. **Empirical-Bayes support shrinkage:** For configurable prior strength $`m_0 \ge 0`$ (default $`m_0 = 5.0`$) and effective sample count $`n_{\mathrm{eff}, i}`$:

```math
\tilde{p}_i = \frac{n_{\mathrm{eff}, i}\,\hat{p}_i + 0.5\,m_0}{n_{\mathrm{eff}, i} + m_0}.
```

3. **Standardized coordinates (higher = more alarming):** Surprisal $`u_i = -\ln(\tilde{p}_i)`$ and clipped probit $`z_i = \Phi^{-1}(1 - \tilde{p}_i) \in [-6, 6]`$ (computed via `scipy.stats.norm.isf` to avoid tail cancellation).

If an event has zero active clues, all validators return `0.0`.

## Validators and Baselines Tested

We compare five model families on identical inputs and scoring rows (`tools/validator_models.py`, `tools/run_validator_study.py`):

- **No-validator floor controls (zero Stage A/B validation):**
  - `single_clue_*`: evaluates each of the 8 clues individually, filling unavailable entries with a strictly lower sentinel (`min_train_raw - 1.0`).
  - `no_val_raw_sum`: sums `raw_value` directly over active clues (`0.0` if zero active clues) with no calibration, shrinkage, or dependency adjustment.
  - `no_val_global_z_mean`: standardizes each clue using one pooled `train` mean and standard deviation across all relations combined, then averages active z-scores (`0.0` if zero active clues).
- **Additive and independence controls (on Stage A calibrated coordinates):**
  - `calibrated_mean`: averages active surprisal $`\bar{u} = \frac{1}{k}\sum_{i \in \mathcal{A}} u_i`$.
  - `fisher`: computes $`T_{\mathcal{A}} = 2\sum_{i \in \mathcal{A}} u_i`$ and normalizes via $`S = -\log_{10}\mathrm{sf}_{\chi^2_{2k}}(T_{\mathcal{A}})`$, with an asymptotic Gamma log-survival fallback (`_chi2_neg_log10_sf`) when $`T_{\mathcal{A}}`$ exceeds SciPy's `chi2.logsf` underflow threshold.
- **Flat dependence controls (redundancy-aware without a graph):**
  - `fisher_brown`: estimates the `train` pairwise covariance matrix $`\Sigma_U`$ of $`W_i = 2u_i`$ over jointly available pairs (`min_pair_support=30`, PSD eigenvalue floor $`10^{-6}`$, fallback diagonal variance `4.0`), then applies Satterthwaite rescaling $`c = \mathrm{Var}(T_{\mathcal{A}}) / (4k)`$ and $`f = 8k^2 / \mathrm{Var}(T_{\mathcal{A}})`$ to score $`-\log_{10}\mathrm{sf}_{\chi^2_f}(T_{\mathcal{A}} / c)`$.
  - `cauchy_cct`: computes $`T_{\mathrm{CCT}} = \frac{1}{k}\sum_{i \in \mathcal{A}} \tan((0.5 - \tilde{p}_i)\pi)`$ (using $`1 / (\pi \tilde{p}_i)`$ for $`\tilde{p}_i \lt 10^{-15}`$ and $`1 / (\pi T_{\mathrm{CCT}})`$ for $`T_{\mathrm{CCT}} > 10^{12}`$) and maps via standard Cauchy survival to $`-\log_{10} p_{\mathrm{CCT}}`$ with zero covariance parameters.
- **Flat learned combiner:**
  - `masked_autoencoder`: a compact PyTorch autoencoder (`Linear(2M, H) -> Tanh -> Linear(H, M)`) trained on `[z_filled, availability]` with masked MSE loss over active nodes only and early stopping on a chronological 85/15 unlabeled `train`-tail split. Events are scored by asymmetric upper-tail error $`\frac{1}{k}\sum_{i \in \mathcal{A}} (\mathrm{softplus}(z_i - \hat{z}_i)^2 + 0.25\,\mathrm{softplus}(z_i))`$, calibrated via per-`(relation, k)` train ECDFs with smooth $`\ln(1 + (e - e_{\max}) / s_{\mathrm{tail}}) / \ln(10)`$ tail extension above `ref[-1]`. A 3-config search on `seed=42` (`cfg1_h4_m20`: `0.190718`; `cfg2_h6_m25`: `0.066722`; `cfg3_h4_m35`: `0.221891`) selected `H=6, mask_prob=0.25`, which was then run across seeds `42, 43, 44`.
- **Graph / dependency validators (evidence-question trees):**
  - `chow_liu_graph`: estimates `train` pairwise probit correlations shrunk by $`n_{ij}/(n_{ij}+\tau)`$ ($`\tau=5`$) and clipped to $`\rho_{\max}`$, computes mutual information $`I_{ij} = -\frac{1}{2}\ln(1 - \hat{\rho}_{ij}^2)`$ (pruned below `mi_threshold`), builds a maximum-weight spanning forest via Kruskal's algorithm, selects canonical roots by highest incident MI, performs exact missing-node path-product marginalization $`\rho_{a,j} = \prod_{e \in \mathrm{path}(a,j)} \hat{\rho}_e`$, and scores one-sided Rosenblatt conditionals $`z_{j \mid a} = (z_j - \rho_{a,j} z_a) / \sqrt{1 - \rho_{a,j}^2}`$ via $`\chi^2_{2k}`$ survival.
  - `chow_liu_sym`: root-symmetric variant averaging $`\bar{T}_C = \frac{1}{k_C}\sum_{r \in C} T_{C, r}`$ over every active node in each connected component as root.
  - `chow_liu_sym_per_rel` and pruning/capping variants (`*_prune02` at `mi_threshold=0.02` vs. `0.005`, and $`\rho_{\max} \in \{0.80, 0.85, 0.90, 0.995\}`$): fits one Chow–Liu forest per relation with a global fallback.

## Synthetic Invariant Probes

Seven label-free validators (`tools/validator_models.py`) were verified on `N_train = 10,000` synthetic probes (`tools/check_validator_probes.py`, `seed=42`):

- `calibrated_mean`: mean surprisal $`\bar{u}`$ over active clues.
- `fisher`: independence combiner $`T = 2\sum_{i \in \mathcal{A}} u_i`$, normalized via $`-\log_{10}\mathrm{sf}_{\chi^2_{2|\mathcal{A}|}}(T)`$.
- `fisher_brown`: covariance-adjusted Fisher combiner estimating $`\Sigma_U`$ on `train` $`W_i = 2u_i`$ over jointly available pairs.
- `cauchy_cct`: Cauchy combination test over active $`\tilde{p}_i`$.
- `masked_autoencoder`: compact PyTorch masked autoencoder on `[z_filled, availability]` with smooth ECDF tail extension above `ref[-1]`.
- `chow_liu_graph`: train-only Gaussian-copula Chow–Liu spanning forest with canonical root selection, exact missing-node path-product marginalization, and one-sided Rosenblatt scoring.
- `chow_liu_sym` (and per-relation `chow_liu_sym_per_rel`): root-symmetric Chow–Liu variant averaging Rosenblatt test statistics over every active node in each connected component as root.

| Validator | P1 Super / Med / Anom | P2 Single $\to$ Dup (Ratio) | P3 Redund X / Comp Y (Y - X) | P4A 3-Clue P / 6-Clue Q | P4B Chain AC / Indep AD | P5 Cold $`s=1`$ ($`m_0=0/5/20`$) | P6A Rel1 Top-1% Share |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `calibrated_mean` | 0.008 / 0.690 / 7.332 | 8.517 $\to$ 8.517 (1.000x) | 4.635 / 4.642 (+0.007) | 3.175 / 1.820 | 6.657 / 6.384 | 5.269 / 0.873 / 0.741 | 0.530 |
| `fisher` | 0.000 / 0.182 / 7.130 | 3.699 $\to$ 6.142 (1.660x) | 3.991 / 4.000 (+0.008) | 2.389 / 1.405 | 4.627 / 4.406 | 3.514 / 0.320 / 0.249 | 0.530 |
| `fisher_brown` | 0.000 / 0.182 / 7.137 | 3.728 $\to$ 3.736 (1.002x) | 2.993 / 2.998 (+0.006) | 2.403 / 1.402 | 3.369 / 4.473 | 3.522 / 0.299 / 0.187 | 0.530 |
| `cauchy_cct` | 0.004 / 0.299 / 3.193 | 3.699 $\to$ 3.699 (1.000x) | 2.694 / 2.694 (+0.000) | 3.046 / 0.790 | 2.897 / 2.776 | 2.288 / 0.379 / 0.322 | 0.475 |
| `masked_autoencoder` | 0.000 / 0.181 / 4.224 | 4.571 $\to$ 3.699 (0.809x) | 2.398 / 4.342 (+1.944) | 2.222 / 1.454 | 4.815 / 5.224 | 3.699 / 0.403 / 0.317 | 0.500 |
| `chow_liu_graph` | 0.000 / 0.182 / 7.130 | 3.699 $\to$ 3.059 (0.827x) | 2.185 / 8.799 (+6.614) | 2.389 / 1.405 | 3.003 / 4.406 | 3.514 / 0.320 / 0.249 | 0.530 |
| `chow_liu_sym` | 0.000 / 0.182 / 7.130 | 3.699 $\to$ 3.059 (0.827x) | 2.178 / 6.222 (+4.043) | 2.389 / 1.405 | 2.990 / 4.406 | 3.514 / 0.320 / 0.249 | 0.530 |

Key synthetic findings:

- **Probe 6B root-order sensitivity & permutation invariance:** On asymmetric firing ($`z_A = 3.5, z_B = 0.0, \rho = 0.8`$), `chow_liu_graph` differs by `4.3187` between `root=clue_1` (`2.4523`) and `root=clue_2` (`6.7710`). Under genuine column permutation and refitting from scratch, `chow_liu_sym` is invariant (`|diff| = 8.9e-16` on the 2-node pair; `|diff| = 0.0` on a 3-node chain with asymmetric firing `(3.5, 0.0, 1.5)`). `chow_liu_sym` with `rho_max = 0.85` also passes Probe 2 duplicate damping (`ratio <= 1.05`) and Probe 3 partial-redundancy separation (`Y - X > 0.5`).
- **Probe 3 `fisher_brown` limitation:** `fisher_brown` discounts globally relative to `fisher` (`2.993` vs. `3.991`), but is permutation-invariant over $`u_{\mathcal{A}}`$ on a fixed active subset (`Y - X = +0.006`).
- **Probe 4B missing-node marginalization:** On chain $`A - B - C`$ ($`\rho_{AB} = \rho_{BC} = 0.8`$) with $`B`$ missing, active-root marginalization recovers induced $`\rho_{AC} = 0.6383`$ (vs. $`0.64`$).

## Causal Evidence Clues (8 Stand-In Nodes)

These eight strictly $`\lt t`$ clues (`tools/extract_validator_evidence.py`) serve as an independent Milestone 2 testbed for Issue 2.3 (to be replaced by 2.1/2.2 evidence heads in M3), using fixed December 2009 LDAP (`2009-12.csv`, `-1` fallback) and two-action vocabularies per relation (`file`: File Open/File Write; `logon`: Logon/Logoff; `device`: Connect/Disconnect).

| Clue (`evidence_id`) | Scope / Reference | Causal Formula ($`\lt t`$) | Support & Availability Rule | Purpose & Val Availability |
| --- | --- | --- | --- | --- |
| `pair_novelty` | `pair` / `self_history` | $`1 / (1 + c_{\mathrm{pair}, r})`$ | `support` = $`c_{\mathrm{src}, r}`$; avail if $`c_{\mathrm{src}, r} > 0`$ | Pair unfamiliarity in focal relation; 99.99% (99.98% F / 100.00% L / 99.99% D) |
| `dept_dst_crossing` | `pair` / `peer_group` | $`1 / (1 + c_{\mathrm{dept}, \mathrm{dst}, r})`$ | `support` = $`c_{\mathrm{dept}, r}`$; avail if $`\mathrm{dept} \ge 0`$ & $`c_{\mathrm{dept}, r} > 0`$ | Peer-group host crossing (intentionally correlated with `pair_novelty`); 98.98% (99.21% F / 98.56% L / 99.65% D) |
| `pair_any_rel_novelty` | `pair` / `self_history` | $`1 / (1 + c_{\mathrm{pair}, \mathrm{any}})`$ | `support` = $`c_{\mathrm{src}, \mathrm{any}}`$; avail if $`c_{\mathrm{src}, \mathrm{any}} > 0`$ | Cross-stream pair familiarity; 100.00% all relations |
| `hour_of_week_rarity` | `src` / `self_history` | $`-\ln((c_{\mathrm{src}, r, \mathrm{how}} + 1) / (c_{\mathrm{src}, r} + 168))`$ | `support` = $`c_{\mathrm{src}, r}`$; avail if $`c_{\mathrm{src}, r} > 0`$ | Temporal 168-hour schedule rarity; 99.99% (99.98% F / 100.00% L / 99.99% D) |
| `burst_rate_1h` | `src` / `self_history` | $`\ln(1 + c_{\mathrm{src}, r, 1\mathrm{h}}) - \ln(1 + \lambda_{\mathrm{exp}})`$ | `support` = $`c_{\mathrm{src}, r}`$; avail if $`c_{\mathrm{src}, r} > 0`$ & $`t > t_{0,\mathrm{src},r}`$ | Short-window 1h activity burst vs. historical rate; 99.99% (99.98% F / 100.00% L / 99.99% D) |
| `action_role_rarity` | `event` / `peer_group` | $`-\ln((c_{\mathrm{role}, r, \mathrm{act}} + 1) / (c_{\mathrm{role}, r} + 2))`$ | `support` = $`c_{\mathrm{role}, r}`$; avail if $`\mathrm{role} \ge 0`$ & $`c_{\mathrm{role}, r} > 0`$ | Role-level action rarity; 100.00% all relations |
| `other_rel_pair_gap` | `cross_relation` / `other_relation` | $`\ln(1 + t - t_{\mathrm{last}, \mathrm{pair}, \neq r})`$ | `support` = $`c_{\mathrm{pair}, \neq r}`$; avail if $`c_{\mathrm{pair}, \neq r} > 0`$ | Cross-relation pair recency gap (organic missingness on `logon`); 60.13% (100.00% F / 21.84% L / 100.00% D) |
| `other_rel_src_recency_gap` | `cross_relation` / `other_relation` | $`\ln(1 + t - t_{\mathrm{last}, \mathrm{src}, \neq r})`$ | `support` = $`c_{\mathrm{src}, \neq r}`$; avail if $`c_{\mathrm{src}, \neq r} > 0`$ | Cross-relation user recency gap (organic missingness on `logon`); 62.11% (100.00% F / 25.71% L / 100.00% D) |

## CERT r5.2 Three-Relation Validation Study

We reused the exact chronological 3-relation 4-way split from `tools/three_relation_study.py::split(logs)` (`warmup`: 52,043; `train`: 2,437,844; `val`: 522,399 across 81 days with 1,666 positives across 40 cases; `test`: 522,389 rows untouched). Eight causal clues (`pair_novelty`, `dept_dst_crossing`, `pair_any_rel_novelty`, `hour_of_week_rarity`, `burst_rate_1h`, `action_role_rarity`, `other_rel_pair_gap`, `other_rel_src_recency_gap`) were extracted strictly before each timestamp group (`tools/extract_validator_evidence.py`, verified against a 2,000-event brute-force oracle with 203 tied timestamp pairs). Ground-truth answers were joined only inside `tools/eval_validator_study.py`.

### Main Validator Ladder (`val`, 522,399 events, $`m_0 = 5.0`$)

| Arm | Pooled AUROC | Pooled AP | File AUROC / AP | Logon AUROC / AP | Device AUROC / AP | Cases@50 | Hits@50 (Exp Ties) | Queue Share @50 (F / L / D) | Latency (ms/1k) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `single_clue_dept_dst_crossing` | 0.7825 | 0.25818 | 0.9718 / 0.57983 | 0.8256 / 0.20951 | 0.6961 / 0.00914 | 32 / 40 | 879 (882.1) | 43.9% / 28.5% / 27.7% | 0.011 |
| `no_val_raw_sum` | 0.6726 | 0.00437 | 0.6214 / 0.00780 | 0.8089 / 0.00315 | 0.4989 / 0.00361 | 9 / 40 | 15 (15.0) | 0.0% / 99.0% / 1.0% | 0.047 |
| `no_val_global_z_mean` | 0.8475 | 0.07331 | 0.9349 / 0.36494 | 0.9627 / 0.12852 | 0.5104 / 0.00602 | 26 / 40 | 280 (280.0) | 9.3% / 86.3% / 4.4% | 0.204 |
| `calibrated_mean` | 0.8372 | 0.03030 | 0.9549 / 0.07871 | 0.9618 / 0.06141 | 0.5259 / 0.00457 | 29 / 40 | 175 (175.0) | 11.5% / 79.3% / 9.1% | 0.112 |
| `fisher` | 0.8334 | 0.04421 | 0.9548 / 0.07545 | 0.9669 / 0.12400 | 0.5259 / 0.00406 | 30 / 40 | 223 (223.0) | 17.1% / 69.9% / 13.0% | 2.102 |
| `fisher_brown` | 0.8315 | 0.05403 | 0.9547 / 0.07568 | 0.9684 / 0.16757 | 0.5259 / 0.00439 | 30 / 40 | 244 (244.0) | 19.8% / 65.7% / 14.5% | 6.729 |
| `cauchy_cct` | 0.9075 | 0.03932 | 0.9452 / 0.07829 | 0.9592 / 0.05442 | 0.7796 / 0.00798 | 28 / 40 | 246 (246.0) | 36.9% / 45.3% / 17.8% | 0.736 |
| `masked_autoencoder` (3-seed mean ± SD) | 0.8665 ± 0.0416 | 0.03152 ± 0.01633 | 0.8361 / 0.03492 | 0.9520 / 0.08309 | 0.8235 / 0.01003 | 26.7 ± 2.3 | 205.0 ± 106.5 | 31.9% / 48.1% / 20.0% | 1.551 |
| `chow_liu_graph` | 0.7725 | 0.07867 | 0.9687 / 0.35606 | 0.9521 / 0.05370 | 0.4351 / 0.00329 | 26 / 40 | 354 (354.0) | 9.8% / 59.9% / 30.4% | 6.454 |
| `chow_liu_sym` | 0.7924 | 0.05444 | 0.9776 / 0.39478 | 0.9711 / 0.03466 | 0.4378 / 0.00346 | 26 / 40 | 287 (287.0) | 8.1% / 74.9% / 17.0% | 7.829 |
| `chow_liu_sym_per_rel` | 0.7847 | 0.12530 | 0.9567 / 0.35474 | 0.9733 / 0.03862 | 0.3240 / 0.00276 | 27 / 40 | 328 (328.0) | 26.2% / 8.1% / 65.7% | 8.384 |
| `chow_liu_sym_prune02` | 0.7794 | 0.02347 | 0.9605 / 0.09574 | 0.9668 / 0.02392 | 0.4105 / 0.00308 | 24 / 40 | 138 (138.0) | 20.0% / 63.6% / 16.5% | 7.637 |
| `chow_liu_sym_per_rel_prune02` | 0.7965 | 0.23383 | 0.9884 / 0.63575 | 0.9733 / 0.03862 | 0.3240 / 0.00276 | 29 / 40 | 534 (534.0) | 20.5% / 9.7% / 69.8% | 7.905 |

Stage A calibration (`EvidenceCalibrator.transform(val)`) adds `3.3024 ms/1k` events (`1.73s` total on `val`), amortized once across all calibrated Stage B combiners and omitted from the `no_val_*` and `single_clue_*` baselines.

Note: [Three-relation study](../Three-Relation-Study.md) models (`Isolation Forest` AP `0.01580`, `R-off TGN` AP `0.00378`, `R-on TGN` AP `0.01442`) use different upstream tabular/recurrent features and are not part of this matched same-evidence comparison.

### Individual Clue Standalone Sub-Table (`single_clue_*`)

| Clue | Pooled AUROC | Pooled AP | File AP | Logon AP | Device AP | Cases@50 | Hits@50 (Exp Ties) | Tied Days |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dept_dst_crossing` | 0.7825 | 0.25818 | 0.57983 | 0.20951 | 0.00914 | 32 / 40 | 879 (882.1) | 46 / 81 |
| `pair_novelty` | 0.7739 | 0.02091 | 0.10882 | 0.01750 | 0.00625 | 6 / 40 | 25 (100.5) | 70 / 81 |
| `pair_any_rel_novelty` | 0.7926 | 0.01863 | 0.21396 | 0.01365 | 0.00840 | 11 / 40 | 35 (80.3) | 66 / 81 |
| `burst_rate_1h` | 0.6750 | 0.01542 | 0.02578 | 0.00915 | 0.00404 | 2 / 40 | 24 (24.0) | 1 / 81 |
| `hour_of_week_rarity` | 0.6156 | 0.00680 | 0.00797 | 0.01534 | 0.00348 | 24 / 40 | 71 (70.3) | 3 / 81 |
| `other_rel_src_recency_gap` | 0.6452 | 0.00455 | 0.00694 | 0.00533 | 0.00364 | 19 / 40 | 38 (38.0) | 0 / 81 |
| `other_rel_pair_gap` | 0.6001 | 0.00356 | 0.00694 | 0.00156 | 0.00361 | 1 / 40 | 1 (1.0) | 0 / 81 |
| `action_role_rarity` | 0.3881 | 0.00237 | 0.00359 | 0.00142 | 0.00382 | 3 / 40 | 10 (10.0) | 4 / 81 |

### Learned Chow–Liu Edges & Support Shrinkage ($`m_0`$)

- **Global Chow–Liu tree (`chow_liu_sym`):** Root `pair_novelty`; strongest edges `other_rel_pair_gap -- other_rel_src_recency_gap` ($`\hat{\rho} = 0.964`$, MI `1.327`), `dept_dst_crossing -- pair_novelty` ($`\hat{\rho} = 0.902`$, MI `0.840`), and `pair_any_rel_novelty -- pair_novelty` ($`\hat{\rho} = 0.889`$, MI `0.779`).
- **Per-relation trees (`chow_liu_sym_per_rel`):** `file` and `device` have even tighter redundancy between `dept_dst_crossing` and `pair_novelty` ($`\hat{\rho} = 0.993`$, MI `2.12–2.16`), whereas `logon` has weaker coupling ($`\hat{\rho} = 0.812`$) and lower cross-relation clue availability (`21.8%`–`25.7%` vs. `100%` on `file`/`device`).
- **Support shrinkage $`m_0 \in \{0, 5, 20\}`$:**

| Validator | $`m_0 = 0`$ (AUROC / AP / Cases@50 / Hits@50) | $`m_0 = 5`$ (AUROC / AP / Cases@50 / Hits@50) | $`m_0 = 20`$ (AUROC / AP / Cases@50 / Hits@50) |
| --- | --- | --- | --- |
| `calibrated_mean` | 0.8472 / 0.04178 / 30 / 239 | 0.8372 / 0.03030 / 29 / 175 | 0.8306 / 0.02312 / 26 / 154 |
| `fisher` | 0.8442 / 0.05708 / 30 / 319 | 0.8334 / 0.04421 / 30 / 223 | 0.8256 / 0.03488 / 27 / 202 |
| `fisher_brown` | 0.8425 / 0.06466 / 31 / 345 | 0.8315 / 0.05403 / 30 / 244 | 0.8232 / 0.04398 / 28 / 219 |
| `cauchy_cct` | 0.8742 / 0.03110 / 21 / 90 | 0.9075 / 0.03932 / 28 / 246 | 0.9101 / 0.07019 / 27 / 370 |
| `chow_liu_sym` | 0.7242 / 0.00775 / 2 / 4 | 0.7924 / 0.05444 / 26 / 287 | 0.8024 / 0.03635 / 27 / 190 |
| `chow_liu_sym_per_rel` | 0.7681 / 0.02026 / 14 / 35 | 0.7847 / 0.12530 / 27 / 328 | 0.8021 / 0.27802 / 30 / 621 |

### Real-CERT Duplicate-Evidence Stress Test (`pair_novelty` duplicated)

| Arm | Base $\to$ Dup AUROC | $`\Delta\mathrm{AP}`$ | $`\Delta\mathrm{Cases@50}`$ | Top-50 Overlap |
| --- | ---: | ---: | ---: | ---: |
| `no_val_raw_sum` | 0.6726 $\to$ 0.6863 | +0.00019 | 0 | 99.0% |
| `no_val_global_z_mean` | 0.8475 $\to$ 0.8544 | +0.00056 | 0 | 91.1% |
| `calibrated_mean` | 0.8372 $\to$ 0.8450 | +0.00110 | 0 | 85.8% |
| `fisher` | 0.8334 $\to$ 0.8406 | -0.00191 | -1 | 82.8% |
| `fisher_brown` | 0.8315 $\to$ 0.8374 | -0.00052 | -1 | 80.6% |
| `cauchy_cct` | 0.9075 $\to$ 0.9100 | -0.00002 | 0 | 94.0% |
| `chow_liu_sym` | 0.7924 $\to$ 0.7939 | +0.01399 | 0 | 92.8% |
| `chow_liu_sym_per_rel` | 0.7847 $\to$ 0.7920 | +0.03942 | 0 | 92.2% |

### Bounded $`\rho_{\max}`$ Capping Diagnostic

To test whether capping $`\rho_{\max}`$ below `0.995` prevents conditional tail amplification on `device`, we swept $`\rho_{\max} \in \{0.80, 0.85, 0.90, 0.995\}`$ ($`m_0 = 5.0`$) plus $`m_0 = 0`$ and duplicate-clue checks at $`\rho_{\max} = 0.85`$:

| Arm | $`\rho_{\max}`$ | Pooled AUROC | Pooled AP | File AUROC / AP | Logon AUROC / AP | Device AUROC / AP | Cases@50 | Hits@50 | Queue Share @50 (F / L / D) |
| --- | ---: | ---: | ---: | --- | --- | --- | ---: | ---: | --- |
| `chow_liu_sym_rho80` | 0.80 | 0.7913 | 0.01338 | 0.9397 / 0.06426 | 0.9483 / 0.01215 | 0.4619 / 0.00328 | 18 / 40 | 64 | 3.3% / 86.7% / 10.0% |
| `chow_liu_sym_rho85` | 0.85 | 0.8014 | 0.04613 | 0.9741 / 0.30524 | 0.9731 / 0.04630 | 0.4560 / 0.00344 | 28 / 40 | 287 | 8.7% / 77.1% / 14.1% |
| `chow_liu_sym_rho90` | 0.90 | 0.7912 | 0.05220 | 0.9769 / 0.39488 | 0.9710 / 0.03420 | 0.4397 / 0.00343 | 26 / 40 | 288 | 7.7% / 74.0% / 18.3% |
| `chow_liu_sym` | 0.995 | 0.7924 | 0.05444 | 0.9776 / 0.39478 | 0.9711 / 0.03466 | 0.4378 / 0.00346 | 26 / 40 | 287 | 8.1% / 74.9% / 17.0% |
| `chow_liu_sym_per_rel_prune02_rho80` | 0.80 | 0.7754 | 0.02821 | 0.9223 / 0.05318 | 0.9752 / 0.05575 | 0.4384 / 0.00335 | 28 / 40 | 206 | 7.9% / 86.4% / 5.7% |
| `chow_liu_sym_per_rel_prune02_rho85` | 0.85 | 0.7622 | 0.02733 | 0.9203 / 0.05692 | 0.9748 / 0.05174 | 0.4014 / 0.00319 | 27 / 40 | 213 | 7.2% / 86.8% / 6.0% |
| `chow_liu_sym_per_rel_prune02_rho90` | 0.90 | 0.7574 | 0.02802 | 0.9182 / 0.06263 | 0.9744 / 0.04752 | 0.3449 / 0.00290 | 24 / 40 | 204 | 8.6% / 82.4% / 9.0% |
| `chow_liu_sym_per_rel_prune02` | 0.995 | 0.7965 | 0.23383 | 0.9884 / 0.63575 | 0.9733 / 0.03862 | 0.3240 / 0.00276 | 29 / 40 | 534 | 20.5% / 9.7% / 69.8% |

- **$m_0 = 0$ stability at $`\rho_{\max} = 0.85`$:** `chow_liu_sym_rho85_m0_0` remains unstable (`0.7514` AUROC, `0.00944` AP, `2/40` Cases@50, `4` hits), and `chow_liu_sym_per_rel_prune02_rho85_m0_0` drops to `0.7373` AUROC, `0.01554` AP, `14/40` Cases@50 (`48` hits). Support shrinkage ($`m_0 \ge 5`$) remains mandatory.
- **Duplicate-clue stress test at $`\rho_{\max} = 0.85`$:** `dup_chow_liu_sym_rho85` degrades sharply ($`\Delta\mathrm{AUROC} = -0.00348`$, $`\Delta\mathrm{AP} = -0.02849`$, $`\Delta\mathrm{Cases@50} = -8`$, `54.1%` Top-50 overlap) because the exact duplicate ($`\hat{\rho} = 1.0`$) is artificially capped at `0.85`; `dup_chow_liu_sym_per_rel_prune02_rho85` has $`\Delta\mathrm{AUROC} = +0.00269`$, $`\Delta\mathrm{AP} = +0.00479`$, $`\Delta\mathrm{Cases@50} = -1`$, `90.4%` Top-50 overlap.

## Negative Findings, Limitations, and M3 Handoff

- **Negative / inconclusive findings:**
  - **Single-clue dilution and polarity screening:** `single_clue_dept_dst_crossing` outperformed all multi-clue combiners on Pooled AP (`0.25818`) and Cases@50 (`32/40`) because `action_role_rarity` has inverted polarity (`AUROC = 0.3881`) and four other clues have low standalone AP (`0.0036`–`0.0154`). M3 must screen upstream 2.1/2.2 evidence nodes for valid polarity before passing them into an unsupervised validator.
  - **Capping $`\rho_{\max}`$ does not rescue `device`:** Although $`\rho_{\max} \le 0.85`$ reduces `device` queue flooding (`69.8%` $\to$ `6.0%`), `device` AUROC remains below `0.50` (`0.324`–`0.462`), while `chow_liu_sym_per_rel_prune02` loses its `file` AP (`0.63575` $\to$ `0.05692`) and `chow_liu_sym` loses duplicate-clue invariance (`54.1%` overlap).
  - **`no_val_raw_sum` duplicate-overlap artifact:** Its `99.0%` Top-50 overlap under duplicated `pair_novelty` is a raw scale-domination artifact (`pair_novelty` in `(0, 1]` drowned out by `other_rel_*_gap` in `[0, 18]`), not redundancy handling.
  - **Theoretical caveats of `chow_liu_sym` and AE search:** (a) induced-tree marginalization is exact for missing degree-2 nodes and a tree approximation when missing nodes have degree $`\ge 3`$; (b) averaging $`\bar{T}_C`$ preserves mean $`2k_C`$ while reducing variance slightly below $`4k_C`$ (producing slightly conservative tail scores); (c) AE config search used unmasked unlabeled `train`-tail MSE, naturally favoring wider bottlenecks and lower masking, and `masked_autoencoder` exhibits high seed variance (`SD = 0.0416` AUROC, `±106.5` Hits@50).
- **Data-specific dependencies:** `dept_dst_crossing` and `action_role_rarity` use static December 2009 LDAP (`2009-12.csv`, falling back to unavailable when missing). Calibration and survival functions use `scipy` (`scipy==1.16.3`), which is present in the environment outside `requirements.txt`.
- **Smallest justified M3 handoff shortlist:**
  1. **`cauchy_cct`** (`0.9075` Pooled AUROC, `0.7796` Device AUROC, `28/40` Cases@50, `94.0%` duplicate overlap, `0.74 ms/1k`).
  2. **`fisher_brown`** (`30/40` Cases@50, `0.9684` Logon AUROC, `0.05403` AP) paired with simple control **`fisher`** (`30/40` Cases@50, `2.10 ms/1k`).
  3. **`chow_liu_sym_per_rel_prune02` with $`m_0 \ge 5`$ and $`\rho_{\max} = 0.995`$** (`0.9884` File AUROC, `0.63575` File AP, `29/40` Cases@50, `534` hits) — retained strictly as a relation-scoped `file`/`logon` specialist rather than a universal `device` scorer.

## Reproduction

```sh
python -B -u tools/check_validator_probes.py
python -B -u tools/extract_validator_evidence.py
python -B -u tools/run_validator_study.py
python -B -u tools/run_validator_study.py --only-rho-max
python -B -u tools/eval_validator_study.py
```

All cached evidence, frozen `.npz` score arrays, `run_metadata.json`, and `eval_results.json` are stored under `local_outputs/validator_2_3/`.

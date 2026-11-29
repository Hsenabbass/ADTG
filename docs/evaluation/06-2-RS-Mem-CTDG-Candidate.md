# Multi-Expert Self-Normalized RS-Mem-CTDG (v3, M6.2 Stage 1 Candidate, R-on)

## 1. Goals and Reading Route

This document specifies **Multi-Expert Self-Normalized `RS-Mem-CTDG` (`v3`)** ([rs_mem_ctdg.py](../../src/models/rs_mem_ctdg.py), adapter `rs_mem_ctdg` in [study_adapters.py](../../src/eval/study_adapters.py)), a Stage 1 (`R-on`) candidate stream anomaly detector designed for M6.2 development studies on CERT r5.2.

### Evolution from `v1`/`v2` to `v3`

Our initial `v1`/`v2` passes (`rs_v1_default`, `rs_v2_cal`) achieved fast training (`~383s`), low memory (`1.26 GB` RSS), M5.5 balanced pairing separation across all 4 seeds, and beat `Original R-on` on July (`overnight_2_200k`: AP `0.01533` vs. `0.00968`). However, cross-split evaluation exposed five concrete deviations fixed in `v3`:

1. **Truncated 24h horizon -> 6-horizon `10m..84d` kernels + lagged KL mix-shift:** Replaced `24h`-capped kernels with six `float64` horizons (`600s` to `7,257,600s`) and lagged `84d`-vs-`7d`/`24h` hierarchical relation-mix deviance.
2. **Uncalibrated `E_temp` hijacking (`93.7%` dominance) -> Per-`(expert, relation)` unlabeled fit-window calibration:** Added `robust_z` and 512-quantile `emp_tail` calibration fitted strictly on unlabeled training predictions, reducing max benign expert dominance from `93.7%` to `27.0%–30.6%` (`emp_tail`).
3. **Protocol-impure Mode 0 & artificial Mode 2 noise -> Strict M3 `L_event` (`S, T, C`) + pure Gate-E2 `L_cross`:** Removed `src`/`dst` endpoint mixing from `L_cross` and removed artificial `+U[1.8, 4.5]` noise from `L_event`. `L_cross` now holds `(u, v, r, a, t)` and `H_same` 100% fixed, swapping only `H_other` via exact 3-scope availability and $`\lfloor \log_2(1+n) \rfloor`$ volume-bin buckets.
4. **Missing `role_id` / `dept_id` & peer context -> Train-only embeddings + causal peer LRU in `E_struct`:** Added `8`-dim train-only `role_id`/`dept_id` embeddings and causal per-computer peer profiles matching [peer_context.py](../../src/models/peer_context.py).
5. **Replay bottleneck & incomplete comparisons -> Exact disjoint-node coalesced replay + `step=5/10` + `RelationMix`:** Cut prefix replay time while preserving `atol=1e-6` wave-by-wave equivalence, and evaluated `step=5`, `step=10`, and `+RelationMix` across `overnight_1..4_200k`.

**Scope and evaluation boundaries:**
- Stage 1 evaluates **`R-on` only** ($`\mathrm{cross\_weight} \gt 0`$), with `R-off` ($`\mathrm{cross\_weight} = 0.0`$) wired and unit-tested for Stage 2.
- **Held-out `full.test` (`391,206` events) and `holdout/` were never accessed or scored.**

**Reading route:**
- [Section 2](#2-causal-stream-engine-and-6-horizon-mix-shift) defines the 6-horizon $`O(1)`$ kernels, lagged KL mix-shift, self-normalization, and causal peer context.
- [Section 3](#3-multi-expert-tgn-calibration-and-pure-l_cross-training) specifies strict `H_same`/`H_other` isolation, unlabeled fit-window calibration, and `L_event` / `L_cross` training.
- [Section 4](#4-mathematical-invariants-and-unit-verification) summarizes the 11 unit and invariant tests.
- [Section 5](#5-200k-development-benchmarks-and-forgetting-audit) reports the complete `v1 -> v2 -> v3` ledger and Tables 1–3 across `overnight_1..4_200k`.

---

## 2. Causal Stream Engine and 6-Horizon Mix Shift

Let an observed event stream be ordered chronologically by `(timestamp, relation_id, action_id, raw_id)` and partitioned into simultaneous timestamp groups $`G_t = \{e_i : t_i = t\}`$. Each event $`e = (u, v, r, a, t)`$ has user $`u`$, computer $`v`$, relation $`r \in \{0=\mathrm{SESSION\_EVENT}, 1=\mathrm{DEVICE\_EVENT}\}`$, and action $`a \in \{0=\mathrm{Logon}, 1=\mathrm{Logoff}, 2=\mathrm{Connect}, 3=\mathrm{Disconnect}\}`$.

### 2.1 Six-Horizon $`O(1)`$ Semigroup Kernels and Lagged Relation-Mix Deviance

For six timescales $`\tau_k \in \{600, 3600, 86400, 604800, 2419200, 7257600\}`$ seconds (`10m, 1h, 24h, 7d, 28d, 84d`), `CausalStreamEngine` maintains decayed counts $`C_k(x, t)`$ for $`x \in \{(u, r), (v, r), (u, v, r)\}`$ in `float64`:

```math
C_k(x, t^-) = C_k(x, t_{\mathrm{last}}(x)) \cdot \exp\left(-\frac{\max(0, t - t_{\mathrm{last}}(x))}{\tau_k}\right)
```

All events in $`G_t`$ read $`C_k(x, t^-)`$ before any event in $`G_t`$ commits $`C_k(x, t) \leftarrow C_k(x, t^-) + 1`$. To prevent a 7-day attack surge from contaminating its own slow baseline, we define the lagged slow mass:

```math
C_{\mathrm{base}}(x, r, t^-) = \max\!\bigl(0,\; C_{84\mathrm{d}}(x, r, t^-) - C_{7\mathrm{d}}(x, r, t^-)\bigr)
```

Using hierarchical Dirichlet shrinkage (pair borrows from user/computer endpoints; endpoints borrow from global causal prior), we compute smoothed proportions $`\hat{p}_r^{(\mathrm{base})}`$ and $`\hat{p}_r^{(w)}`$ for $`w \in \{24\mathrm{h}, 7\mathrm{d}\}`$, and the signed binomial KL mix-increase deviance:

```math
D_{\mathrm{mix}}^{(w)}(x, r, t^-) = \mathrm{sign}\!\left(\hat{p}_r^{(w)} - \hat{p}_r^{(\mathrm{base})}\right)\sqrt{2\, n_{\mathrm{eff}}^{(w)}\, \mathrm{KL}\!\left(\hat{p}_r^{(w)} \,\|\, \hat{p}_r^{(\mathrm{base})}\right)}
```

clamped to $`[-10, 10]`$ and scaled by $`1/4`$, alongside log normalized rate-lifts $`\log\frac{1 + C_{7\mathrm{d}}/7}{1 + C_{\mathrm{base}}/77}`$ and $`\log\frac{1 + C_{1\mathrm{h}}}{1 + C_{28\mathrm{d}}/672}`$. Own-relation ($`r`$) statistics feed `E_burst`; other-relation ($`1-r`$) statistics feed `E_cross`.

### 2.2 Per-Entity Self-Normalization and Causal Peer Context

- **Burst, off-hours, and novel-pair EWMAs:** Slow causal per-user EWMAs normalize burst intensity ($`z_{\mathrm{burst}}`$), off-hours surprise, and novel-pair surprise without penalizing cold-start entities (`0.0` neutral prior when $`n_u \lt 2`$).
- **Causal peer context:** Each computer $`v`$ maintains a `64`-user LRU of distinct prior users' `(role_id, dept_id)` attributes strictly before $`t`$, producing the 6-tuple `(role_match, role_obs, dept_match, dept_obs, pair_match, pair_obs)` fed alongside train-only `8`-dim `role_id` and `dept_id` embeddings into `E_struct`.

---

## 3. Multi-Expert TGN, Calibration, and Pure `L_cross` Training

### 3.1 Strict `H_same` / `H_other` Isolation and Normalized Active-Expert LSE

`RSMemCTDGNet` maintains separate `16`-dim node memories and `10`-dim pending message stores for `SESSION_EVENT` (`0`) and `DEVICE_EVENT` (`1`) updated by four `GRUCell(10, 16)` modules (`TBPTT-1`).
- `E_struct`, `E_temp`, and `E_burst` read **only** own-relation state `H_same` (never `s_oth`, `d_oth`, or `other_r` features).
- `E_cross` reads low-rank ($`k=8`$) bilinear products between `H_same` and `H_other` plus `27` cross-relation features, and is zeroed whenever $`\mathrm{has\_other} = 0`$ or $`\mathrm{cross\_weight} = 0`$.

At the end of each checkpoint epoch, using **only unlabeled training predictions**, `fit()` computes per-`(expert, relation)` median/IQR scale (`robust_z`) and a 512-quantile grid (`emp_tail`, $`z_m = -\log \hat{p}_{m,r}(E_m)`$). Active calibrated energies fuse via normalized Log-Sum-Exp soft-OR:

```math
s_{\mathrm{cal}}(e) = \tau_{\mathrm{lse}} \log \sum_{m \in \mathcal{M}_{\mathrm{active}}(e)} w_m \exp\!\left(\frac{z_m(e)}{\tau_{\mathrm{lse}}}\right) - \tau_{\mathrm{lse}} \log \sum_{m \in \mathcal{M}_{\mathrm{active}}(e)} w_m
```

### 3.2 Protocol-Clean `L_event` (`S, T, C`) and Pure Gate-E2 `L_cross`

- **`L_event` (`S, T, C`):** (1) `S` swaps `v -> v'` from causal computers in relation $`r`$; (2) `T` transplants a real causal clock phase `(hour', dow')` and real causal donor short-window cadence `(C_10m..C_7d)` onto `(u, v)`'s slow baseline (no artificial uniform noise); (3) `C` flips `Logon <-> Logoff` or `Connect <-> Disconnect`.
- **Pure Gate-E2 `L_cross`:** Holds `(u, v, r, a, t)` and `H_same` 100% fixed, querying causal prefix-signature buckets keyed by `(other_r, floor(log2(1+n_pair)), floor(log2(1+n_user_rem)), floor(log2(1+n_pc_rem)))`. Empty `other_r` history or empty buckets contribute `0.0` loss and are logged honestly as `empty_other_history` / `bucket_misses` (never falling back to `src`/`dst` swaps).

---

## 4. Mathematical Invariants and Unit Verification

All 11 tests in [test_rs_mem_ctdg.py](../../tests/test_rs_mem_ctdg.py) passed (`11 passed in 45.26s`, 0 warnings):
- **Theorem 1 (`test_six_horizon_decay_and_fast_replay_equivalence`, `test_simultaneous_group_causality_and_future_invariance`):** 6-horizon $`O(1)`$ decay matches brute-force $`\lt t`$ scan (`atol=1e-5`); coalesced `update_state` matches sequential wave-by-wave replay (`atol=1e-6`); group-order and future-event invariance hold (`atol=1e-6`).
- **Theorem 2 (`test_balanced_pairing_strict_separation_all_seeds`, `test_zero_missing_history_penalty_and_empty_other_omission`):** Strict separation ($`\max s_{\mathrm{genuine}} \lt \min s_{\mathrm{swapped}}`$) across seeds `42..45`; neutral priors (`0.0`) on unseen entities and omitted `E_cross` on empty `H_other`.
- **Theorem 3 (`test_pure_l_cross_isolation_and_gate_e2_bucketing`):** Swapping `H_other` leaves `E_struct, E_temp, E_burst` bit-for-bit identical (`atol=1e-6`), enforces 3-scope volume bins with honest `bucket_misses`, and `cross_weight=0.0` (`R-off`) zeroes `E_cross` and skips $`L_{\mathrm{cross}}`$.
- **Behavioral Probes & `study.py` Parity (`test_habitual_vs_sudden_burster_and_multiweek_mix_shift`, `test_study_end_to_end_and_calibration_restore_parity`):** Sudden USB burster outranks habitual burster; 7d-vs-84d mix shift produces positive `D_mix`; `robust_z` and `emp_tail` checkpoints restore identically (`atol=1e-5`) through `study.run_study`.

---

## 5. 200K Development Benchmarks and Forgetting Audit

All runs executed serially on Windows CPU (`float32`, `threads=4`, `batch_targets=256`, `seed=42`) via `src/eval/study.py`. Teammate `one_hop` anchors are cited from [all_models.csv](../../verification/issue38_overnight/all_models.csv). Aggregated outputs are stored in `verification/issue38_rs_mem_ctdg/`.

### Table 1: Daily Budget Comparison (`50 / 100 / 200 / 250`) and Threshold-Free Metrics (`step=5` and `step=10`)

| Split | Model | Ep | Pooled AP | S AP | D AP | AUROC | @50 (Inc) | @100 (Inc) | @200 (Inc) | @250 (Inc) | Fit (s) | RAM (MiB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `overnight_1_200k` (May, 6/1) | `Original R-on` (`base`, CSV) | 5 | 0.028382 | — | — | — | 2/6 (1/1) | 2/6 (1/1) | — | — | 681.2 | — |
| `overnight_1_200k` | `base+joint/joint` (CSV) | 5 | 0.021351 | — | — | — | 2/6 (1/1) | 2/6 (1/1) | — | — | — | — |
| `overnight_1_200k` | `Original R-on` (`base`, CSV) | 10 | 0.003184 | — | — | — | 2/6 (1/1) | 2/6 (1/1) | — | — | 681.2 | — |
| `overnight_1_200k` | `rs_v3_robust_z` | 5 | 0.004870 | 0.004940 | — | 0.8567 | 3/6 (1/1) | 4/6 (1/1) | 4/6 (1/1) | 4/6 (1/1) | 1191.1 | 1382.6 |
| `overnight_1_200k` | **`rs_v3_emp_tail`** | 5 | **0.009650** | 0.011050 | — | **0.9721** | **4/6 (1/1)** | **4/6 (1/1)** | 4/6 (1/1) | 4/6 (1/1) | 1191.1 | 1382.6 |
| `overnight_1_200k` | `rs_v3_emp_tail+RelationMix` | 5 | 0.008480 | 0.010240 | — | 0.9684 | 4/6 (1/1) | 4/6 (1/1) | 4/6 (1/1) | 4/6 (1/1) | 1191.1 | 1382.6 |
| `overnight_1_200k` | `rs_v3_emp_tail` | 10 | 0.008540 | 0.009430 | — | 0.9027 | 4/6 (1/1) | 4/6 (1/1) | 4/6 (1/1) | 4/6 (1/1) | 1191.1 | 1374.4 |
| `overnight_2_200k` (July, 66/9) | `Original R-on` (`base`, CSV) | 5 | 0.009681 | — | — | — | 10/66 (5/9) | 15/66 (6/9) | — | — | 735.4 | — |
| `overnight_2_200k` | `base+joint/joint` (CSV) | 5 | 0.089650 | — | — | — | 28/66 (8/9) | 31/66 (9/9) | — | — | — | — |
| `overnight_2_200k` | `Original R-on` (`base`, CSV) | 10 | 0.018308 | — | — | — | 15/66 (6/9) | 22/66 (8/9) | — | — | 735.4 | — |
| `overnight_2_200k` | `base+joint/joint` (CSV) | 10 | 0.098294 | — | — | — | 31/66 (8/9) | 35/66 (8/9) | — | — | — | — |
| `overnight_2_200k` | `peer_exercise+joint` (CSV) | 10 | 0.099954 | — | — | — | 29/66 (8/9) | 39/66 (8/9) | — | — | — | — |
| `overnight_2_200k` | `rs_v1_default` (prior) | 5 | 0.010975 | — | — | 0.9238 | 13/66 (6/9) | 19/66 (8/9) | 27/66 (9/9) | 32/66 (9/9) | 396.7 | — |
| `overnight_2_200k` | `rs_v2_cal` (prior) | 5 | 0.015327 | — | — | 0.9353 | 16/66 (8/9) | 21/66 (8/9) | 34/66 (8/9) | 40/66 (8/9) | 382.9 | 1263.7 |
| `overnight_2_200k` | `rs_v3_robust_z` | 5 | 0.017329 | 0.025846 | 0.023064 | 0.7302 | 15/66 (5/9) | 24/66 (6/9) | 32/66 (7/9) | 34/66 (8/9) | 1158.0 | 1566.8 |
| `overnight_2_200k` | `rs_v3_robust_z+RelationMix` | 5 | 0.093440 | 0.024870 | 0.157370 | 0.7634 | 35/66 (8/9) | 41/66 (8/9) | 41/66 (8/9) | 42/66 (8/9) | 1158.0 | 1566.8 |
| `overnight_2_200k` | `rs_v3_emp_tail` | 5 | 0.042158 | 0.028700 | 0.093925 | 0.7373 | 21/66 (7/9) | 29/66 (7/9) | 35/66 (9/9) | 36/66 (9/9) | 1158.0 | 1566.8 |
| `overnight_2_200k` | `rs_v3_emp_tail+RelationMix` | 5 | 0.087321 | 0.027962 | 0.135814 | 0.7654 | 29/66 (7/9) | 37/66 (8/9) | 39/66 (9/9) | 41/66 (9/9) | 1158.0 | 1566.8 |
| `overnight_2_200k` | `rs_v3_t05_cw075_emp_tail` | 5 | **0.066150** | 0.085850 | 0.263050 | 0.7721 | **36/66 (8/9)** | **39/66 (8/9)** | 41/66 (8/9) | 43/66 (8/9) | 1193.5 | 1385.9 |
| `overnight_2_200k` | **`rs_v3_t05_cw075_emp_tail+RelationMix`** | 5 | **0.104480** | 0.085140 | 0.150260 | 0.7812 | **38/66 (8/9)** | **42/66 (9/9)** | **43/66 (9/9)** | **44/66 (9/9)** | 1193.5 | 1385.9 |
| `overnight_2_200k` | `rs_v3_emp_tail` | 10 | 0.018320 | 0.015890 | 0.071110 | 0.7636 | 15/66 (7/9) | 25/66 (7/9) | 31/66 (7/9) | 33/66 (9/9) | 1158.0 | 1566.8 |
| `overnight_2_200k` | `rs_v3_emp_tail+RelationMix` | 10 | 0.079480 | 0.015310 | 0.149930 | 0.7730 | 28/66 (7/9) | 34/66 (8/9) | 37/66 (8/9) | 38/66 (9/9) | 1158.0 | 1566.8 |
| `overnight_3_200k` (Sept, 246/14) | `Original R-on` (`base`, CSV) | 5 | 0.006207 | — | — | — | 12/246 (6/14) | 14/246 (6/14) | — | — | 776.9 | — |
| `overnight_3_200k` | `base+joint/joint` (CSV) | 5 | 0.017263 | — | — | — | 41/246 (7/14) | 48/246 (7/14) | — | — | — | — |
| `overnight_3_200k` | `peer_exercise+joint` (CSV) | 10 | 0.020211 | — | — | — | 44/246 (6/14) | 53/246 (8/14) | — | — | — | — |
| `overnight_3_200k` | `rs_v2_cal` (prior) | 5 | 0.006728 | — | — | 0.5955 | 8/246 (4/14) | 12/246 (6/14) | 15/246 (7/14) | 18/246 (7/14) | 400.2 | 1362.2 |
| `overnight_3_200k` | `rs_v3_emp_tail` | 5 | 0.005560 | 0.013020 | 0.010570 | 0.5457 | 9/246 (5/14) | 13/246 (6/14) | 15/246 (6/14) | 18/246 (6/14) | 1218.6 | 1363.0 |
| `overnight_3_200k` | **`rs_v3_emp_tail+RelationMix`** | 5 | 0.013490 | 0.012120 | 0.023910 | 0.6014 | 33/246 (7/14) | **49/246 (8/14)** | 51/246 (8/14) | **53/246 (8/14)** | 1218.6 | 1363.0 |
| `overnight_3_200k` | `rs_v3_emp_tail+RelationMix` | 10 | 0.014640 | 0.003560 | 0.033800 | 0.6754 | 23/246 (7/14) | 41/246 (7/14) | 48/246 (8/14) | 52/246 (8/14) | 1218.6 | 1363.0 |
| `overnight_4_200k` (Nov, 84/8) | `Original R-on` (`base`, CSV) | 5 | 0.014630 | — | — | — | 7/84 (4/8) | 7/84 (4/8) | — | — | 785.2 | — |
| `overnight_4_200k` | `base+joint/joint` (CSV) | 5 | 0.015399 | — | — | — | 6/84 (3/8) | 7/84 (4/8) | — | — | — | — |
| `overnight_4_200k` | `rs_v2_cal` (prior) | 5 | 0.004130 | — | — | 0.5313 | 3/84 (2/8) | 4/84 (3/8) | 7/84 (3/8) | 9/84 (3/8) | 474.4 | 1432.8 |
| `overnight_4_200k` | `rs_v3_emp_tail` | 5 | 0.004010 | 0.021410 | 0.002800 | 0.5153 | **7/84 (4/8)** | **8/84 (4/8)** | 9/84 (4/8) | 9/84 (4/8) | 1333.6 | 1446.5 |
| `overnight_4_200k` | `rs_v3_emp_tail+RelationMix` | 5 | 0.004880 | 0.021070 | 0.005220 | **0.7137** | **7/84 (4/8)** | **8/84 (4/8)** | 9/84 (4/8) | 9/84 (4/8) | 1333.6 | 1446.5 |
| `overnight_4_200k` | `rs_v3_emp_tail+RelationMix` | 10 | 0.003760 | 0.011190 | 0.004430 | **0.7257** | 5/84 (3/8) | 7/84 (4/8) | 8/84 (4/8) | 8/84 (4/8) | 1333.6 | 1446.5 |

### Table 2: Labeled Action Breakdown (`@50 / @100 / @250`) and Forgetting Audit

| Split | Model | Ep | Budget | Logon | Logoff | Connect | Disconnect | Total Hits | Incidents |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `overnight_1_200k` | `rs_v3_emp_tail` | 5 | 100 | 3 | 1 | 0 | 0 | 4/6 | 1/1 |
| `overnight_2_200k` | `rs_v2_cal` (prior) | 5 | 250 | 4 | 5 | 14 | 17 | 40/66 | 8/9 |
| `overnight_2_200k` | `rs_v3_emp_tail` | 5 | 100 | 8 | 5 | 9 | 7 | 29/66 | 7/9 |
| `overnight_2_200k` | `rs_v3_emp_tail` | 5 | 250 | 10 | 5 | 12 | 9 | 36/66 | 9/9 |
| `overnight_2_200k` | `rs_v3_emp_tail+RelationMix` | 5 | 250 | 10 | 5 | 13 | 13 | 41/66 | 9/9 |
| `overnight_2_200k` | `rs_v3_t05_cw075_emp_tail` | 5 | 250 | 12 | 8 | 11 | 12 | 43/66 | 8/9 |
| `overnight_2_200k` | `rs_v3_t05_cw075_emp_tail+RelationMix` | 5 | 250 | 12 | 8 | 11 | 13 | 44/66 | 9/9 |
| `overnight_3_200k` | `rs_v3_emp_tail` | 5 | 250 | 11 | 2 | 1 | 4 | 18/246 | 6/14 |
| `overnight_3_200k` | `rs_v3_emp_tail+RelationMix` | 5 | 250 | 11 | 2 | 20 | 20 | 53/246 | 8/14 |
| `overnight_4_200k` | `rs_v3_emp_tail` | 5 | 250 | 7 | 2 | 0 | 0 | 9/84 | 4/8 |
| `overnight_4_200k` | `rs_v3_emp_tail` | 10 | 250 | 7 | 0 | 1 | 0 | 8/84 | 4/8 |

**Forgetting audit (`overnight_2_200k`, `rs_v2_cal ep=5` vs. `rs_v3_t05_cw075_emp_tail ep=5` in [forgetting_audit.json](../../verification/issue38_rs_mem_ctdg/forgetting_audit.json)):**
- At `@100`: `15` retained (`3` Logon, `5` Connect, `7` Disconnect), `6` lost, **`24` newly discovered** (`9` Logon, `6` Logoff, `6` Connect, `3` Disconnect) — net `+18` hits (`39/66` vs. `21/66`).
- At `@250`: `23` retained, `17` lost, **`20` newly discovered** (`9` Logon, `5` Logoff, `3` Connect, `3` Disconnect) — net `+3` hits (`43/66` vs. `40/66`).

### Table 3: Honest Gate-E2 Donor Coverage and Post-Calibration Expert Dominance (`ep=10`)

| Split | Model | `DEVICE_EVENT` Accepted (`rate`, margin) | `SESSION_EVENT` Accepted (`rate`, `empty`, `miss`, margin) | Expert Dominance (`all_dom`, `w_struct / w_temp / w_burst / w_cross`) |
| :--- | :--- | :--- | :--- | :--- |
| `overnight_1_200k` | `rs_v3_emp_tail` | `63,010 / 63,690` (`98.93%`, `+4.294`) | `25,007 / 120,929` (`20.68%`, `15,395`, `95,922`, `+1.334`) | `30.2% / 30.5% / 27.1% / 12.2%` |
| `overnight_2_200k` | `rs_v3_emp_tail` | `62,485 / 63,636` (`98.19%`, `+3.626`) | `26,111 / 127,225` (`20.52%`, `9,148`, `101,114`, `+0.948`) | `25.4% / 20.8% / 27.0% / 26.8%` |
| `overnight_3_200k` | `rs_v3_emp_tail` | `63,269 / 63,873` (`99.05%`, `+4.275`) | `27,078 / 129,409` (`20.92%`, `6,718`, `102,331`, `+1.109`) | `23.9% / 25.7% / 30.6% / 19.7%` |
| `overnight_4_200k` | `rs_v3_emp_tail` | `61,420 / 62,793` (`97.81%`, `+4.179`) | `27,309 / 130,767` (`20.88%`, `6,450`, `103,458`, `+1.134`) | `24.8% / 22.8% / 25.4% / 27.1%` |

---

## 6. Reproduction Commands & Next Step (Stage 2)

```bash
python -B -m pytest -q -p no:cacheprovider tests/test_rs_mem_ctdg.py
python -B -m tools.benchmark_rs_mem_ctdg --split overnight_2_200k --stage stage_a --name rs_v3_robust_z --with-joint-rm
python -B -m tools.benchmark_rs_mem_ctdg --split overnight_3_200k --stage stage_a --name rs_v3_robust_z --with-joint-rm
python -B -m tools.benchmark_rs_mem_ctdg --split overnight_4_200k --stage stage_b --name rs_v3_robust_z --with-joint-rm
python -B -m tools.benchmark_rs_mem_ctdg --split overnight_1_200k --stage stage_b --name rs_v3_robust_z --with-joint-rm
python -B -m tools.benchmark_rs_mem_ctdg --stage aggregate
```

**Stage 2 Next Step:** Run `R-on` vs. `R-off` (`cross_weight=0.0`) matched controls, classical baseline comparisons on full canonical `val`, M6.3 freeze, and M6.4 held-out `test` evaluation.

# Milestone 4 — Shared pipeline and baselines

**Updated:** 7 November 2026

**Status:** Complete under the scope approved by the project owner on 7 November 2026: implementation/runs verified and teammate reviews approved. Reproduction on another machine is deferred to M8, not claimed complete.

**GitHub:** [M4 is closed](https://github.com/Hsenabbass/ADTG/milestone/4), with issues #27–#30 all completed (7 November 2026).

**Purpose:** Main team review document. The [plan](../../Plan/Milestones/04-Pipeline-and-Baselines.md) tracks tasks; the issue reports below hold technical details.

## 1. Goal and transition from M3

M3 agreed the study rules: which events to score, what earlier information is allowed, how to split the data and how to measure results. M4 turns those rules into a working, checked pipeline and three simple baseline detectors. A baseline gives us a starting result against which to compare our later model.

The working sequence is **source files → prepared events → baseline scores → measured results and saved records**. M4 establishes this shared foundation. It does not yet test whether our proposed cross-relation learning improves detection.

## 2. What each issue delivered

| Issue | Work and outcome | Review state |
|---|---|---|
| [4.1 — Data preparation](../data/04-1-Canonical-Data-Pipeline.md) | Checked source files and labels, built chronological splits and features from earlier events, separated labels from model inputs, and saved verified local data with checksums. | Accepted; teammate approval reported by project owner. |
| [4.2 — Baselines](../baselines/04-2-Baselines-and-Detector-Contract.md) | Implemented EdgeBank, adapted MIDAS-R and Isolation Forest with the same scoring interface. Checked history boundaries, simultaneous events, reset/replay and failed-score records. | Verified and accepted; teammate approval reported by owner. |
| [4.3 — Evaluation](../baselines/04-3-Evaluation-and-Provenance.md) | Checked ranking and daily-review measures, incident coverage, bootstrap tools and timing/memory records. Failed or incomplete runs cannot enter primary comparisons. | Verified and accepted; teammate approval reported by owner. |
| [4.4 — Integration and runs](../baselines/04-4-Integration-and-Runs.md) | Connected the components, ran the fixed development plan, saved results/checkpoints and verified metrics and replay. | Verified and accepted; cross-machine reproduction deferred to M8. |

Original contributions and subsequent repairs are recorded in each issue report. Codex performed the current repairs and integration; teammate review approval was reported by the project owner on 7 November 2026. Individual reviewer names were not supplied.

## 3. Data and method

### Data and splits

Use CERT r5.2 session actions (Logon/Logoff) and device actions (Connect/Disconnect), represented as directed **user → computer** events. User and computer identities stay separate. There are **2,647,054 events**, 2,000 users and 2,004 computers. Exact answer-key joins identify **3,300 incident-associated observations** covering 97 of the 99 source incidents. These observations can include preparation; unmatched events are background under this label convention, not proven harmless.

Use December 2009 directory context only. Exclude later directory snapshots, `file_tree` and evaluator labels from model inputs. Keep original source-calendar timestamps without inventing a timezone. IDs identify entities; their spelling or numeric size is not a predictive feature.

| Partition | Event count | Purpose |
|---|---:|---|
| Warmup | 39,008 | First seven days: initialize history without fitting parameters. |
| Training | 1,825,644 | Fit preprocessing and learned parameters. |
| Validation | 391,196 | Development evaluation; 814 incident-associated events. |
| Test | 391,206 | Reserved for M6's frozen final evaluation. |

After warmup, use combined-stream chronological 70/15/15 splits, moving boundaries to preserve whole timestamp groups. The separate pilot uses January 9–March 9, 2010 with its own 70/30 train/validation split and training-fitted preprocessing. It has **no positive labels**, so it checks execution and resource use, not detection quality.

### History and fitting rules

Score all events sharing a timestamp using only earlier timestamps, then add that group to history. Reject backward, repeated or incomplete replay. Training-only preprocessing prevents later data from changing fitted encodings or scales. Validation starts by resetting dynamic history and replaying warmup plus all training events while keeping fitted parameters frozen.

Features include action/time/context, six elapsed times (user, computer and pair, each for session and device history), availability masks, and counts over the preceding hour and day. Counts use `[t-W, t)`: include the left boundary and exclude simultaneous events. Missing earlier history remains explicit.

All three methods consume the shared event tables directly; none needs a learned graph encoder. EdgeBank and MIDAS-R maintain stream summaries. Isolation Forest learns from tabular features that summarize earlier activity.

| Method | Simple explanation | Fixed settings used |
|---|---|---|
| EdgeBank | A user–computer pair never seen before receives a higher score. It is a memory rule, not a transformer. | Infinite memory; directed pair ignoring relation/action; binary unseen-pair score; deterministic seed 42. |
| Adapted MIDAS-R | Compares recent activity counts with longer-term counts to identify bursts for a pair or either endpoint. Compact count tables can have collisions. | 2 sketch rows, 2,719 buckets, 60-second ticks, decay 0.5; seeds 42, 43, 44. |
| Isolation Forest | Learns partitions of training features; easily isolated feature patterns receive higher anomaly scores. | 150 trees; automatic sample/contamination settings; one-hot categories; zero missing-elapsed fill plus masks; 1h/24h counts; one job; seeds 42, 43, 44. |

MIDAS-R is adapted to M3's earlier-history rule: each event is queried as a hypothetical addition without exposing simultaneous events to each other. Isolation Forest fits its transformations on training only; its scoring features come from live replay history. Computational batching was improved without changing the score definition.

The budget was fixed before results: **one configuration per method, no parameter search, 7,200 seconds per worker**, batch target 500 with complete timestamp groups. Eleven workers ran: three pilot runs, seven main full-validation runs and one fresh-process EdgeBank repeat. Repeated seeds measure variation; they are not tuning trials. M4 checks that the pipeline works end to end and produces traceable results. It does not determine the best settings. M6 must fairly tune **all three baselines** alongside learned models, using declared validation-only budgets before the final freeze/test. These M4 settings remain the starting record, not performance ceilings.

## 4. Important formulas and measures

### Earlier history and baseline scores

For event `e` at time `t`, let `H<t` mean observed events strictly before `t`. All scores use this history; higher scores mean more unusual activity, not an attack probability.

For a scope `a` (user, computer or pair) and relation `r`, elapsed time is:

```math
\Delta t_{a,r}=t-\max\{t' : t'\lt t,\ e'\text{ matches scope }a\text{ and relation }r\}.
```


If there is no matching earlier event, the value is missing and its availability mask is false.

EdgeBank's recorded score is:

```math
s(e)=\begin{cases}1 & \text{if the directed pair is absent from earlier history},\\
0 & \text{otherwise}.\end{cases}
```


For MIDAS-R, let `k` be the current 60-second tick number from the first replayed event, `a` a decayed recent sketch count plus one hypothetical event, and `c` the cumulative sketch count plus that event. Its burst statistic is:

```math
B(a,c,k)=\begin{cases}
\dfrac{(a-c/k)^2 k^2}{c(k-1)} & k>1,\ c>0,\ a>c/k,\\
0 & \text{otherwise}.
\end{cases}
```


The event score is the maximum statistic for its pair, user and computer. The implementation uses a `1e-12` numerical tolerance in its positive-count/difference/denominator checks. Recent counts decay by `0.5` for each elapsed tick; cumulative counts do not decay. These are approximate sketch counts. Isolation Forest uses `s(e) = -score_samples(x_e)`, where `x_e` is its transformed feature row. The minus sign makes larger values more anomalous. The [4.2 report](../baselines/04-2-Baselines-and-Detector-Contract.md) gives the full definitions and optional variants.

### Ranking and daily review

**Average precision (AP)** is primary. At successive distinct score thresholds `j`, let `P_j` be precision (fraction of selected events labelled positive) and `R_j` recall (fraction of all positive events selected):

```math
\mathrm{AP}=\sum_j (R_j-R_{j-1})P_j.
```


Equal scores stay tied at a shared threshold. Supporting **AUROC** measures how often a positive event ranks above a background event, giving half credit to ties. Ranking results are saved overall and separately by relation. No-positive slices have undefined AP/AUROC, saved as null with a reason.

For daily review, choose one shared budget `K=50` across both relations. Sort by descending score, then ascending `event_idx` for ties. Let `N_d` be the number of events on day `d`, `k_d=min(50,N_d)` the number selected, `TP_d` the selected positive count and `P_d` all positives that day:

```math
\mathrm{MicroPrecision@50}=\frac{\sum_d TP_d}{\sum_d k_d},\qquad
\mathrm{MicroRecall@50}=\frac{\sum_d TP_d}{\sum_d P_d}.
```


Incident coverage is the number of represented incident instances with at least one selected observation divided by all represented incident instances in the evaluated split. It is distinct from scenario-template coverage. Empty days are excluded from daily denominators; nonempty days without positives contribute zero precision and `k_d` false alarms. Recall without any positives is undefined. Expected random tie-breaking remains a supporting calculation, not the primary daily selection rule.

Stochastic results below are the mean and sample standard deviation across three seeds:

```math
\bar m=\frac{1}{S}\sum_{i=1}^{S}m_i,\qquad
\mathrm{SD}=\sqrt{\frac{\sum_i(m_i-\bar m)^2}{S-1}},\quad S=3.
```


These spreads are **not confidence intervals**. M4 also verified paired day-block bootstrap tools: 2,000 replicates, seven-day primary blocks, one-/fourteen-day sensitivities and 95% percentile intervals. Real final comparisons using those tools belong to M6.

## 5. Actual validation results

Each full run evaluated all 391,196 validation events. Positive prevalence was about **0.002081 (0.2081%)**. The daily budget selected 4,050 events over 81 days.

| Method | AP | AUROC | Micro precision@50 | Micro recall@50 | Incident coverage |
|---|---:|---:|---:|---:|---:|
| EdgeBank | 0.005191 | 0.579747 | 0.008148 | 0.040541 | 0.400000 |
| MIDAS-R | 0.004989 ± 0.002199 | 0.514723 ± 0.008540 | 0.006914 ± 0.001283 | 0.034398 ± 0.006383 | 0.300000 ± 0.025000 |
| Isolation Forest | 0.003726 ± 0.000284 | 0.736238 ± 0.019277 | 0.000576 ± 0.000377 | 0.002867 ± 0.001877 | 0.050000 ± 0.025000 |

Values are fractions. EdgeBank is deterministic; the other rows show mean ± sample SD. No method was selected or retuned from these results.

All three have low absolute detection/review yield. EdgeBank gives every device event zero because those untyped pairs already appeared in session history; it cannot distinguish those device events. MIDAS-R varies noticeably by seed. Isolation Forest has the highest AUROC but very poor top-50 yield: ranking over the whole population and finding positives at the very top measure different behavior. These results provide baseline evidence, not proof of a useful deployed detector or of our proposed contribution.

| Method | Fit, seconds | History replay, seconds | Scoring, ms/1,000 events | Sampled peak RAM, MB |
|---|---:|---:|---:|---:|
| EdgeBank | Not applicable | 68.39 | 57.77 | 1903.2 |
| MIDAS-R | Not applicable | 91.48 | 99.10 | 2086.3 |
| Isolation Forest | 5.84 | 3.63 | 81.12 | 5665.0 |

These are CPU measurements averaged across the main runs, not hardware-independent speed rankings. Forest fitting includes preprocessing/internal history work. Scoring includes live causal feature work but excludes loading, prefix replay and metric evaluation. RAM is process resident memory sampled every 10 ms and can miss short peaks; MB means one million bytes. Preparation/loading/checkpoint-writing costs are recorded separately in local artifacts.

## 6. Verification, artifacts and reproduction

The final suite passed **116 tests** and all **11 worker runs** passed. Checks covered timestamp boundaries, features, split membership, failure handling, measures and artificial final-test replay. All saved metric dictionaries recalculated identically; a separate daily-selection calculation matched. All 103 original-input checksums stayed unchanged. A restored actual Isolation Forest checkpoint reproduced 1,024 validation scores exactly. A fresh-process EdgeBank repeat matched every prediction and metric.

Every production run records its actual preparation-manifest checksum, split membership, settings, seed, code/protocol versions, fitted-model identity, complete predictions, measures and resources. Failed targets retain null scores and reasons; incomplete/failed runs are invalid for primary comparisons. This prevents missing events from silently improving results.

Run code revision: `7327406`. Verified environment: Python 3.14.5, NumPy 2.5.4, pandas 3.1.1, PyArrow 26.0.1, scikit-learn 1.9.1 and joblib 1.6.0. See [aggregate verification](../../verification/issue44_verification.json) and [4.4's detailed settings and reproduction recipe](../baselines/04-4-Integration-and-Runs.md). [START_HERE](../../START_HERE.md) provides setup/preparation/run commands.

Original data stays in each member's own local dataset folder. On this machine it is `/Users/hsen/Desktop/CERT r5.2/`; generated data is under `prepared_m4_41_v2/`, and predictions, checkpoints and detailed run records are grouped under `prepared_m4_41_v2/runs/m4_v1/`. Use a new output directory for a repeat. Data-bearing manifests, prepared data, predictions and checkpoints stay out of GitHub; code, instructions and suitable aggregate evidence are versioned.

Independent reproduction on another machine is assigned to [M8](../../Plan/Milestones/08-Report-and-Release.md), near final release, by project-owner decision on 7 November 2026. It has not occurred and is not required for M4 acceptance. At that stage, a teammate records their name, date, environment and outcome. Compare source checksums and split membership first, then predictions and measures within `1e-12`; timing/RAM may differ by machine. Separately prepared manifest hashes may differ because preparation records environment and time. Automated repeats verify the current run; M8 still checks portability and the final reproduction instructions.

## 7. Remaining work and handoff

**Acceptance:** the project owner reported teammate approval of the delivered work on 7 November 2026 and deferred cross-machine reproduction to M8. M4 meets its revised acceptance requirements; no cross-machine success is claimed. M3's instructor-approval item remains tracked there; implementation does not grant approval.

**Intentionally later:** M5 builds one encoder, the proposed/reference model and required matched controls. M6 fairly tunes EdgeBank, adapted MIDAS-R and Isolation Forest as well as the learned comparisons, prepares any optional stronger learned baselines, selects on validation, freezes choices, then evaluates the real held-out test. M7 handles analysis/extensions; M8 consolidates the report/release and performs independent reproduction on another machine. M4 neither trained the proposed neural model nor scored the real held-out test.

M5 receives checked data/interfaces, causal baselines, reusable evaluation tools, a working runner and measured development results. Future comparisons must preserve M3's information/split rules and disclose tuning budgets, including the M4 configurations already tried. Any new search needs a declared validation-only budget.

# Milestone 4 — Shared pipeline and baselines

**Status:** Complete: implementation/development runs verified and teammate approval reported by the project owner on 7 November 2026. Individual reviewer names were not supplied. Reproduction on another machine is assigned to M8 and has not occurred.

[Execution plan](../../Plan/Milestones/04-Pipeline-and-Baselines.md) · [Closed milestone](https://github.com/Hsenabbass/ADTG/milestone/4) · **Updated:** 7 November 2026.

## Goal and reading route

M3 fixed the experimental rules. M4 delivered a working, checked path from **source records → prepared events → three baseline scores → evaluated and saved results**. Its purpose was to establish reliable execution at full development scale, not find the best model settings or prove the proposed neural contribution.

| Issue | Delivered work | Detailed report |
|---|---|---|
| 4.1 | Data validation, exact labels, causal features, splits and manifests | [Preparation](../data/04-1-Canonical-Data-Pipeline.md) |
| 4.2 | Shared detector lifecycle and three causal baseline adapters | [Detectors](../baselines/04-2-Baselines-and-Detector-Contract.md) |
| 4.3 | Ranking/review metrics, uncertainty tools and resource records | [Evaluation](../baselines/04-3-Evaluation-and-Provenance.md) |
| 4.4 | Complete runs, failure handling, saved artifacts and repeats | [Integration](../baselines/04-4-Integration-and-Runs.md) |

Read the five steps below. Original teammate work and Codex's repairs/integration are credited in issue reports. Examples explain calculations; actual measurements are explicitly identified.

## Step 1 — Turn local sources into separate events and annotations

CERT r5.2 session actions (Logon/Logoff) and device actions (Connect/Disconnect) become directed **user→computer** events. Keep separate user/computer identities, repeated observations and all four actions. There are 2,647,054 events, 2,000 users and 2,004 computers. Exact stream/raw-ID joins with timestamp/user/computer checks identify 3,300 observations belonging to 97/99 incident instances.

Labels are held separately for the evaluator. A match can be preparation; background is not independently verified benign. Use December 2009 role/department only, exclude `file_tree`/later directory data, and preserve source-calendar timestamps without inventing a timezone. IDs identify entities; numeric magnitude/spelling is not a feature.

Prepare a seven-day warmup, then combined-stream chronological 70/15/15 target splits at whole timestamp groups:

| Partition | Event count | Purpose |
|---|---:|---|
| Warmup | 39,008 | First seven days: initialize history without fitting parameters. |
| Training | 1,825,644 | Fit preprocessing and learned parameters. |
| Validation | 391,196 | Development evaluation; 814 incident-associated events. |
| Test | 391,206 | Reserved for M6's frozen final evaluation. |

The separate [2010-01-09,2010-03-09) pilot has 225,251/96,521 train/validation targets and independent training-fitted preprocessing. It contains no matched positives: AP/AUROC are undefined and it checks mechanics/resources only. Full validation has 814 matched observations. Test remains reserved for M6.

A **manifest** records source/output hashes, rules and exact split membership. Integrity verification can inspect prepared holdout files; no real held-out scoring or test-guided selection occurred. Sources, prepared data, memberships and data-bearing outputs stay local.

## Step 2 — Compute features from earlier observations

For all events sharing a time: calculate features/scores using only earlier timestamps, then commit the genuine observations. Reject backward, repeated or incomplete replay. Fit transformations/vocabularies only on training; warmup supplies history, not fitted statistics.

Six elapsed values cover user/computer/pair × session/device. Each is time since the latest earlier event in its scope; no match means missing plus a false indicator. For example, a 09:07 Connect after the latest pair Logon at 09:00 has 420 seconds pair-session elapsed. Counts use the preceding 1h/24h, including the left boundary and excluding simultaneous events.

Before validation, freeze fitted parameters/preprocessing, reset dynamic state and replay warmup+training. This reconstructs the same permitted prefix for every method. Missing history is explicit, not a reason to drop a score.

## Step 3 — Produce three baseline scores

A **baseline** is a simple comparison method. All use the shared events, but their representations differ; higher scores mean more unusual activity, not attack probability.

| Method | Simple explanation | Fixed settings used |
|---|---|---|
| EdgeBank | A user–computer pair never seen before receives a higher score. It is a memory rule, not a transformer. | Infinite memory; directed pair ignoring relation/action; binary unseen-pair score; deterministic seed 42. |
| Adapted MIDAS-R | Compares recent activity counts with longer-term counts to identify bursts for a pair or either endpoint. Compact count tables can have collisions. | 2 sketch rows, 2,719 buckets, 60-second ticks, decay 0.5; seeds 42, 43, 44. |
| Isolation Forest | Learns partitions of training features; easily isolated feature patterns receive higher anomaly scores. | 150 trees; automatic sample/contamination settings; one-hot categories; zero missing-elapsed fill plus masks; 1h/24h counts; one job; seeds 42, 43, 44. |

**EdgeBank** asks whether this directed pair was seen before. It returns 1 for unseen, 0 for seen. A prior session on Alice→PC-7 makes a later device event on the same pair “seen,” because the recorded setting ignores relation/action.

**MIDAS-R** uses compact hashed count tables, called sketches, for the pair and each endpoint. These are approximate and can collide. It compares recent activity with a historical average, decaying recent counts by 0.5 per elapsed tick. For k ticks, hypothetical recent count a and cumulative count c, the positive-burst statistic is:

```math
B(a,c,k)=\begin{cases}
\dfrac{(a-c/k)^2 k^2}{c(k-1)} & k>1,\ c>0,\ a>c/k,\\
0 & \text{otherwise}.
\end{cases}

```

The event takes the maximum across its three scopes; zero is returned outside the valid positive-burst case, with implementation tolerance 1e-12. Example: k=5, a=4 and c=10 gives (4−2)²×25/(10×4)=2.5. The counts include one hypothetical target while reading unchanged earlier sketches. Only after the whole group is scored are actual updates committed. This is a documented causal adaptation, not a claim of exact published execution.

**Isolation Forest** learns partitions of training feature rows. Its native score is sign-reversed: s(e)=−score_samples(x_e), where x_e is the transformed event row, so larger means more anomalous. It uses action/calendar/initial context and both relations' causal summaries/indicators. Preprocessing is fitted on training; scoring reconstructs features from live history. Execution batching improved speed without changing information or score definitions. [4.2](../baselines/04-2-Baselines-and-Detector-Contract.md) retains exact formulas/options.

## Step 4 — Rank events and simulate daily review

**Average Precision (AP)** measures precision gained as score thresholds recover more matched observations:

```math
\mathrm{AP}=\sum_j (R_j-R_{j-1})P_j.

```

P_j is selected matches/selected events at threshold j; R_j is selected matches/all matches, initially zero. For positives at distinct ranks 1 and 3, AP=½×1+½×⅔≈0.833. Compute complete-split AP and pooled/per-relation **AUROC**, which summarizes positive/background ordering with half credit for ties. Shared thresholds keep tied scores together. AP without positives and AUROC without both classes are null with reasons.

Review uses **one shared K=50 events per source-calendar day**, ordered by descending score then event_idx. Let k_d=min(50,N_d) be selections from N_d events, TP_d selected positives and P_d all positives:

```math
\mathrm{MicroPrecision@50}=\frac{\sum_d TP_d}{\sum_d k_d},\qquad
\mathrm{MicroRecall@50}=\frac{\sum_d TP_d}{\sum_d P_d}.

```

For 5 selected matches in 50 reviews out of 20 total matches, precision is 0.10 and recall 0.25. Macro measures average eligible days; micro measures pool totals. Nonempty no-positive days contribute zero precision and unmatched selections; recall is undefined. Empty days have no daily denominators. Relation results describe shares of the same budget, not 50 each.

**Incident coverage** counts represented incident instances selected at least once / all represented instances, preserving multiple memberships. It is not scenario-template coverage or campaign reconstruction. Unmatched selections are apparent false alerts under the answer key. Uniform random-tie expectation remains a separate sensitivity; deterministic selections are primary.

Report stochastic seed mean/sample SD, not an ensemble or confidence interval. M4 verified paired day-block tools (2,000 replicates, seven-day primary blocks, one/fourteen-day sensitivities, 95% percentile intervals). Final research comparisons using them belong to M6.

## Step 5 — Read the actual development results and their limits

The plan was fixed before results: one configuration per method, no search, 7,200 seconds per worker, batch target 500 with complete groups. Three pilot runs + seven main validation runs + one fresh-process EdgeBank repeat = 11 workers. Stochastic seeds were 42/43/44; deterministic EdgeBank used 42. Seed repeats are not tuning trials.

Every full run scored 391,196 validation events. Positive prevalence was 0.002081 (0.2081%); 4,050 reviews were selected over 81 days.

| Method | AP | AUROC | Micro precision@50 | Micro recall@50 | Incident coverage |
|---|---:|---:|---:|---:|---:|
| EdgeBank | 0.005191 | 0.579747 | 0.008148 | 0.040541 | 0.400000 |
| MIDAS-R | 0.004989 ± 0.002199 | 0.514723 ± 0.008540 | 0.006914 ± 0.001283 | 0.034398 ± 0.006383 | 0.300000 ± 0.025000 |
| Isolation Forest | 0.003726 ± 0.000284 | 0.736238 ± 0.019277 | 0.000576 ± 0.000377 | 0.002867 ± 0.001877 | 0.050000 ± 0.025000 |

Values are fractions; ± is three-seed sample SD. No method was selected/retuned. Absolute AP/review yield is low. EdgeBank gives all device events zero because those untyped pairs already have session history; it cannot distinguish them. MIDAS-R varies by seed. Forest AUROC is higher while top-50 yield is poor: these measures examine different aspects of ranking. Poor results were retained; they establish neither deployment readiness nor neural benefit.

| Method | Fit, seconds | History replay, seconds | Scoring, ms/1,000 events | Sampled peak RAM, MB |
|---|---:|---:|---:|---:|
| EdgeBank | Not applicable | 68.39 | 57.77 | 1903.2 |
| MIDAS-R | Not applicable | 91.48 | 99.10 | 2086.3 |
| Isolation Forest | 5.84 | 3.63 | 81.12 | 5665.0 |

These are CPU measurements averaged over main runs, not hardware-independent rankings. Forest fit includes preparation/internal replay. Scoring includes live features, excludes loading/prefix replay/metrics; preparation/loading/checkpoint costs are separate. RAM is process resident memory sampled every 10 ms and may miss spikes; MB is one million bytes.

## Verification, reproduction and handoff

Final historical evidence: 116 tests/11 workers passed; all metric dictionaries recalculated identically; independent daily selections matched; all 103 input hashes stayed unchanged. Restoring an actual forest checkpoint reproduced 1,024 validation scores exactly; fresh-process EdgeBank reproduced all predictions/metrics. These are recorded checks, not newly rerun tests or universal proofs.

Each production run saves actual manifest identity, complete predictions/failures, model/checkpoint/configuration/seed/version identities and cost. Failed targets retain null scores/reasons and invalidate comparison, preventing silent removal of difficult rows.

Run revision `7327406`; environment Python 3.14.5, NumPy 2.5.4, pandas 3.1.1, PyArrow 26.0.1, scikit-learn 1.9.1, joblib 1.6.0. See [aggregate evidence](../../verification/issue44_verification.json), [4.4](../baselines/04-4-Integration-and-Runs.md) and [START_HERE](../../START_HERE.md).

Sources stay in `/Users/hsen/Desktop/CERT r5.2/` on this machine. Generated preparation is under `prepared_m4_41_v2/`; runs/checkpoints/predictions are under `prepared_m4_41_v2/runs/m4_v1/`. Use new output roots for deliberate repeats; data-bearing artifacts stay out of GitHub.

**Acceptance remains complete.** Teammate approval was reported by the owner; another-machine reproduction was explicitly moved to M8. There a named teammate records date/environment/outcome, compares source hashes and membership before predictions/metrics at tolerance 1e-12, and explains timing/RAM differences. Manifest hashes may differ between preparations because environment/time are recorded. No cross-machine success is claimed.

M5 receives the working foundation and builds neural models/controls. **M6 fairly tunes all three classical baselines and learned comparisons**, accounts for earlier trials, selects/freezes then evaluates real test. M7 analyzes/extensions; M8 finalizes report/reproduction. Instructor constraint approval remains tracked by M3. This readability rewrite changes no algorithm, result, budget or acceptance.

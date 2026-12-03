# 2.1 — Preprocessing

Updated December 3, 2026. Use structural, temporal and context history at arrival as the M2.1 default. Automatic window selection and graph-based peer groups are candidates for later comparisons. The CERT neighbor and profile-transition validators use the temporal and context families directly. Drop the learned four-family correction to the frozen R-on Temporal Graph Network (TGN). It lowered mean case recall from 30.56% to 12.04% across the standard CERT folds and reduced test AUROC on SPEDIA. Independent review and contributor and reviewer assignments are pending. [CERT correction results](#cert-development-results) · [SPEDIA results](#spedia-v2-development-results) · [Validator handoff](02-3-Validator.md#m3-handoff)

## Evidence at arrival

Use this history design as the default for all future experiments unless the experiment explicitly specifies a different design. Trainers and validators can each select the fields they use from this shared evidence. The default entry point is `TypedPreprocessing.summarize_history`. It returns the structural, temporal and context families in that order. [Implementation](../../tools/m2_preprocessing.py)

Reuse the baseline's typed endpoint keys, relation and action schema, and chronological replay order. For a query at source time *t*, read the focal attributes and history strictly before *t*. Other events at *t* contribute only to later queries. Read histories at the source endpoint, target endpoint, and exact pair. A per-endpoint count minus the exact pair count gives activity with other partners. Keep separate relation views and a pooled view of compatible relations. A source-qualified event retains its original row identity throughout evaluation. [Existing arrival contract](../Three-Relation-Study.md#chronological-split)

Each feature has a name and an availability mask. A supported zero remains zero. A missing mark, an empty reference, or an unsupported group estimate has a missing value. Coverage and sample size describe how much evidence the model has. The CERT adapter uses a common, continuous observation interval that starts at the declared warmup boundary. Rates measure observations per unit of log time. Actual user opportunity and source outages require separate metadata.

Choose four increasing durations for each dataset before scoring. Use these rolling windows alongside cumulative history since the declared observation start. CERT and SPEDIA use 1 hour, 24 hours, 7 days and 28 days. The THEIA and ATLAS validator runs use 1 minute, 5 minutes, 1 hour and 4 hours. For a new dataset, record its preset, clock unit, calendar availability and observation start. Coverage records short observation spans, including SPEDIA’s partially observed 28-day window.

### Structural evidence

For each scope and relation view, compute cumulative count, rolling count, and the rate over the observed portion of each window. Include relation share, exact pair share of either endpoint's activity, activity with other partners, and distinct partners. The share denominator is the corresponding observed activity total and requires a positive count. Counts and rates enter the model after a log-one-plus transform.

Compare each recent count with the mean count over up to four complete, adjacent earlier windows of the same duration. If the recent count is *n* and the earlier mean is *m*, the difference is $\log(1+n)-\log(1+m)$. For example, eight events now versus two on average gives $\log(9)-\log(3)$. Carry the raw transformed count, transformed mean, difference, observed proportion of the current window, and number of complete reference windows. A recent count can be observed before an earlier comparison is available.

Distinct partner counts use the union of the time intervals in which each observed pair is active. An event at time *s* contributes its pair at query times later than *s* through *s* plus the window duration. Repeated events that extend the same active interval keep its contribution at one. Prefix counts of interval starts minus interval ends give the exact distinct count at a cutoff.

### Temporal evidence

Compute elapsed time since the last observation for each scope and relation view, along with the median and interquartile range of up to 32 prior gaps between distinct timestamps inside the longest window. Work in log-one-plus seconds. The difference between the current elapsed time and median prior gap gives a measure of unusually short or long recurrence. A gap requires two distinct times. The spread requires at least two gaps. For meaningful calendar clocks, measure the historical probability of the focal hour with a uniform prior equivalent to eight observations.

For cross-relation timing, use the exact pair and find the most recent strictly earlier timestamp of each other relation. Compare the resulting age with up to 32 completed predecessor lags measured at earlier, distinct timestamps of the focal relation on that pair. For example, a file open two minutes after connection and one two hours after connection can have the same daily counts. Each is compared with earlier connection-to-file lags. The reference describes observed temporal proximity and carries its own sample count. [Temporal motifs](https://arxiv.org/abs/1612.09259)

### Context evidence

CERT uses the six declared action codes and the two file-only removable-media flags. For a categorical mark, compute its smoothed frequency at both endpoints and the exact pair. Start with the relation-wide category distribution. Each endpoint estimate borrows eight equivalent observations from that distribution. The pair estimate borrows the same amount from the mean of its endpoint references. The scorer receives the focal category, its negative log frequency, the number of earlier observed marks, and field availability. Schema categories are fixed independently of the evaluation rows.

A dataset adapter can also supply numeric marks. The numeric path uses the latest 32 observed values per scope and a relation-wide reference over the latest 32 observations. It summarizes their median and interquartile range and shrinks local summaries toward comparable parents. The model receives the focal value, reference, spread, a scaled deviation, and support. These are bounded-sample summaries. The current CERT comparison exercises categorical marks.

Verify the history fields, tied timestamps and agreement with the earlier four-family experiment using `python -B tools/check_m2_preprocessing.py` in the M1 environment.

## Candidates for later comparison

- **Automatic window selector.** Use gaps between distinct timestamps at the same endpoint in an earlier, unlabeled fitting interval to estimate the dataset’s activity timescale. One candidate takes four prespecified gap quantiles (25th, 50th, 75th and 95th), rounds to source-clock ticks and freezes the result for scoring. Fall back to the dataset preset if the fitting history yields fewer than four distinct positive widths or the longest width exceeds the admitted history span. Compare against the preset on the same later events with the same trainer and validator. This selector has no measured advantage yet.
- **Graph-based peer groups.** Compare the history-only default with two separate additions. Weakly connected components indicate whether the endpoints belong to the same connected region. Relation-aware interaction groups compare the event with earlier activity among peers with similar connection patterns. Build groups from a strictly earlier snapshot and expose membership coverage and peer support. At the same daily budget, compare case reach and event hits with the history-only queue, including on rows where group evidence is unavailable.

### Earlier graph prototype

The CERT prototype built one snapshot per 24-hour source bucket from the previous seven days of directed, typed observations. Use `include_groups=True` to reproduce the additional graph fields. Each snapshot uses only earlier edges and only the nodes active in those edges. The graph supplies a weak component indicator when both endpoints are present. It also supplies relation-specific affinity between interaction groups obtained with the existing degree-normalized typed block procedure. Group labels are local to each snapshot. The scorer receives group statistics and support, without group label IDs. [Graph snapshot implementation](../../tools/m2_preprocessing_groups.py) · [Typed block procedure](../../tools/typed_history_groups.py) · [Degree correction reference](https://arxiv.org/abs/1008.3926)

For a focal relation, the expected group-pair volume under independent endpoint activity is the product of the groups' outgoing and incoming relation volumes divided by total relation volume in the snapshot. The affinity is the difference between the log-one-plus observed and expected group-pair volumes. Include both volumes. For example, 30 interactions where endpoint volume predicts 10 yields $\log(31)-\log(11)$. For each endpoint, also compute the mean daily rate of its same-role group peers, excluding the endpoint itself, and its recent departure from that reference. Retain peer count and snapshot coverage and age.

The component flag can lose resolution as a graph becomes more connected. In an observation-only probe before the final December training week, 4.8% of rows with two active endpoints crossed components in a seven-day graph, versus 0.6% in a 28-day graph. The group affinity captures variation even when nodes belong to the same component. The first comparison holds retrieval and donor policies fixed. A later training comparison can use these snapshot references to rank equivalent candidates within the existing admissible pools. [Current donor policies](02-2-Self-Supervised-Training.md)

## Frozen TGN comparison

Load the M1 final standard R-on checkpoint for the selected fold and reconstruct its chronological replay and ordinary contrasts. Require its validation scores to match the frozen M1 score array in export order. Score the exact ordinary alternatives with the frozen weights and the same earlier memory. Recompute preprocessing evidence at any substituted endpoint or mark. The new head uses ordinary pairs only. The original R-on weights retain the R objective's contribution, and pooled evidence stays out of auxiliary swaps. [M1 checkpoint protocol](../milestones/01-Competitor-Reproduction.md#adtg-tgn-on-the-fixed-splits)

The head adds a bounded correction to the baseline anomaly logit. Each family has an eight-unit projection with inputs standardized from genuine fitting rows and accompanied by presence masks. The shared 24-unit head reads those projections, the baseline logit, and the focal relation. It subtracts its output with neutral projections from its output with the supplied evidence and applies a hyperbolic tangent to bound the correction to one logit in either direction. Masking every family recovers the baseline exactly. Initialize the correction at zero. Fit for five epochs using AdamW, batch size 2,048, learning rate 0.001, weight decay 0.001, and seed 42. Mask each family with probability 0.15 during training, sharing the draw across both members of each ordinary pair.

Each preparation saves scores for the frozen baseline, the full correction, and four single-family masks. Those masks measure reliance of the fitted head. Freeze all selected folds before opening annotation files. Report equal-weight mean case recall at 50 alerts per day, pooled average precision per fold, and per-relation event and case counts with denominators. Also report feature availability by relation and time spent on replay, evidence construction, head fitting, and scoring. The fixed folds are development data. A gain on these folds remains subject to confirmation on held-forward data. [Comparison runner](../../tools/run_m2_preprocessing.py)

## CERT development results

The August, October, and December validation weeks contained 146,853 observed events, 268 annotated events, and 24 case memberships across folds. Each arm reviewed 350 events per fold. The table gives each fold equal weight for mean case recall and mean average precision (AP). AP uses the full ranking within each fold. Event hits are summed by relation. The three folds contained 72 annotated file, 36 logon, and 160 device events.

| Scoring arm | August cases / 8 | October cases / 9 | December cases / 7 | Mean case recall | Mean AP | File / logon / device hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen R-on TGN | 2 | 6 | 0 | 30.56% | 1.208% | 24 / 2 / 0 |
| Full correction | 2 | 1 | 0 | 12.04% | 0.606% | 11 / 2 / 0 |
| Mask added structural evidence | 2 | 2 | 0 | 15.74% | 0.491% | 10 / 2 / 0 |
| Mask added temporal evidence | 3 | 2 | 0 | 19.91% | 0.755% | 14 / 3 / 0 |
| Mask added context evidence | 2 | 4 | 0 | 23.15% | 0.827% | 20 / 2 / 0 |
| Mask added graph evidence | 2 | 1 | 0 | 12.04% | 0.611% | 11 / 2 / 0 |

The full correction lost 13 annotated file events and five cases in October without adding any annotated events or cases across the three folds. Its October queue allocated 116 alerts to file events and reached zero annotated file events. The frozen baseline reached 13 with 85 file alerts. The full correction retained the same 12 August event hits. All arms reached zero device events and zero December cases.

A retrospective calculation on the frozen arrays gave mean area under the receiver operating characteristic curve (AUROC) of 57.44% for the baseline and 56.73% for the full correction. The August comparison was 55.24% to 53.28%, October was 62.52% to 64.75%, and December was 54.55% to 52.15%. October's higher AUROC accompanied lower case coverage at the fixed budget. The local run's `auroc.json` contains the six configurations.

Within the fitted correction, masking context recovered three October cases and nine event hits across folds. This produced the best case recall and mean AP among the correction arms. Masking temporal evidence recovered one case each in August and October and raised mean AP. Keeping structural evidence raised mean AP by 0.115 percentage points relative to its mask, while costing one October case. The graph mask left case and event hit totals unchanged. These are scoring interventions on one fitted head per fold. They measure the incremental families in that head alongside the frozen TGN's existing evidence. Retrained subsets and individual features remain unmeasured.

All four regression fixtures passed. All three restored TGN checkpoints reproduced the saved validation arrays exactly, and masking all four families recovered the same scores. An independent queue reconstruction verified score digests, denominators, event and case hits, and AP for all 18 score arrays. The runner initially compared the M1 model label with its directory name. It was corrected to use the recorded model label before completing the three-fold run. Review the aggregate checks in the ignored run's `verification.json`.

## Forest-guided CERT checkpoints

Repeat the correction and scoring masks on the saved December R-on TGN with full forest guidance on R donors and on the R-on TGN with 50% guidance for ordinary and R contrasts. Rebuild the corresponding donor pools, guidance choices, ordinary pairs, and training replay from the saved sampler contracts. Match the donor audit and reproduce each checkpoint's original validation scores. Fit only the correction. Each arm scores the same 47,548 validation events, including 83 annotated events in seven cases, at 50 alerts per day. [Original sampler protocols](../../tools/m2_forest_sampler.py)

| Frozen checkpoint | Scoring arm | AUROC | AP | Event hits / 83 | Cases reached / 7 |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest-guided R donors | Baseline | 53.93% | 0.2388% | 2 | 1 |
| Forest-guided R donors | Full correction | 52.48% | 0.2034% | 2 | 1 |
| Forest-guided R donors | Mask structural | 50.33% | 0.1822% | 2 | 1 |
| Forest-guided R donors | Mask temporal | 54.37% | 0.3379% | 2 | 1 |
| Forest-guided R donors | Mask context | 51.93% | 0.2051% | 2 | 1 |
| Forest-guided R donors | Mask graph | 52.53% | 0.1978% | 2 | 1 |
| Mixed guidance | Baseline | 52.69% | 0.2243% | 1 | 1 |
| Mixed guidance | Full correction | 51.43% | 0.1889% | 0 | 0 |
| Mixed guidance | Mask structural | 50.74% | 0.1853% | 1 | 1 |
| Mixed guidance | Mask temporal | 52.21% | 0.2100% | 1 | 1 |
| Mixed guidance | Mask context | 50.60% | 0.1849% | 1 | 1 |
| Mixed guidance | Mask graph | 51.57% | 0.1905% | 1 | 1 |

Masking the added temporal evidence increased AUROC and AP above the R-only checkpoint and kept its two hits and one case. The same mask restored the mixed checkpoint's single file hit and case, with lower AUROC and AP than the frozen mixed baseline. The full correction lowered AUROC and AP for both checkpoints. These are scoring-time interventions on one development fold. The correction trained on each checkpoint's ordinary pairs, and the sampler's own input features stayed fixed.

Four preprocessing regression fixtures passed. A separate reconstruction verified the 12 score digests, both byte-identical baselines, daily alert queues, AP, and hit denominators. Rank-based AUROC and aggregate checks are in `verification.json` in the ignored `runs/m2-preprocessing-forest-r-v1/` and `runs/m2-preprocessing-forest-mixed-v1/` directories. Runs took 140.9 and 152.4 seconds through score freeze, respectively.

To reproduce, use the M1 environment and a fresh output path. For mixed guidance, use `runs/m2-forest-mixed-v1/december` as the sampler directory and a separate output path.

```sh
local_outputs/m1-competitors/.venv-smoke/bin/python -B tools/run_m2_preprocessing.py prepare \
  --sampler-run runs/m2-forest-hybrids-v1/december --output runs/m2-preprocessing-forest-r-repeat
local_outputs/m1-competitors/.venv-smoke/bin/python -B tools/run_m2_preprocessing.py evaluate \
  --output runs/m2-preprocessing-forest-r-repeat
```

## SPEDIA v2 development results

Use the pinned 72,250-event SPEDIA v2 release and the original chronological split. Reuse the R-on TGN checkpoint selected at epoch 5 by validation AUROC. The correction uses the original 50,198 valid ordinary pairs from 50,575 fitting events. It uses the same windows, optimizer settings, and family masking as CERT, with SPEDIA's six relations and action vocabulary. The longest window has partial coverage because the release spans less than 28 days. Replay reproduces the original validation and test scores exactly. Freeze all test scores before opening test labels. [M1 SPEDIA contract](../milestones/01-Competitor-Reproduction.md#spedia-v2-development-split) · [SPEDIA runner](../../tools/run_m2_preprocessing_spedia.py)

| Scoring arm | Full-test AUROC | Seen-agent AUROC |
| --- | ---: | ---: |
| Frozen R-on TGN | 72.00% | 60.84% |
| Full correction | 44.34% | 36.58% |
| Mask added structural evidence | 50.10% | 42.90% |
| Mask added temporal evidence | 34.75% | 24.44% |
| Mask added context evidence | 47.45% | 39.37% |
| Mask added graph evidence | 45.58% | 37.88% |

Full test covers 10,836 events with 10,244 positives. The seen-agent subset contains 2,471 events with 1,879 positives. The correction reduced AUROC on both populations. Keeping temporal evidence improved AUROC within the correction by 9.58 percentage points overall and 12.13 points on seen agents. Masking added structural evidence gave the largest recovery on both populations. The masks measure the fitted correction at scoring time. A separate rank-based calculation reproduced both AUROC measures for all six score arrays and verified that the baseline score file was byte-identical to the saved M1 file.

The run took 26.9 seconds through score freeze on the local arm64 CPU. Scores, digests, and result denominators are under ignored `runs/m2-preprocessing-spedia-v1/`. Reproduce with the M1 environment and a fresh output path.

```sh
local_outputs/m1-competitors/.venv-smoke/bin/python -B tools/run_m2_preprocessing_spedia.py \
  --output runs/m2-preprocessing-spedia-repeat
```

## Cost and reproduction

Index construction sorts observed history by typed key and timestamp. On large endpoint universes, compact observed-pair addresses keep time indexing within integer bounds. A declared relation with an empty history returns zero supported counts and unavailable historical comparisons. Both cases have [regression fixtures](../../tools/check_m2_validator.py). At query time, ordinary counts use binary searches in those sorted arrays. Distinct partner counts query two sorted interval boundary indexes per scope and window. Each recurrence or numeric reference reads a bounded sample. Graph refresh builds a sparse matrix from the window's observed edges and fits groups on active nodes only. Group lookup reads the cached snapshot. Replay and feature construction batch over rows. The runner uses temporary disk-backed feature matrices and removes them once the scores are computed. The CERT matrix dimensions imply roughly 1.5 GB of scratch space for one fold. Peak memory remains unmeasured.

On the local arm64 CPU with one numerical thread, preprocessing and materialization took 75.2–77.6 seconds per fold for 543 feature columns. The correction fit took 11.2–12.0 seconds per fold. Scoring the full correction on materialized evidence took about 0.11 seconds per validation week. Each fold took 125.2–126.7 seconds through score freeze, including baseline preparation and replay. These are batch timings. The M1 environment used Python 3.13.13, NumPy 2.4.6, SciPy 1.17.1, scikit-learn 1.8.0, and PyTorch 2.10.0.

From the repository root, use the M1 Python environment and saved checkpoint directory. Prepare defaults to all three fixed folds. Add `--pair december` to prepare a single development fold.

```sh
local_outputs/m1-competitors/.venv-smoke/bin/python -B tools/check_m2_preprocessing.py

local_outputs/m1-competitors/.venv-smoke/bin/python -B tools/run_m2_preprocessing.py prepare \
  --output runs/m2-preprocessing-v1

local_outputs/m1-competitors/.venv-smoke/bin/python -B tools/run_m2_preprocessing.py evaluate \
  --output runs/m2-preprocessing-v1
```

The ignored `runs/m2-preprocessing-v1/` directory holds the contract, correction weights and feature schema, training traces, score arrays, feature coverage, phase timings, `results.json`, and `verification.json`. Choose a fresh output directory for a repeat.

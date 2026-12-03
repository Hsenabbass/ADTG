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

The retired experiment added a learned correction to a frozen R-on TGN using four evidence families. The three CERT validation weeks use the registered 50-alert daily queue. The frozen model reached more cases and annotated events overall. In October the correction lifted AUROC from 62.52% to 64.75% while cutting case reach from six to one of nine. Retain fixed evidence at arrival and treat the correction as development evidence. [Archived protocol and implementation](https://github.com/Hsenabbass/ADTG/blob/7b2ba732db8c4d78c4ddf6a2edd51ce4fcf54bb2/docs/exploration/02-1-Preprocessing.md#frozen-tgn-comparison)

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

Masking context recovered three October cases and nine event hits across folds. The mask measures how the fitted head used the inputs. The largest recovery still trailed the frozen model. In October the full correction allocated 116 file alerts and hit zero annotated file events. The frozen model hit 13 with 85 file alerts. [Full CERT comparison and controls](https://github.com/Hsenabbass/ADTG/blob/7b2ba732db8c4d78c4ddf6a2edd51ce4fcf54bb2/docs/exploration/02-1-Preprocessing.md#cert-development-results)

## Forest-guided CERT checkpoints

The full correction lowered AUROC and average precision on both frozen forest-guided December checkpoints. Removing its temporal inputs raised the R-only checkpoint's AUROC from 53.93% to 54.37% and average precision from 0.2388% to 0.3379%. Both reached one case. [Checkpoint results and commands](https://github.com/Hsenabbass/ADTG/blob/7b2ba732db8c4d78c4ddf6a2edd51ce4fcf54bb2/docs/exploration/02-1-Preprocessing.md#forest-guided-cert-checkpoints)

## SPEDIA v2 development results

The correction reduced test AUROC from 72.00% to 44.34% over 10,836 events with 10,244 positives. Seen-agent AUROC fell from 60.84% to 36.58% over 2,471 events with 1,879 positives. Masking structural evidence recovered the most AUROC within the correction.

The original runners, options and replay checks remain in the pinned revision. Their per-event outputs remain in local storage. [SPEDIA results](https://github.com/Hsenabbass/ADTG/blob/7b2ba732db8c4d78c4ddf6a2edd51ce4fcf54bb2/docs/exploration/02-1-Preprocessing.md#spedia-v2-development-results) · [CERT runner](https://github.com/Hsenabbass/ADTG/blob/7b2ba732db8c4d78c4ddf6a2edd51ce4fcf54bb2/tools/run_m2_preprocessing.py) · [SPEDIA runner](https://github.com/Hsenabbass/ADTG/blob/7b2ba732db8c4d78c4ddf6a2edd51ce4fcf54bb2/tools/run_m2_preprocessing_spedia.py)

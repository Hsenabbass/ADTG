# 2.1 — Preprocessing

[Issue #44](https://github.com/Hsenabbass/ADTG/issues/44) closed December 4, 2026. Fixed structural, temporal and context history is the active preprocessing. Isolation Graph uses this interface, as did the validator experiments. The fixed-history TGN comparison checks what changes when the standard TGN receives these features. [Latest comparison](../milestones/02-Component-Exploration.md#latest-native-sample-results)

## Evidence at arrival

Use this history design for active experiments with fixed preprocessing. Trainers and validators can each select the fields they use from this shared evidence. The default entry point is `TypedPreprocessing.summarize_history`. It returns the structural, temporal and context families in that order. [Implementation](../../tools/m2_preprocessing.py)

Reuse the baseline's typed endpoint keys, relation and action schema, and chronological replay order. For a query at source time *t*, read the focal attributes and history strictly before *t*. Other events at *t* contribute only to later queries. Read histories at the source endpoint, target endpoint, and exact pair. A per-endpoint count minus the exact pair count gives activity with other partners. Keep separate relation views and a pooled view of compatible relations. A source-qualified event retains its original row identity throughout evaluation. [Benchmark replay contract](../milestones/01-Competitor-Reproduction.md#fixed-cert-development-splits)

Each feature has a name and an availability mask. A supported zero remains zero. A missing mark or an empty reference produces a missing value. Coverage and sample size describe how much evidence the model has. The CERT adapter uses a common, continuous observation interval that starts at the declared warmup boundary. Rates measure observations per unit of log time. Actual user opportunity and source outages require separate metadata.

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

Verify the history fields, unavailable evidence and tied timestamps using `python -B tools/check_m2_preprocessing.py` in the M1 environment.

## Fixed-history TGN

The native experiment gives the matched R-on and R-off TGN arms the same fixed fields, training examples, seed and replay schedule. Availability is represented alongside each value. The R intervention replaces one named relation block while preserving the focal fields and pooled history. CERT, THEIA and ATLAS use the final epoch. SPEDIA selects by earlier validation AUROC. [Feature packing](../../tools/m1_fixed_preprocessing.py) · [Tracked sample contract](../../manifests/m1-native-development-v1.json) · [Runner](../../tools/run_m1_fixed_tgn.py)

R-on improved full-sample AUROC on CERT, SPEDIA and THEIA under fixed preprocessing and lowered it on ATLAS. Absolute AUROC from the standard and fixed-history TGN varies by dataset and fitting population. Use the [common evaluation rows](../milestones/02-Component-Exploration.md#latest-native-sample-results) for the current reference.

```sh
python -B tools/run_m1_fixed_tgn.py cert --output runs/fixed-history-repeat/cert
python -B tools/run_m1_fixed_tgn.py cert --replay runs/m1-fixed-preprocessing-comparison-v1/cert/fixed
```

[Past experiments](../past-experiments/README.md) preserves alternative preprocessing and the frozen correction tests.

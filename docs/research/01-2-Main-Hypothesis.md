# Issue 1.2 — Main hypothesis

**Team overview:** [Main M1 report](../milestones/01-Research-Foundations.md).


**Status:** Complete — team reviewed and approved, as reported on 25 October 2026. **Updated:** 25 October 2026.

Based on the approved [comparison](01-1-Paper-Review.md) and [project direction](../../Plan/README.md). The mechanism and novelty remain provisional.

## Informal hypothesis

An event can look ordinary in its structure, timing and attributes yet be unusual given preceding activity of another relation type. Explicitly training for that compatibility may improve event-level anomaly detection beyond a model that already aggregates the same typed history. For example, learn whether a network interaction fits a host's preceding authentication activity, without prescribing an attack rule.

## Formal hypothesis and candidate mechanism

Let an observed event contain endpoints, relation, timestamp and attributes:

```math
e = (u, v, r, t, x), \qquad r \in \{A, B\}.
```


Let $`\mathcal{H}_{r}^{\lt t}`$ and $`\mathcal{H}_{\neg r}^{\lt t}`$ denote available history strictly before $`t`$ of the same and other relation type. Each may contain many events and paths. The event's anomaly score is

```math
s_e = S_{\theta}\!\left(e \mid \mathcal{H}_{r}^{\lt t},\, \mathcal{H}_{\neg r}^{\lt t}\right),
```


where a higher score means more anomalous.

**Candidate mechanism:** add a cross-relation consistency objective alongside structural, temporal and contextual learning:

```math
\mathcal{L}(\theta)
= \mathcal{L}_{\mathrm{event}}(\theta)
+ \lambda\,\mathcal{L}_{\mathrm{cross}}(\theta).
```


$`\mathcal{L}_{\mathrm{cross}}`$ favors actual event–other-history pairings over plausible mismatches while holding the event and same-relation context fixed. Build mismatches from training data with valid types, earlier timestamps, compatible entity mappings and comparable activity volume. Observed pairings can contain anomalies; mismatches are artificial contrasts, not verified attacks, and must not update observed history. Check identity, missingness and volume shortcuts. The exact loss, sampler, score integration and treatment of contaminated training history remain open.

**Prediction:** on held-out observed events, improve a preselected detection measure relative to the same model trained with $`\lambda = 0`$:

```math
\Delta
= M\!\left(S_{\mathrm{cross}}\right)
- M\!\left(S_{\mathrm{reference}}\right)
> 0,
```


with $`M`$ oriented so higher values are better. Match input/history access, supervision, capacity and tuning effort; report training, runtime and memory costs. Milestone 03 will specify the metric, useful effect size and uncertainty procedure using data-feasibility evidence.

## Proposed distinction and novelty check

The [review](01-1-Paper-Review.md#quick-comparison) establishes typed aggregation in Reha/THGNN, relation prediction in [KAIROS](01-1-Paper-Review.md#kairos), and relation evolution/meta-path learning in [ReadGraph](01-1-Paper-Review.md#readgraph) and [ExpGraph](01-1-Paper-Review.md#expgraph). These can already learn cross-relation dependencies.

The proposed addition is the event–other-history consistency task and evidence of its incremental value. Its novelty is unverified: compare the eventual loss, context construction and scoring use against those methods and related history-contrast objectives. If equivalent work exists, revise the distinction or frame the contribution as an evaluated adaptation.

## What would test it?

| Outcome | Interpretation |
|---|---|
| Reproducible useful gain over the same-history reference and relevant relation-aware alternatives; dependency diagnostics agree. | Supports the hypothesis in the tested setting. |
| No useful gain with adequate evaluation, or gains explained by added capacity, compute or generic regularization. | Weakens the proposed benefit. Include a comparable same-relation corruption control to test the latter explanation. |
| Improvement only on our generated mismatches; weak labels, low coverage or wide uncertainty. | Leaves benefit on observed anomalies unresolved. |

Use context disruptions that approximately preserve individual-stream statistics to probe dependency sensitivity; score changes alone do not establish detection quality or causation. Evaluate observed labeled anomalies separately from synthetic probes, use chronological splits and keep test labels out of selection. Dataset/relation pair, scored population, history policy, supervision and exact comparisons remain open for milestones 02–03.

**Team review:** Approved, as reported on 25 October 2026; individual reviewer names were not recorded. No corrections requested. [Issue 1.2](https://github.com/Hsenabbass/ADTG/issues/1) is complete. The candidate mechanism remains provisional; its novelty checks and empirical test remain as specified above.

# 6.4 — Held-out evaluation and evidence

**Milestone:** [M6 plan](../../Plan/Milestones/06-Controlled-Evaluation.md) · [Main report](../milestones/06-Controlled-Evaluation.md) · [Issue #40](https://github.com/Hsenabbass/ADTG/issues/40)

**Updated:** 26 November 2026. **Status:** Revised plan for review. **Planning contributor:** Codex. **Execution and review:** Pending assignment and the accepted [6.3 freeze](06-3-Freeze-and-Review.md).

## Goal and route

Run the frozen study on the full canonical test split. Save and verify predictions, then estimate the paired R-on versus R-off gain and report the control and baseline results. Hand the evidence and limitations to M7 and the reproduction recipe to M8.

## Execute and verify

```text
verify the accepted freeze and the exact selected artifacts before test access
for each frozen model configuration and required seed:
    restore fitted state and preprocessing in a fresh scoring instance
    reset dynamic history and replay warmup, training and validation with fitting disabled
    score every test timestamp group against strictly earlier history
    commit genuine events only after scoring the group
    save predictions and verify exact target IDs, run status, identities and score direction
    evaluate the saved predictions with evaluator-only annotations
run the frozen paired analysis and report failures, resources and results
```

Keep every target prediction or explicit error row and verify finite scores for a valid comparison. Record actual setup, optimization, replay, inference, loading, writing, metric and overall tuning costs separately, including hardware, precision and memory. Keep failed attempts and retry only under the frozen rule. Run the inference disruption separately with the same frozen model and genuine persistent state. Preserve its original scores. [M3 replay and artifact rules](../milestones/03-Study-Design.md#step-8--save-complete-outputs-and-hand-off-the-contract) · [6.1 replay argument](06-1-Comparison-Readiness.md#procedure-and-reasoning)

## Analyze the paired gain

Average Precision (AP) measures ranking quality across the full observed-event split. Compute pooled AP from each seed's own prediction table before averaging. With common seeds in set $S$, let $M_{a,s}(D)$ be the frozen metric for arm $a$ and seed $s$ on the ordered test days $D$. Compute the mean paired difference:

```math
\Delta(D)=
\frac{1}{\lvert S\rvert}
\sum_{s\in S}
\left(M_{\mathrm{on},s}(D)-M_{\mathrm{off},s}(D)\right).
```

Use pooled AP for the primary gain. For example, three paired AP differences of 0.02, 0.01 and 0.03 give a mean gain of 0.02 AP units. This is an illustration. Report each seed's result and sample standard deviation for stochastic models. For a deterministic baseline, pair its one prediction table against each aligned stochastic seed and identify the shared table in the record.

Use the M3 paired moving-block bootstrap on saved predictions. In each of 2,000 replicates, resample blocks of consecutive source-calendar days with replacement, include empty days in the calendar span, truncate to the original duration, and use the same sampled day occurrences for both arms and every seed. Recompute the metric for each arm and seed, then apply the same paired difference. Use seven-day blocks for the primary 95% percentile interval and one- and fourteen-day blocks for sensitivity. Keep undefined replicates without redrawing and flag reliability below 95% valid. Record duration, available blocks and positive support. The interval is conditional on these fitted models and saved predictions. Sparse labels, dependence, drift and incidents that span days limit inference. [Approved metrics and uncertainty](../milestones/03-Study-Design.md#8-how-success-is-measured) · [Existing bootstrap implementation](../../src/eval/bootstrap.py)

**6.4-C1 · Conditional seed aggregation.** For the same finite seed set and a metric defined for every arm and seed, the mean paired difference equals the difference of the arm means by linearity of finite sums. Check this with synthetic prediction outputs and identical day draws. The equality applies to already computed metrics. Averaging raw scores would define a different prediction rule. Block intervals remain approximate, and seed standard deviation describes run variability. **Review and checks pending.**

Report pooled and per-relation AP and AUROC with counts and prevalence, one shared daily top 50 with the frozen deterministic tie rule, expected random-tie yield separately, and descriptive incident coverage. Contrast practical yield and incremental cost with the criterion in the freeze. Label specificity and shuffled-training findings by the controls' actual shared support. Explain whether the evidence supports a gain, excludes a practically useful gain under this design, remains inconclusive, or is incomplete because a required run failed. Donor difficulty and unequal R coverage limit what can be attributed to alignment.

## Complete the handoff

Record final values, provenance, costs, limitations and review in the main report. Give M7 the paired results and claim/evidence inventory. Give M8 exact commands, artifact hashes, environment and tolerances for independent reproduction of a final main result and representative baseline. Keep raw, prepared and prediction artifacts local. **Done** requires valid required comparisons or explicit scoped decisions, plus the reviewed evidence and usable reproduction package.

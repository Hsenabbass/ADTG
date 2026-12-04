# 3.1 — Cross-relation benchmark

[Verified results](../../R-Benchmark/results.json) · [M3 benchmark report](../milestones/03-Benchmarking-and-Paper.md#benchmark-results)

Updated December 4, 2026. [Issue #47](https://github.com/Hsenabbass/ADTG/issues/47) is closed as completed. The [R-Benchmark model adapters](../../R-Benchmark/README.md) support paired training for Poštuvan’s TGN, GraphMixer and DyGFormer. The benchmark measured whether explicit R training improves each encoder on held-forward events. Effects varied by encoder and dataset. [M3 report](../milestones/03-Benchmarking-and-Paper.md) · [M1 report](../milestones/01-Competitor-Reproduction.md)

Use the [shared validation-AUROC tuning rule](../milestones/03-Benchmarking-and-Paper.md#shared-tuning-rule) for model selection.

[Benchmark definition, models and split references](../../R-Benchmark/README.md) · [Benchmark recreation](../../benchmarks/README.md#recreate-both-benchmark-tables)

## Procedure

1. Verify the frozen model revisions, checkpoint hashes, feature and contrast settings, seeds, target populations, and evaluator. Confirm that the freeze includes the planned [final model benchmark](03-2-Model-Benchmark.md).
2. Replay both arms over the same observed history and score the same targets with genuine evidence. Join case annotations separately and produce one shared queue per arm at up to 100 alerts per source day.
3. Report R-on minus R-off AUROC as the primary paired effect. Compare secondary metrics, including changes by model and relation, exact event and case exchanges in local storage, and the eligibility and cost of R. Apply the uncertainty procedure declared in the freeze where support permits.

## Secondary case-recall effect

Let $`C`$ be the set of annotated cases with at least one eligible event in the evaluation population. Let $`C_{\mathrm{on}}`$ and $`C_{\mathrm{off}}`$ be cases reached by the corresponding queues. For nonempty $`C`$, the effect on case recall is

```math
\Delta_{100}=\frac{\lvert C_{\mathrm{on}}\rvert-\lvert C_{\mathrm{off}}\rvert}{\lvert C\rvert}.
```

For example, if R-on reaches nine of 20 cases and R-off reaches seven, $`\Delta_{100}=0.10`$, a gain of 10 percentage points. The count difference summarizes net coverage. The case exchanges show how much the two arms overlap. Record case recall as undefined when the evaluation population has no annotated cases.

## Completion and review

The aggregate record contains 27 matched pairs across three models, datasets and seeds. The closeout audit checked the frozen selection and checkpoint hashes and recomputed the test metrics from 54 saved score arrays. The [M3 report](../milestones/03-Benchmarking-and-Paper.md#paired-r-comparison) summarizes the gains, regressions and swap coverage. [M3.3](03-3-Results-and-Paper.md#completion-and-review) tracks independent reproduction and review of the deliverables.

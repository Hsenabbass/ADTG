# 3.2 — Final model benchmark

[Verified results](../../Final-Benchmark/results.json) · [M3 benchmark report](../milestones/03-Benchmarking-and-Paper.md#benchmark-results)

Updated December 4, 2026. [Issue #48](https://github.com/Hsenabbass/ADTG/issues/48) is closed as completed. The benchmark compares fixed-preprocessing Isolation Graph with five baselines on CERT, ATLAS and SPEDIA. Isolation Graph led on mean test AUROC at 91.69%. [M3 report](../milestones/03-Benchmarking-and-Paper.md) · [M2 candidate results](../milestones/02-Component-Exploration.md)

Use the [shared validation-AUROC tuning rule](../milestones/03-Benchmarking-and-Paper.md#shared-tuning-rule) for model selection.

[Benchmark definition, models and split references](../../Final-Benchmark/README.md) · [Benchmark recreation](../../benchmarks/README.md#recreate-both-benchmark-tables)

## Procedure

1. Use the shared benchmark contract registered in M1 and frozen in M3. Check eligible populations, observation deadlines, supervision policy, comparability of tuning allowances, and artifact identities before executing the scored comparison.
2. Replay every eligible target for each method. Report AUROC as the primary metric on the shared three-dataset population. At up to 100 alerts per source day, compare case recall, event precision and recall, and case and event overlap. Report pooled average precision, per-relation performance, time to first alert where defined, and fit and scoring costs. Use the recorded IG R-on scores and the matching M3.1 R-off scores for GraphMixer, DyGFormer and Poštuvan’s TGN.
3. If a compatible second release or dataset passes the data and annotation audit, evaluate the declared transfer protocol. Apply any observation-only adaptation under its recorded rules and report it separately from frozen transfer.

## Completion and review

The closeout audit recomputed the test metrics for all 54 competitive rows from saved scores, including the nine Isolation Graph runs and the 27 reused R-off runs. The [M3 report](../milestones/03-Benchmarking-and-Paper.md#final-model-comparison) records the rankings and their scope. The benchmark tuned each model by dataset. Transfer evidence, cost interpretation, and independent reproduction are addressed in the [M3.3 deliverables handoff](03-3-Results-and-Paper.md).

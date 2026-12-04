# M3 — Model development and refinement

The two candidate entries are Original tuned IG and Tuned IG + fixed preprocessing. They share one tuned R-on configuration and have identical scores. The paired R-on and R-off comparison with the standalone neighbor and anchored N-only is complete on all four native samples. The report retains the validator runs as experiments and gives the shortlist alongside the four baselines. [Current results](../../docs/milestones/03-Model-Development.md)

## Work and acceptance

1. Use the recorded candidate shortlist for the model comparison. Preserve the validator experiments, their controls and their case exchanges.
2. Use the same fixed-history preprocessing throughout. For R comparisons, match the ordinary objective, inputs, fitting rows, seed and replay schedule. Compare any tuned weights with the frozen default and log the tuning allowance.
3. Verify the finalist, paired R arms, and benchmark comparators. Freeze data boundaries, prior exposure, checkpoint selection and evaluator before the final benchmark.

[Final benchmark plan](../../docs/benchmarking/04-2-Model-Benchmark.md) · [Previous combination experiments](../../docs/past-experiments/README.md)

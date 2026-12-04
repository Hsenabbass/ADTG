# M3 — Model development and refinement

Isolation Graph is the current candidate. The paired R-on and R-off comparison with the standalone neighbor and anchored N-only is complete on all four native samples. The two active validator families are the standalone 32-neighbor and Chow–Liu graph. [Current results](../../docs/milestones/03-Model-Development.md)

## Work and acceptance

1. Compare Isolation Graph alone and a small set of combinations with each validator on the same rows. Keep the untouched neighbor queue as a control and record which cases and relations each addition gains or loses.
2. Use the same fixed-history preprocessing throughout. For R comparisons, match the ordinary objective, inputs, fitting rows, seed and replay schedule. Compare any tuned weights with the frozen default and log the tuning allowance.
3. Verify the finalist, paired R arms, and benchmark comparators. Freeze data boundaries, prior exposure, checkpoint selection and evaluator before the final benchmark.

[Final benchmark plan](../../docs/benchmarking/04-2-Model-Benchmark.md) · [Previous combination experiments](../../docs/past-experiments/README.md)

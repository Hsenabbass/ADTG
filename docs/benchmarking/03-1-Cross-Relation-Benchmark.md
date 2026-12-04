# 3.1 — Cross-relation benchmark

Updated December 2, 2026. Planned. Contributor and reviewer assignments are pending. Confirm whether explicit R training improves the eligible models from M1 on held-forward events. Use the matched model pairs and the freeze reviewed before held-forward evaluation. [M3 report](../milestones/03-Benchmarking-and-Paper.md) · [M1 report](../milestones/01-Competitor-Reproduction.md)

## Procedure

1. Verify the frozen model revisions, checkpoint hashes, feature and contrast settings, seeds, target populations, and evaluator. Confirm that the freeze includes the planned [final model benchmark](03-2-Model-Benchmark.md).
2. Replay both arms over the same observed history and score the same targets with genuine evidence. Join case annotations separately and produce one shared queue per arm at 50 alerts per source day.
3. Compare the paired results, including changes by model and relation, exact event and case exchanges in local storage, and the eligibility and cost of R. Apply the uncertainty procedure declared in the freeze where support permits.

## Paired effect

Let $`C`$ be the set of annotated cases with at least one eligible event in the evaluation population. Let $`C_{\mathrm{on}}`$ and $`C_{\mathrm{off}}`$ be cases reached by the corresponding queues. For nonempty $`C`$, the effect on case recall is

```math
\Delta_{50}=\frac{\lvert C_{\mathrm{on}}\rvert-\lvert C_{\mathrm{off}}\rvert}{\lvert C\rvert}.
```

For example, if R-on reaches nine of 20 cases and R-off reaches seven, $`\Delta_{50}=0.10`$, a gain of 10 percentage points. The count difference summarizes net coverage. The case exchanges show how much the two arms overlap. Record case recall as undefined when the evaluation population has no annotated cases.

## Completion and review

Release aggregate paired effects with denominators and disclose regressions, inconclusive results, and unsupported model pairings. Record the commands, local evidence, and exact replay checks. Independent replication and acceptance are pending.

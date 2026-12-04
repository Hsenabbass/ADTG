# 3.2 — Final model benchmark

Updated December 2, 2026. Planned. Contributor and reviewer assignments are pending. Compare the frozen ADTG detector against the strongest eligible M1 competitors and measure what R contributes inside the final design. [M3 report](../milestones/03-Benchmarking-and-Paper.md) · [M2 candidate results](../milestones/02-Component-Exploration.md)

## Procedure

1. Use the shared benchmark contract registered in M1 and frozen in M3. Check eligible populations, observation deadlines, supervision policy, comparability of tuning allowances, and artifact identities before executing the scored comparison.
2. Replay every eligible target for each method. At 50 alerts per source day, compare case recall, event precision and recall, and case and event overlap. Report pooled average precision, per-relation performance, time to first alert where defined, and fit and scoring costs. Evaluate the final model's frozen R-on/R-off pair on the same population.
3. If a compatible second release or dataset passes the data and annotation audit, evaluate the declared transfer protocol. Apply any observation-only adaptation under its recorded rules and report it separately from frozen transfer.

## Completion and review

Apply the success criterion recorded before competitor scores were inspected. Show which gains survive by relation and where a simpler method remains stronger. Document deviations, unsupported transfer, and uncertainty as appropriate. Provide the evidence and reproduction instructions to [3.3](03-3-Results-and-Paper.md). Execution, independent verification, and acceptance are pending.

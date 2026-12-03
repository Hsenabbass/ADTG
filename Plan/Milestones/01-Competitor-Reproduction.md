# M1 — Competitor reproduction and R hypothesis

Updated December 4, 2026. Active. M1 measures when cross-relation training, called R, helps and tests whether relation-specific memory helps ADTG use it. The original five-model development comparison and the crossed-history pilot are complete on CERT r5.2, SPEDIA v2, THEIA E3, and ATLASv2 EDR. Native reproduction and project-owner review are pending. [M1 report](../../docs/milestones/01-Competitor-Reproduction.md) · [Benchmark goal](../../docs/milestones/01-Competitor-Reproduction.md#benchmark-goal-and-evidence-required) · [Research plan](../README.md)

## Work and acceptance

1. Complete native reproduction of the pinned shortlist. Record deviations from the released protocol and the measured gaps. [Native reproduction tasks](../../docs/milestones/01-Competitor-Reproduction.md#reproduce-the-shortlisted-methods)
2. Review the recommendation to use crossed-history R for both GraphMixer and DyGFormer. Reproduce one pilot, then audit which other-relation histories are visible to each encoder and which generate usable pairs. Preserve the native swap runs for diagnosing token order and neighbor co-occurrence. [Crossed-history handoff](../../docs/01-1-Crossed-History.md#handoff-and-reproduction)
3. Run the crossed-history protocol with shared and relation-specific TGN memory, each with R-on and R-off. Keep the pair list and evaluation fixed across all four configurations. Compare pairing accuracy, case reach, and where each design gains or loses alerts. [Proposed follow-up](../../docs/01-1-Crossed-History.md#recommended-follow-up)
4. Register the common benchmark contract and success criterion before examining final scores. Use the same observations, evidence deadline, tuning allowance, metrics, and alert budget for the finalized TGN and eligible competitors. Use case recall at 50 alerts per source day as the CERT headline. [Final benchmark plan](../../docs/benchmarking/04-2-Model-Benchmark.md)

The next contributor starts with step 2. The project owner reviews the comparator recommendation and the memory-test protocol. M1 hands the later milestones a reproducible shortlist, evidence about when R helps, and a record of open failure cases.

# M3 — Model development and refinement

Planned after M2. Build and refine one detector from the most useful components. Use the shared reference models and development protocol established in M1. [Team report](../../docs/milestones/03-Model-Development.md) · [Research plan](../README.md)

Use the standalone 32-neighbor validator as the CERT default and baseline for new datasets. [M2.3 selection](../../docs/exploration/02-3-Validator.md#m3-handoff)

## Work and acceptance

1. Select a base design and stage the component additions. Keep working R-on and R-off variants.
2. Compare combinations and run ablations, which measure the effect of removing individual components. Use the declared development splits, settings, and tuning allowance.
3. Verify the chosen model and reference runs. Freeze configurations, checkpoint selection, data boundaries, and the evaluator for M4.

The handoff requires reproducible frozen candidates, a record of why the team chose them, and a review of causal replay and matched R behavior.

Use default TGN R as the reference, paired R for case reach and anchored conditional R for event yield. Isolation Graph has single-seed CERT results and awaits replication. [M2.2 handoff](../../docs/exploration/02-2-Self-Supervised-Training.md#m3-training-handoff)

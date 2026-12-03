# M3 — Model development and refinement

Updated December 2, 2026. Planned after M2. Build one detector from the supported preprocessing, training, and validator candidates. The goal is stronger coverage on a shared review queue across event types, with a reproducible account of which components contribute. [Execution plan](../../Plan/Milestones/03-Model-Development.md) · [M2 report](02-Component-Exploration.md)

Use the standalone 32-neighbor validator as the CERT default and baseline for new datasets. M2.3 retired the other tested validators and review policies. [M2.3 validator decision](../exploration/02-3-Validator.md#m3-handoff)

## Assemble and refine the model

Start from a reproducible base. For each proposed addition, name the failure it addresses and the result that would justify retaining it. Add components in stages and compare promising combinations on the same development populations. Use ablations to test what happens when each retained component is removed. Keep R-on and R-off as paired versions of the chosen architecture, including the same evidence interface and validator settings.

Use the competitors' successful cases to diagnose complementary strengths at equal individual budgets. Track case recall and event precision at 50 alerts per day, pooled average precision, per-relation performance, and computational cost. The M1 selection criterion governs model choice. Record the search budget, all evaluated settings, checkpoint selection, and why the chosen combination earned the next test.

## Verify and freeze

Verify history cutoffs, fitting data isolation, matched R inputs and training settings, checkpoint replay, and shared evaluator coverage. Record the precise architecture, feature and loss definitions, settings, commands, and checks once selected. Freeze the finalist, paired R variants, and competitor configurations together with the benchmark protocol. The freeze identifies data and checkpoint versions as well as metrics and rerun rules. Implementation, independent reproduction, and freeze approval are pending. [M4 report](04-Benchmarking-and-Paper.md)

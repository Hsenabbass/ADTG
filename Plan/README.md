# ADTG research plan

Updated December 4, 2026. Both M3 benchmarks are complete. The current work is the Research Paper Draft and review of the evidence package. The [project walkthrough](../docs/Research-Walkthrough.md) explains what we retained and why. The [M3 benchmark report](../docs/milestones/03-Benchmarking-and-Paper.md) records the executed evaluation and results.

| Work retained for the paper | Record |
| --- | --- |
| Final detector and features | [Isolation Graph](../docs/exploration/02-2-Self-Supervised-Training.md) with [fixed structural, temporal, and contextual history](../docs/exploration/02-1-Preprocessing.md). |
| Paired training experiment | [Matched R-on and R-off comparison](../docs/benchmarking/03-1-Cross-Relation-Benchmark.md) for Poštuvan’s TGN, GraphMixer, and DyGFormer. |
| Competitive experiment | [Isolation Graph versus five baselines](../docs/benchmarking/03-2-Model-Benchmark.md) on CERT, ATLAS, and SPEDIA. |

| Milestone | Plan | Status |
| --- | --- | --- |
| M1 | [Competitor reproduction and R](Milestones/01-Competitor-Reproduction.md) | Closed. Development reference and course backup accepted. |
| M2 | [Component exploration](Milestones/02-Component-Exploration.md) | Closed. Preprocessing, training and validator experiments completed. |
| M3 | [Benchmark and paper](Milestones/03-Benchmarking-and-Paper.md) | Open. Both benchmark issues closed and presentation delivered. [Deliverables preparation](../docs/benchmarking/03-3-Results-and-Paper.md) is underway. |

Use strictly earlier observations, record prior exposure, and compare on the same rows and alert budget. R refers to the cross-relation training intervention. For Isolation Graph it adds prediction questions about hidden other-relation history. Preserve both a matched R comparison and a competitive model comparison. Both M3 benchmarks use CERT, ATLAS and SPEDIA. AUROC is primary, with budgeted metrics at up to 100 alerts per source day per dataset. [Final benchmark plan](../docs/benchmarking/03-2-Model-Benchmark.md)

Keep annotations separate from scoring, and store run artifacts and per-event evidence locally. Use the [past experiments](../docs/past-experiments/README.md) only for optional review or publication context.

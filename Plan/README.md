# ADTG research plan

Updated December 4, 2026. The two candidate entries are Original tuned IG and Tuned IG + fixed preprocessing. They identify the original run and its exact reproduction. Both use fixed history, cross-relation training and the IG score alone. The M2 report records the candidate configurations, per-dataset results and mean AUROC. [Candidate comparison](../docs/milestones/02-Component-Exploration.md#latest-native-sample-results)

| Role | Active work |
| --- | --- |
| Main model | [Isolation Graph](../docs/exploration/02-2-Self-Supervised-Training.md), with a matched cross-relation check where available |
| References | MIDAS-R, Isolation Forest, GraphMixer and DyGFormer. [M1 report and course backup](../docs/milestones/01-Competitor-Reproduction.md) |
| Preprocessing | [Fixed structural, temporal and context history](../docs/exploration/02-1-Preprocessing.md), including the fixed-history TGN comparison |
| Experiments | [Standard and fixed-history TGN, neighbor and Chow–Liu variants, and IG combinations](../docs/past-experiments/README.md) |

| Milestone | Plan | Status |
| --- | --- | --- |
| M1 | [Competitor reproduction and R](Milestones/01-Competitor-Reproduction.md) | Closed. Development reference and course backup accepted. |
| M2 | [Component exploration](Milestones/02-Component-Exploration.md) | Closed. Preprocessing, training and validator experiments completed. |
| M3 | [Benchmark and paper](Milestones/03-Benchmarking-and-Paper.md) | Open. Both benchmark issues closed and presentation delivered. [Deliverables preparation](../docs/benchmarking/03-3-Results-and-Paper.md) is underway. |

Use strictly earlier observations, record prior exposure, and compare on the same rows and alert budget. R refers to the cross-relation training intervention. For Isolation Graph it adds prediction questions about hidden other-relation history. Preserve both a matched R comparison and a competitive model comparison. Both M3 benchmarks use CERT, ATLAS and SPEDIA. AUROC is primary, with budgeted metrics at up to 100 alerts per source day per dataset. [Final benchmark plan](../docs/benchmarking/03-2-Model-Benchmark.md)

Keep annotations separate from scoring, and store run artifacts and per-event evidence locally. Use the [past experiments](../docs/past-experiments/README.md) only for optional review or publication context.

# ADTG research plan

Updated December 4, 2026. Isolation Graph is the lead model. The paired native-sample comparison of fixed preprocessing, standalone 32-neighbor and anchored N-only is complete. The full Chow–Liu comparison and final model freeze remain open. [Latest results and next checks](../docs/milestones/03-Model-Development.md)

| Role | Active work |
| --- | --- |
| Main model | [Isolation Graph](../docs/exploration/02-2-Self-Supervised-Training.md), with a matched cross-relation check where available |
| References | MIDAS-R, Isolation Forest, GraphMixer, DyGFormer, and standard ADTG TGN with R on and off. [M1 report and course backup](../docs/milestones/01-Competitor-Reproduction.md) |
| Preprocessing | [Fixed structural, temporal and context history](../docs/exploration/02-1-Preprocessing.md), including the fixed-history TGN comparison |
| Validators | [Standalone 32-neighbor and Chow–Liu graph](../docs/exploration/02-3-Validator.md) |

| Milestone | Plan | Status |
| --- | --- | --- |
| M1 | [Competitor reproduction and R](Milestones/01-Competitor-Reproduction.md) | Development reference and course backup available |
| M2 | [Component exploration](Milestones/02-Component-Exploration.md) | Active component scope set |
| M3 | [Model development](Milestones/03-Model-Development.md) | Paired neighbor comparison complete. Full graph comparison and freeze pending. |
| M4 | [Benchmark and paper](Milestones/04-Benchmarking-and-Paper.md) | Follows the model and benchmark freeze |

Use strictly earlier observations, record prior exposure, and compare on the same rows and alert budget. R refers to the cross-relation training intervention. For Isolation Graph it adds prediction questions about hidden other-relation history. Preserve both a matched R comparison and a competitive model comparison. CERT uses case recall at 50 alerts per source day as the primary operational metric. [Final benchmark plan](../docs/benchmarking/04-2-Model-Benchmark.md)

Keep annotations separate from scoring, and store run artifacts and per-event evidence locally. Use the [past experiments](../docs/past-experiments/README.md) only for optional review or publication context.

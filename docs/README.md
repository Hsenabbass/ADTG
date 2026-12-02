# ADTG research records

## Milestones

Use the [research plan](../Plan/README.md) for status, sequence, and acceptance checks. The reports and issue records hold the methods and evidence.

| Milestone report | Issue records |
| --- | --- |
| [M1 — Competitor reproduction and R hypothesis](milestones/01-Competitor-Reproduction.md) | — |
| [M2 — Component exploration](milestones/02-Component-Exploration.md) | [Preprocessing](exploration/02-1-Preprocessing.md) · [Self-supervised training](exploration/02-2-Self-Supervised-Training.md) · [Validator](exploration/02-3-Validator.md) |
| [M3 — Model development and refinement](milestones/03-Model-Development.md) | — |
| [M4 — Benchmarking and paper](milestones/04-Benchmarking-and-Paper.md) | [Cross-relation benchmark](benchmarking/04-1-Cross-Relation-Benchmark.md) · [Final model benchmark](benchmarking/04-2-Model-Benchmark.md) · [Results and paper](benchmarking/04-3-Results-and-Paper.md) |

## Current experiment

The current CERT r5.2 comparison trains and validates on observed file, logon, and device events. The default review budget is 50 alerts per day across the three relations. The report also records results at 25 and 100 alerts per day on the same split. [Three-relation comparison](Three-Relation-Study.md#validation-results)

| Experiment | Training objective |
| --- | --- |
| Isolation Forest | Fit random isolation trees to observed event features without labels. |
| R-off TGN | Distinguish genuine events from endpoint or mark substitutions. |
| R-on TGN | Use the R-off objective and learn to detect replacements of other-relation history. |

The [research prospectus](../Research%20Prospectus/paper.pdf) gives the research question and roadmap. The [reading library](../Reading%20Library/README.md) indexes the source papers.

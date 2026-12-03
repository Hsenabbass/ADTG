# ADTG research records

## Milestones

Use the [research plan](../Plan/README.md) for status, sequence, and acceptance checks. The reports and issue records hold the methods and evidence.

| Milestone report | Issue records |
| --- | --- |
| [M1 — Competitor reproduction and R hypothesis](milestones/01-Competitor-Reproduction.md) | [Crossed-history R and TGN memory comparison](01-1-Crossed-History.md) |
| [M2 — Component exploration](milestones/02-Component-Exploration.md) | [Preprocessing](exploration/02-1-Preprocessing.md) · [Self-supervised training](exploration/02-2-Self-Supervised-Training.md) · [Validator](exploration/02-3-Validator.md) |
| [M3 — Model development and refinement](milestones/03-Model-Development.md) | — |
| [M4 — Benchmarking and paper](milestones/04-Benchmarking-and-Paper.md) | [Cross-relation benchmark](benchmarking/04-1-Cross-Relation-Benchmark.md) · [Final model benchmark](benchmarking/04-2-Model-Benchmark.md) · [Results and paper](benchmarking/04-3-Results-and-Paper.md) |

## Current development comparisons

M1 compares MIDAS-R, Isolation Forest, GraphMixer, DyGFormer, and ADTG TGN. The CERT folds report event ranking and case recall at 50 alerts per day. SPEDIA reports full-test and seen-agent AUROC. THEIA reports event ranking and labeled event hits. ATLAS reports node ranking and scenarios found from event alerts. [CERT results](milestones/01-Competitor-Reproduction.md#cert-results) · [SPEDIA results](milestones/01-Competitor-Reproduction.md#spedia-results) · [THEIA results](milestones/01-Competitor-Reproduction.md#theia-results) · [ATLAS results](milestones/01-Competitor-Reproduction.md#atlasv2-edr-results)

The earlier CERT study records the ADTG TGN and Isolation Forest results at 25, 50, and 100 alerts per day on its separate three-relation split. [Three-relation study](Three-Relation-Study.md#validation-results)

The [research prospectus](../Research%20Prospectus/paper.pdf) gives the research question and roadmap. The [reading library](../Reading%20Library/README.md) indexes the source papers.

# M2 — Component exploration

M2 explored which evidence, training objectives and review policies could address the failures observed in M1. The [M3 shortlist](../../docs/milestones/02-Component-Exploration.md#m3-shortlist) records the decisions for all three issues and the reasons for dropping candidates.

| Issue | Selected handoff |
| --- | --- |
| [2.1 — Preprocessing](../../docs/exploration/02-1-Preprocessing.md) | Fixed structural, temporal and context history. Automatic window selection and graph-based peer groups are later candidates. |
| [2.2 — Self-supervised training](../../docs/exploration/02-2-Self-Supervised-Training.md#m3-training-handoff) | Use default TGN R as the reference, paired R for case reach and anchored conditional R for event yield. Isolation Graph has single-seed CERT results and awaits replication. |
| [2.3 — Validator](../../docs/exploration/02-3-Validator.md#m3-handoff) | Standalone 32-neighbor validator as the CERT default and baseline for new datasets. |

An issue is ready for review when it explains what each retained idea could improve, what evidence supports it, and which uncertainty remains. The milestone ends when the project owner accepts the shortlist for M3.

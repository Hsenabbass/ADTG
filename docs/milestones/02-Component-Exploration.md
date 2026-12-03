# M2 — Component exploration

Updated December 2, 2026. Planned after M1. This milestone evaluates ideas for the representation of history, the self-supervised objective, and the combination of evidence at scoring time. The deliverable is a short list of mechanisms with credible reasons to try them in M3. [Execution plan](../../Plan/Milestones/02-Component-Exploration.md) · [M1 report](01-Competitor-Reproduction.md)

| Issue | Question |
| --- | --- |
| [2.1 — Preprocessing](../exploration/02-1-Preprocessing.md) | Use structural, temporal and context history by default. Compare automatic windows and graph-based peer groups later. |
| [2.2 — Self-supervised training](../exploration/02-2-Self-Supervised-Training.md) | Default TGN R, paired R for case reach, anchored conditional R for event yield, and Isolation Graph as a proposal. |
| [2.3 — Validator](../exploration/02-3-Validator.md#m3-handoff) | Standalone 32-neighbor validator as the CERT default and baseline for new datasets. |

Use a controlled example, a formal argument, or a bounded experiment when it can answer the question. Explain the information a candidate needs, when it helps, and what it costs. Document inconclusive and negative findings alongside useful ones. M3 receives candidates tied to specific M1 failures, the controls that distinguish their effects, and any design assumptions that still need testing.

Independent review is pending. Candidate specifications and verification evidence will live in the issue records.

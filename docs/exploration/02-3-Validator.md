# 2.3 — Validator

Updated December 2, 2026. Planned. Contributor and reviewer assignments are pending. Ask how a detector should combine available evidence into an anomaly priority. The validator is the model's evidence-combination stage. Chronological validation measures the priorities it produces. [M2 report](../milestones/02-Component-Exploration.md) · [Prospectus](../../Research%20Prospectus/paper.pdf)

## Scope and method

Define a common input for each piece of evidence, including its scope, reference, availability, confidence or support where defined, and earliest usable time. Consider an additive score, a flat learned combiner, and a graph or another dependency model. In the validator graph, nodes represent evidence questions and edges represent dependencies to test. For example, novelty and component crossing may describe the same unusual pairing. A combiner should be able to account for the overlap if the evidence supports it.

Use the same evidence, scoring rows, decision deadline, and review budget across the compared validators. If a delayed review is explored, give its comparison arms the same later observations and report the effect of the later deadline separately. Define behavior when evidence is missing or duplicated.

## Evidence and completion

Probe whether a validator can handle redundant and complementary inputs. Measure the effect on rankings, case coverage, and per-relation queue allocation when a development comparison is warranted. Record evidence support, computational cost, and any reliance on data-specific definitions.

Hand M3 the smallest set of justified validator candidates and their corresponding simple controls. Design selection, implementation, and review are pending.

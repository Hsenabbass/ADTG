# 2.1 — Preprocessing

Updated December 2, 2026. Planned. Contributor and reviewer assignments are pending. Ask whether graph representations expose useful evidence that a detector can read at the scoring deadline. Start from the data contract and failure cases identified in M1. [M2 report](../milestones/02-Component-Exploration.md)

## Scope and method

Consider causal counts, endpoint and pair histories, graph projections, and structural groups or identities. Apply the same construction principle to compatible endpoint roles and relations. Record any type-specific fields and how the method handles an absent history, a new node, or a schema that lacks those fields.

For each candidate, specify the observed input, cutoff, state or index, output, update and lookup costs, and any approximation. For a group or structural identity, explain how it is learned or updated and how the scorer could use it for comparison, retrieval, or ranking. Describe where the chosen history representation loses information.

## Evidence and completion

Use a controlled example, derivation, or bounded experiment to test the claimed benefit. When evaluating a representation, share the scoring rows, deadline, and scorer across arms where the design permits. Check earlier-only access and tied timestamps. Measure feature availability by relation and identify the cases or behaviors the candidate can distinguish. Record exact settings and artifact references for any run.

Hand M3 the representations worth combining, the evidence for that judgment, and their cost and failure modes. Candidate selection, implementation, and review are pending.

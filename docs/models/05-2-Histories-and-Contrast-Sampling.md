# 5.2 — Causal histories and contrast sampling

**Milestone:** [M5 plan](../../Plan/Milestones/05-Model-Development.md) · [Main report](../milestones/05-Model-Development.md)

**Status:** Planned — implementation and experiments not started.

**Updated:** 9 November 2026

**Contributors:** Codex (planning); assignments outside this request.

**Review:** Implementation review and acceptance have not occurred.

**GitHub:** [#32](https://github.com/Hsenabbass/ADTG/issues/32) — open, planned work.

**Depends on:** [5.1](05-1-Design-and-Development-Contract.md).

**Current planning, 9 November:** the owner approved the [design in Gate E](05-1-Design-and-Development-Contract.md#gate-e-approved). The owner approved the [Gate F preflight](05-1-Design-and-Development-Contract.md#gate-f-approved). Later run limits await measurements.

## Goal and inputs

Build faithful strictly earlier history and valid training contrasts using canonical development tables/manifests. Follow [M3](../protocol/03-2-Evaluation-and-Comparisons.md). Histories of the same and other relation must remain separately replaceable through the complete input path, not merely the donor list.

## Planned work

- [ ] Define history/donor eligibility as sets conditioned on scoring time and permitted information, with pseudocode and invariants. Give conditional arguments for chronology, replacement isolation and exclusion of synthetic examples from observed state; distinguish these arguments from code checks.
- [ ] Specify each sampling distribution's support, conditioning, normalization and randomness, including rejection, bounded retries, remapping and fallback. Justify claimed validity/termination under stated assumptions; approximate volume matching does not imply equal donor distributions or difficulty.

- [ ] Build bounded chronological retrieval by the chosen user/computer/pair scopes; preserve node types, relations/actions, order and new-node behavior.
- [ ] All equal-time targets read one unchanged earlier state. Commit observed events after the group; match single-group and multi-group execution.
- [ ] Define empty representations/masks and distinguish no observed history from excluded history. No fixed anomaly penalty or dropped score for missing context.
- [ ] Use Gate E’s enabled S/T/C contrast families, one valid alteration per family where available. Record zero-contrast targets as ineligible for the paired loss and retain them in replay and scoring.
- [ ] Rebuild endpoint-dependent contexts/features after endpoint changes and action-derived fields after action changes. An enabled time contrast uses an earlier observed training timestamp and reconstructs the features and histories from its own strict prefix.
- [ ] Construct same/other-history donors from eligible warmup/training observations strictly before each training target, using entities already available then. Preserve temporal order, consistent entity remapping and written availability/approximate-volume matching tolerances.
- [ ] Replace all attributable context paths: embeddings, elapsed/count summaries, retention/availability masks and caches. Preserve the target's source attributes and non-replaced context; disclose any unavoidable coupling.
- [ ] Define a reproducible common auxiliary-eligible target population and matching/random-stream policy for proposed, same-relation and shuffled controls. No valid cross donor means zero cross loss with counts, while event training/scoring continues.
- [ ] Expose seeded causal reassignment for shuffled training and inference diagnostics. Evaluation diagnostics can use earlier replayed observed history, never future history or labels.
- [ ] Log model-specific observed/retained availability, donor eligibility, original/replacement volume, acceptance/retry/failure reasons and common eligibility by relation. Canonical masks alone do not measure donor eligibility. Expose these counts for Gate F’s label-free donor preflight and cost profile.

## Verification and acceptance

Implement direct-history fixture oracles with simultaneous/new events, empty contexts, expired windows and donor shortages. Compare every corruption's reconstructed fields/history to the oracle. Perturb future records and verify earlier retrieval/sampling does not change. Snapshot state to check synthetic examples never update it; universal claims require their stated invariant/correctness argument as well.

Check the unchanged branch through the whole model, including features/caches. Cached representations must match checkpoint, preprocessing and eligible history.

**Done when:** retrieval and replacement match independent calculations; eligibility and finite sampling are reproducible; all targets remain scoreable; no labels, later entities/events or validation/test records construct training contrasts.

**Handoff:** retrieval/sampler API, configuration, fixtures and eligibility diagnostics for 5.3–5.5. Record actual paths, commands, counts and tests here when implemented. No implementation results exist yet.

## Superseded handoff and current dependency

The numerical handoff below is historical. See the current [5.1 design and preflight](05-1-Design-and-Development-Contract.md).

<details>
<summary>Historical 7 November candidate — not the current contract</summary>


Implement [5.1 history and contrast specifications](https://github.com/Hsenabbass/ADTG/blob/69d62aa3cfac5331a0df6cf1b45b812aabef4695/docs/models/05-1-Design-and-Development-Contract.md): disjoint 24h channels with K = 32, inclusive 1h/24h counts, all-prefix elapsed/masks, whole-slot replacement, one event contrast with action fallback, and bounded 16-anchor donor proposals. Common auxiliary eligibility requires two distinct other donors and one same donor. Develop D1–D3/D7 against independent fixture oracles; any departure needs a prospective design/budget amendment.

</details>

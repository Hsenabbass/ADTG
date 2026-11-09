# 5.4 — Cross-relation objective and matched controls

**Milestone:** [M5 plan](../../Plan/Milestones/05-Model-Development.md) · [Main report](../milestones/05-Model-Development.md)

**Status:** Planned — implementation and experiments not started.

**Updated:** 9 November 2026

**Contributors:** Codex (planning); assignments outside this request.

**Review:** Implementation review and acceptance have not occurred.

**GitHub:** [#34](https://github.com/Hsenabbass/ADTG/issues/34) — open, planned work.

**Depends on:** [5.2](05-2-Histories-and-Contrast-Sampling.md) + [5.3](05-3-Reference-Training-and-Checkpoints.md).

**Current planning, 9 November:** the owner approved the [design in Gate E](05-1-Design-and-Development-Contract.md#gate-e-approved). The owner approved the [Gate F preflight](05-1-Design-and-Development-Contract.md#gate-f-approved). Later run limits await measurements.

## Goal and variants

Isolate explicit cross-relation learning from extra auxiliary training or easier contrasts. Follow [M3's exact objectives/controls](../protocol/03-2-Evaluation-and-Comparisons.md).

| Variant | Training | Ordinary evaluation |
|---|---|---|
| Reference | Event loss only, lambda = 0, both histories. | Original histories; common scalar head. |
| Proposed | Event plus cross-relation loss with E’s starting auxiliary weight of 0.5. | Same original inputs and score. |
| Same-relation auxiliary | Substitute same-relation history in the auxiliary task. | Same original inputs and score. |
| Shuffled-training | Consistently disrupt other-history alignment causally during training. | Original observed histories. |
| Inference disruption | Reuse a trained proposed checkpoint; no extra fit. | Seeded replacement of only other-history inputs, reported separately. |

## Planned work

- [ ] Derive the cross/same-relation auxiliary objectives from M3, with eligibility-conditioned averaging and repeated observed terms. Specify every stochastic component and the lambda = 0 reduction to the reference, distinguishing mathematical equivalence from floating-point/random-stream checks.
- [ ] Write substitution/shuffling pseudocode and conditional arguments for preserved target/non-replaced inputs and observed state. State precisely what matching controls and what it leaves uncontrolled; successful matching alone does not prove learned dependence or causation.

- [ ] Implement cross loss with its observed positive term and mean over valid replacements, averaged over auxiliary-eligible targets. No eligible targets gives zero auxiliary loss and explicit counts; event training continues.
- [ ] Share architecture/capacity, features, eligible histories, initialization policy, scalar head, event targets and event-corruption policy.
- [ ] Use common auxiliary targets supported by both history samplers for direct proposed/control comparisons. Match auxiliary weight, repeated positive term, contrast counts, optimizer steps and tuning opportunity.
- [ ] Match shuffled-training auxiliary eligibility/loss structure to the proposed run. Reassign other history wherever it enters training, including event-loss paths. Use the F donor preflight and record coverage by seed and path. Any unavailable required nonempty path invalidates the full shuffled comparison under E.
- [ ] Preserve actual observed updates; donors never edit persistent state. Restore original history at ordinary evaluation of the shuffled model.
- [ ] Separate and record random streams for initialization, event contrasts, donors and diagnostics. Sampling failures cannot silently alter variant training populations or steps.
- [ ] Record donor availability/volume, acceptance and contrast difficulty. Equal contrast counts do not establish equal difficulty.
- [ ] Implement fixed seeded causal inference disruption; preserve original primary predictions and save diagnostic score/detection changes separately.
- [ ] Keep broader-eligibility proposed runs optional, separately budgeted/labelled, and additional to the common-eligibility comparison.

## Verification and acceptance

Hand-check event/cross/auxiliary terms, normalization and gradients. Under matched random streams, lambda = 0 must follow reference behavior. Audit parameter counts, fields, eligibility and actual optimization steps. Check unchanged target/context/state before and after replacements.

Use a fixture with multiple other-context input paths to test shuffled consistency. Verify original evaluation histories and repeatable state-preserving inference disruption.

**Done when:** all four trained variants and the diagnostic run through shared interfaces; capacity/loss/input/eligibility/randomness matching is checked; donor failures/difficulty are visible; original and diagnostic predictions stay distinct.

**Handoff:** model configurations, matching audit and variants for 5.5/5.6. No experiment, detection gain, novelty or causal explanation is claimed yet.

## Superseded handoff and current dependency

The numerical handoff below is historical. See the current [5.1 design and preflight](05-1-Design-and-Development-Contract.md).

<details>
<summary>Historical 7 November candidate — not the current contract</summary>


Use [5.1's initial contrast/control contract](https://github.com/Hsenabbass/ADTG/blob/69d62aa3cfac5331a0df6cf1b45b812aabef4695/docs/models/05-1-Design-and-Development-Contract.md): λ = 0.5, one auxiliary negative, common targets with two other-history donors plus one same-history donor. Shuffled training uses distinct donors for its auxiliary positive/negative and disrupts other-history throughout event-loss paths, including corrupted endpoints. Missing donor exceptions are counted. Verify D2/D4; keep ordinary evaluation histories genuine.

</details>

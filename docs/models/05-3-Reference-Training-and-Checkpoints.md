# 5.3 — Reference model, training and checkpoints

**Milestone:** [M5 plan](../../Plan/Milestones/05-Model-Development.md) · [Main report](../milestones/05-Model-Development.md)

**Status:** Planned — implementation and experiments not started.

**Updated:** 9 November 2026

**Contributors:** Codex (planning); assignments outside this request.

**Review:** Implementation review and acceptance have not occurred.

**GitHub:** [#33](https://github.com/Hsenabbass/ADTG/issues/33) — open, planned work.

**Depends on:** [5.1](05-1-Design-and-Development-Contract.md); [5.2](05-2-Histories-and-Contrast-Sampling.md) for integration.

**Current planning, 9 November:** the owner approved the [design in Gate E](05-1-Design-and-Development-Contract.md#gate-e-approved). The owner approved the [Gate F preflight](05-1-Design-and-Development-Contract.md#gate-f-approved). Later run limits await measurements.

## Goal

Build the learned reference first. It receives both relation histories and all matched inputs, with lambda = 0. A reference deprived of other-relation information would not test the approved hypothesis.

## Planned work

- [ ] Specify training, score/update and frozen replay in pseudocode with preconditions, state transitions and invariants. Develop conditional arguments for causal access, parameter/preprocessing preservation during evaluation and equivalent reset/replay; state numerical/determinism limits separately.
- [ ] Derive the implemented event loss and gradients from M3's expression, including valid-contrast normalization, zero-eligibility cases and numerical stabilization. State the contrast-task probability interpretation and assumptions; neither a sigmoid nor decreasing loss establishes calibration or global optimization convergence.

- [ ] Implement the encoder, separate contexts, common fusion and scalar head behind M3's lifecycle; return s = 1 - p for every action, with complete score/failure records.
- [ ] Implement M3's event loss, including observed term, mean over valid event contrasts and averaging over eligible targets. Check any numerically stable equivalent against the written formula.
- [ ] Fit preprocessing/parameters only on training targets. Warmup builds history; labels and generated examples never update observed state.
- [ ] Reset state and replay warmup each epoch. Form every timestamp group's scores/losses before observed updates and optimize only after those scores exist. Use E’s whole-group update blocks and separate task gradient sums. Use the same model path for the CPU and Mac GPU preflight, with disposable weights and training-only inputs. Set epochs and validation exposure after measurement.
- [ ] Add external checkpoint selection: evaluate each candidate in a separate frozen instance/evaluation mode, reset, replay warmup + training without optimization, then score validation via the existing evaluator. Return aggregate metrics only and preserve the training controller's state/mode.
- [ ] Use a fixed schedule on the zero-positive pilot. Full-validation AP guides only predeclared development decisions, with every evaluated checkpoint logged. No refit on validation or real-test access.
- [ ] Save weights, configuration, preprocessing, seeds and code/data/manifest identities; evaluation cannot depend on polluted end-of-training memory. If training resume is supported, separately save/verify optimizer and random state; otherwise require clean restarts.
- [ ] Add a neural development entry point reusing M4 loaders, guards, evaluator and artifacts while preserving its fixed classical entry point/results.
- [ ] Record actual optimization/epoch, warmup/replay, checkpoint evaluation, inference, total development and I/O costs, precision/device and RAM/GPU peaks. Do not inherit one-epoch/float64 assumptions from the classical wrapper.
- [ ] Preserve failed/nonfinite/incomplete targets and timeout causes. Charge elapsed work and any launched full-validation evaluation to the declared budget. Use clean restarts only within the repair rules.

## Verification and acceptance

Hand-check event loss/gradients; demonstrate parameter updates and learning on a controlled learnable fixture. Verify both context branches reach the head. Artificial contrast accuracy is not observed-event detection quality.

Check epoch resets, fixed parameters/preprocessing during replay, validation isolation and fresh-process reload. Compare restored predictions/metrics using documented tolerances. Reject mixed full/pilot preprocessing and double transformations.

**Done when:** the reference uses the proposed model's planned information/capacity; training/checkpoint replay follows M3; all targets get finite scores or explicit invalid-run records; restoration and actual resource metadata are checked. Favorable CERT metrics are not required.

**Handoff:** reference adapter, trainer/controller, checkpoint format and artifact/resource support for 5.4/5.6. Record actual runtime, commands and measured checks here later; none is claimed now.

## Superseded handoff and current dependency

The numerical handoff below is historical. See the current [5.1 design and preflight](05-1-Design-and-Development-Contract.md).

<details>
<summary>Historical 7 November candidate — not the current contract</summary>


Use [5.1's delivered contract](https://github.com/Hsenabbass/ADTG/blob/69d62aa3cfac5331a0df6cf1b45b812aabef4695/docs/models/05-1-Design-and-Development-Contract.md): 32-dimensional stateless attention, shared 254 → 64 → 1 head, AdamW 0.001, two epochs and one step per timestamp group. Build the isolated pinned runtime and verify import/autograd before trials. Implement D1/D3/D5 checks, complete-group microbatching and the declared checkpoint/exposure/resource limits; no model implementation is claimed here.

</details>

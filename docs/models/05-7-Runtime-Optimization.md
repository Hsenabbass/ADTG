# 5.7 — Runtime optimization

**Updated** 14 November 2026

**Status** Planned in M5.

**Contributor** Codex (planning)

[GitHub issue #41](https://github.com/Hsenabbass/ADTG/issues/41) · [M5 plan](../../Plan/Milestones/05-Model-Development.md) · [M5 report](../milestones/05-Model-Development.md) · [5.6 measurements](05-6-Pilots-and-M6-Handoff.md#cpu-and-mac-gpu-results)

## Goal

Make the existing model faster to train and score. Use the Gate F timings as the baseline, verify that each speedup preserves the comparison, and pass measured costs to 5.6 for the M6 handoff.

## Work in order

1. **Start with history retrieval.** The current older-history selection can scan a long prefix to retain a small number of records. Try indexed selection and bounded reuse of repeated history queries or feature construction. Check results against the current scan before timing. [History retrieval](../../src/models/history.py)
2. **Batch model calls within existing optimizer blocks.** Construct examples in chronological order and commit only complete groups of genuine observations. Batch the resulting inputs while weights are fixed. Preserve each objective's eligible-target denominator and the original update boundaries. [Training loop](../../src/models/reference_training.py)
3. **Measure training and scoring separately.** Repeat the matched Gate F windows on the same local device and settings. Measure history preparation, model work, replay, wall time and peak memory. After those checks, use a proposed 10K-target, one-epoch mechanics run and a 10K-target frozen scoring pass to estimate end-to-end costs. Declare the population and resource limit before running. Keep all earlier observed events available to replay. [Preflight recipe](05-6-Pilots-and-M6-Handoff.md#what-the-preflight-measures)

## Equivalence and exit evidence

For the same input and seed, require the same retained histories, visible inputs, contrast and donor decisions, coverage counts and optimizer boundaries. Check losses, gradients, updates and restored scores within declared numerical tolerances. A lookup can be reused only when its keys capture the inputs that determine the result, including the relevant cutoff and history configuration. Batching changes how computations are grouped. The block update still uses the same inputs and fixed parameters, with each loss normalized over its own eligible targets. Test exact discrete agreement and numerical agreement separately.

Record before/after timings, memory, failed attempts, equivalence checks and remaining bottlenecks. Send that evidence to [5.6](05-6-Pilots-and-M6-Handoff.md) for the readiness decision. If a speedup changes retained evidence, donor sampling, the encoder or the training schedule, record it as a candidate for validation in [6.2](../evaluation/06-2-Validation-Tuning-and-Selection.md). The 5.7 timing work uses fixed settings and makes no quality-selection decisions.

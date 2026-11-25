# 5.4 — Cross-relation objective and coverage

[Issue #34](https://github.com/Hsenabbass/ADTG/issues/34) · [M5 plan](../../Plan/Milestones/05-Model-Development.md) · [Main M5 report](../milestones/05-Model-Development.md)

**Updated:** 26 November 2026. **Status:** Locally verified. The project owner accepted 5.4 and closed #34 on 25 November 2026. **Contributor:** Codex. **Reviewer:** Project owner.

**Goal.** Specify exactly what the cross-relation exercise changes, how accepted swaps contribute to the loss, and how coverage is measured. M6 owns the matched comparison with the exercise disabled. [Design contract](05-1-Design-and-Development-Contract.md)

## What R changes

Write the scorer input as $`(c,h_{\mathrm{own}},h_{\mathrm{other}})`$ in conceptual order, with current fields $c$ and one block per relation. An R example is $`(c,h_{\mathrm{own}},\widetilde h_{\mathrm{other}})`$, where the replacement is read at the original cutoff from an alternative pair observed earlier in warmup or training. A device event swaps its session block. A session event swaps its device block. The representation retains the same scope layout in either direction.

Match each of the three groups on occupancy and the full-prefix count bin $`\lfloor\log_2(1+n)\rfloor`$. Reject a replacement with identical visible inputs. For example, three and four prior pair records share a bin even if the latest record is six seconds old in one and four seconds old in the other. The test checks those unequal ages, exact equality of the untouched scorer segments, and genuine history at the next timestamp. [Sampler](../../src/models/one_hop.py) · [Scorer tests](../../tests/test_one_hop_cross_objective.py)

## How R changes training

Let $E$ contain the block's accepted event pairs and $`A\subseteq E`$ the pairs with an accepted R replacement. For each $`e\in A`$, use the [paired binary loss](05-3-Reference-Training-and-Checkpoints.md#how-learning-works) $`\ell(g_e,g_e^{\mathrm{swap}})`$. The genuine logit $g_e$ is shared with that event's S/T/C term. Average the R penalties over $A$ and multiply by the configured weight, 0.5 by default. Two event pairs and one R pair give denominators two and one. A failed swap leaves the event penalty intact. An empty $A$ contributes zero.

```text
for each original training target at the current timestamp:
    build the genuine input and try one authorized event alteration
    if the event alteration succeeds and the other history is populated:
        search for an earlier replacement at the target cutoff
    record the R outcome
    if the replacement is valid, stage it and audit the two other-history blocks
commit each timestamp group using its original observations
with fixed weights inside the optimizer block:
    use all eligible event pairs for the event mean
    use only accepted R pairs for the weighted R mean
    audit genuine-minus-swap logits before the weight update
    apply the combined gradient once after clipping
```

## What the report measures

The trainer writes `cross_audit` in `fit.json` for each completed epoch, broken down by target relation and chosen S/T/C family. It distinguishes empty context, absent support, search exhaustion and cap hits. Let $N$ be the number of targets, $N_E$ the number with an accepted event alteration, $N_C$ the number with that alteration and a populated other history, and $N_A$ the successful swaps. The reported fractions are

```math
\frac{N_A}{N},\qquad \frac{N_A}{N_E},\qquad \frac{N_A}{N_C}.
```

$N_C$ includes targets with zero alternate candidates. A zero denominator gives a null rate. The three rates describe the sampled targets under the recorded search policy.

For accepted swaps, the report compares original and replacement totals and retained counts for each group, and the time since the latest edge for populated groups. It records separate means, mean absolute differences, and how often the replacement value is higher or lower. For scored training pairs, it also records the mean genuine logit minus swapped logit and the count where the genuine logit is strictly higher. Those margins describe training pairs as the weights change during the epoch. A replay-only coverage check reports the sampling counts and group differences with no scored-pair margins. [Audit implementation](../../src/models/one_hop_audit.py) · [Trainer integration](../../src/models/one_hop_training.py)

## Correctness and limits

| Claim | Reasoning and verification |
|---|---|
| **5.4-C1 · Isolation** | Given a canonical prefix and a valid donor, the sampler replaces one block and writes no observed rows. The scorer transforms each group before joining the blocks. Tests check both directions and the next genuine replay state. Distinct blocks can have equal learned summaries. |
| **5.4-C2 · Eligibility** | By construction every accepted R pair also has an event pair. Tests cover a failed swap with an active event term and a target with neither term. The 5.3 gradient check verifies the separately normalized means. |
| **5.4-C3 · Accounting** | The populations are nested, with one R outcome per target. Fixtures check the counts and donor gaps, and the trainer records a logit margin only for a scored, accepted R pair. |

Matching controls occupancy and broad prefix volume. Retained length, precise volume, recency and actions can still differ. A positive training margin measures the response to these sampled swaps. The [balanced pairing test](05-5-Correctness-and-Dependency-Probes.md) controls the individual history distributions. The [CERT pilot](05-6-Pilots-and-M6-Handoff.md) measures coverage on a larger window. M6 will need both pieces of evidence when interpreting quality comparisons.

## Local evidence

The focused 5.2–5.4 suite had 24 passes. The full suite had 212 passes and two skips for Apple GPU access. A replay-only check reused the first 256 pilot training targets from [5.2](05-2-Histories-and-Contrast-Sampling.md#verification-and-handoff), with seed 42 and epoch 0. It read warmup and training observations only. All targets had a valid event alteration.

| Target relation | Targets | Empty other history | Reached search cap | Accepted R swaps |
|---|---:|---:|---:|---:|
| Session | 157 | 60 | 78 | 19 |
| Device | 99 | 0 | 57 | 42 |

Among accepted swaps with a populated exact-pair group, the average absolute gap between the two latest-record ages was about 30.3 hours for session targets and 28.0 hours for device targets. Those are properties of sampled replacements in one early window. The check used no model fit, scores or incident annotations.

```sh
python -B -m pytest -q -p no:cacheprovider tests/test_one_hop.py tests/test_one_hop_training.py tests/test_one_hop_cross_objective.py
python3 -B tools/check_docs.py --self-test
```

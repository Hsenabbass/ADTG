# M1.1 — Crossed-history R comparison

Updated December 4, 2026. Recommendation pending project-owner review. Use crossed-history R for the next matched GraphMixer, DyGFormer, and ADTG TGN comparison. Use the earlier native swap experiments to identify what each encoder exposes to R. The existing runs show inconsistent gains. The proposed TGN memory comparison will test whether relation-specific memory helps R learn a useful dependency. [M1 benchmark goal](milestones/01-Competitor-Reproduction.md#benchmark-goal-and-evidence-required)

## Why the encoder may matter

GraphMixer mixes a short window of recent interactions. DyGFormer uses a short history at each endpoint and recomputes neighbor co-occurrence from those sequences. Both can lose an earlier event when newer events fill their windows. ADTG TGN maintains a separate recurrent state for each relation at each endpoint. We hypothesize that this helps retain information such as a device event that is relevant to a later file event. Coverage, the training objective, the inherited encoder fit, and the scoring head could also affect the result. The fixed-encoder experiments establish how the tested setups behave and motivate testing these explanations. [Encoder shortlist and settings](milestones/01-Competitor-Reproduction.md#competitor-shortlist) · [CERT native swap evidence](milestones/01-Competitor-Reproduction.md#cert-swap-coverage-by-relation-pair)

| R implementation | What it tells us | Recommendation |
| --- | --- | --- |
| Native history swap | The strict CERT swap used logon as the replacement history for over 99.5% of accepted swaps in both encoders. In the October pilot, relaxing positions increased GraphMixer case reach from 1 to 4 of 9 and decreased DyGFormer case reach from 4 to 0. The relaxation changed the admitted donors as well as the history layout. The inherited CERT trainer also saturated the ordinary classification outputs. | Retain the strict and relaxed runs as diagnostics of visibility and swap sensitivity. Check DyGFormer's neighbor co-occurrence and GraphMixer's token order on the same eligible rows to isolate these effects. |
| Guarded reranking | The donor-based reranker and the genuine-history predictor both fell back to the saved R-off ranking in all eight encoder–dataset comparisons. These runs measure proposed score changes and evidence for activating them. | Keep the guarded runs as score-policy diagnostics. |
| Crossed-history training | Both arms learn a new scoring head from the same frozen embeddings and ordinary examples. The added R loss directly trains the score used to rank anomalies. On CERT, both R-on heads stayed close to chance on the crossed-pair diagnostic even though each reached 8 of 9 cases. | Use this implementation for the matched encoder comparison and the TGN memory test. |

The relaxed CERT results are in the ignored `runs/m1-relaxed-r-pilot-v1/results.json` and the guarded results are in `runs/m1-guarded-r-v1/comparison.json` and `runs/m1-predictive-r-v1/comparison.json`. [Native trainer limitation](milestones/01-Competitor-Reproduction.md#cert-results)

## Tested protocol

1. Freeze the archived R-off graph encoder and compute each observed event's endpoint embeddings once using the capped chronological sample. Fit both scoring heads from the same initialization with the same ordinary order and optimizer schedule. The ordinary contrast substitutes earlier observed focal marks and keeps the frozen endpoint embeddings and event clock. Both heads train the ordinary objective with raw compatibility logits.
2. Select a supported nonfocal relation at the exact endpoint pair when possible. Otherwise require earlier activity at both endpoints. Encode that relation's counts, recency, availability, and counts over four fixed windows. For auxiliary training, pair two events with the same focal marks, endpoint-type pattern where available, other relation, and coarse history support, volume, and recency. Require different endpoint pairs and different history features. Build both histories at the start of their common time bucket, using strictly earlier observations. The bucket is one hour on CERT and SPEDIA and five minutes on THEIA and ATLAS.
3. In the R-on arm, score the two genuine combinations and their two crossed combinations with the same head. The native embeddings stay fixed for all four scores. R uses weight 0.5 and divides each batch’s summed crossed loss by the ordinary batch size. Each arm runs eight epochs with seed 42 and ranks genuine evaluation observations by negative compatibility at the final checkpoint. Labels enter the anomaly evaluation after scores are saved. [Runner](../tools/run_m1_crossed_history.py)

Let $`x_A`$ and $`x_B`$ be the focal inputs, including the frozen embeddings, for events A and B. Let $`h_A`$ and $`h_B`$ be their earlier other-relation histories. The compatibility head $s(x,h)$ gives higher scores to more compatible pairs. The crossed margin $d$ is the total score of the genuine pairs minus the total score of the crossed pairs. The auxiliary loss $`L_R`$ penalizes a low margin.

```math
\begin{aligned}
d &= s(x_A,h_A) + s(x_B,h_B) \\
  &\quad - s(x_A,h_B) - s(x_B,h_A), \\
L_R &= \log(1 + \exp(-d)).
\end{aligned}
```

For example, if the genuine scores sum to 4 and the crossed scores sum to 1, the margin is 3 and the loss rewards that ordering. A contribution that depends only on the focal input or only on the history cancels from the margin because it appears once on each side. The same scoring head evaluates genuine input at arrival. The pairing diagnostic counts margins greater than zero, with ties contributing zero.

## Comparison populations

These four chronological samples reuse observations from previously examined benchmarks. The size includes warmup, fitting, validation where present, and evaluation. Pairs are eligible comparisons of histories, and their counts do not represent annotation counts.

| Dataset | Total events | Evaluation events | Fitting pairs | Evaluation pairs |
| --- | ---: | ---: | ---: | ---: |
| CERT r5.2 | 287,095 | 49,086 | 30,239 | 7,463 |
| SPEDIA v2 | 72,250 | 10,836 | 157 | 1 |
| THEIA E3 | 293,006 | 150,002 | 234 | 2,712 |
| ATLASv2 EDR | 294,588 | 167,583 | 7,846 | 7,798 |

CERT reuses the October validation week. SPEDIA reuses the pinned chronological release split. THEIA uses the first 150,002 events of the earlier test period. ATLAS uses a later slice of the earlier test period and covers four of the ten benchmark scenarios. The exact row boundaries, artifact hashes, and fitting counts are in the local contracts. Treat all four as development evidence. [Original populations](milestones/01-Competitor-Reproduction.md#development-benchmark-setup)

## What the pilot found

Area under the receiver operating characteristic curve (AUROC) summarizes event rankings on CERT, SPEDIA, and THEIA and incident-node rankings on ATLAS. The alert counts use 50 review slots per source day. ATLAS counts alerts that touch a labeled process.

| Dataset | Encoder | AUROC, R-off → R-on | Alert hits, R-off → R-on |
| --- | --- | ---: | ---: |
| CERT | GraphMixer | 90.32% → 90.12% | 32 → 31 |
| CERT | DyGFormer | 84.59% → 84.87% | 32 → 32 |
| SPEDIA | GraphMixer | 60.59% → 63.79% | 50 → 50 |
| SPEDIA | DyGFormer | 59.51% → 58.03% | 50 → 50 |
| THEIA | GraphMixer | 70.74% → 70.25% | 0 → 0 |
| THEIA | DyGFormer | 73.51% → 70.15% | 0 → 0 |
| ATLAS | GraphMixer | 91.56% → 90.17% | 11 → 10 |
| ATLAS | DyGFormer | 82.18% → 81.88% | 38 → 48 |

On CERT, R-on ranked the genuine pairing higher for 50.07% of GraphMixer pairs and 51.83% of DyGFormer pairs. R-off scored 49.18% and 51.83%, respectively. Every head reached 8 of 9 cases. The fresh R-off heads each found 32 events, compared with 0 for archived GraphMixer and 4 for archived DyGFormer on the same evaluation rows. That earlier comparison changed the scoring head and ordinary contrast design. The fresh R-off head is the control for the crossed loss.

On SPEDIA, GraphMixer's seen-agent AUROC increased from 45.45% to 48.33%. The single qualified test pair gives little evidence about the pairing mechanism. On ATLAS, DyGFormer found four labeled processes with R-on versus three with R-off, with the same two scenarios reached. THEIA produced zero alert hits in all four arms. These single-seed results establish where the tested configurations differed. They leave the effect of relation-specific memory open. The aggregate evidence is in the ignored `runs/m1-crossed-history-v1/comparison.json`.

## Recommended follow-up

1. **Audit what each encoder can use.** Before fitting, record how often the selected nonfocal relation exists in earlier history, appears in the encoder's visible window, and yields an eligible pair. Break down coverage by focal relation, context relation, and history support. Hold the eligible rows and donor pool fixed when varying GraphMixer token order or DyGFormer co-occurrence. An advantage concentrated where the graph encoder cannot see an earlier relation would support the history-retention explanation.
2. **Run the TGN memory ablation.** Fit shared-memory R-off, shared-memory R-on, relation-specific-memory R-off, and relation-specific-memory R-on. Keep the observed stream, typed inputs, scoring head, training examples, crossed pairs, checkpoint rule, and budget fixed. Match memory capacity as closely as practical and record residual differences. Compare the R-on minus R-off gain in each memory design on a common set of eligible rows. A larger gain with separate memory, alongside better genuine-pair ranking and case reach, supports the proposed mechanism. A gain only in pairing accuracy would show that the training task improved while leaving its alert value open.
3. **Test the finalized model on the common benchmark.** Freeze the comparator configurations, chronological evaluation rows, evidence cutoff, tuning allowance, seeds, metrics, and success criterion before examining the final scores. Report the final TGN's advantage over the strongest eligible comparator and its paired R effect. On CERT, use case recall at 50 alerts per source day and include gained and lost cases, event hits, and relation-level results. Use a documented held-forward period and record prior exposure, including earlier file-only results. [Benchmark goal](milestones/01-Competitor-Reproduction.md#benchmark-goal-and-evidence-required) · [Final benchmark plan](benchmarking/04-2-Model-Benchmark.md)

If shared and relation-specific memory give similar R gains on the common pairs, check the scorer or choice of contrasts as the next explanation. If the apparent gain occurs only because one variant admits more pairs, report that coverage advantage separately from the effect on matched pairs.

## Handoff and reproduction

The next contributor can start by verifying the split contracts and reproducing one frozen-encoder pair. Use the [M1 environment and pinned competitor sources](milestones/01-Competitor-Reproduction.md#development-benchmark-setup). This pilot's runner depends on the following local inputs, which Git ignores.

- The capped sample loader `runs/m1-fixed-preprocessing-comparison-v1/runner.py` and each dataset's `fixed/sample.json` under the same run directory.
- `runs/m1-canonical-results-v2/results.json` gives the CERT and SPEDIA encoder directories. Each required encoder directory holds `fit.json` and `checkpoint.pt`. For THEIA and ATLAS, use `contract.json` and each `graphmixer-off` and `dygformer-off` directory's `result.json` and selected `epoch-*.pt` checkpoint in the [original run directories](milestones/01-Competitor-Reproduction.md#verification-and-handoff). Use `runs/m1-guarded-r-v1/comparison.json` for the already measured archived R-off comparison.
- The prepared observations and separate evaluation labels used by the original benchmark. Raw CERT identifiers, answer keys, and per-event evidence stay in authorized local storage.

Make the source and run inputs available on the other machine through the project's authorized workspace or regenerate them there. The pilot entry point and its helper can be reviewed in the workspace. [Crossed-history runner](../tools/run_m1_crossed_history.py) · [Shared helper](../tools/run_m1_guarded_r.py)

From the repository root, create a new output parent and run one dataset. The command fits both graph encoders' scoring-head pairs. Substitute `spedia`, `theia`, or `atlas` for `cert` to check the other samples and give each a fresh output path.

```sh
mkdir -p runs/m1-crossed-history-review
PYTHONPATH=tools local_outputs/m1-competitors/.venv-smoke/bin/python -B \
  tools/run_m1_crossed_history.py cert --output runs/m1-crossed-history-review/cert
```

The recorded run checked the sample, matched head initialization and schedules, checkpoint score replay, and aggregate score hashes. Independent reproduction, the TGN memory experiment, and project-owner review remain pending.

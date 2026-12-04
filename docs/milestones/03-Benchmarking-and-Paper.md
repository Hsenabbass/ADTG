# M3 benchmark report

Updated December 4, 2026. Isolation Graph had the highest mean ranking performance on the three evaluated windows. Adding explicit cross-relation training helped in some model and dataset combinations and harmed others. At a fixed alert budget, a simpler baseline could reach more cases even when Isolation Graph ranked individual units better. This report records the frozen protocol and complete results. Start with the [project walkthrough](../Research-Walkthrough.md) for the research story and rubric. [Execution plan](../../Plan/Milestones/03-Benchmarking-and-Paper.md)

| Issue | Question and output |
| --- | --- |
| [3.1 — Cross-relation benchmark](../benchmarking/03-1-Cross-Relation-Benchmark.md) | Closed. The matched effects varied by encoder and dataset. |
| [3.2 — Final model benchmark](../benchmarking/03-2-Model-Benchmark.md) | Closed. Isolation Graph led mean AUROC. The best method depends on the ranking measure and review budget. |
| [3.3 — Results and paper](../benchmarking/03-3-Results-and-Paper.md) | Open. The team presented the results and assembled the report and reproduction materials. Independent reproduction and final review are pending. |

## Research question

Security analysts can review only a limited number of alerts. A file write may look ordinary by itself. An earlier logon or device connection can add context about whether the sequence is usual for that user and machine. The task here is to rank already observed events for review from their attributes and the history available when they arrive. Researchers need to know whether explicitly teaching a model to use relationships between activity types changes that ranking enough to justify the added training objective. [CERT data and motivation](https://www.sei.cmu.edu/library/insider-threat-test-dataset/) · [Research prospectus](../../Research%20Prospectus/paper.pdf)

Poštuvan and colleagues use ordinary training contrasts that change endpoints, time, or context. Our paired question is whether adding a matched swap of another relation’s history changes the ranking when ordinary training inputs and evaluation are shared. A consistent gain would support that intervention for the tested encoder and population. A consistent loss would support retaining the ordinary objective there. Mixed seed directions or a change across datasets limit the recommendation to the settings with support. Our second question is how the selected Isolation Graph configuration compares with simple and learned baselines at the same observed rows and review budget. [Prior continuous-time benchmark](https://arxiv.org/abs/2405.18050) · [Paired benchmark](../benchmarking/03-1-Cross-Relation-Benchmark.md) · [Competitive benchmark](../benchmarking/03-2-Model-Benchmark.md)

## How Isolation Graph works

Each event is a directed edge with a time, relation and action. CERT connects users to machines through file, logon and device events. SPEDIA connects users to agents. ATLAS connects processes, files and network endpoints. Fixed preprocessing maintains relation-specific history at both endpoints and the pair. It records recent activity and time since prior observations, with unavailable history represented explicitly. Current features and model memory use observations strictly earlier than the event time. All events tied at a time receive their scores before those observations advance memory. [Fixed preprocessing](../exploration/02-1-Preprocessing.md) · [Dataset definitions](../../benchmarks/m3-benchmark-v1.json)

1. Fit 64 isolation trees per relation on the training observations, using up to 256 examples per tree and maximum depth eight. A branch asks a question about earlier activity, such as whether the gap since the prior device connection exceeds a threshold.
2. Train a Temporal Graph Network (TGN) to predict the observed answers from the current event and endpoint histories. For a cross-relation question, hide the entire queried relation’s feature block. The branch answers supply training targets without anomaly labels. Anomaly annotations inform validation selection and final evaluation.
3. Score each event by the negative log probability of its observed answers, giving an answer at depth `d` weight `1/(d+1)`. For example, an observed branch predicted at 7% contributes more surprise than an observed branch predicted at 93%. Average within ordinary and cross-relation questions separately. The frozen CERT score uses the cross-relation component where available. ATLAS and SPEDIA use the ordinary component from a model trained with both kinds of questions. [Training controls and missing-history checks](../exploration/02-2-Self-Supervised-Training.md) · [Frozen scoring weights](../../Final-Benchmark/benchmark.json)

The comparisons answer different questions. The paired TGN, GraphMixer and DyGFormer arms test an additional history-swap objective within each encoder. The competitive table uses their R-off arms and compares complete model configurations. MIDAS-R is a streaming count control. Isolation Forest uses flat summaries from the same underlying observations and tests whether the learned graph representation adds value. The models still differ in how they represent that history and how they score it. M2's matched Isolation Graph controls provide development evidence about branch scoring and cross-relation training. [Baseline settings](../../Final-Benchmark/README.md) · [M2 controls](../exploration/02-2-Self-Supervised-Training.md#cert-development-results)

## Shared evaluation settings and sample audit

Both benchmarks use CERT, ATLAS and SPEDIA. The primary metric is area under the receiver operating characteristic curve (AUROC), the probability that a labeled positive ranks ahead of a negative, with ties counted as half. Average precision summarizes precision as more of the ranking is inspected. Use those full-ranking statistics alongside the budgeted outcomes. Select the highest-scoring 100 events per source day, or all eligible events on days with fewer than 100. Alert precision divides annotated hits by reviewed alerts. On CERT, case recall divides cases reached by the number of eligible annotated cases. ATLAS ranks incident nodes by maximum incident event score and counts labeled processes and scenarios reached by its event queue.

Both benchmarks use the same three frozen chronological populations. Each boundary keeps equal timestamps together. CERT and ATLAS were selected with knowledge of label coverage. All three datasets have prior development exposure.

| Dataset | Training events | Validation events | Test events | Validation / test coverage |
| --- | ---: | ---: | ---: | --- |
| CERT, May 24 through August 1, 2010 | 341,674 | 73,214 | 73,218 | 58 / 98 labeled events, 7 / 7 cases. Two cases occur in both periods. |
| ATLAS, final 875,001 events | 612,501 | 131,250 | 131,250 | 6 / 34 labeled process nodes, 3 / 4 scenarios. One labeled process occurs in both periods. |
| SPEDIA v2, all 83 agents | 50,575 | 10,839 | 10,836 | 8,191 / 10,244 labeled events across the validation and test splits. |

CERT uses ten weeks of file, logon and device events across all users. ATLAS takes a chronological tail targeting 875,000 events and includes the entire first millisecond. SPEDIA uses all 72,250 events and the original M1 chronological boundaries. The test period spans one afternoon and contains 592 negatives. [Original split](01-Competitor-Reproduction.md#spedia-v2-development-split)

Both benchmarks consume the same prepared streams. Source releases and annotation files are linked in the [reproduction instructions](../../benchmarks/README.md#obtain-the-frozen-inputs). The [frozen manifest](../../benchmarks/m3-benchmark-v1.json) records exact split offsets, timestamp units, class counts and checksums. Training uses earlier observations without anomaly labels. Hold the parameters fixed for replay and join the evaluation annotations separately.

## Shared tuning rule

For both M3 benchmarks, fit on the chronological training split and select the setting with the highest unrounded validation AUROC for each dataset, model and R arm. CERT and SPEDIA rank events. ATLAS ranks incident nodes by the maximum validation event score at either endpoint. Its validation set contains six labeled process nodes, so each model gets just three settings. Apply the same budget on all three datasets. [Executable selector](../../benchmarks/benchmark_tuning.py)

| Model | Parameter | Candidates in tie order | Single-class default |
| --- | --- | --- | --- |
| Poštuvan’s TGN, GraphMixer, DyGFormer and Isolation Graph | Training epoch | 1, 3, 5 | 3 |
| Isolation Forest | Number of trees | 160, 320, 640 | 320 |
| MIDAS-R | Count decay per tick | 0.25, 0.5, 0.75 | 0.5 |

Train each neural arm once per seed and evaluate the three saved checkpoints. Pair R-on and R-off on the same seed, ordinary training inputs and epoch grid. Keep other hyperparameters fixed in advance, including Isolation Graph’s previously selected scoring weight for each dataset and arm. Use one selection result for both labels of the same Isolation Graph configuration. Select independently per seed and report every registered seed.

For an exact AUROC tie, take the first tied setting in table order. If validation has only one class, use the listed default and record AUROC as undefined. Record validation class counts, all three AUROCs and the chosen setting before test evaluation. The IG selections were locked before its own replay. All remaining baseline selections were locked together before their test replay. The daily alert budget of 100 applies to secondary metrics only.

## Benchmark results

The tables average test AUROC over seeds 42, 43 and 44. The last column gives CERT, ATLAS and SPEDIA equal weight. The final comparison imports the recorded Isolation Graph result and uses the three graph encoders’ R-off arms from the paired benchmark. The spreads across three seeds measure sensitivity to initialization on these windows. They do not give uncertainty across cases, releases or time periods.

### Final model comparison

| Model | CERT | ATLAS nodes | SPEDIA | Mean AUROC |
| --- | ---: | ---: | ---: | ---: |
| Fixed-preprocessing Isolation Graph R-on | 82.68% | 99.03% | 93.37% | 91.69% |
| Isolation Forest | 69.60% | 76.29% | 91.14% | 79.01% |
| MIDAS-R | 58.62% | 32.20% | 95.15% | 61.99% |
| DyGFormer R-off | 70.73% | 79.26% | 28.09% | 59.36% |
| Poštuvan’s TGN R-off | 49.55% | 85.94% | 40.66% | 58.72% |
| GraphMixer R-off | 37.54% | 76.92% | 24.98% | 46.48% |

Isolation Graph leads on CERT and ATLAS and has the highest three-dataset mean. Its mean is 12.68 percentage points above Isolation Forest, the highest-mean baseline. MIDAS-R leads on SPEDIA by 1.78 percentage points. Isolation Graph's individual SPEDIA seeds span 91.58% to 95.88%, so the mean reversal coexists with a higher Isolation Graph score in one seed.

The two candidate names identify the same fixed-preprocessing IG configuration and share one set of scores. The test ranks 73,218 CERT events with 98 positives, 31,707 ATLAS nodes with 34 positives and 10,836 SPEDIA events with 10,244 positives. [Per-seed results and secondary metrics](../../Final-Benchmark/results.json) · [IG evidence](../../Final-Benchmark/ig-r-on-results.json)

### Paired R comparison

| Model | CERT R-off → R-on | ATLAS R-off → R-on | SPEDIA R-off → R-on | Mean change, pp |
| --- | ---: | ---: | ---: | ---: |
| Poštuvan’s TGN | 49.55% → 30.11% | 85.94% → 94.14% | 40.66% → 40.31% | -3.86 |
| GraphMixer | 37.54% → 64.04% | 76.92% → 86.52% | 24.98% → 5.63% | +5.58 |
| DyGFormer | 70.73% → 70.72% | 79.26% → 75.76% | 28.09% → 31.34% | -0.09 |

The mean change averages the paired AUROC differences over seeds and datasets in percentage points (pp). R-on adds the matched history-swap objective. The per-seed record contains the admitted swap counts, AUROC, average precision and alert outcomes. The effect of R varies by encoder and dataset. GraphMixer gained 26.50 percentage points on CERT and lost 19.35 on SPEDIA. SPEDIA supplied only 4 to 38 accepted swaps per epoch across the three encoders and seeds, making those R results sensitive to a small set of training examples. [Paired results](../../R-Benchmark/results.json)

GraphMixer's gain on CERT ranged from 16.52 to 33.06 points across seeds. Its losses on SPEDIA ranged from 13.77 to 24.51 points. The SPEDIA result is compatible with sparse swap coverage or with a mismatch between the swapped histories and the evaluation task. M1 documented that fewer than 6% of CERT development targets admitted a swap in GraphMixer or DyGFormer and that over 99.5% of accepted swaps used logon history. This motivated the M2 branch-prediction design, which asks about available genuine history. The controlled M2 timing check showed a larger surprise for an unusual gap in a synthetic stream. The benchmark does not isolate which reason caused the SPEDIA reversal. [Swap diagnostic](01-Competitor-Reproduction.md#cert-results) · [Synthetic timing control](../exploration/02-2-Self-Supervised-Training.md#synthetic-checks)

### What the alert budget changes

All CERT queues cover 12 source days and seven eligible cases. The cap sweep uses identical test scores at each budget. At the 100-alert cap, Isolation Graph reaches 4–5 cases, but only 30–37 of the 1,200 alerts have a matching annotation. ATLAS shows the reverse of the overall AUROC ranking for scenario coverage. Isolation Graph reaches three of four scenarios in every seed and Isolation Forest reaches all four in seeds 42 and 43. SPEDIA has 10,244 positives out of 10,836 test events, so several methods fill the top 100 with labeled positives. The same precision would mean something different on a rarer event stream. [Competitive evidence](../../Final-Benchmark/results.json)

| CERT alerts/day | Total alerts | Isolation Graph labeled hits across seeds | Isolation Graph cases reached | MIDAS-R labeled hits / cases |
| ---: | ---: | ---: | ---: | ---: |
| 25 | 300 | 11–17 | 1–4 of 7 | 4 / 1 |
| 50 | 600 | 15–27 | 4–5 of 7 | 6 / 1 |
| 100 | 1,200 | 30–37 | 4–5 of 7 | 8 / 1 |

Compared with 50 alerts per day, 100 doubled the number of reviews and raised mean labeled hits from 21 to 33.3. It raised case reach from four to five for seed 44 and left the other two seeds’ totals unchanged. At 25 per day, that seed reached one case. Treat 100 as the measured benchmark cap. The earlier project plan used 50 per day, and instructor approval for the later cap is unverified. [Cap sweep, relation-level counts, and baseline timing](../../Final-Benchmark/operating-results.json)

Isolation Graph recovered 19–23 of 24 labeled file events across seeds at 100/day. It recovered 6–9 of 62 labeled device events, even though 351–515 alerts in its queues were device events. That weak device yield limits its value for a reviewer focused on removable-media activity. The same queue is shared across relations. [Relation-level counts](../../Final-Benchmark/operating-results.json)

## Verification and reproduction

All 72 baseline selections and score files and all nine Isolation Graph evaluations were checked against the frozen inputs and a fresh evaluation of the saved scores. Replaying the nine packaged checkpoints on the reference machine regenerated all nine test score hashes. Use the [quick verification command](../../benchmarks/README.md#check-the-published-results) to check the published summaries without downloading data, the [downloadable checkpoints](../../Final-Benchmark/weights/README.md) to replay Isolation Graph, or the [full commands](../../benchmarks/README.md#recreate-both-benchmark-tables) to refit. The submission preserves the original three-setting grids, seeds and benchmark source hashes. The [aggregate timing record](../../Final-Benchmark/operating-results.json) includes selection and replay. Selection combines fitting or configuration replay with validation scoring. Some ATLAS jobs were suspended across laptop sleep, so these are operational wall times. A production latency comparison would need a controlled replay measurement.

## Responsible use and limits

- **Data leakage and selection.** The prepared inputs keep equal timestamps together and the score joins to labels are separate. The validation/test audit found two shared cases in CERT and one shared annotated process in ATLAS. Removing the 12 labeled CERT test events belonging to those two cases left 86 positives among 73,206 events. On the same saved scores Isolation Graph still led at 80.80% mean AUROC, followed by DyGFormer R-off at 69.91%. This post hoc check varies the evaluation population and leaves training and validation unchanged. All three releases had prior development exposure, including the SPEDIA split. CERT and ATLAS windows used label-coverage information, and ATLAS validation has six positive process nodes. Isolation Graph test scores were available before the later baseline runs. These conditions limit any generalization to unseen incidents. [Overlap sensitivity](../../Final-Benchmark/operating-results.json) · [Selection record](../../Final-Benchmark/README.md#recorded-isolation-graph-result)
- **Human oversight.** CERT’s annotated alert yield and missed cases show the need for a review queue. An event score gives relative priority. It does not identify intent or establish malicious activity. Keep raw CERT identifiers, answer keys, and per-event scores local. [Budget results](#what-the-alert-budget-changes)
- **Robustness and distribution shift.** Three seeds expose instability in close comparisons. Model ranks and the benefit of R vary across datasets and across full-ranking and budgeted metrics. The earlier THEIA development comparison also favored DyGFormer over Isolation Graph. No frozen cross-release transfer result is available. [Earlier THEIA evidence](02-Component-Exploration.md) · [Per-seed paired effects](../../R-Benchmark/results.json)

Temporal-graph researchers can use the benchmark to select a candidate objective for a particular encoder and data window. Check its gain against a count or flat-feature baseline at the actual operating budget, and retain the simpler alternative where it reaches more cases or training support is weak. For analyst use, reconsider the recommendation if a new window, a tighter cap or missing relation history removes the case-coverage advantage. A follow-up on fresh windows and a controlled variation in swap coverage would clarify those boundaries. The intended community is temporal-graph and anomaly-detection researchers. The presentation identifies Transactions on Machine Learning Research as a possible venue for an expanded study. [M3.3 evidence index and review status](../benchmarking/03-3-Results-and-Paper.md) · [Presentation notes](../../Presentation/slides.tex)

# Issue 1.1 — Sources, code and open questions

**Updated:** 24 October 2026

Read the [paper comparison](01-1-Detailed-Comparison.md) first. Use this file when checking a source, choosing code to reuse, or reviewing an unresolved detail. It supports issue 1.1 only.

## What we checked

| Source | Review completed | Limit to remember |
|---|---|---|
| MIDAS, AAAI 2020 | Local 8-page paper, including methods, results and references. | Current code also includes later MIDAS-F. |
| Learning-Based Link Anomaly Detection in Continuous-Time Dynamic Graphs, TMLR 2024 | Local 25-page paper and appendices; public v2 linked in the comparison. | Model selection uses anomaly labels; THEIA has one run and a time cap. |
| Anomaly Detection in Continuous-Time Temporal Provenance Graphs, Reha et al., workshop 2023 | Local 16-page paper and appendices. | Data preprocessing and expert labels define a specific THEIA/TRACE version. |
| GADY, Lou et al., 2023 | Full 10-page arXiv v1. | Different method from our local GADY PDF. |
| GADY, Tian, 2025 | Full local 10-page PDF; matching OpenReview metadata found. | Submission identified; acceptance and an official arXiv revision relationship unverified. |
| TGN | Full 16-page v3 paper and appendices. | Original tasks are link prediction/node classification. |
| KAIROS, S&P 2024 | Author-hosted 19-page file, including appended review/response material. | Reviewer comments and author responses are not experimental results. |
| ReadGraph, WWW Companion 2025 | Full 5-page paper. | Label sources and parts of the evaluation procedure need clarification. |
| THGNN, CIKM 2023 | Author-uploaded text, including methods, results and ablations; code inspected. | PDF download failed, so tables were not checked visually. |
| PINT, NeurIPS 2022 | Relevant encoder/expressivity sections, especially §4 and Propositions 9–10. | Full proofs were not independently checked. |
| ExpGraph, TKDE 2026 | Full local 14-page published paper supplied by the user; methods, evaluation, ablations and case studies read; Tables I–III and score/loss equations checked visually. | Paper/code differences and protocol details remain reproduction checks, not missing full text. |
| MuSK, Computer Networks 2026 | Publisher abstract, public section snippets and metadata. Preview-only coverage accepted on 24 October. | Full text/code unverified; does not block 1.1. |
| AGDiff, ICML 2025 | Full local 17-page paper, including methods, experiments and Appendices A–F; results tables checked visually. | Static whole-graph task; score/selection details need care before reuse. |
| AIT-ADS, CSET 2024 | Full local 13-page paper, including labeling, demonstrations and Appendices A–C; Table 1 and detector-score formula checked visually. | Alert data and retrospective demonstrations, not an event-scoring model. |

Selected tables/equations in the downloaded PDFs were checked visually. The six background papers below received a focused review of their main ideas and relevant results, not a full proof check. No experiments were reproduced or large datasets downloaded. This is a review of selected relevant work, not an exhaustive literature survey.

Paper sections/tables are linked from the comparison. Where PDF pages are given, they refer to page positions in the file. The [saved source records](sources/01-1-followup-source-records.json) keep the follow-up metadata, code revisions and file hashes; they do not need to be read during an ordinary team review.

## Terms and comparison rules

- **Training objective:** what the model is trained to get right. **Anomaly score:** how unusual an observed event appears. These are related, but not the same thing.
- **Negative samples:** artificial examples treated as abnormal or nonexistent during training. How we make them can strongly affect results. They need not be added to the graph's history.
- **Memory:** a compressed summary of earlier activity. Sampling earlier neighbors is another history choice; neither means the model can retrieve every past event.
- **Validation vs test:** validation guides model/checkpoint selection; the test set should assess the final choice. Record where real anomaly labels are used and how anomalous events affect later history.
- **AUROC vs AP:** both assess ranking, but they measure different things. AP is particularly sensitive to the fraction of events labeled anomalous. High AUROC can still mean poor precision or a large false-alert workload. Recall at the known anomaly count is not an analyst's review budget.
- **Observed vs future events:** THGNN incorporates the current event before classifying it. That can be valid when scoring an observed event. TGN's future-link task needs a different update order. Neither task permits future information or anomaly labels to give away the answer.
- **Same name does not mean same data:** GADY's UCI has 13,838 edges; the link-anomaly paper's has 59,835. Reha and KAIROS also use different THEIA populations and labels. Compare data versions, splits and evaluation units, not just names.
- **Capacity is not proof of learning:** typed inputs or relation attention can allow a dependency to be learned. Overall accuracy alone does not show that it was learned. Likewise, success on a few datasets is not a general guarantee.

## Code we could reuse

We read the code but did not run complete reproductions. Links identify the inspected revisions. A repository being available does not establish that it works as described. “License unverified” means we did not confirm a license covering the whole repository; some subfolders may have one.

| Code | Possible use | Checks before reuse |
|---|---|---|
| [CTDG link-anomaly code](https://github.com/timpostuvan/CTDG-link-anomaly-detection/tree/de599d13401da64a55357332956b479d853e83d0), MIT | Temporal encoders, contextual predictor, changed endpoint/time/message examples, evaluation. | Also needs the separate [TGB data/generation repository](https://github.com/timpostuvan/TGB-link-anomaly-detection). Pin both versions and try a small example. [Training source](https://github.com/timpostuvan/CTDG-link-anomaly-detection/blob/de599d13401da64a55357332956b479d853e83d0/train_tgb_linkanomdet.py#L366). |
| [ProvCTDG](https://github.com/JakubReha/ProvCTDG/tree/5db3e89ececa5dc038e352bbd3a2f0323453f5fa), license unverified | Typed TGN variants, data preprocessing and labels. | Check feature availability, aggregation and environment setup. Visualization/database tools may not be needed for training. [Type-aware sampler](https://github.com/JakubReha/ProvCTDG/blob/5db3e89ececa5dc038e352bbd3a2f0323453f5fa/src/negative_sampler.py#L53); [models](https://github.com/JakubReha/ProvCTDG/blob/5db3e89ececa5dc038e352bbd3a2f0323453f5fa/src/models/ctdg_models.py). The preprocessing folder has a license file. |
| [TGN](https://github.com/twitter-research/tgn/tree/d55bbe678acabb9fc3879c408fd1f2e15919667c), Apache-2.0 | Node memory and temporal neighborhoods. | Older Python/PyTorch setup. Check update order, batching and new-node handling. [Model source](https://github.com/twitter-research/tgn/blob/d55bbe678acabb9fc3879c408fd1f2e15919667c/model/tgn.py). |
| [MIDAS](https://github.com/Stream-AD/MIDAS/tree/8193235187bfd44ff4188721d4be5a913b231edc), Apache-2.0 | Lightweight streaming baseline. | Repository now belongs to Stream-AD; demo defaults to later MIDAS-F. Choose the intended variant and time ticks. [Original-style core](https://github.com/Stream-AD/MIDAS/blob/8193235187bfd44ff4188721d4be5a913b231edc/src/NormalCore.hpp); [relational core](https://github.com/Stream-AD/MIDAS/blob/8193235187bfd44ff4188721d4be5a913b231edc/src/RelationalCore.hpp). |
| [GADY demo](https://github.com/mufeng-74/GADY/tree/1e8e4503e238f0a6c093c3aba946085aa3959410), license unverified | Conditioned generator and time-weighted aggregation. | Closer to the local/2025 design, but not a verified reproduction. Version, loss, feature and evaluation checks are listed below. |
| [KAIROS](https://github.com/ubc-provenance/kairos/tree/0e0b633beb46a1117c0a6d63be5d2481b59ac0dc), license unverified | Relation-prediction scoring; investigation pipeline if later needed. | Repository redirected to ubc-provenance. Full setup includes databases/notebooks and pretrained artifacts. Check message ordering and event-type mapping. [Classifier source](https://github.com/ubc-provenance/kairos/blob/0e0b633beb46a1117c0a6d63be5d2481b59ac0dc/DARPA/CADETS_E3/model.py). |
| [THGNN](https://github.com/THGNN/THGNN/tree/61eef207fc79ada0a4fadebec20fb939fa515a97), license unverified | Sequential typed updates and time-aware LSTM. | Nine-file release imports absent `anomaly_generation_test` and `anomaly_generation_all` modules. Check configuration and attention against the paper. [Model](https://github.com/THGNN/THGNN/blob/61eef207fc79ada0a4fadebec20fb939fa515a97/model.py#L121); [attention](https://github.com/THGNN/THGNN/blob/61eef207fc79ada0a4fadebec20fb939fa515a97/module.py#L53); [missing imports](https://github.com/THGNN/THGNN/blob/61eef207fc79ada0a4fadebec20fb939fa515a97/train.py#L26). |
| [ExpGraph](https://github.com/anonymous-123a/ExpGraph/tree/7c3d11bdbee47574fa5991a1dd6bf6c1955f6d2e), license unverified | Relation combination, recurrent snapshot models and prototypes. | Test-based stopping needs a separate validation set. Check generation, score direction and agreement with the paper; details below. |
| [AIT-ADS scripts](https://github.com/ait-aecid/alert-data-set/tree/ce927ddaeaa674f6909e1de676fa7dc293e393bd), GPL-3.0 | Alert normalization, label matching and analysis utilities. | Paths/dependencies need setup. Event labeling defaults off; example filtering uses known attack phases. See checks below. |

No official implementation was verified for AGDiff; same-name molecular-geometry repositories are different work. No implementation was verified for ReadGraph or MuSK. ExpGraph's full paper links its repository and identifies it as a ReadGraph extension; this does not establish it as the exact ReadGraph implementation. Not finding code is different from proving none exists.

### ExpGraph

The inspected code provides these useful reference points:

- [Relation/snapshot encoder](https://github.com/anonymous-123a/ExpGraph/blob/7c3d11bdbee47574fa5991a1dd6bf6c1955f6d2e/Component.py#L420): pools relation-specific subgraphs and uses a GRU for each relation.
- [Relation crossing](https://github.com/anonymous-123a/ExpGraph/blob/7c3d11bdbee47574fa5991a1dd6bf6c1955f6d2e/Component.py#L856): combines relation channels with attention.
- [Prototypes](https://github.com/anonymous-123a/ExpGraph/blob/7c3d11bdbee47574fa5991a1dd6bf6c1955f6d2e/Component.py#L1014): learns representative patterns. This is not the same as keeping chronological node memory.
- [Loss and score](https://github.com/anonymous-123a/ExpGraph/blob/7c3d11bdbee47574fa5991a1dd6bf6c1955f6d2e/mode.py#L36): combines two sigmoid predictions; training uses binary cross-entropy, regularization and temporal contrastive loss.
- [Stopping rule](https://github.com/anonymous-123a/ExpGraph/blob/7c3d11bdbee47574fa5991a1dd6bf6c1955f6d2e/main.py#L239): uses AUROC on `snap_test` to choose/stop the model. This lets test labels affect selection.
- [Generation](https://github.com/anonymous-123a/ExpGraph/blob/7c3d11bdbee47574fa5991a1dd6bf6c1955f6d2e/anomaly_generation.py#L6): makes synthetic edges, while the README describes injected labels; uses 1=normal and 0=anomaly.

**Full-paper cross-check (24 October):** the user supplied the published 14-page paper. The Introduction and §IV-I explicitly identify ExpGraph as a ReadGraph extension, with prototype alignment and multi-level semantic learning as the two main additions. The linked repository is confirmed by the paper's first-page code note. Its broad architecture matches the inspected code, but the following details do not match exactly:

- **Prediction:** paper Eq. 14 uses an equal average and higher=anomaly. The [code](https://github.com/anonymous-123a/ExpGraph/blob/7c3d11bdbee47574fa5991a1dd6bf6c1955f6d2e/mode.py#L49) learns a mixing weight, and its generated-data labels use 1=normal. Check score direction end to end.
- **Loss:** paper Eq. 15 prints cross-entropy without a leading minus; code uses PyTorch binary cross-entropy. Paper regularization targets `1 − anomaly score`; code compares reconstructed connectivity to its first prediction branch. Reconcile definitions rather than copying the printed formula.
- **Anomalies:** §V-A2 describes randomly assigning anomalous labels to 10% of Digg/Amazon training edges. The [preparation script](https://github.com/anonymous-123a/ExpGraph/blob/7c3d11bdbee47574fa5991a1dd6bf6c1955f6d2e/prepare_data.py#L51) calls the generator with an initial training fraction of zero, then sorts and splits the generated stream into training/test data. Thus synthetic edges can occur in both splits; this differs from simply relabeling existing edges. The released version is not a verified reproduction of the published tables.
- **Selection:** paper §V-A4 gives 250 epochs, patience 70 and grid search, but does not clearly identify a validation split or early-stopping metric. The inspected runner selects/stops using `snap_test` AUC. This is verified for that code version; the paper does not establish which exact runner produced Table II.
- **Time:** Eq. 13 defines neighboring snapshots as `t−1` and `t+1` during training. [Code sampling](https://github.com/anonymous-123a/ExpGraph/blob/7c3d11bdbee47574fa5991a1dd6bf6c1955f6d2e/utils.py#L269) looks at the target snapshot and preceding snapshots; its [contrastive code](https://github.com/anonymous-123a/ExpGraph/blob/7c3d11bdbee47574fa5991a1dd6bf6c1955f6d2e/Component.py#L66) compares stored snapshots. Using future training neighbors is not automatically test leakage. Still, using a complete target snapshot differs from scoring each event as it arrives.

Table I reports Digg/Yelp/Amazon edge counts of **4,748,185 / 359,052 / 34,686,770**, with two node types in each and **4/2/2** relation types including inverses. Table II gives results without standard deviations or run counts. The abstract's “16.2%” headline is not used as a universal gain. Table III removes prototypes for ExpGraph but explanation subgraphs for SubGraphX, so fidelity values use different interventions. Prototype visualizations/case interpretations are illustrative; they are not independent verification of malicious intent. Eq. 9 also does not clearly show a normal-edge-only mask although the prose describes normal prototypes. These questions remain in the reuse notes, without reopening the resolved full-text access gap.

### Checks for the added papers

**AGDiff:** the full title is *Leveraging Diffusion Model as Pseudo-Anomalous Graph Generator for Graph-Level Anomaly Detection* (ICML 2025). Its local filename omits “Level”; the PDF itself matches the PMLR title/authors. The perturbation condition depends on a static graph embedding plus noise, not a preceding event history. Appendix A gives a conditional divergence argument, not a general guarantee that generated negatives improve our task. Before reuse, reconcile the printed KL-loss sign in Eq. 7, normal=1 scoring in Eq. 13, and validation/F1-threshold selection. §5.2.1 quotes DD baseline values that differ from Table 1: SIGNET AUC **70.67** versus **59.53**, and DO2HSC **66.04** versus **77.12**. Keep this discrepancy visible rather than choosing whichever supports a stronger claim.

**AIT-ADS:** reviewed [README](https://github.com/ait-aecid/alert-data-set/blob/ce927ddaeaa674f6909e1de676fa7dc293e393bd/README.md), [analysis/labeling](https://github.com/ait-aecid/alert-data-set/blob/ce927ddaeaa674f6909e1de676fa7dc293e393bd/analyze.py#L160) and [filtering](https://github.com/ait-aecid/alert-data-set/blob/ce927ddaeaa674f6909e1de676fa7dc293e393bd/filter.py#L50). `do_event_labeling = False` is the default; event matching needs AIT-LDSv2 and AIT-NDS. Missing/unmatched labels must not automatically be treated as verified benign events. The filter uses a fixed list of detectors and `get_phase` to remove alerts outside known attack windows. This is suitable for the paper's illustration, but those labels cannot be an input to a detector being evaluated. Also distinguish source-event timestamps from alert availability when considering streaming use. We did not download the alert archive or run these scripts.

## GADY: which version are we using?

| Version | What distinguishes it? | How to cite/use it |
|---|---|---|
| [Lou et al., 2023, arXiv v1](https://arxiv.org/abs/2310.16376) | Six authors; PINT encoder; three-layer noise-driven interaction generator. | Cite as the 2023 preprint. Inspected arXiv history lists only v1. |
| [Tian, 2025, XJTU submission](https://openreview.net/forum?id=amSCYTOghq) | Single author; time-weighted aggregation, status features and a conditioned five-layer subgraph generator. Matches the local PDF's author/abstract/method description. | Cite separately as a submission to Computer Science Undergraduate Conference 2025 @ XJTU. Record says “under review”; acceptance is unverified. |
| [mufeng-74/GADY demo](https://github.com/mufeng-74/GADY/tree/1e8e4503e238f0a6c093c3aba946085aa3959410) | Conditioned generator and time weighting resemble the 2025 design, but code differences remain. | Cite the exact code revision and state which manuscript/design we implement. No verified checkpoint-to-table match. |

We can now identify and cite the local variant without mixing its results with the 2023 paper. We cannot call it arXiv v2, infer why the author list changed, or claim WSDM acceptance from the repository's anonymous WSDM appendix.

The [OpenReview API search](https://api2.openreview.net/notes/search?term=GADY) returned submission `amSCYTOghq` (number 10), created 27 February 2025 and modified 1 March 2025 UTC. Its record, attachment path and the local PDF's hash are in the [saved source records](sources/01-1-followup-source-records.json). The remote attachment download was blocked, so matching content does not establish identical file bytes.

Before reproducing GADY, check:

- [Generator](https://github.com/mufeng-74/GADY/blob/1e8e4503e238f0a6c093c3aba946085aa3959410/modules/GAN.py#L5): two conditioned five-layer branches, unlike the 2023 noise-only design.
- [Aggregation](https://github.com/mufeng-74/GADY/blob/1e8e4503e238f0a6c093c3aba946085aa3959410/modules/embedding_module.py#L256): retains positional features and adds a neighbor-count factor; it is not an exact formula match to the local paper.
- [Losses](https://github.com/mufeng-74/GADY/blob/1e8e4503e238f0a6c093c3aba946085aa3959410/utils/utils.py#L146): reconcile signs, score direction, feature scaling and generator targets with the chosen manuscript.
- [Evaluation](https://github.com/mufeng-74/GADY/blob/1e8e4503e238f0a6c093c3aba946085aa3959410/evaluation/evaluation.py#L23): skips the final batch and averages batch metrics. Check against metrics over the complete event stream. The README also labels a Bitcoin-OTC link “Bitcoin-alpha.”

These reproduction checks do not prevent us from documenting the two manuscripts separately in issue 1.1.

## Background papers

These six local papers concern learning or speeding up algorithms. Their execution steps are not the arrival times of graph events. They offer ideas, but none is an event-anomaly baseline.

| Paper | Main idea | What is useful here? |
|---|---|---|
| [Neural Execution of Graph Algorithms](../../Related%20Papers/1-%20Neural%20Execution%20of%20Graph%20Algorithms.pdf), supplied ICLR 2020 review version | Imitates BFS, Bellman–Ford and Prim step by step; shares a processor across tasks. Max aggregation did better than tested alternatives when moving from 20-node training graphs to larger ones (§§2–4, Tables 1–3). | Aligning a model with its task and supervising intermediate steps can help. This does not establish that max aggregation improves anomaly detection. |
| [CLRS Benchmark](../../Related%20Papers/2-%20The%20CLRS%20Algorithmic%20Reasoning%20Benchmark.pdf), ICML 2022; [code](https://github.com/google-deepmind/clrs) | CLRS-30 provides typed inputs/outputs and optional intermediate “hints” for 30 algorithms (§§3–4). | Standardized evaluation and tests on larger/unseen inputs. Our task does not automatically have a reference algorithm or hints. |
| [Discrete Neural Algorithmic Reasoning](../../Related%20Papers/3-%20Discrete%20Neural%20Algorithmic%20Reasoning.pdf), ICML 2025; [code](https://github.com/yandex-research/dnar) | Finite states, hard attention and separate scalar operations make selected algorithm executions checkable. Hint-supervised tests reach 1,600-node graphs (§§3–5, Table 1). | Easier-to-inspect computations. Correctness depends on verified transitions; no-hint results are much weaker (§6). |
| [Primal-Dual Neural Algorithmic Reasoning](../../Related%20Papers/4-%20Primal-Dual%20Neural%20Algorithmic%20Reasoning.pdf), He and Vitercik | Represents primal/dual variables as a bipartite graph; learns approximation steps plus optimal small-instance solutions for vertex cover, set cover and hitting set (§§3–5). | Distinguish an architecture that can represent an algorithm from a model that actually learned it. Theorem 4.1/corollaries describe suitable parameterizations, not every trained model. Its two sides are not our two relation types. |
| [Faster Fundamental Graph Algorithms via Learned Predictions](../../Related%20Papers/5-%20Faster%20Fundamental%20Graph%20Algorithms%20via%20Learned%20Predictions.pdf), ICML 2022 | Predicted dual values help start matching/shortest-path algorithms closer to a solution; runtime depends on prediction error. Includes reductions and learnability results (§§1, 3–6). | Evaluate what a prediction helps achieve downstream. Its optimization/runtime guarantees do not provide an anomaly score or false-positive bound. |
| [Which Algorithms Can GNNs Learn? — public v2](https://arxiv.org/pdf/2602.13106v2), Wittig et al., 23 August 2026 | Gives conditional results on learning algorithms and generalizing to larger graphs, using model capacity, informative data and controlled regularization (§§2–5). | Keep representational ability, learnability and measured success separate. Simply using a GNN does not guarantee generalization. |

**Local paper 6 is now valid:** [Which Algorithms Can GNNs Learn?](../../Related%20Papers/6-%20Which%20Algorithms%20Can%20Graph%20Neural%20Networks%20Learn_.pdf) is a readable 76-page copy identifying itself as arXiv:2602.13106v2, 23 August 2026. The earlier damaged-file warning no longer applies. The focused background summary above remains applicable; the full proof appendices have not been independently checked.

## MuSK coverage decision

**24 October 2026 — approved by the project owner:** keep MuSK as preview-only; obtaining its full text is not required to close issue 1.1.

**Reason:** accessible-copy searches were unsuccessful, and its reported node/subgraph focus is less directly aligned with our task than the reviewed event-scoring methods. This is a scope decision, not evidence that MuSK lacks relevant capabilities.

Keep its history rules, exact score, evaluation unit and results unverified. Revisit if later work makes it a close comparator or a full copy becomes available. The [source records](sources/01-1-followup-source-records.json) retain access checks; teammate review is the remaining closure requirement.

## Small technical checks for later

Keep these with the implementation work rather than treating printed formulas as ready-to-copy code:

- ReadGraph's displayed cross-entropy lacks the usual leading minus sign.
- Public GADY's generator range/projection and target-score expression need reconciliation.
- MIDAS's printed proof includes a probability-inequality sign that needs checking.

These are reading concerns, not independently verified failures of the methods or their theoretical results.

## Suggested team review

| Review group | What to check first |
|---|---|
| Link-anomaly paper, TGN and GADY | Context, training negatives, history rules and GADY versions. |
| Reha, KAIROS, ReadGraph and THGNN | How relations are combined, score/update timing and what the reported metrics measure. |
| MIDAS, reusable code, ExpGraph and MuSK | Source/code versions, ExpGraph paper/code differences and MuSK's preview-only limits. |
| AGDiff and AIT-ADS | Static graphs versus temporal events; score direction; attack-time versus event labels; filtering and evaluation units. |

Assign names as a team and have someone else check each person's corrections. This is a suggested split, not a completed independent review. Record the reviewer/date and corrections in the [main comparison](01-1-Detailed-Comparison.md#before-we-close-issue-11).

# Issue 1.1 — Paper comparison

**Status:** Draft ready for team review. ExpGraph and MuSK still need full-text checks.

**Updated:** 24 October 2026

**Goal:** understand what the closest methods already do before we decide what our contribution could be. Our task is to score each observed event using its features and earlier graph history, starting with two relation types.

Start with the table, then read the notes for each paper. The [supporting notes](01-1-Source-and-Reading-Audit.md) contain code checks, source versions and background papers. **Issue 1.2 has not been started.**

## What we learned so far

- **Our general setting already exists.** Reha et al. and THGNN detect anomalous events in heterogeneous continuous-time graphs.
- **Several methods already combine relation information.** Reha's variants, THGNN and ReadGraph do this in their architecture. KAIROS predicts the current relation from earlier activity. ExpGraph's inspected code also combines relations.
- **This does not tell us exactly which dependency each model learns.** Having relation-aware attention or good overall results is different from showing that a particular cross-relation pattern was learned.
- **Results need context.** Papers use different data, labels, artificial anomalies and evaluation units. Their headline scores cannot form one fair ranking.

Two relation types can involve many earlier events and paths. They do not limit us to checking only the previous event. We have not chosen our mechanism or claimed novelty here.

## Quick comparison

The table focuses on how each method works. Data, results, limitations and possible reuse are in the linked paper notes.

**Relation labels:** **Explicit** means the architecture or training task directly uses relation types. **Possible** means the supplied features/history could allow it, but there is no dedicated mechanism or test. **No** means the reviewed version lacks the needed relation information. **Not reported** means the paper does not describe the feature; **unverified** means we could not check it. Separate relation channels only count as independent if their information is never combined.

| Method | What history does it use? | What does it learn or score? | Cross-relation handling |
|---|---|---|---|
| [MIDAS / MIDAS-R](#midas) | Recent and total activity counts; R also tracks endpoint activity. | Scores sudden changes in event frequency; no neural training. | **No** semantic relation types. |
| [TGN](#tgn) | A memory for each node, plus earlier neighbors. | Predicts whether a link will occur. Anomaly scoring needs adaptation. | **Possible** if relation features are supplied. |
| [Learning-Based Link Anomaly Detection](#learning-based-link-anomaly-detection) | Depends on the temporal model; includes current-event context. | Distinguishes observed links from altered examples; anomaly score is `1 − normality score`. | **Possible**, without a dedicated relation-dependency test. |
| [EdgeBank](#learning-based-link-anomaly-detection) | Previously seen endpoint pairs, forever or within a window. | Treats unseen pairs as more unusual. | **No** in this endpoint-only version. |
| [Reha et al.](#reha-et-al) | Typed earlier events, node memory and neighborhoods. | Predicts link existence using type-aware negatives; scores unlikely links. | **Explicit:** typed transformations and cross-type combination. |
| [GADY 2023](#gady-2023-preprint) | PINT temporal memory and features that count temporal walks. | Trains a detector using generated negative interactions. | **No** semantic relation types in this version. |
| [GADY local / 2025](#gady-local--2025-submission) | Time-weighted neighborhood information and status features. | Generates negative subgraphs using event/neighborhood features. | Semantic cross-relation mechanism **not reported**. |
| [KAIROS](#kairos) | Earlier typed provenance events and node memory. | Predicts the observed event type; unexpected types get higher scores. | **Explicit relation-prediction task**; dependencies can be learned through history. |
| [ReadGraph](#readgraph) | Heterogeneous subgraphs across snapshots. | Learns labeled edge-anomaly scores and structural consistency. | **Explicit:** attention within and across relations. |
| [THGNN](#thgnn) | Recurrent node states and earlier neighbors. | Classifies an event after incorporating it into node states. | **Explicit:** relation-specific updates and cross-type attention. |
| [ExpGraph](#expgraph-code-review) — code review | Snapshot history, relation-specific recurrent models and learned prototypes. | Combines structural and prototype-based predictions. | **Explicit in code:** relation channels are combined. |
| [MuSK](#musk-preview-only) — preview only | Exact temporal history policy not verified. | Reconstructs graph information, then checks suspicious nodes/subgraphs. | **Reported meta-path modeling**; temporal dependencies unverified. |

**How to read the evidence:** numerical results below come from the papers; we have not reproduced them. “Reported result” means an experiment in the paper. Broader statements from the authors remain claims. Relation labels and reuse suggestions are our interpretation. “Not reported” does not mean “not possible.”

## Paper notes

### MIDAS

**Idea:** detect bursts using Count-Min sketches—small tables of approximate counts—without storing the full graph. MIDAS compares a pair's recent count with its historical rate using a chi-squared-style statistic. MIDAS-R adds time decay and source/destination activity, then uses the largest score.

**Data and setup:** directed, repeated `(source, destination, time)` edges in discrete time ticks. No event attributes or semantic relation types. Datasets: DARPA 1998, TwitterSecurity and TwitterWorldCup.

**Reported results and limits:** on DARPA, MIDAS/MIDAS-R reach AUROC **0.940/0.977** and AP **0.969/0.987**. The false-positive bound depends on statistical and sketch assumptions; it does not automatically apply to MIDAS-R or our model. Constant processing cost assumes fixed sketch sizes. The claimed 46–52% AUROC improvement is relative, not percentage points.

**Use for us:** a fast burst-detection baseline. “Relations” in MIDAS-R means temporal/spatial relationships between edges, not heterogeneous relation types. Its DARPA 1998 data differs from the later provenance datasets.

**Source:** [AAAI 2020 paper](https://ojs.aaai.org/index.php/AAAI/article/view/5724), [local PDF](../../Related%20Papers/MIDAS.pdf): pp. 2–5 for the score, Theorem 1 and MIDAS-R; pp. 5–7, Tables 2–4 for data/results.

### TGN

**Idea:** keep a learned memory for each node and combine it with earlier neighbors to represent the node at a given time. This summarizes history; it does not retain every past event exactly.

**Data and training:** timestamped interactions with node/edge features; Wikipedia, Reddit and Twitter. The original study predicts links using observed interactions and sampled negative links, and also evaluates node classification. It has no dedicated heterogeneous benchmark or event-anomaly evaluation.

**Reported results and limits:** Wikipedia link-prediction AP is **98.46 ± 0.1%**. This does not establish anomaly accuracy or a reliable probability that an event is normal. Training delays the current interaction's memory update to avoid giving away a future-link target; events in a batch share memory, so batch size affects freshness. New-node support does not establish support for unseen relation types.

**Use for us:** a reusable temporal encoder and reference for memory handling. We would still need anomaly-specific training and evaluation.

**Source:** [TGN v3](https://arxiv.org/pdf/2006.10637v3): §§3.1–3.2, Fig. 2, Table 2 and Appendix A.2.

### Learning-Based Link Anomaly Detection

**Idea:** adapt temporal link models for anomaly detection by including the current event's context and training against changes to endpoints, time and attributes. It compares five learned models—TGN, CAWN, TCL, GraphMixer and DyGFormer—plus EdgeBank variants; these are not five new encoders.

**Data and history:** events contain endpoints, time and a message/features. Datasets: TempSynthGraph, Wikipedia, Reddit, MOOC, Enron, UCI, LANL and DARPA-THEIA. They include attributed, bipartite and provenance graphs, so they are not all homogeneous. History depends on the encoder; earlier observed anomalies can enter later history.

**Reported results:** adding context raises synthetic contextual AUROC from **52.05% to 97.24%**. On LANL, CAWN scores **94.34 ± 0.06%**, compared with TGN's **87.54 ± 3.16%**. On THEIA, DyGFormer scores **90.42%**, compared with TGN's **77.18%**. These comparisons do not identify one universal winner.

**Limits:** validation uses anomaly labels even though fitting uses artificial negatives. Training perturbations and test anomaly generation are different procedures. THEIA has one initialization and a training-time cap. Appendix C shows that good AUROC can coexist with low AP. Its `Recall@k` sets k to the known number of anomalies, not an analyst's review capacity. Injected categories are temporal, contextual, temporal+contextual, structural+contextual, and all three. The missing purely structural category reflects the paper's taxonomy, not a universal rule.

**EdgeBank reminder:** it stores known pairs and treats unseen pairs as unusual. The reviewed version ignores event context and relation semantics, making it a useful simple memory baseline.

**Use for us:** reusable encoders, a context-aware scoring head, negative-generation comparisons and evaluation code. TGN uses memory; CAWN uses temporal walks; TCL uses attention; GraphMixer uses mixing; DyGFormer uses patches and co-occurrence features. They need matching history rules for a fair comparison.

**Source:** [TMLR 2024 record](https://openreview.net/forum?id=8imVCizVEw), [v2 PDF](https://arxiv.org/pdf/2405.18050v2), [local PDF](../../Related%20Papers/Learning%20Based%20Link%20Anomaly%20Detection.pdf): §3.2; §§4.1–4.3; §5.1; Tables 2–5; Appendices A.2/A.3 and C, Tables 12–13.

### Reha et al.

**Idea:** adapt TGN to typed, directed provenance events. Each event includes a source, relation, destination, time and attributes. Hetero-TGN combines type-specific transformations; HGT-TGN uses attention across typed interactions.

**Data and training:** process/file/socket nodes in THEIA and TRACE, with 8 and 10 relations after preprocessing. They contain about **8.416M/10.102M edges** and **211/262 labeled malicious events**. Training predicts observed links against destination replacements of the same node type; anomaly score is `1 − predicted link score`.

**Reported results:** anomaly AUROC on **TRACE/THEIA**, in percent: TGN **85.3/83.5**, no-memory TGN **88.0/85.0**, HGT-TGN **87.6/77.1**. Results use five runs. Added heterogeneity and memory do not consistently improve these experiments; this does not prove either is generally useless.

**Limits:** expert labels may be incomplete. The example threshold gives roughly 2–3% false positives, which is a large workload over millions of events. Link-prediction AUROC against artificial negatives differs from anomaly AUROC on observed events. These processed graphs must not be confused with KAIROS's versions.

**Use for us:** close prior work for our graph setting, typed models, preprocessing and labels. It already combines relation information, but does not separately test the dependency we want to study.

**Source:** [workshop paper](https://openreview.net/forum?id=88tGIxxhsf), [local PDF](../../Related%20Papers/AD%20on%20Heterogenous%20TG.pdf): §§2–4; Table 2/Fig. 3; Appendix A/Table 3 for data; Appendix B and Table 6 for architecture/cost.

### GADY 2023 preprint

**Idea:** train a temporal detector with generated negative interactions. The encoder comes from PINT: node memory, aggregation designed to help distinguish histories, and features that count temporal walks. A three-layer generator takes noise and outputs endpoints/time; extra losses aim for useful and diverse negatives. Higher detector output means more anomalous.

**Data and evaluation:** UCI, Email-DNC and Bitcoin-OTC; chronological 50/50 split and 1/5/10% injected cross-cluster anomalies. Spectral clustering of the whole graph is used to construct test anomalies, which should be disclosed when reusing the setup.

**Reported results and limits:** on UCI at 10%, adding the generator raises AP from **0.4784 to 0.7617**, but lowers AUROC from **0.9656 to 0.9597**. It does not help every metric or establish performance on real-world labeled anomalies. The graph has no semantic relation types in this formulation.

**Use for us:** negative-generation ideas and a temporal encoder reference. Do not attribute PINT's features to a new GADY relation mechanism, or interpret expressivity proofs as guaranteed anomaly performance.

**Source:** [six-author arXiv v1](https://arxiv.org/pdf/2310.16376v1): Method/Experiments, Eqs. 1–8, Table 1 and appendices. [PINT, NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/file/d029c97ee0db162c60f2ebc9cb93387e-Paper-Conference.pdf): §4, Eqs. 7–11, Propositions 9–10.

### GADY local / 2025 submission

**Idea:** the local PDF describes a different design: Prioritization Temporal Aggregation, status features, and a five-layer generator conditioned on source/time/neighborhood information. It generates negative subgraphs rather than the 2023 version's noise-only interactions.

**Data:** UCI, Email-DNC and Bitcoin-OTC with synthetic anomalies. Its results belong to this manuscript, not the 2023 version.

**Source identity:** the author and method description match Yuyang Tian's **2025 XJTU undergraduate-conference submission**. Its record says “under review”; acceptance was not verified. It is not established as an official revision of the six-author 2023 preprint. Keep their methods and results separate.

**Use for us:** possible generation/aggregation ideas. The located demo is closer to this design, but differs in aggregation and retains positional features. We have not matched a checkpoint to either paper's tables. The [supporting notes](01-1-Source-and-Reading-Audit.md#gady-which-version-are-we-using) explain how to cite and reuse it.

**Source:** [local PDF](../../Related%20Papers/GADY%20Unsupervised%20Anomaly%20Detection.pdf), §§III–IV/Table I; [matching manuscript](https://openreview.net/pdf?id=amSCYTOghq), [submission record](https://openreview.net/forum?id=amSCYTOghq).

### KAIROS

**Idea:** given two entities and their earlier activity, predict the current event type. Score the observed type using `−log(predicted type probability)`: an unexpected type receives a larger anomaly score. It then groups suspicious activity into 15-minute windows and investigation graphs.

**Data and history:** processes, files and sockets with 9 event types; TGN memory and earlier typed neighbors, excluding the current event from encoder history. Datasets: StreamSpot, DARPA E3/E5 THEIA/CADETS/CLEARSCOPE and OpTC.

**Reported results and limits:** Table 4 reports **100% window recall** across eight settings, with precision **0.438–1**. This is not 100% event recall. Table 5's manually adjusted labels are a separate analysis. The system assumes trustworthy audit data and suitable benign training data; it does not prove general protection against mimicry, contamination or drift.

**Use for us:** a close example of scoring an observed relation using mixed-relation history. Its window alarms and investigation pipeline are separate from event scoring; we have not adopted its 15-minute choice.

**Source:** [S&P 2024 paper](https://www.vanbastelaer.com/publication/kairos/kairos.pdf): §§4.2–4.4; §5/Tables 4–5; §6; Appendix A.6 for timing.

### ReadGraph

**Idea:** sample heterogeneous subgraphs around an edge, combine relation information with attention, and use a GRU to track changes across snapshots. Training combines label-based classification with structural regularization.

**Data:** Digg following/voting, and Yelp/Amazon reviews, including reverse relations. A reverse edge increases the formal relation count without necessarily adding a new kind of observed behavior.

**Reported results and limits:** it wins five of six AUROC settings, but on Yelp at 5% scores **0.5683**, below RGCN's **0.6162**. It uses labels, including synthetic ones. The Digg/Amazon label construction, test-generation details and Yelp label source need clarification. Its snapshot results do not establish continuous-time scoring using only information available at event arrival.

**Use for us:** direct prior work on relation-aware temporal anomaly detection. No verified implementation was found; do not assume ExpGraph's code is ReadGraph's code.

**Source:** [WWW Companion 2025 paper](https://chenhao-ma.github.io/papers/WWW25readgraph.pdf), [DOI](https://doi.org/10.1145/3701716.3715509): §2/Eqs. 3–6/Fig. 2; §3.1; Table 2; §3.3.

### THGNN

**Idea:** maintain recurrent node states, use relation-specific transformations, and distribute an interaction's influence to earlier neighbors with type-aware attention. Relation channels interact rather than acting as separate detectors.

**Data and scoring:** typed, attributed events from Yelp-Hotel, Yelp-Restaurant, Digg and Epinions. Training uses synthetic anomalies and chronological 80/10/10 splits; original training edges are treated as normal, including on Yelp. It scores an event after incorporating it into node states. Encoding an observed event this way is not automatically leakage; predicting an unseen future link is a different task.

**Reported results and limits:** Table 2 gives AUROC **0.5733** on Yelp-H at original prevalence and **0.7574** on Digg at 10%. Reported variation across Digg/Epinions time periods is not variation across repeated training runs. Ablations do not isolate our intended dependency. The available code also lacks two imported generation scripts.

**Use for us:** a close continuous-time heterogeneous event detector. Reconcile its code/formulas before reproduction. Full text was read through the author copy's extracted text; PDF download and visual table checks were unavailable.

**Source:** [author-uploaded CIKM 2023 text](https://www.researchgate.net/publication/374904434_THGNN_An_Embedding-based_Model_for_Anomaly_Detection_in_Dynamic_Heterogeneous_Social_Networks), [DOI](https://doi.org/10.1145/3583780.3615079): §§2–4, Eqs. 6–11, Tables 1–3. Code evidence is linked in the [supporting notes](01-1-Source-and-Reading-Audit.md#code-we-could-reuse).

### ExpGraph: code review

**Idea seen in code:** combine relation-specific subgraphs, attention across relations, GRUs across snapshots, and learned prototypes—representative behavior patterns. The classifier mixes structural and prototype-based predictions. Training includes classification, structural/prototype regularization and temporal contrastive loss.

**Data and limits:** code covers Digg, Yelp and Amazon. Its generator uses 1=normal, so score direction needs care. The current runner uses test AUROC for stopping/model selection; it needs a separate validation set for a fair experiment. The code generates synthetic edges while the README describes injected labels. These findings concern the inspected code, not a verified account of the published experiments.

**Use for us:** relevant relation-evolution and prototype mechanisms. The indexed author abstract links this repository, but the journal full text, tables and exact relationship to ReadGraph remain unverified.

**Source:** [TKDE 2026 DOI](https://doi.org/10.1109/TKDE.2026.3665892), [indexed author abstract](https://api.openalex.org/works/https://doi.org/10.1109/TKDE.2026.3665892). Exact code links are in the [supporting notes](01-1-Source-and-Reading-Audit.md#expgraph).

### MuSK: preview only

**Idea reported in the preview:** reconstruct node features, meta-path edges and positions, then check suspicious nodes using surrounding subgraphs. A meta-path describes a sequence of node/relation types.

**Data and limits:** process/file/socket provenance graphs; nine settings are claimed across DARPA E3/E4, StreamSpot, Unicorn SC-2 and ACIdata. The exact history policy, score formula, evaluation unit and individual-event scoring remain unverified. No implementation was verified, and no numerical performance claim is adopted from the preview.

**Use for us:** related work on heterogeneous context and reconstruction, with a different reported node/subgraph focus. Full text is still needed.

**Source:** [publisher preview](https://www.sciencedirect.com/science/article/pii/S1389128626007401), [DOI](https://doi.org/10.1016/j.comnet.2026.112728), Computer Networks, October 2026.

## Before we close issue 1.1

- [ ] Obtain ExpGraph and MuSK full texts, update their entries, or record a justified team decision to keep the limited coverage.
- [ ] Have another teammate check the relation classifications, selected results and GADY citations against the linked sources.
- [ ] Record the reviewer, date, corrections and any unresolved concerns below.

Running experiments is later work, not a condition for closing this literature comparison. Code availability and a successful reproduction are different things. We should not claim to be the first heterogeneous or cross-relation temporal anomaly detector based on this review.

**Reviewer:** — | **Date:** —

**Corrections / open concerns:** —

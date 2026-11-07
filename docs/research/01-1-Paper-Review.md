# Issue 1.1 — Paper review

**Team overview:** [Main M1 report](../milestones/01-Research-Foundations.md).


**Status:** Issue 1.1 remains complete; the original review was team-approved on 25 October 2026. The FusionITD addition below (26 October) awaits teammate review before final milestone closure. MuSK remains preview-only.

**Updated:** 26 October 2026

**Goal:** understand what the closest methods already do before we decide what our contribution could be. Our task is to score each observed event using its features and earlier graph history, starting with two relation types.

Start with the table, then read the notes for each paper. AGDiff is a whole-graph generation reference; AIT-ADS is a dataset and alert-analysis reference. Neither is a direct event-scoring baseline. Use [Code and Source Checks](01-1-Paper-Review.md#code-and-source-checks) only when verifying a version or preparing to reuse code. The resulting [issue 1.2 hypothesis](01-2-Main-Hypothesis.md) has been reviewed and approved by the team.

## What we learned so far

- **Our general setting already exists.** Reha et al. and THGNN detect anomalous events in heterogeneous continuous-time graphs.
- **Several methods already combine relation information.** Reha's variants, THGNN and ReadGraph do this in their architecture. KAIROS predicts the current relation from earlier activity. ExpGraph explicitly combines relation information and models its evolution across snapshots.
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
| [ExpGraph](#expgraph) | Edge-centered subgraphs across snapshots, relation-specific GRUs and learned prototypes. | Averages prototype/evolution and meta-path semantic predictions for each edge. | **Explicit:** relation fusion, temporal evolution and multi-level meta-path learning. |
| [FusionITD](#fusionitd) | Daily work/rest graphs, a GRU and retrieved text examples. | Reconstructs behavior graphs and fuses their output with LLM semantic judgments; decisions concern user/windows or days. | **Possible** through jointly encoded behavior features; explicit graph/text fusion is not our event–other-history objective. |
| [MuSK](#musk-preview-only) — preview only | Exact temporal history policy not verified. | Reconstructs graph information, then checks suspicious nodes/subgraphs. | **Reported meta-path modeling**; temporal dependencies unverified. |
| [AGDiff](#agdiff) — generation background | A collection of static attributed graphs; no event history. | Generates pseudo-anomalous graphs and trains a whole-graph classifier. | **No** temporal cross-relation mechanism in the reviewed model. |
| [AIT-ADS](#ait-ads) — data/analysis resource | Timestamped alerts across eight simulated scenarios. | Illustrates detector ranking, alert aggregation and attack-graph extraction. | Heterogeneous alert sources; **not** a learned cross-relation event scorer. |

**How to read the evidence:** numerical results below come from the papers; we have not reproduced them. “Reported result” means an experiment in the paper. Broader statements from the authors remain claims. Relation labels and reuse suggestions are our interpretation. “Not reported” does not mean “not possible.”

## Reading terms

- **Objective vs score:** the objective guides training; the score ranks an observed event's unusualness.
- **Negative samples:** artificial abnormal or nonexistent examples used in training; they need not enter graph history.
- **Memory:** a compressed history summary. Neither memory nor sampled neighbors guarantees access to every past event.
- **Validation vs test:** validation guides model selection; test data assesses the final choice.
- **AUROC vs AP:** both assess ranking; AP is especially sensitive to anomaly prevalence. High AUROC can coexist with poor precision. Recall at the known anomaly count is not an analyst's review budget.
- **Observed vs future events:** incorporating the current event can be valid for scoring it; future-link prediction needs a different update order. Neither permits unavailable future information or target labels.
- **Dataset versions:** GADY's UCI has 13,838 edges; the link-anomaly paper's has 59,835. Reha and KAIROS also use different THEIA versions. Match populations, labels and splits before comparing scores.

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

**Source identity:** this is Yuyang Tian's **2025 XJTU undergraduate-conference submission**, not a verified revision of the six-author 2023 preprint. Acceptance is unverified. Keep their results separate; [version evidence](01-1-Paper-Review.md#source-check-gady-version-verification) is recorded separately.

**Use for us:** possible generation/aggregation ideas. The located demo is closer to this design, but differs in aggregation and retains positional features. We have not matched a checkpoint to either paper's tables. See the [GADY code checks](01-1-Paper-Review.md#source-check-gady-code-checks) before reuse.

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

**Reported results and limits:** Table 2 gives AUROC **0.5733** on Yelp-H at original prevalence and **0.7574** on Digg at 10%. Reported variation across Digg/Epinions time periods is not variation across repeated training runs. Ablations do not isolate our intended dependency. Code completeness is checked in [Code and Source Checks](01-1-Paper-Review.md#source-check-code-we-could-reuse).

**Use for us:** a close continuous-time heterogeneous event detector. Its source-access limits and reproduction checks are recorded in [Code and Source Checks](01-1-Paper-Review.md#source-check-source-coverage).

**Source:** [author-uploaded CIKM 2023 text](https://www.researchgate.net/publication/374904434_THGNN_An_Embedding-based_Model_for_Anomaly_Detection_in_Dynamic_Heterogeneous_Social_Networks), [DOI](https://doi.org/10.1145/3583780.3615079): §§2–4, Eqs. 6–11, Tables 1–3. Code evidence is linked in the [supporting notes](01-1-Paper-Review.md#source-check-code-we-could-reuse).

### ExpGraph

**Idea:** an extension of ReadGraph, adding prototype alignment and multi-level meta-path semantic learning. Sample a typed neighborhood around each target edge, fuse relation information, and use GRUs to track relation-specific structural changes. A second branch learns meta-path information within and across snapshots. Learned prototypes represent common behavior patterns.

**Inputs and history:** typed `(source, relation, destination, optional attributes, snapshot)` edges. Digg has user/story nodes and following/voting relations; Yelp and Amazon have user/hotel or user/item nodes and reviews. Reverse relations bring the counts to **4/2/2**. Table I lists **4,748,185 / 359,052 / 34,686,770 edges**, respectively. Snapshots contain a fixed number of edges; the paper searches **500–2,500 edges per snapshot** and **2–6 snapshots** of context. This is snapshot-based edge scoring, not a demonstrated event-arrival-only protocol.

**Training and score:** label-based classification plus structural regularization, prototype alignment and temporal contrastive losses. Eq. 14 averages two sigmoid predictions, one from prototype-enhanced relational evolution and one from meta-path semantics; **higher means more anomalous in the paper**. Prototype distance supports learning/explanation; it is not the whole final anomaly score.

**Reported results:** Table II reports AUCs of **0.9141** on Digg at 10%, **0.6119** on Yelp at 10.27%, and **0.7759** on Amazon at 10%. ExpGraph leads five of six settings; on Yelp at 5%, RGCN reaches **0.6162** versus ExpGraph's **0.6055**. Table III reports higher explanation fidelity, but the removed components differ between methods. Ablations support several modules on these datasets; they do not isolate one particular cross-relation dependency. Prototype case studies suggest possible explanations, not verified malicious intent.

**Limits and use for us:** close prior work for our setting and direction. Digg/Amazon anomalies are synthetic; Yelp's label source and construction need care. Reverse edges are not independent behavior types. The paper does not clearly report a separate validation split or repeated-run uncertainty. Predefined meta-paths require domain knowledge. Its neighboring-snapshot training loss includes `t+1`; that alone does not prove inference leakage, but event-arrival causality is not established. See the [paper/code differences](01-1-Paper-Review.md#source-check-expgraph) before reuse.

**Source:** [TKDE 2026 DOI](https://doi.org/10.1109/TKDE.2026.3665892), [local 14-page paper](../../Related%20Papers/Explainable_Anomaly_Detection_in_Dynamic_Heterogeneous_Graphs_via_Relation_Evolution.pdf): Introduction/§IV-I for ReadGraph extensions; §§III–IV, Eqs. 3–15 for model/history/score; §V, Tables I–III and Figs. 3–8 for evaluation; §VI for limitations. [Pinned code checks](01-1-Paper-Review.md#source-check-expgraph).

### FusionITD

**What it uses:** CERT r4.2/r5.2, with user/computer nodes and behavior counts aggregated into daily work/rest windows. An edge-aware GNN and GRU reconstruct behavior graphs; a retrieval-augmented LLM analyzes email/web content. Learned weights combine the outputs. The graph branch is self-supervised, but retrieval examples are manually labeled and fusion uses anomaly labels (pp. 5–10).

**Use for us:** learn from its graph mapping and temporal features, and consider an adapted graph-only reference with our two relations. Joint behavior features can learn dependencies; its explicit graph/text fusion differs from our proposed event–other-relation-history objective. It does not establish our novelty. Its cited [LAN baseline](https://arxiv.org/abs/2403.09209) is a useful next check because LAN targets individual activities.

**Reuse limits:** its user/window results are not directly comparable with event-level scores. Do not copy the stated first-150-days-benign assumption: our raw r5.2 audit found 12 labeled session events in that period. Its hosted LLM/embedding setup is outside our local-data scope. No public implementation was verified.

**Source:** [Cybersecurity 2026 paper](https://doi.org/10.1186/s42400-026-00555-w), [local PDF](../../Related%20Papers/FusionITD.pdf): pp. 5–9 for graph, objectives and fusion; pp. 10–11 for setup/results; p. 16 for prompt and availability. See the [dataset notes](../data/02-1-Contents-and-Graph-Mapping.md#graph-context-extensions-and-next-steps) for potential reuse.

### MuSK: preview only

**Idea reported in the preview:** use a masked graph autoencoder to jointly reconstruct node features, meta-path edges and structural positions, then check suspicious nodes using surrounding subgraphs. The authors describe self-supervised learning without attack labels. A meta-path describes a sequence of node/relation types; whether its instances enforce time order is unverified.

**Data and limits:** process/file/socket provenance graphs; nine settings are claimed across DARPA E3/E4, StreamSpot, Unicorn SC-2 and ACIdata. The exact history policy, score formula, evaluation unit and individual-event scoring remain unverified. No implementation was verified, and no numerical performance claim is adopted from the preview.

**Coverage decision — 24 October 2026:** retain as preview-only. Its reported node/subgraph focus is less direct than our closest event-scoring methods, and the full text could not be obtained. Unverified details stay marked; this does not block issue 1.1. Revisit if it becomes directly relevant.

**Source:** [publisher abstract](https://www.sciencedirect.com/science/article/pii/S1389128626007401), [public section snippets](https://www.sciencedirect.com/science/article/abs/pii/S1389128626007401), [DOI](https://doi.org/10.1016/j.comnet.2026.112728), Computer Networks, October 2026.

## Additional papers: generation and alert data

### AGDiff

**Idea:** learn a latent representation of normal graphs, freeze its encoder/decoder, and generate pseudo-anomalous graphs through conditioned latent diffusion. Jointly train the diffusion model and a GIN-based graph classifier using classification and denoising losses.

**Inputs and score:** static adjacency matrices and node features, with no event times or historical node memory. The classifier is trained with **1=normal, 0=generated anomaly**; a higher-is-more-anomalous score therefore needs the opposite direction to its normality output. Diffusion steps are noise/denoising iterations, not graph-event time.

**Data and results:** MUTAG, DD, COX2, ER_MD, SW-620, MOLT-4, PC-3 and MCF-7; minority graph classes are treated as anomalies. Appendix C trains on 80% of normal graphs. Tables 1–2 report means/standard deviations over ten runs: DD AUC **88.23 ± 0.67%** and PC-3 **94.32 ± 2.19%**. On ER_MD, Table 3 reports **91.21%** AUC for AGDiff versus **63.88%** without latent diffusion; that ablation also switches to reconstruction scoring, so it changes more than the generator alone.

**Limits and use for us:** useful for later negative-generation ideas, with no demonstrated temporal or heterogeneous-relation extension. Its eight static datasets do not establish event-level performance. Appendix A gives a conditional divergence argument, not a general guarantee of improvement. Appendix C describes hyperparameter search but no separate validation split or F1-threshold selection procedure. Some baseline numbers in §5.2.1 disagree with Table 1; the values above follow the table. [Exact discrepancies and code availability](01-1-Paper-Review.md#source-check-agdiff) are recorded separately.

**Source:** [ICML 2025 / PMLR record](https://proceedings.mlr.press/v267/cai25l.html), [local 17-page PDF](../../Related%20Papers/Leveraging%20Diffusion%20Model%20as%20Pseudo-Anomalous%20Graph%20Generator%20for%20Graph%20Anomaly%20Detection%20%28AGDiff%29.pdf): §§4–6, Eqs. 7–14, Algorithm 1, Tables 1–3 and Appendices A–F.

### AIT-ADS

**Idea:** publish alerts from Wazuh, Suricata and AMiner over eight variations of simulated multi-step attacks and normal behavior. This is a dataset paper with analysis demonstrations, rather than a new temporal GNN.

**Inputs, history and score:** **2,655,821 alerts** with **93 detector signatures**, from the AIT-LDSv2 logs/network traffic. Formats and available attributes vary by detector. AMiner learns from the first two days, then its models stop updating. Appendix A ranks **detectors**, using alert rates during known attack phases versus normal periods and consistency across scenarios; it does not assign a history-conditioned anomaly score to each alert. SAGE learns attack graphs from alert episodes; AECID incrementally merges similar alert groups. These are different analysis units.

**Labels and evidence:** §3.4 distinguishes attack-time labels from labels matched to underlying events/flows. An alert during an attack interval can still be unrelated, and event labels can be incomplete. Table 1 reports average reductions of **97.73%** for SAGE and **98.93%** for aggregation, after detector/attack-window filtering. These measure alert compression, not anomaly-detection accuracy or preserved recall. The examples use known attack intervals and manually chosen settings; they do not establish an end-to-end live detector.

**Limits and use for us:** useful for alert-workload context and later data feasibility checks. The observations are already detector-selected alerts, not all underlying events; three IDSs or 93 signatures do not automatically define our graph relations. A graph/entity/relation mapping and usable label coverage still need checking. The paper notes that exfiltration is active from the start, so an early period must not automatically be assumed attack-free. We have not selected this dataset for our model.

**Available resources:** [Zenodo dataset](https://zenodo.org/records/8263181), [generation/analysis code](https://github.com/ait-aecid/alert-data-set), and the separate [AIT-LDSv2 source logs](https://zenodo.org/records/5789064). See [labeling and filtering code checks](01-1-Paper-Review.md#source-check-ait-ads) before using the scripts.

**Source:** [CSET 2024 DOI](https://doi.org/10.1145/3675741.3675748), [local 13-page PDF](../../Related%20Papers/Introducing%20a%20New%20Alert%20Data%20Set%20for%20Multi-Step%20Attack%20Analysis.pdf): §§3–5, Table 1, Appendices A–C; printed pp. 41–53. A 2023 preprint/data-release date should not replace the conference citation.

## Background papers

These six papers concern learning or speeding up algorithms; their main ideas and relevant results received a focused review, not a full proof check. Their execution steps are not the arrival times of graph events. They offer ideas, but none is an event-anomaly baseline.

| Paper | Main idea | What is useful here? |
|---|---|---|
| [Neural Execution of Graph Algorithms](../../Related%20Papers/1-%20Neural%20Execution%20of%20Graph%20Algorithms.pdf), supplied ICLR 2020 review version | Imitates BFS, Bellman–Ford and Prim step by step; shares a processor across tasks. Max aggregation did better than tested alternatives when moving from 20-node training graphs to larger ones (§§2–4, Tables 1–3). | Aligning a model with its task and supervising intermediate steps can help. This does not establish that max aggregation improves anomaly detection. |
| [CLRS Benchmark](../../Related%20Papers/2-%20The%20CLRS%20Algorithmic%20Reasoning%20Benchmark.pdf), ICML 2022; [code](https://github.com/google-deepmind/clrs) | CLRS-30 provides typed inputs/outputs and optional intermediate “hints” for 30 algorithms (§§3–4). | Standardized evaluation and tests on larger/unseen inputs. Our task does not automatically have a reference algorithm or hints. |
| [Discrete Neural Algorithmic Reasoning](../../Related%20Papers/3-%20Discrete%20Neural%20Algorithmic%20Reasoning.pdf), ICML 2025; [code](https://github.com/yandex-research/dnar) | Finite states, hard attention and separate scalar operations make selected algorithm executions checkable. Hint-supervised tests reach 1,600-node graphs (§§3–5, Table 1). | Easier-to-inspect computations. Correctness depends on verified transitions; no-hint results are much weaker (§6). |
| [Primal-Dual Neural Algorithmic Reasoning](../../Related%20Papers/4-%20Primal-Dual%20Neural%20Algorithmic%20Reasoning.pdf), He and Vitercik | Represents primal/dual variables as a bipartite graph; learns approximation steps plus optimal small-instance solutions for vertex cover, set cover and hitting set (§§3–5). | Distinguish an architecture that can represent an algorithm from a model that actually learned it. Theorem 4.1/corollaries describe suitable parameterizations, not every trained model. Its two sides are not our two relation types. |
| [Faster Fundamental Graph Algorithms via Learned Predictions](../../Related%20Papers/5-%20Faster%20Fundamental%20Graph%20Algorithms%20via%20Learned%20Predictions.pdf), ICML 2022 | Predicted dual values help start matching/shortest-path algorithms closer to a solution; runtime depends on prediction error. Includes reductions and learnability results (§§1, 3–6). | Evaluate what a prediction helps achieve downstream. Its optimization/runtime guarantees do not provide an anomaly score or false-positive bound. |
| [Which Algorithms Can GNNs Learn? — v2](../../Related%20Papers/6-%20Which%20Algorithms%20Can%20Graph%20Neural%20Networks%20Learn_.pdf), Wittig et al., 23 August 2026 | Gives conditional results on learning algorithms and generalizing to larger graphs, using model capacity, informative data and controlled regularization (§§2–5). | Keep representational ability, learnability and measured success separate. Simply using a GNN does not guarantee generalization. |

## Issue 1.1 completion record

- [x] Coverage settled: ExpGraph reviewed in full; MuSK retained as preview-only by project decision (24 October 2026).
- [x] Team review completed; the comparison was approved as written, as reported by Hussein on 25 October 2026.
- [x] Record the review outcome, reporting date, corrections and remaining limitations below.

Running experiments is later work, not a condition for closing this literature comparison. Code availability and a successful reproduction are different things. We should not claim to be the first heterogeneous or cross-relation temporal anomaly detector based on this review.

**Reviewer:** Project team (individual names not recorded) | **Approval reported:** 25 October 2026

**Corrections / open concerns:** No corrections requested. Existing source-access limits and paper/code discrepancies remain documented for later reuse. Approval completes [issue 1.1](https://github.com/Hsenabbass/ADTG/issues/2); it does not establish novelty or select a mechanism. The [approved issue 1.2 hypothesis](01-2-Main-Hypothesis.md) proposes a provisional candidate for further study.

## Code and source checks

**Updated:** 24 October 2026

Use this reference when verifying a paper version or preparing to reuse code. Summaries, comparisons, background papers and the review checklist live in [Paper Review](#what-we-learned-so-far). No experiments have been reproduced.

### Source check: Source coverage

The reviewed anomaly papers were available in full except **THGNN** (author-uploaded extracted text; no visual PDF table check) and **MuSK** (publisher preview only). MuSK's [coverage decision](#musk-preview-only) is recorded in Paper Review. PINT's encoder sections and the six algorithmic background papers received focused reading, without a full proof audit. KAIROS's appended reviewer/response material is separate from its results.

The local [paper 6](../../Related%20Papers/6-%20Which%20Algorithms%20Can%20Graph%20Neural%20Networks%20Learn_.pdf) is now a valid 76-page arXiv v2 copy. AGDiff's filename omits “Level”, but its PDF title/authors match the PMLR record. Paper section/table references are in Paper Review; PDF page numbers refer to positions in the file.

**Optional evidence log:** [followup-source-records.json](sources/01-1-followup-source-records.json) stores source metadata, inspected code revisions, file checksums and access attempts. It helps identify exactly what was reviewed; it is neither experiment data nor a model configuration. Historical failed lookups do not override the current coverage decisions above. Teammates do not need to read it routinely.

### Source check: GADY version verification

The [OpenReview record](https://openreview.net/forum?id=amSCYTOghq) identifies Yuyang Tian's 2025 XJTU undergraduate-conference submission and matches the local PDF's author/abstract/method description. The API record and local file checksum are preserved in the JSON. Remote PDF download was blocked, so identical file bytes were not established. Neither acceptance nor an official revision relationship to Lou et al.'s 2023 arXiv paper was verified. The demo's anonymous WSDM appendix does not establish acceptance.

### Source check: Code we could reuse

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

No implementation was verified for ReadGraph or MuSK. ExpGraph's repository is linked by its paper; it is not a verified release of the original ReadGraph model. Not finding code is different from proving none exists.

#### Source check: ExpGraph

Architecture locations: [relation/snapshot encoder](https://github.com/anonymous-123a/ExpGraph/blob/7c3d11bdbee47574fa5991a1dd6bf6c1955f6d2e/Component.py#L420), [relation fusion](https://github.com/anonymous-123a/ExpGraph/blob/7c3d11bdbee47574fa5991a1dd6bf6c1955f6d2e/Component.py#L856), [prototypes](https://github.com/anonymous-123a/ExpGraph/blob/7c3d11bdbee47574fa5991a1dd6bf6c1955f6d2e/Component.py#L1014).

The paper and linked code broadly agree on the architecture, but these details require reconciliation before reuse:

- **Prediction:** paper Eq. 14 uses an equal average and higher=anomaly. The [code](https://github.com/anonymous-123a/ExpGraph/blob/7c3d11bdbee47574fa5991a1dd6bf6c1955f6d2e/mode.py#L49) learns a mixing weight, and its generated-data labels use 1=normal. Check score direction end to end.
- **Loss:** paper Eq. 15 prints cross-entropy without a leading minus; code uses PyTorch binary cross-entropy. Paper regularization targets `1 − anomaly score`; code compares reconstructed connectivity to its first prediction branch. Reconcile definitions rather than copying the printed formula.
- **Anomalies:** §V-A2 describes randomly assigning anomalous labels to 10% of Digg/Amazon training edges. The [preparation script](https://github.com/anonymous-123a/ExpGraph/blob/7c3d11bdbee47574fa5991a1dd6bf6c1955f6d2e/prepare_data.py#L51) calls the generator with an initial training fraction of zero, then sorts and splits the generated stream into training/test data. Thus synthetic edges can occur in both splits; this differs from simply relabeling existing edges. The released version is not a verified reproduction of the published tables.
- **Selection:** paper §V-A4 gives 250 epochs, patience 70 and grid search, but does not clearly identify a validation split or early-stopping metric. The inspected runner selects/stops using `snap_test` AUC. This is verified for that code version; the paper does not establish which exact runner produced Table II.
- **Time:** Eq. 13 defines neighboring snapshots as `t−1` and `t+1` during training. [Code sampling](https://github.com/anonymous-123a/ExpGraph/blob/7c3d11bdbee47574fa5991a1dd6bf6c1955f6d2e/utils.py#L269) looks at the target snapshot and preceding snapshots; its [contrastive code](https://github.com/anonymous-123a/ExpGraph/blob/7c3d11bdbee47574fa5991a1dd6bf6c1955f6d2e/Component.py#L66) compares stored snapshots. Using future training neighbors is not automatically test leakage. Still, using a complete target snapshot differs from scoring each event as it arrives.
- **Prototype masking:** Eq. 9 does not clearly show a normal-edge-only mask although the prose describes normal prototypes. Verify the intended population before implementation.

#### Source check: GADY code checks

Check the selected design against:

- [Generator](https://github.com/mufeng-74/GADY/blob/1e8e4503e238f0a6c093c3aba946085aa3959410/modules/GAN.py#L5): two conditioned five-layer branches, unlike the 2023 noise-only design.
- [Aggregation](https://github.com/mufeng-74/GADY/blob/1e8e4503e238f0a6c093c3aba946085aa3959410/modules/embedding_module.py#L256): retains positional features and adds a neighbor-count factor; it is not an exact formula match to the local paper.
- [Losses](https://github.com/mufeng-74/GADY/blob/1e8e4503e238f0a6c093c3aba946085aa3959410/utils/utils.py#L146): reconcile signs, score direction, feature scaling and generator targets with the chosen manuscript.
- [Evaluation](https://github.com/mufeng-74/GADY/blob/1e8e4503e238f0a6c093c3aba946085aa3959410/evaluation/evaluation.py#L23): skips the final batch and averages batch metrics. Check against metrics over the complete event stream. The README also labels a Bitcoin-OTC link “Bitcoin-alpha.”

#### Source check: AGDiff

No official implementation was verified; same-name molecular-geometry repositories are different work. Before reuse, check the KL-loss sign in Eq. 7 and the selection/score details noted in Paper Review. §5.2.1 quotes DD baseline AUCs that differ from Table 1: SIGNET **70.67 vs 59.53**, DO2HSC **66.04 vs 77.12**. The review follows the tables, without silently resolving the discrepancy.

#### Source check: AIT-ADS

Reviewed [README](https://github.com/ait-aecid/alert-data-set/blob/ce927ddaeaa674f6909e1de676fa7dc293e393bd/README.md), [labeling](https://github.com/ait-aecid/alert-data-set/blob/ce927ddaeaa674f6909e1de676fa7dc293e393bd/analyze.py#L160) and [filtering](https://github.com/ait-aecid/alert-data-set/blob/ce927ddaeaa674f6909e1de676fa7dc293e393bd/filter.py#L50). `do_event_labeling = False` is the default; enabling it requires AIT-LDSv2 and AIT-NDS. Missing matches are not verified benign labels. The filter uses a fixed detector list and known attack phases; do not copy this label-based filtering into a detector's evaluation inputs. Distinguish log-event time from alert availability for streaming use. No alert archive was downloaded or scripts executed.

### Source check: Small technical checks for later

Keep these with the implementation work rather than treating printed formulas as ready-to-copy code:

- ReadGraph's displayed cross-entropy lacks the usual leading minus sign.
- MIDAS's printed proof includes a probability-inequality sign that needs checking.

These are reading concerns, not independently verified failures of the methods or their theoretical results.

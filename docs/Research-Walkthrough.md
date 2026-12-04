# ADTG research walkthrough

ADTG studies when explicitly learning dependencies across event types improves anomaly ranking in temporal graphs. We built **Isolation Graph**, a model that learns to predict patterns in earlier activity, and ran two benchmarks. One measures what an added cross-relation training task does within three existing encoders. The other measures Isolation Graph against five baselines. Isolation Graph led the second benchmark at **91.69% mean test area under the receiver operating characteristic curve (AUROC)** across three datasets. The first benchmark found gains and losses from cross-relation training, and the alert queues sometimes favored a simpler model.

Read from [the research question](#the-research-question) through [the benchmark results](#what-the-benchmarks-found) for the project story. Use [reproduction](#verify-replay-and-refit) to check the numbers, or go directly to [the 13 research rubric criteria](#research-rubric). The [M3 benchmark report](milestones/03-Benchmarking-and-Paper.md) contains the frozen settings and full tables. [HTML course presentation](../Presentation/README.md)

## The research question

An analyst receives a file write. Its timestamp and action tell only part of the story. How the same user and machine interacted earlier through logons, device connections, and file activity can make that write ordinary or worth inspecting. We rank events at arrival using the focal event and observations available before its timestamp. The analyst decides what to investigate from the resulting queue.

Poštuvan and colleagues train continuous-time graph models with contrasts that change endpoints, time, or context. We asked whether explicitly training a model to recognize dependencies across event types would improve that ranking. We use **cross-relation training**, or **R**, for this idea. We studied two implementations of it. In existing graph encoders, R adds a comparison between genuine earlier history and a matched substitute from another interaction. In Isolation Graph, R adds questions about another event type’s genuine earlier history. The two experiments answer different questions about the training intervention and the final system. [Prior temporal-link anomaly benchmark](https://arxiv.org/abs/2405.18050) · [Paired training record](benchmarking/03-1-Cross-Relation-Benchmark.md)

## How we arrived at the final model

1. **Build a common comparison.** We adapted a streaming count baseline, a flat Isolation Forest, and temporal graph encoders to rank observed events on chronological splits. Within the graph encoders, we paired training with and without the extra R objective. That gave us a control for graph architecture, ordinary training examples, and evaluation eligibility. [Baseline and paired design](milestones/01-Competitor-Reproduction.md#matched-r-comparison)
2. **Check where the training signal comes from.** Early CERT runs showed that GraphMixer accepted swaps on 5.44% of training targets and DyGFormer on 4.78%. More than 99.5% of accepted swaps in each model replaced logon history. The matching rules gave the experiment a controlled perturbation and left little coverage outside logon. This motivated asking questions about genuine available history in Isolation Graph. [Swap coverage](milestones/01-Competitor-Reproduction.md#cert-swap-coverage-by-relation-pair)
3. **Keep a consistent observation-time feature set.** We retained explicit structural, temporal, and contextual summaries. We checked that ties, time units, and unavailable fields behaved consistently. The original tuned Isolation Graph experiment and its fixed-preprocessing reproduction produced identical scores on their development samples. Those two names identify the same retained configuration. [Preprocessing checks](exploration/02-1-Preprocessing.md#evidence-at-arrival) · [Candidate decision](milestones/02-Component-Exploration.md#candidate-selection)
4. **Test training and scoring choices separately.** On three earlier CERT validation weeks at 50 alerts/day, ordinary-only training and scoring reached 6 of 24 labeled case appearances. The R-trained model reached 9 of 24 when scored with its ordinary questions and 15 of 24 using its combined surprise score. The two scores from the same R-trained model show that the scoring choice mattered on those development folds. The M3 benchmark then tested the chosen configuration with frozen dataset-specific score weights. [Development controls](exploration/02-2-Self-Supervised-Training.md#3-fold-mean-summary-and-case-exchanges-seed42) · [Final scoring configuration](../Final-Benchmark/benchmark.json)

## How Isolation Graph scores an event

Each event is a timestamped, directed connection between entities. A **relation** is its event type, such as file, logon, or device in CERT. The same representation handles users and agents in SPEDIA and processes, files, and network endpoints in ATLAS. Before scoring an event, we assemble history by relation for its source, destination, and exact pair. An availability indicator distinguishes an observed zero from unavailable evidence. Events with the same timestamp cannot affect one another’s scores. [Input definitions](../benchmarks/m3-benchmark-v1.json)

| Feature family | What the model can use when a file event arrives |
| --- | --- |
| Structure | How often this user and machine have interacted in the recent window, and how many other partners appeared in their histories. |
| Time | Seconds since this pair’s last device connection, and how that gap compares with earlier device-to-file gaps on the pair. |
| Context | How often the current action has appeared for the endpoints or pair. CERT also carries the available removable-media marks for file events. |

We use cumulative history and rolling windows. The registered windows are 1 hour, 24 hours, 7 days, and 28 days for CERT and SPEDIA, and 1 minute, 5 minutes, 1 hour, and 4 hours for ATLAS. This lets the representation track recent activity while recording how much reference history was available. [Feature definitions](exploration/02-1-Preprocessing.md#evidence-at-arrival) · [Dataset clock and feature adapter](../tools/m1_fixed_preprocessing.py)

1. **Fit questions on training history.** For each focal relation, we fit 64 isolation trees, each using up to 256 training examples and depth at most eight. A random split asks a yes-or-no question about a history feature. Ordinary questions use the focal relation. Cross-relation questions ask about a different relation. The real feature value determines which branch the event takes. Traversal stops if the next feature is unavailable. [Isolation Graph training](exploration/02-2-Self-Supervised-Training.md#training-and-scoring)
2. **Learn the expected answers.** A Temporal Graph Network, or **TGN**, maintains earlier endpoint memories. We train it to predict each observed branch from the focal attributes, those memories, and the visible history summaries. For every question, the readout masks the queried relation’s explicit history features and availability indicators. Ordinary questions mask the focal relation and cross-relation questions mask the other relation. The earlier endpoint memories for all relations remain inputs. The observed tree branches provide the training targets, so this fit uses no incident labels. [Branch predictor](../tools/m2_isolation_graph.py) · [Final fitting code](../Final-Benchmark/benchmark_ig.py)
3. **Turn unexpected answers into an alert score.** Consider a file write where a tree asks whether the device gap is at most 30 minutes. Suppose the actual answer is no and the model gives no a probability of 7%. That branch contributes about 2.66 units of surprise, the negative natural log of 0.07. We give earlier splits more weight, average across observed branches, and calculate ordinary and cross-relation surprise separately. The example’s threshold and probability are illustrative. [Interactive example](../Presentation/index.html#isolation-graph) · [Scoring code](../Final-Benchmark/benchmark_ig.py)

All final Isolation Graph fits train with both kinds of questions. For **CERT**, the final score uses cross-relation surprise when available and falls back to ordinary surprise otherwise. For **ATLAS and SPEDIA**, it uses ordinary surprise from the R-trained model. The training objective and the quantity used to rank an event are two separate choices. [Frozen scoring weights](../Final-Benchmark/benchmark.json)

## How we ran the benchmarks

| Dataset | Train events | Validation events | Test events | Ranking unit and labeled test support |
| --- | ---: | ---: | ---: | --- |
| CERT r5.2 | 341,674 | 73,214 | 73,218 | Event. 98 labeled events and seven cases. |
| ATLASv2 EDR | 612,501 | 131,250 | 131,250 | Incident node. 34 labeled process nodes among 31,707 nodes. Four scenarios. |
| SPEDIA v2 | 50,575 | 10,839 | 10,836 | Event. 10,244 labeled positives. |

**M3.1 tests the added training objective.** We trained Poštuvan’s TGN, GraphMixer, and DyGFormer with and without R. Each pair shares an initialization seed, ordinary training data and examples, model architecture, and evaluation rows. R-on adds a loss on admissible earlier donor-history swaps. Both arms score genuine histories. We select the epoch separately for each arm using the same validation rule and report R-on minus R-off test AUROC. [Paired definitions](../R-Benchmark/README.md) · [Per-seed paired evidence](../R-Benchmark/results.json)

**M3.2 tests the selected detector.** Isolation Graph competes against MIDAS-R, Isolation Forest, and the R-off arms of the three graph encoders. The count baseline tests how much simple activity bursts explain. The flat forest tests how far tabular history summaries can go. The temporal encoders test alternative ways to model historical interactions. The competitive comparison measures whole configurations. [Final benchmark definitions](../Final-Benchmark/README.md)

For both benchmarks, we fit on chronologically earlier observations with anomaly labels withheld. Validation AUROC selects from three settings per model and seed. Neural models select epoch 1, 3, or 5. Isolation Forest selects 160, 320, or 640 trees. MIDAS-R selects count decay 0.25, 0.5, or 0.75. Each run fixes the selected setting before scoring its test window. The three reported seeds are 42, 43, and 44. [Split manifest](../benchmarks/m3-benchmark-v1.json) · [Selection rules and exposure history](milestones/03-Benchmarking-and-Paper.md#shared-tuning-rule)

**AUROC** measures how often a labeled positive ranks ahead of a benchmark negative, with ties counting as half. CERT and SPEDIA rank events. ATLAS assigns each incident node its highest incident event score, then ranks the nodes. The three-dataset mean weights each dataset equally after averaging the seeds. Separately, each model fills one event queue of up to 100 alerts per source day. The evaluator counts annotated hits and eligible cases or scenarios reached. Those outcomes measure what fits inside the analyst’s review budget. [Evaluator](../benchmarks/benchmark_data.py) · [Exact populations and metrics](milestones/03-Benchmarking-and-Paper.md#shared-evaluation-settings-and-sample-audit)

## What the benchmarks found

### Added cross-relation training

The effects below are test AUROC changes in percentage points, averaged across the three seeds. A positive value means the R-on arm ranked better.

| Encoder | CERT | ATLAS | SPEDIA | Equal-dataset mean |
| --- | ---: | ---: | ---: | ---: |
| Poštuvan’s TGN | −19.44 | +8.20 | −0.35 | −3.86 |
| GraphMixer | +26.50 | +9.60 | −19.35 | +5.58 |
| DyGFormer | −0.01 | −3.50 | +3.25 | −0.09 |

GraphMixer gained on CERT and lost on SPEDIA in every seed. Its CERT gains ranged from 16.52 to 33.06 points and its SPEDIA losses from 13.77 to 24.51 points. DyGFormer’s CERT mean was close to zero, with seed effects from −6.13 to +10.34 points. The 27 pairs support an encoder- and dataset-specific conclusion. They also show why the mean alone can hide marked changes in either direction. [Paired results](../R-Benchmark/results.json)

### Final Isolation Graph comparison

| Dataset or summary | Isolation Graph test AUROC | Strongest comparison baseline by AUROC |
| --- | ---: | --- |
| CERT events | 82.68% | DyGFormer R-off, 70.73% |
| ATLAS incident nodes | 99.03% | Poštuvan’s TGN R-off, 85.94% |
| SPEDIA events | 93.37% | MIDAS-R, 95.15% |
| Equal-dataset mean | **91.69%** | Isolation Forest, 79.01% |

Isolation Graph led overall by 12.68 percentage points and on two datasets. MIDAS-R’s SPEDIA mean was 1.78 points higher. The full ranking comparison can identify a strong candidate for a dataset, while case coverage and alert yield determine what a reviewer receives at the operating limit. [Six-model table](milestones/03-Benchmarking-and-Paper.md#final-model-comparison) · [Per-seed competitive evidence](../Final-Benchmark/results.json)

## What changed at the review budget

On CERT seed 42, a 100-alert daily cap gives both models 1,200 review slots over 12 days. Isolation Graph reached **5 of 7 cases** with **33 labeled event hits**. MIDAS-R reached **1 of 7 cases** with **8 labeled event hits**. The other Isolation Graph seeds reached four and five cases. Even the 33-hit result means 1,167 alerts had no matching annotation. An alert is a lead for an analyst to investigate. [CERT competitive results](../Final-Benchmark/results.json)

| CERT daily cap | Review slots | Isolation Graph labeled hits across seeds | Isolation Graph cases reached |
| ---: | ---: | ---: | ---: |
| 25 | 300 | 11–17 | 1–4 of 7 |
| 50 | 600 | 15–27 | 4–5 of 7 |
| 100 | 1,200 | 30–37 | 4–5 of 7 |

The same scores drive all three queues. Going from 50 to 100 per day doubled reviews and raised mean labeled event hits from 21 to 33.3. Seed 44 reached a fifth case. Case counts for the other seeds stayed the same. On **ATLAS**, Isolation Graph reached 3 of 4 scenarios in every seed. Isolation Forest reached all four in seeds 42 and 43 at the same 200-alert total. The benchmark uses the measured 100/day cap. Evidence of instructor approval for that cap is pending. [Operating results and timings](../Final-Benchmark/operating-results.json)

## Verify, replay, and refit

| Review task | Evidence or command |
| --- | --- |
| Check the published arithmetic and artifacts | From the repository root, run `python3 -B benchmarks/review/reproduce.py verify`. It checks the result summaries, source and split fingerprints, 100/day workload rows, and checkpoint hashes. |
| Regenerate one Isolation Graph score array | Use the [SPEDIA seed 42 quick replay](../benchmarks/README.md#quick-model-replay). Expect 91.58% AUROC. Replay rebuilds the trees and training feature summaries, loads [the selected weights](../Final-Benchmark/weights/README.md), and scores in time order. |
| Refit and compare both benchmarks | Follow the [dataset, setup, and full-run instructions](../benchmarks/README.md#recreate-both-benchmark-tables). The baseline launcher fits and replays 72 jobs. The separate Isolation Graph refits recover its nine rows. |

The team audited metrics from 81 unique saved score arrays, reproduced all nine Isolation Graph score hashes by replaying the bundled checkpoints, and matched the original SPEDIA seed-42 hash in a fresh refit. These are project-side checks. The full independent review run remains pending. Source observations, raw identifiers, answer keys, and per-event scores stay in local ignored storage. [Verification record](milestones/03-Benchmarking-and-Paper.md#verification-and-reproduction)

## Research rubric

Each answer below links the [course research rubric](../Course%20Regulations/EECE490%20-%20Project%20grading%20rubric.pdf) to the work the team carried out and the result a reviewer can check.

### 1. Research problem

We started with a concrete triage decision. A security analyst can review a finite queue and needs to know whether an arriving event warrants attention. The research question for temporal-graph practitioners is whether an explicit objective about the relationship between event types improves that choice. The prior temporal-link benchmark supplies ordinary endpoint, time, and context contrasts. Our added question concerns dependence between, for example, earlier logon history and the observed file event under a shared observation deadline.

We found a practical reason to investigate that gap. In the early CERT GraphMixer and DyGFormer experiments only 5.44% and 4.78% of targets, respectively, admitted the controlled swap. The accepted examples were overwhelmingly from logon history. Researchers choosing a cross-relation objective therefore need to consider what training examples their encoder can support. [Prior benchmark](https://arxiv.org/abs/2405.18050) · [Our swap coverage audit](milestones/01-Competitor-Reproduction.md#cert-swap-coverage-by-relation-pair)

### 2. Question and test

We asked whether adding an R objective changes test AUROC within a given encoder. Each matched comparison keeps the encoder, seed, ordinary examples, and test rows common. Both arms select their epoch under the same three-setting rule. We compare their test AUROC on the same eligible units. Consistent positive differences support the added objective for that model and window. Losses support retaining ordinary training there. Effects that change sign across seeds warrant narrower conclusions.

The test distinguished those outcomes. GraphMixer improved on CERT in all three seeds and regressed on SPEDIA in all three. DyGFormer’s CERT differences changed sign. The separate competitive test answered whether Isolation Graph, with its own scoring design, outperformed alternative detectors. It gave the strongest mean AUROC, while the alert results exposed differences that mattered to the analyst. [Matched test](benchmarking/03-1-Cross-Relation-Benchmark.md) · [Competitive test](benchmarking/03-2-Model-Benchmark.md)

### 3. Credible comparator

We included three kinds of control. The same encoder with ordinary training is the direct comparator for the R intervention. MIDAS-R tests a simple count-based explanation for unusual activity. Isolation Forest and the R-off temporal graph encoders give flat and learned alternatives for the complete detector. The models use common observed rows, chronological partitions, ranking units, review cap, and a three-setting validation allowance. Isolation Forest was the strongest baseline by mean AUROC at 79.01%, and MIDAS-R led on SPEDIA at 95.15%.

The compared methods consume different representations of those observations and have different computational costs. The graph adapters also retain the upstream ordinary training formulation, which applies a sigmoid before a loss that expects raw logits. We observed saturated outputs on earlier development fits. The M3 scores pertain to these implementations and settings. The effect of changing that loss on the M3 ranking remains open. [Baseline setup](../Final-Benchmark/README.md) · [Adapter implementation](../R-Benchmark/models_r.py) · [Development saturation finding](milestones/01-Competitor-Reproduction.md#cert-results)

### 4. Research contribution

We designed Isolation Graph to turn random isolation-tree branches into self-supervised prediction tasks. The tree determines the observed answer from earlier activity. The neural predictor estimates its probability with the queried explicit features withheld. We also implemented the matched donor-swap task as a separate way to test R in existing encoders. This makes the intervention experiment distinct from the whole-detector comparison.

On the three CERT development weeks, ordinary-only training and scoring reached 6 of 24 case appearances. The R-trained model reached 9 when using only its ordinary score and 15 when using its combined score. The last two numbers come from the same fitted model and directly show that the scoring choice changed the observed queue. The first comparison also varies training. These controls motivate the final design. M3 evaluates the selected configuration over its three windows. [Isolation Graph controls](exploration/02-2-Self-Supervised-Training.md#3-fold-mean-summary-and-case-exchanges-seed42) · [Final implementation](../Final-Benchmark/benchmark_ig.py)

### 5. Data and test validity

We pin the CERT, ATLAS, and SPEDIA releases and check their digests and exact chronological boundaries. We keep tied timestamps together and fit without incident labels. Validation labels select the setting before each test replay. The preprocessing fixture appends simultaneous and future rows and checks that the features for the focal query remain identical. The evaluator uses event labels on CERT and SPEDIA and incident-node labels on ATLAS.

Two CERT cases and one labeled ATLAS process appear in both validation and test. We removed the 12 labeled CERT test events belonging to the shared cases from the saved-score audit. The remaining population had 86 positives among 73,206 events. Isolation Graph still led at 80.80% mean AUROC, with DyGFormer R-off next at 69.91%. This check varies the evaluated cases while preserving the trained models. Release reuse, label-informed window selection for CERT and ATLAS, and the earlier availability of the Isolation Graph test results limit claims about unseen incidents. [Frozen split and exposure audit](milestones/03-Benchmarking-and-Paper.md#shared-evaluation-settings-and-sample-audit) · [Causal preprocessing test](../tools/check_m2_preprocessing.py) · [Overlap sensitivity](../Final-Benchmark/operating-results.json)

### 6. Strength of result

We report 27 paired model, dataset, and seed comparisons and 54 rows in the competitive table. We preserve test denominators, per-seed effects, and operational counts. The main competitive difference is 91.69% versus 79.01% mean AUROC for Isolation Graph and Isolation Forest. For GraphMixer, the CERT gain ranged from 16.52 to 33.06 points and the SPEDIA loss from 13.77 to 24.51 points. Both directions were consistent within each of those three-seed comparisons.

DyGFormer’s −0.09 point overall mean combines gains and losses, including direction changes across seeds. We treat that as mixed evidence. The seed spread measures initialization sensitivity within each fixed test window. Inference about variability across independent cases or new releases would need additional windows or case-level analysis. [Paired effect sizes](../R-Benchmark/results.json) · [Competitive per-seed results](../Final-Benchmark/results.json)

### 7. Failure and rival explanations

We measured failures with the available review slots. On CERT, Isolation Graph recovered 19–23 of 24 labeled file events and only 6–9 of 62 labeled device events while spending 351–515 of its 1,200 alerts on device events. On ATLAS, Isolation Forest reached four scenarios in two seeds while Isolation Graph reached three in each. High overall AUROC therefore supports limited conclusions about a particular relation or scenario queue.

For the SPEDIA R regression, we inspected how much extra training support the encoder actually received. Across encoders and seeds only 4–38 swaps were accepted per epoch. The amount of usable training signal and the relevance of the matched contrasts are both plausible explanations. The controlled Isolation Graph timing fixture shows that an unusual history gap can raise the learned surprise when the stream has a recurring pattern. Variation of swap support under matched training conditions would be needed to identify the reason for the SPEDIA regression. [Relation and scenario results](../Final-Benchmark/operating-results.json) · [SPEDIA swap counts](../R-Benchmark/results.json) · [Timing fixture](exploration/02-2-Self-Supervised-Training.md#synthetic-checks)

### 8. Approved constraint

We used analyst review capacity as the operating constraint. On the same CERT scores, 25, 50, and 100 alerts/day gave 300, 600, and 1,200 reviews over 12 source days. Doubling the cap from 50 to 100 increased mean labeled event hits from 21 to 33.3. Only seed 44 gained a case. At 25/day that seed reached one case, giving a concrete example of how a narrower queue can weaken the conclusion.

The executed cap was 100/day. The earlier plan used 50/day. The results establish the measured trade-off, and instructor approval for the 100/day setting remains unverified. Compare methods at the cap the intended reviewer can actually sustain. [Workload table](#what-changed-at-the-review-budget) · [Frozen cap and sensitivity records](../Final-Benchmark/operating-results.json)

### 9. Responsible ML

We addressed **data leakage**, **human oversight**, and **distribution shift**. The most direct threat to the experimental claim is information flowing across time or evaluation boundaries. We checked earlier-only features and quantified the overlap between validation and test, then repeated the CERT ranking calculation after removing the affected labeled test rows. That supports a claim about the remainder of this observed window. Generalization to new incidents remains open.

For human oversight, 33 of 1,200 alerts in the representative CERT run have matching annotations and two labeled cases are missed. The score can order a human review queue. It provides a priority, and intent or incident confirmation requires investigation. For shift, we report the SPEDIA reversal, sparse swaps, and the large positive-class share so reviewers can see why the same precision or intervention outcome may change elsewhere. Raw identifiers, answer keys, and per-event evidence stay local. [Responsible use and limits](milestones/03-Benchmarking-and-Paper.md#responsible-use-and-limits) · [Budget and overlap results](../Final-Benchmark/operating-results.json)

### 10. Research output

We built a detector, two auditable benchmark comparisons, and a reproduction package for researchers in temporal-graph anomaly detection. This walkthrough ties the method to the exact comparison and its evidence. The benchmark report provides the training choices and all result tables. The release includes full aggregate results, the frozen input manifest, nine selected checkpoints, and a runnable replay example. A reviewer can follow a model claim down to the dataset, seed, selected setting, and score hash.

The standalone Research Paper Draft presents the model and both benchmarks for review. Transactions on Machine Learning Research is a possible venue for an expanded study. [Paper draft](../Paper/Draft/paper.pdf) · [Research report](milestones/03-Benchmarking-and-Paper.md) · [Checkpoint index](../Final-Benchmark/weights/README.md)

### 11. Robustness of the claim

We varied the seed, dataset, and size of the daily queue and checked a narrower CERT evaluation population. The broad AUROC result remains an average of three windows. MIDAS-R’s 95.15% SPEDIA AUROC exceeds Isolation Graph’s 93.37% mean. Isolation Graph ranges from 91.58% to 95.88% on SPEDIA, including a seed where it leads MIDAS-R. On ATLAS, moving from node AUROC to scenarios reached at the same event cap favors Isolation Forest in two seeds.

The analysis tests credible ways for the headline to reverse. Differences by event mix, eligible swap support, and which metric the analyst values affect the recommendation. Frozen cross-release transfer remains open. [Competitive result by dataset and seed](../Final-Benchmark/results.json) · [Cap and overlap sensitivity](../Final-Benchmark/operating-results.json)

### 12. Recommendation and depth

Our design decision followed a sequence of experiments. We first tried explicit history swaps under controls and found that strictly matched substitutes were sparse and concentrated on logon. We then built a branch-prediction task using genuine recorded history and checked that the withheld explicit features, timing, and missing history behaved as intended. The matched development scores motivated the final Isolation Graph configuration. In M3, its mean ranking led, but the best ranking by AUROC did not always deliver the best queue.

Our recommendation is to test R per encoder and dataset and to select a model using the outcome that matters at the actual review cap. For example, the evaluated CERT queue supports including Isolation Graph, while ATLAS scenario coverage gives a reason to use Isolation Forest in some settings. Revisit the choice when case-level gains disappear, history is sparse, or the available review time changes. [Design path](#how-we-arrived-at-the-final-model) · [Operational evidence](#what-changed-at-the-review-budget)

### 13. Independent reproduction

We supply the source revisions and split hashes, environment pins, commands, selected model tensors, and expected outputs. The quick check validates aggregates and hashes. The SPEDIA replay rebuilds causal inputs and regenerates rankings from the included weights. A full reproduction fits the baseline jobs and refits Isolation Graph. The baseline comparison allows 0.10 percentage points of numeric variation in AUROC and average precision and requires identical queue counts. On the reference machine we also compare exact score hashes.

The project-side audit reevaluated 81 saved rankings, reproduced the nine packaged Isolation Graph score hashes, and reproduced SPEDIA seed 42 with a refit. An independent reviewer can start from the same version and follow the recorded commands. A completed independent full rerun and its environment record are pending. [Reproduction guide](../benchmarks/README.md) · [Model hashes and selected checkpoints](../Final-Benchmark/weights/README.md) · [Team contributions](../README.md#team-contributions)

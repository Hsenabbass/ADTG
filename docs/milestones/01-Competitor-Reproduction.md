# M1 — Competitor reproduction and R hypothesis

Updated December 4, 2026. Active. M1 asks when explicit cross-relation training improves anomaly ranking and whether ADTG's relation-specific Temporal Graph Network (TGN) can use it more effectively than GraphMixer and DyGFormer. The five model families completed development comparisons on CERT r5.2, SPEDIA v2, THEIA E3, and ATLASv2 EDR. The effect of R varies across encoders, datasets, and metrics. Native competitor reproduction and project-owner review are pending. [Execution plan](../../Plan/Milestones/01-Competitor-Reproduction.md) · [Reading library](../../Reading%20Library/README.md)

**Recommended next step.** Use crossed-history R as the common diagnostic for GraphMixer, DyGFormer, and ADTG TGN. Compare TGN with shared and relation-specific memory to test what the design adds. Keep the original benchmark and swap experiments as evidence for this recommendation. [Crossed-history comparison and handoff](../01-1-Crossed-History.md) · [CERT results](#cert-results) · [SPEDIA results](#spedia-results) · [THEIA results](#theia-results) · [ATLAS results](#atlasv2-edr-results)

## Course project backup

The four development tables are ready to report with their evaluation populations and limits. Use paired R-on and R-off rows to describe within-model effects, together with queue hits where available. The evidence supports dataset-specific conclusions and motivates the matched TGN memory test. Independent reproduction and the common final benchmark are pending. [CERT](#cert-results) · [SPEDIA](#spedia-results) · [THEIA](#theia-results) · [ATLAS](#atlasv2-edr-results)

## Benchmark goal and evidence required

R is the training intervention that asks a model to distinguish genuine other-relation history from a matched alternative. Both R-on and R-off receive typed history and score genuine observed events. This comparison tests the effect of the training intervention under identical evidence, ordinary training, and scoring.

1. **Measure the value of R.** Compare R-on with R-off within each design. Measure which annotated events and cases enter or leave the queue, where gains concentrate, and where the model has too little cross-relation evidence to benefit.
2. **Test the reason for building ADTG.** We hypothesize that separate memory for each relation preserves relevant observations through periods dominated by another relation. For example, a short window full of logons can lose an earlier device event that helps interpret a file open. Compare otherwise matched TGN variants with shared and relation-specific memory, each with R-off and R-on. Measure whether separate memory improves genuine-pair ranking and increases the downstream gain from R. The present graph runs motivate this hypothesis. The memory comparison is pending. [Proposed test and interpretation](../01-1-Crossed-History.md#recommended-follow-up)
3. **Test benchmark performance.** Compare the finalized ADTG TGN with the strongest eligible comparator on the same chronological evaluation rows, observation deadline, alert budget, and declared tuning allowance. On CERT, use case recall in a shared queue of 50 alerts per source day as the headline. Report event hits, precision and recall, average precision (AP), relation-level results, and runtime. Use the dataset-specific units for SPEDIA, THEIA, and ATLAS described below. Freeze the population and success criterion before examining the final scores. A benchmark win and a larger R effect are separate claims. [Final model benchmark](../benchmarking/04-2-Model-Benchmark.md)

The existing runs are development evidence. MIDAS-R led the original CERT case-recall and SPEDIA AUROC comparisons. DyGFormer R-on led THEIA AUROC, while ADTG TGN R-off led THEIA AP. GraphMixer R-on led ATLAS node AUROC, while Isolation Forest surfaced the most ATLAS scenarios. The final comparison needs a chronological evaluation with documented prior exposure and a reproducible freeze. [Verification and handoff](#verification-and-handoff)

## Competitor shortlist

All five model families rank observed events using the event itself and earlier observations. In the original development benchmark below, GraphMixer and DyGFormer use Poštuvan et al.'s continuous-time link anomaly detection trainer. Their R-on arms use the strict swap policy, which preserves the positions of other-relation history tokens. ADTG TGN uses its matched relation-block swap in that benchmark. The later crossed-history pilot freezes the two graph encoders and fits new scoring heads. [Poštuvan et al., Sections 4–5](https://arxiv.org/html/2405.18050v2#S4) · [ADTG methods](../Three-Relation-Study.md#models) · [Crossed-history protocol](../01-1-Crossed-History.md#tested-protocol)

| Candidate | Why it belongs | Role in the R comparison |
| --- | --- | --- |
| **GraphMixer** | Its mixer uses recent interactions and their elapsed times. | The matched swap acts on recent interaction tokens. The longer aggregation is constant with the zero raw node features used in CERT. [GraphMixer implementation](https://github.com/timpostuvan/CTDG-link-anomaly-detection/blob/de599d13401da64a55357332956b479d853e83d0/models/GraphMixer.py#L115) |
| **DyGFormer** | It uses first-hop sequences and how often neighbors occur in both endpoints' histories. It had the highest average rank on the two datasets with naturally occurring anomalies in Poštuvan et al.'s benchmark. | The matched swap acts on both first-hop sequences before padding. The encoder recomputes neighbor co-occurrence from the resulting inputs. [Benchmark, Table 5](https://arxiv.org/html/2405.18050v2#S5.T5) · [DyGFormer implementation](https://github.com/timpostuvan/CTDG-link-anomaly-detection/blob/de599d13401da64a55357332956b479d853e83d0/models/DyGFormer.py#L110) |
| **MIDAS-R** | It scores bursts on pairs and endpoints with streaming counts. The existing CERT adaptation led the selected classical configurations on pooled validation average precision under its own protocol. | Retain the fixed-counting baseline for reference. Its score comes from a counting rule without a fitted objective. [Upstream MIDAS-R core](https://github.com/Stream-AD/MIDAS/blob/8193235187bfd44ff4188721d4be5a913b231edc/src/RelationalCore.hpp) · [ADTG classical results](https://github.com/Hsenabbass/ADTG/blob/2aff9f1/docs/results/classical-3rel/full-run/README.md) |
| **Isolation Forest** | It scores unusual combinations of focal attributes and earlier typed history summaries using randomly split trees. | Fit the unsupervised reference on observed training features. [ADTG methods](../Three-Relation-Study.md#models) |
| **ADTG TGN** | It combines persistent relation-specific endpoint memory with typed history summaries. | Use matched arms with the same inputs and ordinary objective. R-on adds a contrast that substitutes one other-relation block. [ADTG methods](../Three-Relation-Study.md#models) |

LAN and ReadGraph remain methodological precedents. LAN uses anomaly labels in its training loss and expects prepared inputs. The related ExpGraph release uses snapshots and reports an NVIDIA A40 setup. The public repositories showed no license for adaptation during the shortlist review. [LAN paper](https://arxiv.org/abs/2403.09209) · [LAN release](https://github.com/Li1Neo/LAN) · [ReadGraph paper](https://chenhao-ma.github.io/papers/WWW25readgraph.pdf) · [ExpGraph release](https://github.com/anonymous-123a/ExpGraph)

## Reproduce the shortlisted methods

**GraphMixer and DyGFormer.** Use the public MIT-licensed anomaly trainer and the companion Temporal Graph Benchmark (TGB) fork pinned below. The upstream setup uses Python 3.9, PyTorch 2.0.0, and PyTorch Geometric 2.3.0. The checked-in requirements refer to Compute Canada builds and an SSH dependency. The documented CUDA wheel commands target an NVIDIA environment. The pinned source archives also passed a one-epoch synthetic smoke check on macOS CPU with Python 3.13, PyTorch 2.10, PyTorch Geometric 2.3.0, and pandas 2.3.3. The upstream environment and native result still need reproduction. Local smoke evidence is under `local_outputs/m1-competitors/smoke/`. [Trainer revision](https://github.com/timpostuvan/CTDG-link-anomaly-detection/tree/de599d13401da64a55357332956b479d853e83d0) · [TGB fork revision](https://github.com/timpostuvan/TGB-link-anomaly-detection/tree/3688cc67b1f8851fb4c1916fcff3587b5e9a2716) · [Requirements](https://github.com/timpostuvan/CTDG-link-anomaly-detection/blob/de599d13401da64a55357332956b479d853e83d0/requirements.txt)

**TGN Wikipedia example.** The upstream two-epoch configuration completed on the Apple M3 Pro CPU. It used 110,232 training interactions. The validation and test populations each had 24,802 interactions, including 1,181 injected anomalies that alter time, structure, and context. Model seed 2023, anomaly generator seed 44, one anomaly set, and learning rate 0.0001 were used. The checkpoint selected by validation area under the receiver operating characteristic curve (AUROC) scored **80.94% test AUROC, 12.09% average precision, and 13.46% recall at 1,181 alerts**. The trainer recorded 119.77 seconds for training and validation and 4.82 seconds for test scoring. [Example configuration](https://github.com/timpostuvan/CTDG-link-anomaly-detection/blob/de599d13401da64a55357332956b479d853e83d0/experiments/example.yaml)

PyTorch 2.10 required a local compatibility loader for TGN's serialized node memory. It uses restricted loading with an explicit list of allowed memory types. The pinned training source and example settings were retained. The trainer initializes the input projections before setting the seed, and validation scores differed across the two attempts. Treat the completed run as a one-run setup check. The ignored directory `local_outputs/m1-competitors/tsc-tgn-wikipedia/` holds the dataset checksum, configuration, loader, trainer log, checkpoint, and native result. [Input projection initialization](https://github.com/timpostuvan/CTDG-link-anomaly-detection/blob/de599d13401da64a55357332956b479d853e83d0/utils/DataLoader.py#L389) · [Trainer seed placement](https://github.com/timpostuvan/CTDG-link-anomaly-detection/blob/de599d13401da64a55357332956b479d853e83d0/train_tgb_linkanomdet.py#L143)

For native reproduction, select GraphMixer, DyGFormer, and Wikipedia in the paper configuration. Use the chronological 70/15/15 experiment with injected anomalies that alter time, structure, and context. The published test targets are **97.04% AUROC** for GraphMixer and **98.89%** for DyGFormer. The paper uses three initializations and three injected anomaly sets, with a learning-rate search and validation AUROC for selection. Record any reduced run budget and the measured gap. GraphMixer requests up to 2,000 prior neighbors in one of its lookups. [Paper configuration](https://github.com/timpostuvan/CTDG-link-anomaly-detection/blob/de599d13401da64a55357332956b479d853e83d0/experiments/experiment.yaml) · [Published results, Table 4](https://arxiv.org/html/2405.18050v2#S5.T4)

**MIDAS-R.** Use the public Apache-2.0 C++ repository. Build the demo with CMake and select `RelationalCore`, since the demo defaults to MIDAS-F. Use the bundled DARPA stream of 4,554,344 records and the paper's two hash functions, 2,719 buckets, and 0.5 decay. Record the hash seed and compare AUROC with the paper's approximate **0.95**. Keep the released sketch and the exact-count CERT adaptation identifiable in the evidence. The latter must score a timestamp group from its earlier state before committing that group. [MIDAS revision](https://github.com/Stream-AD/MIDAS/tree/8193235187bfd44ff4188721d4be5a913b231edc) · [Demo source](https://github.com/Stream-AD/MIDAS/blob/8193235187bfd44ff4188721d4be5a913b231edc/example/Demo.cpp) · [Published DARPA experiment](https://arxiv.org/html/1911.04464#S5)

## Development benchmark setup

Run the development commands from the repository root. The completed comparisons used Python 3.13 on macOS CPU. The core versions were NumPy 2.4.6, pandas 2.3.3, scikit-learn 1.8.0, and PyTorch 2.10.0. The graph encoders load the trainer and TGB fork from `local_outputs/m1-competitors/sources/`. Extract each [pinned revision](#reproduce-the-shortlisted-methods) there using the archive's repository-and-revision folder name. The graph imports use PyTorch Geometric 2.3.0. ATLAS uses DuckDB 2.0.1 to read the Parquet export. The historical commands use the environment path `local_outputs/m1-competitors/.venv-smoke/`. Use your virtual environment's Python executable for a fresh checkout. [Environment setup](../../README.md#run-the-experiments)

The [CERT split commands](#materialize-the-frozen-data) specify the local answer-key and observation layout. The split sections for [SPEDIA](#spedia-v2-development-split), [THEIA](#theia-e3-development-split), and [ATLAS](#atlasv2-edr-development-split) identify the prepared inputs. Keep datasets, answer keys, and per-event evidence in ignored local storage. The tables report area under the receiver operating characteristic curve (AUROC) over the full ranking, or the named subset, and average precision (AP) where recorded. CERT, SPEDIA, and THEIA rank events. ATLAS ranks nodes for these metrics and keeps an event queue for the alert budget.

## Fixed CERT development splits

Use `m1-development-v1` for the shared CERT comparison. The same population can support M2 component trials. Each pair uses contiguous observations for a seven-day warmup, training, and then a 168-hour validation window. Validation begins one source-clock second after the last training observation. All rows tied at that last second stay in training. The three pairs have disjoint observation intervals, including warmup. The timestamps use the CERT source clock.

| Pair | Warmup starts at midnight | Training starts at midnight | Last training event, inclusive | Validation stops, exclusive | Train events | Validation events |
| --- | --- | --- | --- | --- | ---: | ---: |
| August | 2010-06-22 | 2010-06-29 | 2010-08-10 23:56:43 | 2010-08-17 23:56:44 | 302,850 | 50,219 |
| October | 2010-08-19 | 2010-08-26 | 2010-10-09 23:56:44 | 2010-10-16 23:56:45 | 307,809 | 49,086 |
| December | 2010-10-17 | 2010-10-24 | 2010-12-08 23:56:57 | 2010-12-15 23:56:58 | 303,824 | 47,548 |

The selected windows preserve all observations and all six actions. Across training and validation, file accounts for 24.3–25.4% of events, logon for 51.0–51.9%, and device for 23.6–24.1%. Each validation week has annotations in all three relations and covers cases from at least three scenario families. Compare the counts below when interpreting recall. The annotation mix varies naturally over time, with device events making up most training positives. The only annotated file write in the validation weeks occurs in October.

| Pair | Annotated training events (file / logon / device) | Training cases | Annotated validation events (file / logon / device) | Validation cases |
| --- | ---: | ---: | ---: | ---: |
| August | 339 (71 / 50 / 218) | 15 | 104 (16 / 8 / 80) | 8 |
| October | 969 (181 / 68 / 720) | 20 | 81 (39 / 22 / 20) | 9 |
| December | 656 (170 / 70 / 416) | 19 | 83 (17 / 6 / 60) | 7 |

The selection used event volumes and answer-key coverage before model runs. Treat the resulting scores as label-informed development evidence. The three pairs end before the earlier three-relation study's validation starts. Two cases have distinct events in both the August and October validation weeks. Within each pair, some cases span training and validation. Training labels were used for aggregate coverage checks.

Initialize each method from its pair's warmup. Fit learned parameters on training observations with labels withheld. Start validation with state built from the chronological warmup and training prefix under frozen parameters. Score each timestamp group using its focal fields and earlier observations, then add the genuine observations to history. Use the same prepared observations for all models. [Current causal replay rules](../Three-Relation-Study.md#chronological-split)

### Report after each run

Use one shared queue of 50 alerts per source day across the three relations, with ties broken by relation name and raw event ID. Each pair has seven source dates with enough events to fill 350 review slots. Calculate event-level AUROC over the full validation ranking, with ties counting as half a win in comparisons between annotated positives and negatives. For each pair, report event precision (hits divided by alerts), event recall (hits divided by annotated events), and case recall (cases reached divided by annotated cases). Include pooled average precision and per-relation results alongside the alert metrics. [Evaluation definitions](../Three-Relation-Study.md#evaluation)

Record wall-clock seconds for preparation and replay, parameter fitting where applicable, validation scoring, and label evaluation, plus total elapsed seconds. Record the machine, device, and thread settings. For MIDAS-R, count the warmup and training-stream updates as replay. Report the arithmetic mean of each time, precision, and recall measure across the three pairs, giving each pair equal weight. If using repeated seeds, average within a pair first. Keep the per-pair denominators and results with the mean.

### Materialize the frozen data

From the repository root, use Python 3.13 with `requirements.txt` installed.

```sh
python3.13 -B tools/prepare_m1_splits.py --data Data/CERT --output local_data/m1-development-v1
```

Use a fresh destination when rematerializing. The [materializer](../../tools/prepare_m1_splits.py) checks source and answer archive digests and writes `manifest.json` with exact boundaries, per-relation and per-action counts, and export digests. Each pair has `observations/{warmup,train,validation}.csv.gz` and a separate `evaluation/labels.csv.gz`. The scorer reads the observation files. The evaluator joins the label file on relation and raw event ID after scoring. Keep the exports in ignored local storage.

## Compare on the shared task

<details>

<summary>Initial baseline and fixed CERT runner details</summary>

### Initial baseline runs

Run the three fixed folds as concurrent jobs for one model at a time on the Apple M3 Pro CPU, with two numerical threads per job. Use seed 42. These runs establish development references. Use the final checkpoint after ten passes over each full training split, with Adam at learning rate 0.001 and chronological batches of 200 events. The learned models use the pinned upstream encoders and contextual compatibility head. The CERT adapter supplies the six action indicators and two removable-media flags as edge attributes and uses zero raw node features.

The GraphMixer run uses the published configuration with 20 recent interaction tokens, 2,000 neighbors for the node-feature aggregation, 60-dimensional features, two mixer layers, and dropout of 0.4. DyGFormer uses the published 32-position limit, patch size one, 50-dimensional node and time features, a 20-dimensional channel, one transformer layer, two heads, and dropout of 0.1. Retain the pinned trainer's ordinary structural, time, and context perturbations and loss. The adapter uses each trainable parameter once in Adam. Freeze the model after the last epoch. Rank genuine validation observations by negative compatibility logit using a strict earlier-time neighbor cutoff. Use the relation-separated, one-hour exact-count MIDAS-R configuration from the earlier CERT baseline run, with decay 0.5. [Upstream configurations](https://github.com/timpostuvan/CTDG-link-anomaly-detection/blob/de599d13401da64a55357332956b479d853e83d0/experiments/experiment.yaml) · [MIDAS-R configuration](https://github.com/Hsenabbass/ADTG/blob/2aff9f1/docs/Full-Stream-Classical.md#detectors-and-locked-grid)

The CPU adapter simplifies GraphMixer's long aggregation because all raw node features are zero, so each projected neighbor has the same value. Before fitting, a fixture matched native outputs and gradients within floating-point tolerance. Batched DyGFormer neighbor counts matched the native counts exactly. A tied-time fixture verified the earlier-only cutoff. [CERT learned-model adapter](../../tools/m1_cert_learned.py)

The baseline run used no tuning on the three validation weeks. All nine score files were frozen before evaluation against the answer keys. Mean case recall at 50 alerts per day is the primary comparison. A numerical improvement on these development folds requires higher mean case recall than the strongest eligible baseline under the same contract. Practical improvement and final acceptance remain separate decisions.

For the original three models, the [runner](../../tools/run_m1_baselines.py) verified export and checkpoint digests. A second evaluation rebuilt the queues and reproduced overall and relation-level alert counts. The three folds overlapped within each model and those model groups ran in order.

```sh
OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  local_outputs/m1-competitors/.venv-smoke/bin/python -B tools/run_m1_baselines.py \
  --data local_data/m1-development-v1 \
  --sources local_outputs/m1-competitors/sources --output runs/m1-baselines-v1
```

The ignored `runs/m1-baselines-v1/` directory holds the frozen contract, checkpoints, scores, and `results.json` with per-relation measures, case coverage, and timing by phase. Use a fresh output directory to refit.

### ADTG TGN on the fixed splits

The ADTG pair uses relation-specific memory, earlier typed history summaries, matched contrasts, and an Adam learning rate of 0.003. Both arms fit for ten epochs with seed 42, use the final checkpoint, and rank by negative compatibility logit. R-on adds the relation-block objective with weight 0.5. Each ADTG fold prepared one replay and fit R-off followed by R-on. All fold jobs overlapped with one numerical thread each. The reported per-fold time for each ADTG arm includes the shared preparation. [ADTG study methods](../Three-Relation-Study.md#models) · [Concurrent runner](../../tools/run_m1_tgn.py)

```sh
OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  local_outputs/m1-competitors/.venv-smoke/bin/python -B -u tools/run_m1_tgn.py \
  --data local_data/m1-development-v1 --sources local_outputs/m1-competitors/sources \
  --baselines runs/m1-baselines-v1 --output runs/m1-tgn-v1
```

The combined runner also evaluated Poštuvan's TGN on CERT. That earlier comparison used the pinned example settings, with whole source seconds kept in one batch. Its checkpoints, phase timings, and metrics remain in `runs/m1-tgn-v1/`. The current comparison uses the ADTG TGN pair from the same run. [Released configuration](https://github.com/timpostuvan/CTDG-link-anomaly-detection/blob/de599d13401da64a55357332956b479d853e83d0/experiments/example.yaml) · [Poštuvan CERT adapter](../../tools/m1_cert_postuvan_tgn.py)

### Isolation Forest on the fixed splits

Run the existing unsupervised ADTG Isolation Forest on the three fixed splits to check device coverage. It uses the focal event attributes and the same earlier-only typed history summaries as the ADTG TGN. The forest fits on observed events with seed 42 and 320 trees, drawing 2,048 rows per tree. Rank validation events by negative forest sample score. The three jobs ran concurrently with one thread each, and all three score files were frozen before opening labels. [Original study model](../Three-Relation-Study.md#models) · [Fixed-fold runner](../../tools/run_m1_isolation_forest.py)

```sh
OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  local_outputs/m1-competitors/.venv-smoke/bin/python -B -u tools/run_m1_isolation_forest.py \
  --data local_data/m1-development-v1 --prior-results runs/m1-tgn-v1/results.json \
  --output runs/m1-isolation-forest-v1
```

The ignored `runs/m1-isolation-forest-v1/` directory holds the contract, frozen scores, forest checkpoints, and updated `results.json` for Isolation Forest and the models evaluated earlier.

</details>

### Matched R comparison

Freeze the comparison contract and the criterion for outperforming competitors before viewing new common-task scores. Specify the observed target events, chronological populations, admissible evidence, score deadline, training and tuning allowance, tie-breaking, metrics, and primary improvement criterion. Use case recall at the shared 50-alert daily budget as the operational headline. Include event precision and recall, pooled average precision, per-relation results, and cost. Record the proposed held-forward protocol and any data exposure that affects its use. [Current evaluation contract](../Three-Relation-Study.md#evaluation)

For each compatible model, fit R-on and R-off with identical typed evidence, architecture, ordinary objective and examples, seed, training schedule, and score procedure. R-on adds an objective that distinguishes genuine other-relation history from a matched replacement. Both arms score genuine evidence. If the backbone needs an adapter, share it across the two versions. A model can remain a competitor when a meaningful matched R intervention is unavailable. Treat comparisons that vary access to other-relation history as evidence about input availability. The matched R pair measures the effect of adding the objective.

#### GraphMixer and DyGFormer

Use GraphMixer and DyGFormer for the competitor R trials. Run R-on on all three fixed folds and use the saved R-off checkpoints. The matched scorer reproduced all six R-off score arrays exactly. Fit R-on from the same initialization with the same ten epochs, batches, ordinary contrast draws, and optimizer steps. Use the same compatibility head for both passes. The existing ADTG contrast loss uses the genuine and altered raw logits at weight 0.5. Separate the donor and auxiliary-dropout random draws from the ordinary training draws. [ADTG contrast loss](../../tools/matched_r_training.py#L339) · [Training adapter](../../tools/m1_cert_learned.py)

Sample one other relation uniformly per training event and hold the choices fixed across epochs. Try at most 16 strictly earlier focal-relation edges as donor pairs. Use up to four recent observations per endpoint, four draws from the latest 512 earlier focal-relation events, and four draws from the full earlier focal-relation prefix. Query both donor endpoints in the chosen relation at the focal time. Match the logarithmic activity-volume bands for the user, computer, and exact pair. Compare the latest visible selected-relation event ages in logarithmic bands on both sides.

Combine the donor's selected-relation events with the focal pair's other-relation events under the existing chronological order. Take each encoder's original history window. Require other-relation tokens to stay at the same positions and retain the same padding. GraphMixer's 20-token window must change an event age or edge attributes. DyGFormer's limit is 31 earlier interactions plus the focal endpoint on each side. Remap donor endpoint identities consistently and reject collisions between distinct copied neighbors. Recompute co-occurrence from the final sequences and preserve the original batch padding widths. Use the first admissible swap. If none survives, use the ordinary objective alone for that event. Both arms score genuine histories at validation. [Swap planner and history adapter](../../tools/m1_cert_r.py)

Record requested, visible, and accepted counts for each directed relation pair. A choice is visible when the native history window contains a token from the selected relation. The counts refer to distinct training targets. The same accepted targets contribute once per epoch. Outcomes measure the effect of R under each adapter's accepted training population. Both arms score the full validation stream. The small correctness check compared the visible histories with native reads and checked causal cutoffs, unchanged padding, and a finite auxiliary loss in both models.

```sh
OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  local_outputs/m1-competitors/.venv-smoke/bin/python -B -u tools/run_m1_r.py \
  --data local_data/m1-development-v1 --sources local_outputs/m1-competitors/sources \
  --baselines runs/m1-baselines-v1 --output runs/m1-r-v1
```

All six R-on jobs ran concurrently with two numerical threads each. The earlier R-off jobs ran three at a time. R-on wall times include donor preparation and exclude the separate R-off score check. The ignored `runs/m1-r-v1/` directory holds the run contract, frozen checkpoints and scores, and `results.json` with per-split and per-relation metrics, case changes, and coverage. Independent reconstruction matched the daily queues, annotated hits, average precision, score digests, and swap counts. [Run and evaluation code](../../tools/run_m1_r.py)

### CERT results

The table gives each of the August, October, and December validation folds equal weight. Case recall, event precision, and event recall use 50 alerts per day. Mean average precision (AP) averages the AP of each full validation ranking. Wall time includes preparation, fitting or replay, validation scoring, and label evaluation. The runs used different concurrency, which affects comparisons of wall time. R coverage counts the targets with an accepted R contrast in each epoch across the 914,483 training targets. A dash denotes a run without R contrasts.

| Method | Mean AUROC | Mean case recall | Mean precision | Mean event recall | Mean AP | Mean wall time (s) | R coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MIDAS-R | 72.69% | 32.67% | 1.81% | 7.20% | 1.17% | 0.96 | — |
| Isolation Forest | 74.67% | 7.41% | 0.86% | 3.70% | 0.84% | 9.49 | — |
| GraphMixer R-off | 56.02% | 4.76% | 0.10% | 0.40% | 0.21% | 1,284.69 | — |
| GraphMixer R-on | 55.29% | 17.39% | 0.38% | 1.54% | 0.28% | 2,286.06 | 49,703 (5.44%) |
| DyGFormer R-off | 63.06% | 16.93% | 0.76% | 3.25% | 0.55% | 2,896.19 | — |
| DyGFormer R-on | 51.66% | 14.81% | 0.57% | 2.47% | 0.54% | 3,733.24 | 43,735 (4.78%) |
| ADTG TGN R-off | 43.90% | 7.41% | 0.57% | 2.47% | 0.46% | 199.76 | — |
| ADTG TGN R-on | 57.44% | 30.56% | 2.48% | 9.61% | 1.21% | 302.93 | 496,052 (54.24%) |

Each fold cell below gives AUROC and the number of cases reached out of the annotated cases in that fold. The event denominators were 104 in August, 81 in October, and 83 in December. The full metric and timing breakdown remains in the saved run records.

| Method | August AUROC · cases | October AUROC · cases | December AUROC · cases |
| --- | ---: | ---: | ---: |
| MIDAS-R | 62.95% · 2/8 | 83.95% · 4/9 | 71.15% · 2/7 |
| Isolation Forest | 61.11% · 0/8 | 94.34% · 2/9 | 68.55% · 0/7 |
| GraphMixer R-off | 54.80% · 0/8 | 58.44% · 0/9 | 54.81% · 1/7 |
| GraphMixer R-on | 56.76% · 1/8 | 55.58% · 1/9 | 53.53% · 2/7 |
| DyGFormer R-off | 63.25% · 0/8 | 69.27% · 2/9 | 56.65% · 2/7 |
| DyGFormer R-on | 46.76% · 0/8 | 63.52% · 4/9 | 44.70% · 0/7 |
| ADTG TGN R-off | 31.97% · 0/8 | 69.69% · 2/9 | 30.04% · 0/7 |
| ADTG TGN R-on | 55.24% · 2/8 | 62.52% · 6/9 | 54.55% · 0/7 |

Isolation Forest led mean AUROC. MIDAS-R led mean case recall and its 19 event hits were all file events. The ADTG TGN improved on both measures with R-on and found 26 annotated events, including 24 file events. GraphMixer R-on increased case recall and slightly lowered AUROC. DyGFormer R-on lowered both means. Across the eight configurations, the separate alert queues reached 3 of 8 cases in August, 7 of 9 in October, and 3 of 7 in December. Isolation Forest found the two distinct device hits across 160 annotated device events.

The six GraphMixer and DyGFormer R-off checkpoints ended training with loss near 0.6931. Their genuine-class sigmoid outputs were below one in ten million throughout validation. Ranking by negative logit preserves variation, and the saturation limits architectural conclusions. The pinned trainer passes sigmoid outputs to a loss that expects logits. [Pinned training loop](https://github.com/timpostuvan/CTDG-link-anomaly-detection/blob/de599d13401da64a55357332956b479d853e83d0/train_tgb_linkanomdet.py#L509)

#### CERT swap coverage by relation pair

| Focal event → replacement history | Requested per model | GraphMixer accepted | DyGFormer accepted |
| --- | ---: | ---: | ---: |
| File → logon | 114,321 | 25,812 | 24,647 |
| File → device | 114,091 | 129 | 7 |
| Logon → file | 234,076 | 7 | 5 |
| Logon → device | 233,708 | 48 | 26 |
| Device → file | 109,081 | 47 | 15 |
| Device → logon | 109,206 | 23,660 | 19,035 |
| **All** | **914,483** | **49,703 (5.44%)** | **43,735 (4.78%)** |

The chosen relation was present in the genuine model window for 551,222 GraphMixer targets and 608,174 DyGFormer targets. Logon history accounted for 99.54% and 99.88% of accepted swaps, respectively. GraphMixer accepted 17,202, 17,112, and 15,389 swaps across August, October, and December. DyGFormer accepted 15,203, 14,783, and 13,749. Each accepted target contributed in all ten epochs. This coverage limits the comparison to a policy concentrated on logon history.

## SPEDIA v2 development split

Use all 72,250 events in the pinned SPEDIA v2 CSV. Its six relations are command, device, email, file, HTTP, and session. Endpoints are user and agent. A missing user receives an unknown identity scoped to its agent. The action vocabulary comes from training, with a reserved category for an unseen action. Use the chronological 70/15/15 split below and keep tied timestamps together. History is read strictly before each event's source-clock second. The dataset includes synthetic events derived from CERT. [SPEDIA v2 release](https://zenodo.org/records/15525713)

| Split | First event | Last event, inclusive | Events | Labeled anomalous |
| --- | --- | --- | ---: | ---: |
| Train | 2025-03-06 11:46:28.000 | 2025-03-28 12:15:42.000 | 50,575 | 23,106 |
| Validation | 2025-03-28 12:18:07.330 | 2025-03-30 11:28:54.000 | 10,839 | 8,191 |
| Test | 2025-03-30 11:28:59.000 | 2025-03-30 19:45:22.120 | 10,836 | 10,244 |

Use the same fixed MIDAS-R and Isolation Forest settings as CERT. Fit the six neural arms for ten epochs with seed 42, preserving the ordinary objective and initialization within each R pair. Use the CERT architectures with SPEDIA's action fields. Adam uses a learning rate of 0.003 for ADTG TGN and 0.001 for GraphMixer and DyGFormer. Both latter models use batches of 200. Each R-on arm uses weight 0.5. Validation AUROC selects each checkpoint, with the earliest epoch breaking ties. Replay the prefix before scoring the test, keeping validation and test scoring batches separate. The DyGFormer arms ran concurrently. The verified GraphMixer comparison reuses the R-off checkpoint and scores it with the same batch boundaries as R-on. [TGN runner](../../tools/run_m1_spedia.py) · [Competitor runner](../../tools/run_m1_spedia_competitors.py)

Use the CSV at `Data/SPEDIA/v2/logs_SPEDIA_annotated_en.csv` as `--data` for both runners. Run `tools/run_m1_spedia.py` first with a fresh `--output`. Pass that output to `tools/run_m1_spedia_competitors.py` as `--tgn-run`, along with `--sources local_outputs/m1-competitors/sources` and a separate `--output`. This fits MIDAS-R, Isolation Forest, and GraphMixer. Run the competitor runner again with a fresh output and `--prior-competitors` pointing at the preceding competitor output to add DyGFormer. Use the strict and R-off rows for the retained comparison.

### SPEDIA results

Full-test AUROC covers all 10,836 test events. Seen-agent AUROC covers the 2,471 events whose agents appeared in training, with 1,879 labeled positives and all 592 negatives. The unseen-agent reference scores unseen agents above seen agents and ties scores within each group. All 8,365 unseen-agent test events carry positive labels. R coverage is the share of 50,575 training events with an accepted R contrast per epoch. SPEDIA v2 supplies event labels for this comparison. CERT case recall uses its separate incident annotations.

| Method | Full-test AUROC | Seen-agent AUROC | R coverage | Selected epoch |
| --- | ---: | ---: | ---: | ---: |
| MIDAS-R | 94.13% | 92.85% | — | — |
| Isolation Forest | 87.17% | 75.90% | — | — |
| GraphMixer R-off | 34.90% | 19.75% | — | 9 |
| GraphMixer R-on | 53.29% | 41.22% | 13 (0.03%) | 1 |
| DyGFormer R-off | 17.02% | 31.38% | — | 7 |
| DyGFormer R-on | 80.12% | 70.47% | 4 (0.01%) | 10 |
| ADTG TGN R-off | 16.17% | 9.02% | — | 5 |
| ADTG TGN R-on | 72.00% | 60.84% | 11,438 (22.62%) | 5 |
| Unseen-agent reference | 90.83% | 50.00% | — | — |

MIDAS-R led both measures and was the only retained model above the unseen-agent reference on the full test. Isolation Forest ranked second on seen agents. R-on improved both measures over R-off in all three graph encoder pairs. DyGFormer R-on led the learned graph variants, with four accepted swaps per epoch. The test covers one afternoon, 94.54% of its events are labeled anomalous, and the fits use one seed. The four swaps and the concentration of positive labels limit how far the DyGFormer gain generalizes.

## THEIA E3 development split

Use the ProvCTDG v1.0.0.0 prepared THEIA E3 release. Preserve directed edges, a common node namespace, eight system call relations, and integer millisecond timestamps. Poštuvan's first and median labeled anomaly timestamps define the cutoffs. History advances only after every event at the current timestamp has been scored. Keeping the first cutoff's entire timestamp group in validation moves one unflagged event from the benchmark's training side. [Prepared release](https://github.com/JakubReha/ProvCTDG/releases/tag/v1.0.0.0) · [Published protocol](https://arxiv.org/html/2405.18050v2#S5.SS1)

| Period | Events | Labeled anomalous |
| --- | ---: | ---: |
| History before fitting | 3,463,037 | 0 |
| Fitting targets | 400,124 | 0 |
| Validation | 3,208,013 | 107 |
| Test | 1,345,013 | 104 |

The fitting window contains the final approximately 400,000 pre-validation events, with the whole starting timestamp included. All eight relations occur in it. MIDAS-R updates counts over the full stream. Isolation Forest and the three graph encoders use the shared fitting window. The neural pairs use seed 42 and ten epochs. Select epoch 5 or 10 by AUROC on all validation events, using epoch 5 on a tie. Preserve donor endpoint types for R contrasts. GraphMixer and DyGFormer also preserve the swapped positions, endpoint direction, and historical neighbor types. The TGN replaces one non-focal relation block using matched earlier activity volumes. [Runner](../../tools/run_m1_theia.py) · [Graph encoders](../../tools/m1_theia_graph.py) · [ADTG TGN](../../tools/m1_theia_tgn.py)

Report full-test AUROC, average precision, and labeled events found at 50 alerts per 24-hour dataset-clock day. Each partial day receives 50 alerts. Source row order breaks score ties. Measure R coverage as accepted training targets per epoch divided by 400,124. The test covers roughly 28 hours and all 104 labeled positives fall in its first 18 minutes. All 104 also have at least one endpoint absent from the pre-validation history. The unseen-endpoint reference gives these events the same score as other events with an unseen endpoint. Seen-endpoint AUROC is undefined because that subset has no positives. The prepared release contains event flags, so this comparison reports event hits.

Extract `edges.csv` and `attributed_nodes.csv` to `Data/THEIA/E3/darpa_theia_0to24/`. With `tools/run_m1_theia.py`, use a fresh shared `--output` and run `midas-r`, `isolation-forest`, `graphmixer-off`, `graphmixer-on`, `dygformer-off`, `dygformer-on`, `adtg-tgn-off`, `adtg-tgn-on`, and `unseen-endpoint` as separate jobs. Start Isolation Forest before the TGN jobs and let it finish building the shared evidence. Run `collect` against that output after all nine jobs finish.

### THEIA results

AUROC and average precision cover all 1,345,013 test events, including 104 labeled anomalies. Hits use 100 alerts across two partial dataset-clock days. The four hits for the unseen-endpoint reference depend on source row order among tied scores.

| Method | Full-test AUROC | Average precision | Hits at 50 per day | R coverage | Selected epoch |
| --- | ---: | ---: | ---: | ---: | ---: |
| DyGFormer R-on | 79.45% | 0.02183% | 0 | 8,724 (2.18%) | 5 |
| DyGFormer R-off | 79.30% | 0.01762% | 0 | — | 10 |
| ADTG TGN R-off | 78.40% | 0.55450% | 0 | — | 10 |
| Isolation Forest | 74.46% | 0.04206% | 0 | — | — |
| ADTG TGN R-on | 74.30% | 0.02788% | 0 | 27,903 (6.97%) | 5 |
| GraphMixer R-off | 60.48% | 0.01362% | 0 | — | 10 |
| GraphMixer R-on | 52.57% | 0.01052% | 0 | 8,462 (2.11%) | 5 |
| Unseen-endpoint reference | 51.59% | 0.00799% | 4 | — | — |
| MIDAS-R | 17.06% | 0.00462% | 0 | — | — |

DyGFormer R-on led AUROC by 0.15 percentage points over R-off. R-on lowered both full-ranking metrics for ADTG TGN and GraphMixer. ADTG TGN R-off had the highest average precision. The five model families found zero labeled events at the daily alert budget. This comparison uses one seed and one test window, with every test positive concentrated near the start of the window.

The run contract, epoch 5 and 10 model checkpoints, frozen scores, and aggregate `results.json` are under the ignored `runs/m1-theia-v1/` directory. In the M1 environment, `python3 tools/run_m1_theia.py collect` checks dataset and score checksums, reconstructs the metrics, and verifies checkpoint selection and matched initialization. All nine score sets passed these checks.

## ATLASv2 EDR development split

Use the PIDSMaker Parquet export in `Data/ATLASv2/EDR/`. Preserve the 21 operation types and the direction of every edge in a shared file, process, and network-flow node catalog. Join event endpoints by index and verify the associated hash against the node table. Join annotation rows by process UUID and index. Floor the nanosecond timestamps to integer milliseconds. Treat events in the same millisecond as simultaneous for history reads, and retain the original nanosecond timestamp and UUID order for alert ties. [Prepared export](https://huggingface.co/datasets/pidsmaker/datasets) · [PIDSMaker dataset guide](https://ubc-provenance.github.io/PIDSMaker/guide/datasets/#atlasv2_edr)

| Period | UTC dates | Events |
| --- | --- | ---: |
| History before fitting | July 15–17, 2022 | 1,021,537 |
| Fitting targets | Tail of July 15–17 | 400,002 |
| Validation | July 18 | 529,020 |
| Test | July 19–20 | 752,581 |

The first four export days precede the labeled processes. The split uses the UTC dates of the supplied Parquet partitions in chronological order. The fitting window includes the final 400,000 events before validation and the rest of the first fitting millisecond. All 21 operations occur in that window. MIDAS-R consumes the complete stream. Isolation Forest and the neural encoders fit on the shared 400,002 targets. Each neural pair starts from the same seed 42 initialization and scores with the fixed epoch 10 checkpoint. Benign validation has no positives for AUROC-based checkpoint selection. The R-on arms use the THEIA policies. GraphMixer and DyGFormer use strict positional swaps, and ADTG TGN uses the matched relation-block swap. [Original ATLASv2 paper](https://arxiv.org/abs/2401.01341) · [Runner](../../tools/run_m1_atlas.py)

The 89 annotation rows resolve to 48 unique process nodes across ten scenarios. Every labeled process appears in test, and none appears in the preceding history. Compute AUROC and average precision over all 168,361 nodes incident to a test event. A node receives the maximum score of its incident test events. The remaining 168,313 nodes are unmarked by the supplied labels. For the alert-budget comparison, take up to 50 scored events per UTC day, including the partial final day. Count alerts with a labeled endpoint, unique labeled processes found, and distinct scenarios found out of ten using the case files' node membership. The node annotations support those counts across the test period. They do not establish that every incident event is anomalous. Report R coverage per epoch against the 400,002 fitting targets.

All eight configurations passed a one-epoch smoke run on a separate 13,905-event subset covering 16 operations. Full-split preparation built the causal history features for all 21 operations and verified all three swap plans without fitting on the full data. The plans accepted 2,844 GraphMixer swaps (0.71%), 2,539 DyGFormer swaps (0.63%), and 8,560 ADTG TGN swaps (2.14%) out of 400,002 targets each.

The `audit` command verifies the input and prints the split and checksums. Use a fresh output directory for a reproduction. The parallel launcher prepares the shared evidence once and runs the five families concurrently. Each neural family runs R-off and R-on in sequence to limit peak memory use. Omit `--parallel` for serial execution. Rerunning with the same output verifies and skips completed configurations. Full-run model times measure wall time after the shared history features were cached, with other families running concurrently.

```bash
local_outputs/m1-competitors/.venv-smoke/bin/python tools/run_m1_atlas.py run \
  --parallel --output runs/m1-atlas-reproduction-v1
```

Use `smoke` in place of `run` and a separate output directory for a one-epoch setup check.

### ATLASv2 EDR results

The comparison scored 752,581 test events and ranked 168,361 incident nodes, including all 48 labeled processes. The alert budget yielded 100 alerts over two UTC days. The alert-hit column counts events with a labeled endpoint.

| Method | Node AUROC | Node average precision | Alert hits | Labeled processes found | Scenarios found | R coverage | Wall time (s) |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| GraphMixer R-on | 92.23% | 0.25460% | 0 | 0 | 0/10 | 2,844 (0.71%) | 1,976.3 |
| GraphMixer R-off | 91.28% | 0.27324% | 0 | 0 | 0/10 | — | 1,866.4 |
| DyGFormer R-on | 88.93% | 0.16865% | 2 | 2 | 1/10 (s4) | 2,539 (0.63%) | 5,596.3 |
| ADTG TGN R-on | 84.71% | 0.18528% | 1 | 1 | 1/10 (m6) | 8,560 (2.14%) | 2,168.9 |
| ADTG TGN R-off | 84.37% | 0.46792% | 5 | 3 | 2/10 (m6, s4) | — | 2,104.2 |
| Isolation Forest | 78.47% | 1.62476% | 15 | 7 | 3/10 (m5, m6, s4) | — | 47.1 |
| DyGFormer R-off | 73.21% | 0.73008% | 7 | 4 | 2/10 (m6, s4) | — | 3,568.3 |
| MIDAS-R | 39.43% | 0.02284% | 0 | 0 | 0/10 | — | 2.4 |

On this split and seed, R-on raised node AUROC and lowered node average precision in all three matched pairs. DyGFormer showed the largest AUROC gain at 15.72 percentage points. DyGFormer and ADTG TGN each found one fewer scenario with R-on. Isolation Forest led node average precision and found all three scenarios surfaced by any configuration at this budget.

The full run took about 2 hours 33 minutes. The run contract, epoch 10 checkpoints, score arrays, per-pair swap counts, and aggregate `results.json` are under the ignored `runs/m1-atlas-v1/` directory. Two shared source files changed in the workspace after the workers started. Collection used the source files in `frozen-tools/` whose 12 checksums matched the original contract. The collector verified all eight score sets, recomputed the test metrics, and checked matched initialization and fit schedules without retraining. Where the original local archive is available, repeat that check with the frozen source.

```bash
PYTHONPATH=tools local_outputs/m1-competitors/.venv-smoke/bin/python \
  runs/m1-atlas-v1/frozen-tools/run_m1_atlas.py collect --output runs/m1-atlas-v1
```

## Verification and handoff

The canonical comparison in `runs/m1-canonical-results-v2/results.json` records the retained rows, per-fold metrics, and source score checksums. A separate evaluation rebuilt all 24 retained CERT alert queues and reproduced the event and case counts. It verified event-level AUROC from the 24 CERT score arrays, eight SPEDIA model configurations, and the SPEDIA diagnostic reference. The frozen model outputs were used throughout this documentation check.

| Evidence | Ignored local directories |
| --- | --- |
| CERT splits and observed-event exports | `local_data/m1-development-v1/` |
| CERT score arrays, checkpoints, per-relation hits, and phase times | `runs/m1-baselines-v1/`, `runs/m1-tgn-v1/`, `runs/m1-isolation-forest-v1/`, `runs/m1-r-v1/` |
| SPEDIA split contracts, checkpoints, scores, and relation-pair coverage | `runs/m1-spedia-v2/`, `runs/m1-spedia-competitors-verified-v2/`, `runs/m1-spedia-dygformer-v2/` |
| THEIA split contract, checkpoints, full validation and test scores, and swap coverage | `runs/m1-theia-v1/` |
| ATLAS split contract, frozen model source files, checkpoints, scores, and swap coverage | `runs/m1-atlas-v1/` |
| Crossed-history split contracts, paired heads, score arrays, and aggregate diagnostics | `runs/m1-crossed-history-v1/` |

The earlier coverage audit and relaxed-swap pilots are under `runs/m1-relaxed-swap-coverage-v1/`, `runs/m1-relaxed-r-pilot-v1/`, and the SPEDIA run artifacts above. Include the earlier classical split, file-only pilot, and capped development comparisons in the exposure inventory before selecting a held-forward population. [Classical validation population](https://github.com/Hsenabbass/ADTG/blob/2aff9f1/docs/results/classical-3rel/full-run/README.md#evaluation-population) · [File-only pilot](https://github.com/Hsenabbass/ADTG/blob/4b38663/docs/File-Context.md#chronological-evaluation) · [Capped splits and earlier exposure](../01-1-Crossed-History.md#comparison-populations)

The next contributor should start with the [crossed-history handoff](../01-1-Crossed-History.md#handoff-and-reproduction) and check that the same pairs can be constructed for the TGN memory comparison. Earlier M1 evidence remains relevant to component work. The original CERT queues surfaced two distinct device events, and position-matched graph swaps rarely replaced file or device history. The project owner reviews the comparator recommendation and the next protocol before acceptance. [M2 plan](../../Plan/Milestones/02-Component-Exploration.md)

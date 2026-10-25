# Issue 1.1 — Code and source checks

**Updated:** 24 October 2026

Use this reference when verifying a paper version or preparing to reuse code. Summaries, comparisons, background papers and the review checklist live in [Paper Review](01-1-Paper-Review.md). No experiments have been reproduced.

## Source coverage

The reviewed anomaly papers were available in full except **THGNN** (author-uploaded extracted text; no visual PDF table check) and **MuSK** (publisher preview only). MuSK's [coverage decision](01-1-Paper-Review.md#musk-preview-only) is recorded in Paper Review. PINT's encoder sections and the six algorithmic background papers received focused reading, without a full proof audit. KAIROS's appended reviewer/response material is separate from its results.

The local [paper 6](../../Related%20Papers/6-%20Which%20Algorithms%20Can%20Graph%20Neural%20Networks%20Learn_.pdf) is now a valid 76-page arXiv v2 copy. AGDiff's filename omits “Level”, but its PDF title/authors match the PMLR record. Paper section/table references are in Paper Review; PDF page numbers refer to positions in the file.

**Optional evidence log:** [followup-source-records.json](sources/01-1-followup-source-records.json) stores source metadata, inspected code revisions, file checksums and access attempts. It helps identify exactly what was reviewed; it is neither experiment data nor a model configuration. Historical failed lookups do not override the current coverage decisions above. Teammates do not need to read it routinely.

## GADY version verification

The [OpenReview record](https://openreview.net/forum?id=amSCYTOghq) identifies Yuyang Tian's 2025 XJTU undergraduate-conference submission and matches the local PDF's author/abstract/method description. The API record and local file checksum are preserved in the JSON. Remote PDF download was blocked, so identical file bytes were not established. Neither acceptance nor an official revision relationship to Lou et al.'s 2023 arXiv paper was verified. The demo's anonymous WSDM appendix does not establish acceptance.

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

No implementation was verified for ReadGraph or MuSK. ExpGraph's repository is linked by its paper; it is not a verified release of the original ReadGraph model. Not finding code is different from proving none exists.

### ExpGraph

Architecture locations: [relation/snapshot encoder](https://github.com/anonymous-123a/ExpGraph/blob/7c3d11bdbee47574fa5991a1dd6bf6c1955f6d2e/Component.py#L420), [relation fusion](https://github.com/anonymous-123a/ExpGraph/blob/7c3d11bdbee47574fa5991a1dd6bf6c1955f6d2e/Component.py#L856), [prototypes](https://github.com/anonymous-123a/ExpGraph/blob/7c3d11bdbee47574fa5991a1dd6bf6c1955f6d2e/Component.py#L1014).

The paper and linked code broadly agree on the architecture, but these details require reconciliation before reuse:

- **Prediction:** paper Eq. 14 uses an equal average and higher=anomaly. The [code](https://github.com/anonymous-123a/ExpGraph/blob/7c3d11bdbee47574fa5991a1dd6bf6c1955f6d2e/mode.py#L49) learns a mixing weight, and its generated-data labels use 1=normal. Check score direction end to end.
- **Loss:** paper Eq. 15 prints cross-entropy without a leading minus; code uses PyTorch binary cross-entropy. Paper regularization targets `1 − anomaly score`; code compares reconstructed connectivity to its first prediction branch. Reconcile definitions rather than copying the printed formula.
- **Anomalies:** §V-A2 describes randomly assigning anomalous labels to 10% of Digg/Amazon training edges. The [preparation script](https://github.com/anonymous-123a/ExpGraph/blob/7c3d11bdbee47574fa5991a1dd6bf6c1955f6d2e/prepare_data.py#L51) calls the generator with an initial training fraction of zero, then sorts and splits the generated stream into training/test data. Thus synthetic edges can occur in both splits; this differs from simply relabeling existing edges. The released version is not a verified reproduction of the published tables.
- **Selection:** paper §V-A4 gives 250 epochs, patience 70 and grid search, but does not clearly identify a validation split or early-stopping metric. The inspected runner selects/stops using `snap_test` AUC. This is verified for that code version; the paper does not establish which exact runner produced Table II.
- **Time:** Eq. 13 defines neighboring snapshots as `t−1` and `t+1` during training. [Code sampling](https://github.com/anonymous-123a/ExpGraph/blob/7c3d11bdbee47574fa5991a1dd6bf6c1955f6d2e/utils.py#L269) looks at the target snapshot and preceding snapshots; its [contrastive code](https://github.com/anonymous-123a/ExpGraph/blob/7c3d11bdbee47574fa5991a1dd6bf6c1955f6d2e/Component.py#L66) compares stored snapshots. Using future training neighbors is not automatically test leakage. Still, using a complete target snapshot differs from scoring each event as it arrives.
- **Prototype masking:** Eq. 9 does not clearly show a normal-edge-only mask although the prose describes normal prototypes. Verify the intended population before implementation.

### GADY code checks

Check the selected design against:

- [Generator](https://github.com/mufeng-74/GADY/blob/1e8e4503e238f0a6c093c3aba946085aa3959410/modules/GAN.py#L5): two conditioned five-layer branches, unlike the 2023 noise-only design.
- [Aggregation](https://github.com/mufeng-74/GADY/blob/1e8e4503e238f0a6c093c3aba946085aa3959410/modules/embedding_module.py#L256): retains positional features and adds a neighbor-count factor; it is not an exact formula match to the local paper.
- [Losses](https://github.com/mufeng-74/GADY/blob/1e8e4503e238f0a6c093c3aba946085aa3959410/utils/utils.py#L146): reconcile signs, score direction, feature scaling and generator targets with the chosen manuscript.
- [Evaluation](https://github.com/mufeng-74/GADY/blob/1e8e4503e238f0a6c093c3aba946085aa3959410/evaluation/evaluation.py#L23): skips the final batch and averages batch metrics. Check against metrics over the complete event stream. The README also labels a Bitcoin-OTC link “Bitcoin-alpha.”

### AGDiff

No official implementation was verified; same-name molecular-geometry repositories are different work. Before reuse, check the KL-loss sign in Eq. 7 and the selection/score details noted in Paper Review. §5.2.1 quotes DD baseline AUCs that differ from Table 1: SIGNET **70.67 vs 59.53**, DO2HSC **66.04 vs 77.12**. The review follows the tables, without silently resolving the discrepancy.

### AIT-ADS

Reviewed [README](https://github.com/ait-aecid/alert-data-set/blob/ce927ddaeaa674f6909e1de676fa7dc293e393bd/README.md), [labeling](https://github.com/ait-aecid/alert-data-set/blob/ce927ddaeaa674f6909e1de676fa7dc293e393bd/analyze.py#L160) and [filtering](https://github.com/ait-aecid/alert-data-set/blob/ce927ddaeaa674f6909e1de676fa7dc293e393bd/filter.py#L50). `do_event_labeling = False` is the default; enabling it requires AIT-LDSv2 and AIT-NDS. Missing matches are not verified benign labels. The filter uses a fixed detector list and known attack phases; do not copy this label-based filtering into a detector's evaluation inputs. Distinguish log-event time from alert availability for streaming use. No alert archive was downloaded or scripts executed.

## Small technical checks for later

Keep these with the implementation work rather than treating printed formulas as ready-to-copy code:

- ReadGraph's displayed cross-entropy lacks the usual leading minus sign.
- MIDAS's printed proof includes a probability-inequality sign that needs checking.

These are reading concerns, not independently verified failures of the methods or their theoretical results.

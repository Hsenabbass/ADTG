# 3.3 — Results and paper

Updated December 4, 2026. The team presented the two completed benchmarks and prepared the [Research Paper Draft](../../Paper/Draft/paper.pdf). The [project walkthrough](../Research-Walkthrough.md) brings together the research question, the choices that led to the final model, the results, and the detailed rubric answers. [M3.1](https://github.com/Hsenabbass/ADTG/issues/47) and [M3.2](https://github.com/Hsenabbass/ADTG/issues/48) are closed. [M3.3](https://github.com/Hsenabbass/ADTG/issues/49) remains open for independent reproduction and manuscript review.

## Submission evidence

| Deliverable | Where to find it |
| --- | --- |
| Research Paper Draft | [Compiled manuscript](../../Paper/Draft/paper.pdf), [LaTeX source](../../Paper/Draft/paper.tex), and [bibliography](../../Paper/Draft/references.bib). The [project walkthrough](../Research-Walkthrough.md) and [M3 benchmark report](../milestones/03-Benchmarking-and-Paper.md) record the supporting evidence. |
| Presentation and ownership | [Course deck and rehearsal notes](../../Presentation/README.md) and the [team contribution record](../../README.md#team-contributions). |
| Benchmark evidence | [Paired graph results](../../R-Benchmark/results.json), [competitive results](../../Final-Benchmark/results.json), [Isolation Graph selection evidence](../../Final-Benchmark/ig-r-on-results.json), and [budget, relation, overlap and cost evidence](../../Final-Benchmark/operating-results.json). |
| Reproduction and model access | [Clean-checkout instructions](../../benchmarks/README.md), [frozen split manifest](../../benchmarks/m3-benchmark-v1.json), [pinned requirements](../../requirements-tgn.txt), and [nine downloadable checkpoints](../../Final-Benchmark/weights/README.md). |

The course uses Path B for research. The [regulations, pp. 2–5](../../Project%20Regulations.pdf) call for a structured GitHub README, documented setup, reproducible experiments, evidence records, model access where appropriate, a presentation, and individual contributions. The [grading slides, pp. 2–4 and 9–10](../../Course%20Regulations/EECE490%20-%20Project%20grading%20slides.pdf) specify a GitHub URL by midnight December 4 Beirut time and allow submissions in formats that let the instructor check the work. Grading assigns 55 points to the evidence review, 35 to instructor team review, and 10 to individual presentation and defense. The root walkthrough gives one representative result, a difficult case, and an independently runnable command.

## Build the manuscript

With TeX Live, `latexmk`, and the `urlbst` bibliography styles installed, run this from the repository root. The compiled draft goes to `Paper/Draft/build/paper.pdf`.

```sh
cd Paper/Draft
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build paper.tex
```

## Research rubric evidence

The [research rubric, pp. 3–4](../../Course%20Regulations/EECE490%20-%20Project%20grading%20rubric.pdf) scores each criterion at 0, 1, 3, or 5 and scales the raw total by 55/65. Open a criterion below for the full explanation, supporting artifacts, and what the experiment can establish.

| Criterion | Evidence and interpretation |
| --- | --- |
| [1. Research problem](../Research-Walkthrough.md#1-research-problem) | We asked whether explicitly learning across event types improves alert triage. Our early CERT audit showed that GraphMixer and DyGFormer could use a controlled swap on only 5.44% and 4.78% of targets. |
| [2. Question and test](../Research-Walkthrough.md#2-question-and-test) | We paired the training arms for three encoders on common inputs, then evaluated the full detectors separately. GraphMixer showed opposite directions on CERT and SPEDIA across all three seeds. |
| [3. Credible comparator](../Research-Walkthrough.md#3-credible-comparator) | We ran a count baseline, a flat forest, and three graph encoders with common populations and tuning allowances. Isolation Forest led the baselines by mean AUROC and MIDAS-R led on SPEDIA. |
| [4. Research contribution](../Research-Walkthrough.md#4-research-contribution) | We built Isolation Graph’s branch-prediction task and tested ordinary versus combined scoring on the same R-trained model. Those queues reached 9 and 15 of 24 case appearances on the CERT development folds. |
| [5. Data and test validity](../Research-Walkthrough.md#5-data-and-test-validity) | We checked chronological feature construction, label separation, and split overlap. Dropping 12 test events from shared CERT cases left Isolation Graph leading at 80.80% mean AUROC on that reduced evaluation. |
| [6. Strength of result](../Research-Walkthrough.md#6-strength-of-result) | We report 27 matched comparisons, with denominators and seed variation. GraphMixer’s CERT gains span 16.52–33.06 points. DyGFormer’s near-zero CERT mean hides seed effects in both directions. |
| [7. Failure and rival explanations](../Research-Walkthrough.md#7-failure-and-rival-explanations) | We counted weak CERT device-event yield, the ATLAS scenario reversal, and SPEDIA’s 4–38 accepted swaps per epoch. The evidence motivates a sparse-training-signal explanation for SPEDIA that remains to be isolated. |
| [8. Approved constraint](../Research-Walkthrough.md#8-approved-constraint) | We reranked the same CERT scores at 25, 50, and 100 alerts/day. Moving from 50 to 100 doubled reviews and added a case for one seed. Instructor approval of the executed cap is unverified. |
| [9. Responsible ML](../Research-Walkthrough.md#9-responsible-ml) | We audited overlap and earlier-only inputs, quantified low annotated alert yield, and reported rank changes across datasets. The output supports human triage on the observed windows. |
| [10. Research output](../Research-Walkthrough.md#10-research-output) | We deliver [the Research Paper Draft](../../Paper/Draft/paper.pdf), a detector, two frozen benchmark comparisons, nine downloadable models, and replay instructions. |
| [11. Robustness of the claim](../Research-Walkthrough.md#11-robustness-of-the-claim) | We varied seeds, datasets, the daily cap, and the evaluation measure. MIDAS-R leads SPEDIA mean AUROC and Isolation Forest reaches more ATLAS scenarios in two seeds. |
| [12. Recommendation and depth](../Research-Walkthrough.md#12-recommendation-and-depth) | Our sparse-swap audit led to genuine-history branch questions. The final comparison supports checking the budgeted queue before choosing a model by AUROC. |
| [13. Independent reproduction](../Research-Walkthrough.md#13-independent-reproduction) | We verified aggregates and hashes, replayed all nine checkpoints, and refitted SPEDIA seed 42 with the original score hash. The independent full rerun is pending. |

## Completion and review

The local audit passed preflight on all three datasets, checked the benchmark fingerprint, and recomputed metrics from 81 unique saved score arrays. A separate six-arm synthetic check exercised both R arms for all three temporal graph encoders. The reproduction package preserves the frozen result records and publishes the selected Isolation Graph tensors with checksums. Raw data and detailed per-event evidence remain local. [Verification and reproduction](../milestones/03-Benchmarking-and-Paper.md#verification-and-reproduction)

The draft and evidence package are available for review. M3.3 closes after the project owner accepts the reviewed manuscript and reproduction package. Record the independent reviewer, environment, data access and outcome, and the instructor’s constraint approval if available. Keep the cross-release transfer claim and any resulting follow-up distinct from the observed benchmark evidence.

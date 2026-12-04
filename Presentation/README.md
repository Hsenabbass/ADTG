# ADTG course presentation

Open the [presentation PDF](slides.pdf) for the course talk or the [HTML deck](index.html) for the interactive examples. On GitHub, download the HTML or open it from the repository checkout in a browser. Slides 1–17 of the HTML deck are the talk, followed by two backup slides. Use the arrow keys to navigate, **N** for speaker notes, and **P** for presenter view. [Project walkthrough](../docs/Research-Walkthrough.md)

The two Beamer PDFs include the same M3 benchmark results as the HTML deck. They share one editable Beamer source and use their own slide numbering.

| Beamer edition | PDF | Build entry point |
| --- | --- | --- |
| Presentation | [slides.pdf](slides.pdf) | [slides.tex](slides.tex) |
| Rehearsal | [prepare.pdf](prepare.pdf) | [prepare.tex](prepare.tex) |

The rehearsal edition places a page of talking points after each slide. The main notes budget about 8 minutes 20 seconds, with time for transitions and each presenter’s contribution. The course instructions describe an approximately five-minute presentation. The later grading slides set a maximum of ten minutes plus up to five minutes for questions. For a five-minute slot, spend about 55 seconds on slides 1–3, 95 seconds on slides 4–7, 75 seconds on slides 8–10 and 75 seconds on slides 11–14. [Course instructions](../Project%20Regulations.pdf) · [Grading slides](../Course%20Regulations/EECE490%20-%20Project%20grading%20slides.pdf)

## Follow the evidence

- The deck and rehearsal notes use the corrected credits from the [team contribution record](../README.md#team-contributions).
- Use the [paired R table](index.html#r-results) for the three matched encoder comparisons and the [final benchmark table](index.html#competitive) for Isolation Graph and the five baselines. Both tables report M3 test results across three seeds.
- The [workload slide](index.html#workload) shows sensitivity to the measured daily cap, and the [test populations](index.html#appendix-populations) give the denominators. The [research report](../docs/milestones/03-Benchmarking-and-Paper.md#what-the-alert-budget-changes) gives the cap comparison and approval status.

## Build

Run from this directory using a TeX Live installation with LaTeXmk and pdfLaTeX.

~~~sh
latexmk -pdf -interaction=nonstopmode -halt-on-error slides.tex prepare.tex
~~~

The [Beamer style](adtg-slides.sty) loads Latin Modern, Microtype, Booktabs, Tabularx, Array, AMSMath, and TikZ/PGF. The TikZ figures use built-in libraries and are editable in [figures](figures). Both versions build without external fonts, image downloads, or shell escape.

## Course presentation coverage in the Beamer editions

| Course criterion | Where to show the evidence |
| --- | --- |
| Research question, intended audience, representative case | Slides 1–4. Explain the file-write example and the analyst's queue. |
| Credible baselines, matched test and research contribution | Slides 5–11. Trace the limited swap coverage to Isolation Graph. Show the shared information and distinguish the graph model comparison from the R intervention. |
| Test validity, effect size, uncertainty and reversal | Slides 6, 12–13 and 15–17. Use the registered splits, label counts, seed ranges and the THEIA reversal. Preserve prior exposure and boundary overlap in the discussion. |
| Operating limit and consequences | Slide 13. Change the cap on the same frozen scores and explain which cases move out of review. |
| Responsible ML, recommendation and research output | Slide 14 and its notes. Discuss temporal leakage, human review and stability. Explain what would change the recommendation. |
| Checking results and individual defense | Slides 15–18 and rehearsal notes. Trace observations to frozen splits and scores. Each speaker explains their contribution and supports a technical choice with evidence. |

## Evidence

- The benchmark slides use the [M3 paired R results](../R-Benchmark/results.json) and [M3 final results](../Final-Benchmark/results.json). The earlier common-sample table appears in the Beamer appendix, with its original [M2 development results](../docs/milestones/02-Component-Exploration.md).
- The three-seed M3 Isolation Graph row uses the [recorded IG R-on test summary](../Final-Benchmark/ig-r-on-results.json). The queue chart reuses its checksum-verified CERT scores, held in ignored local storage. At 25, 50 and 100 alerts per day, seeds 42–44 found 12/17/11, 21/27/15 and 33/37/30 labeled events respectively. Each queue covers 12 source days.
- The [M3 shared protocol](../docs/milestones/03-Benchmarking-and-Paper.md) gives data boundaries, the selection rule and the distinction between event and node AUROC. The discussion of feature corrections is [earlier preprocessing evidence](../docs/past-experiments/README.md).
- The [research rubric](../Course%20Regulations/EECE490%20-%20Project%20grading%20rubric.pdf) was used for the presentation coverage above. Pinned sources for the related work and dataset provenance are linked on the relevant slides and the references slide.

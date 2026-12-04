# ADTG · Anomaly detection on temporal graphs

ADTG is an EECE 490/690 research project about prioritizing security events under a limited review budget. We ask when **cross-relation training (R)**, which teaches a model to use one kind of activity to interpret another, improves the ranking of incoming events. We also compare our selected model, Isolation Graph, with five alternatives. On the three benchmark windows, Isolation Graph led mean area under the receiver operating characteristic curve (AUROC) at **91.69%**. The value of adding cross-relation training varied by model and dataset. [Research report](docs/milestones/03-Benchmarking-and-Paper.md) · [Presentation PDF](Presentation/slides.pdf)

## Start here for grading

1. **Understand one decision.** A file write reaches an analyst’s queue. A preceding logon or device connection can change how unusual the write looks for that user and machine. Isolation Graph scores how surprising the earlier context is for the current event. See the [worked explanation](Presentation/index.html#isolation-graph) or read [how the model works](docs/milestones/03-Benchmarking-and-Paper.md#how-isolation-graph-works).
2. **Check a representative comparison.** With the same 100 alerts per day on CERT, Isolation Graph reached **5 of 7 cases** and **33 labeled events in 1,200 alerts** in seed 42. MIDAS-R, a simple activity-count baseline, reached **1 of 7 cases** and **8 labeled events** at the same workload. [Per-seed competitive results](Final-Benchmark/results.json)
3. **Check where the result reverses.** Isolation Graph reached **3 of 4 ATLAS scenarios** in every seed despite 99.03% mean node-ranking AUROC. At the same cap, Isolation Forest reached **4 of 4** in two seeds. On SPEDIA, MIDAS-R had the highest AUROC. Our recommendation is to evaluate cross-relation training separately for each encoder and choose a ranking using case coverage and alert yield at the available review budget. [Results and limits](docs/milestones/03-Benchmarking-and-Paper.md#benchmark-results)
4. **Check the numbers yourself.** Run the data-free command below. For a model run, replay the SPEDIA checkpoint with the steps in the next section. The [research rubric evidence index](docs/benchmarking/03-3-Results-and-Paper.md#research-rubric-evidence) links all 13 criteria to the submission evidence and open checks.

```sh
git clone https://github.com/Hsenabbass/ADTG.git
cd ADTG
python3 -B benchmarks/review/reproduce.py verify
```

Use Python 3.11 or later for this check. It recomputes the aggregate AUROC table and paired effects from the published per-seed results and verifies the split, run contracts, and nine checkpoint hashes. Expect **91.69%** for Isolation Graph and **+5.58 percentage points** for the mean paired GraphMixer effect. The command checks the published records without fitting a model.

## Replay a downloadable model

The [selected Isolation Graph checkpoints](Final-Benchmark/weights/README.md) cover all three datasets and seeds 42–44. Start with SPEDIA seed 42 because its original CSV is about 46 MB and replay needs no upstream graph-model installs or model training. Use Python 3.13 on macOS or Linux. The reference run used an Apple Silicon CPU. [Full benchmark setup](benchmarks/README.md#install)

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements-tgn.txt
python3 -B benchmarks/review/reproduce.py download spedia
.venv/bin/python -B benchmarks/review/reproduce.py prepare spedia
.venv/bin/python -B benchmarks/review/reproduce.py replay spedia --seed 42
```

Expect **91.58% test AUROC** and **100 labeled events in the top 100 alerts**. SPEDIA has 10,244 positives among 10,836 test events, which matters when interpreting that precision. The commands verify the prepared input hashes and downloaded weights, reconstruct the causal history and isolation trees, then score the frozen test window. [SPEDIA v2 source](https://zenodo.org/records/15525713) · [All checkpoint results](Final-Benchmark/ig-r-on-results.json)

## Recreate both benchmarks

Follow the [full setup](benchmarks/README.md) to obtain the exact CERT r5.2, ATLASv2 EDR, and SPEDIA v2 inputs and the two upstream model sources. Then rebuild the manifest inputs, run the paired and competitive baselines, and refit Isolation Graph using the documented commands. The shared launcher runs 72 baseline jobs and reuses the matching R-off graph scores in the competitive table. The Isolation Graph command recreates its nine fits and test replays. [Paired benchmark](R-Benchmark/README.md) · [Competitive benchmark](Final-Benchmark/README.md)

## Submission contents

| Where | What to read or run |
| --- | --- |
| [Research report](docs/milestones/03-Benchmarking-and-Paper.md) | Research question, method, fair comparisons, results, failures, workload, and recommendation. |
| [Presentation](Presentation/README.md) | Presented slides, HTML deck, source, and rehearsal notes. |
| [Benchmarks](benchmarks/README.md) | Data access and visibility, dependency pins, frozen splits, replay and full-rerun commands. |
| [M3.3 evidence index](docs/benchmarking/03-3-Results-and-Paper.md) | Rubric coverage, status of independent reproduction and constraint approval, and the paper handoff. |
| [Research records](docs/README.md) | Earlier models, development comparisons, original [prospectus](Research%20Prospectus/paper.pdf), and research plan. |

## Team contributions

| Team member | Contribution recorded for the presentation |
| --- | --- |
| Hussein Abbas | [Fixed history preprocessing](docs/exploration/02-1-Preprocessing.md) and [benchmark protocol](benchmarks/README.md). |
| Husein Zahweh | [Isolation Graph implementation and matched CERT checks](docs/exploration/02-2-Self-Supervised-Training.md). |
| Rabih Abdel Khalek | [Preprocessing and temporal-model exploration](docs/milestones/02-Component-Exploration.md). |

The [presentation contribution record](Presentation/team.tex) is the source for these assignments. See the [course regulations](Project%20Regulations.pdf), [research rubric](Course%20Regulations/EECE490%20-%20Project%20grading%20rubric.pdf), and [grading slides](Course%20Regulations/EECE490%20-%20Project%20grading%20slides.pdf).

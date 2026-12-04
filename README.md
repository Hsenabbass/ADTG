# ADTG · Anomaly Detection on Temporal Graphs

**Research paper draft** · [Isolation Graph for Anomaly Detection in Heterogeneous Temporal Graphs (PDF)](Paper/Draft/paper.pdf)

The paper explains how we developed Isolation Graph, describes both benchmarks, and discusses what the results establish.

We study when explicitly learning dependencies across event types improves anomaly ranking in temporal graphs. We built **Isolation Graph** to score incoming security events using earlier observations. For example, it can learn how file activity relates to earlier logons and device connections on the same machine.

We ran two benchmarks on CERT, ATLAS, and SPEDIA. First, we tested what happens when three existing graph models learn explicitly from relationships between event types. Then we compared Isolation Graph with five baselines. Isolation Graph led at **91.69% mean test area under the receiver operating characteristic curve (AUROC)**, which measures how well positives rank above negatives. The effects of cross-relation training varied by model and dataset.

## Review the project

The [project walkthrough](docs/Research-Walkthrough.md) traces the design decisions and includes [detailed answers to all 13 research rubric criteria](docs/Research-Walkthrough.md#research-rubric). The [HTML presentation](Presentation/README.md) gives the shorter overview.

| Question | Where to look |
| --- | --- |
| **What did we build, and why?** | Follow an incoming file write through the [Isolation Graph example](docs/Research-Walkthrough.md#how-isolation-graph-scores-an-event). See why limited history swaps motivated training on questions about genuine earlier activity. |
| **Did cross-relation training help?** | Start with the [paired encoder results](docs/Research-Walkthrough.md#what-the-benchmarks-found). GraphMixer gained **26.50 percentage points** on CERT and lost **19.35** on SPEDIA. Those directions held across all three seeds on each dataset. |
| **What did the model put in front of an analyst?** | In CERT seed 42 at 100 alerts/day, Isolation Graph reached **5 of 7 cases** and MIDAS-R reached **1 of 7**. See the [alert-budget comparison](docs/Research-Walkthrough.md#what-changed-at-the-review-budget) for the counts and the ATLAS reversal, where Isolation Forest reached more scenarios in two seeds. |
| **Where are the underlying results?** | Open the [paired runs](R-Benchmark/results.json), [competitive runs](Final-Benchmark/results.json), or [workload and overlap checks](Final-Benchmark/operating-results.json). The [M3 benchmark report](docs/milestones/03-Benchmarking-and-Paper.md) documents the exact evaluation settings. |

## Verify or reproduce a result

Run the following from the repository root with Python 3.11 or later. The check uses the committed records and needs no datasets or extra Python packages.

```sh
python3 -B benchmarks/review/reproduce.py verify
```

Expect **91.69%** mean Isolation Graph AUROC and **+5.58 percentage points** for the mean paired GraphMixer effect. The command recomputes summaries and checks the split manifest, frozen code, and nine checkpoint hashes. To regenerate scores, [replay SPEDIA seed 42](benchmarks/README.md#quick-model-replay) and expect **91.58% test AUROC**. The [full reproduction guide](benchmarks/README.md) covers downloads, fitting, and evaluation for both benchmarks. All nine [selected checkpoints](Final-Benchmark/weights/README.md) are included in the repository.

## Team contributions

| Team member | Work |
| --- | --- |
| Hussein Abbas | Isolation Graph design and benchmark protocol. [Model design](docs/exploration/02-2-Self-Supervised-Training.md) · [Benchmark protocol](docs/milestones/03-Benchmarking-and-Paper.md#shared-evaluation-settings-and-sample-audit) |
| Husein Zahweh | Tested validation and self-training experiments. [Training tests](docs/exploration/02-2-Self-Supervised-Training.md#synthetic-checks) · [Validation experiments](docs/exploration/02-3-Validator.md) |
| Rabih Abdel Khalek | Explored preprocessing consistency and relevance. [Preprocessing evidence](docs/exploration/02-1-Preprocessing.md) |

[Research records and repository map](docs/README.md) · [M3.3 paper status](docs/benchmarking/03-3-Results-and-Paper.md) · [Course research rubric](Course%20Regulations/EECE490%20-%20Project%20grading%20rubric.pdf)

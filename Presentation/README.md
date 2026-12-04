# ADTG course presentation

Open [index.html](index.html) in a browser from the repository checkout. From GitHub, download the HTML file and open it locally. The presentation includes 17 talk slides, two backup slides, and speaker notes. Use the arrow keys to navigate, **N** to show notes, and **P** for presenter view.

## Find the evidence

| Slide | What it explains |
| --- | --- |
| [Isolation Graph example](index.html#isolation-graph) | How the model scores a file event with a question about earlier device activity. |
| [Paired training results](index.html#r-results) | What changed when we added cross-relation training to three graph encoders. [Per-seed results](../R-Benchmark/results.json) |
| [Test populations](index.html#appendix-populations) and [competitive results](index.html#competitive) | Which data the models ranked and how Isolation Graph compared with five baselines. [Per-seed results](../Final-Benchmark/results.json) |
| [Review workload](index.html#workload) | How the CERT queue changes at 25, 50, and 100 alerts per day. [Budget evidence](../Final-Benchmark/operating-results.json) |
| [Team contributions](index.html#appendix-team) | Who worked on the model and protocol, validation and self-training, and preprocessing. [Contribution record](../README.md#team-contributions) |

Read the [project walkthrough](../docs/Research-Walkthrough.md) for the full research story and the [reproduction guide](../benchmarks/README.md) to check or rerun the results.

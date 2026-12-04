# M3.2 final model benchmark

Compare the tuned R-on Isolation Graph with MIDAS-R, Isolation Forest, GraphMixer, DyGFormer and Poštuvan’s TGN. The original IG and its fixed-preprocessing reproduction share inputs, training and scores. Both candidate labels identify a single fit per dataset and seed. The final table reuses the completed R-on candidate scores. [Model definition](benchmark.json) · [IG implementation](benchmark_ig.py) · [Classical baselines](benchmark_classical.py) · [Shared graph models](../R-Benchmark/benchmark_graph.py)

Use the [shared split manifest](../benchmarks/m3-benchmark-v1.json) for CERT, ATLAS and full SPEDIA. Select epochs 1, 3 or 5 for IG and the graph encoders. Use the registered dataset-specific IG scoring weights. Isolation Forest compares 160, 320 and 640 trees. MIDAS-R compares decays 0.25, 0.5 and 0.75. Reuse the R-off result for each of the three graph baselines from M3.1 at the matching dataset and seed. [Shared tuning rule](../benchmarks/benchmark_tuning.py)

Follow the [benchmark recreation commands](../benchmarks/README.md#recreate-both-benchmark-tables). The primary metric is test AUROC. Secondary results include average precision and alert outcomes at 100 events per day. The shared launcher writes `competitive-results.json` in the run directory. Replay the [nine downloadable Isolation Graph checkpoints](weights/README.md) or refit Isolation Graph with the [separate command](../benchmarks/README.md#replay-weights-or-refit-isolation-graph). [Issue protocol](../docs/benchmarking/03-2-Model-Benchmark.md)

## Recorded Isolation Graph result

| Fixed-preprocessing IG, R-on | Seed 42 AUROC | Seed 43 AUROC | Seed 44 AUROC | Mean AUROC |
| --- | ---: | ---: | ---: | ---: |
| CERT | 81.60% | 81.49% | 84.93% | 82.68% |
| ATLAS nodes | 99.16% | 98.95% | 98.98% | 99.03% |
| SPEDIA | 91.58% | 92.65% | 95.88% | 93.37% |

The equally weighted three-dataset mean is **91.69%**. All nine validation selections were locked before IG test scoring. These test results were visible before the remaining baseline runs. The registered record contains the per-seed selections, test metrics, score hashes and split-manifest digest. [Recorded results](ig-r-on-results.json)

[Verified result record](results.json) · [Review-cap, relation and overlap results](operating-results.json) · [M3 report tables](../docs/milestones/03-Benchmarking-and-Paper.md#benchmark-results)

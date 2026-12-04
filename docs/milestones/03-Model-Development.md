# M3 — Model development and refinement

Updated December 4, 2026. Isolation Graph is the lead model for the remaining combinations. Its best saved AUROC leads the retained model rows on CERT, SPEDIA and ATLAS. DyGFormer R-on leads on THEIA. Keep the standalone 32-neighbor queue as a control while comparing Isolation Graph alone and with each active validator. [Isolation Graph method](../exploration/02-2-Self-Supervised-Training.md) · [Validator evidence](../exploration/02-3-Validator.md)

## Latest native sample results

CERT ranks 49,086 events with 81 positives, SPEDIA ranks 10,836 events with 10,244 positives, and THEIA ranks 150,002 events with 104 positives. ATLAS ranks 35,756 incident nodes with 37 positives across 167,583 events. Each ATLAS node receives its highest incident event score within the sample. The [manifest](../../manifests/m1-native-development-v1.json) records the frozen boundaries and checksums.

| Method | CERT AUROC | SPEDIA AUROC | THEIA AUROC | ATLAS node AUROC |
| --- | ---: | ---: | ---: | ---: |
| Isolation Graph R-on, default | **97.41%** | 81.07% | 70.88% | 95.75% |
| Isolation Graph R-on, selected on earlier labels | 95.53% | **94.48%** | 63.77% | **99.13%** |
| MIDAS-R | 83.95% | 94.13% | 17.39% | 20.62% |
| Isolation Forest | 94.34% | 87.17% | 73.67% | 73.57% |
| GraphMixer R-off | 58.44% | 34.90% | 65.35% | 88.05% |
| GraphMixer R-on | 55.58% | 53.29% | 48.28% | 91.76% |
| DyGFormer R-off | 69.27% | 17.02% | 78.44% | 70.73% |
| DyGFormer R-on | 63.52% | 80.12% | **80.52%** | 88.59% |
| Standard ADTG TGN R-off | 69.69% | 16.17% | 76.54% | 81.74% |
| Standard ADTG TGN R-on | 62.52% | 72.00% | 74.23% | 78.79% |
| Fixed-history TGN R-off | 44.60% | 66.10% | 58.70% | 86.45% |
| Fixed-history TGN R-on | 61.36% | 69.95% | 60.07% | 79.77% |
| Standalone 32-neighbor | 95.68% | 73.29% | 61.44% | 91.43% |

At 50 alerts per source day, selected Isolation Graph reached eight of nine CERT cases and 45 of 81 events. The standalone neighbor also reached eight cases and hit 55 events. On ATLAS, selected Isolation Graph found 22 of 37 labeled nodes across all four scenarios. On THEIA, both Isolation Graph configurations missed all 104 labeled events at the budget. The matched R-off evidence for Isolation Graph comes from the separate three-fold CERT experiment. [Matched CERT results](../exploration/02-2-Self-Supervised-Training.md#cert-development-results)

The rows share evaluation windows and have different fitting histories and tuning allowances. The M1 rows reuse the original frozen scores on the same evaluation rows. Isolation Graph's selected row uses earlier labels to choose an epoch and a cross-relation scoring weight. The selected weight was zero on SPEDIA, THEIA and ATLAS. Cross-relation branch prediction still ran during training. ATLAS tuning used one positive node among 14,266, distinct from the evaluation positives. These are single-seed results on previously examined windows. The final model and benchmark freeze remain open.

The aggregate source is `runs/m2-isolation-graph-native-auroc-v1/comparison.json` with `m1-comparison.json` under each dataset. Fixed-history TGN scores come from `runs/m1-fixed-preprocessing-comparison-v1/comparison.json`. Keep raw scores and annotations in authorized local storage.

## Final combination checks

1. Compare Isolation Graph alone and one combination per validator. Use the frozen default as the primary Isolation Graph input and report the selected score separately when the design allows earlier labeled tuning.
2. Use the same evaluation rows, time cutoffs and queue budget. Compare each combination with its two standalone components. Report case and event changes, including which relation benefits and which alerts are displaced.
3. Check whether adding cross-relation evidence improves the retained design with matched R-on and R-off fits. Retain the separate March CERT check and repeat seeds before relying on a development gain. Freeze the final configurations, tuning allowance and held-forward evaluation. [Final benchmark](../benchmarking/04-2-Model-Benchmark.md)

## Reproduce the active runs

Use Python 3.13 and the prepared inputs in the [M1 setup](01-Competitor-Reproduction.md#development-benchmark-setup). All native commands accept `cert`, `spedia`, `theia` and `atlas`. Use fresh output directories.

```sh
python -B tools/run_m2_isolation_native.py cert --output runs/isolation-graph-repeat/cert
python -B tools/run_m1_fixed_tgn.py cert --output runs/fixed-history-tgn-repeat/cert
python -B tools/run_m2_native_neighbor.py cert --output runs/standalone-neighbor-repeat/cert
python -B tools/run_m2_shared_neighbor_samples.py --dataset cert --use-r --output runs/chow-liu-on/cert
python -B tools/run_m2_shared_neighbor_samples.py --dataset cert --no-use-r --output runs/chow-liu-off/cert
```

Pass `--anchored` to the Chow–Liu runner for its N, R and S variants. The [validator record](../exploration/02-3-Validator.md) specifies the matched controls. The [M1 report](01-Competitor-Reproduction.md#compare-on-the-shared-task) gives the standard TGN and baseline commands. Earlier combinations are available as [past experiments](../past-experiments/README.md).

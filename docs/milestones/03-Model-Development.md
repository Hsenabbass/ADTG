# M3 — Model development and refinement

Updated December 4, 2026. Isolation Graph (IG) is the current candidate. On the four native development samples, adding the standalone neighbor improved the CERT alert queue. IG alone reached the highest SPEDIA AUROC and found the most ATLAS labeled nodes. Every tested combination missed the THEIA positives at the daily alert budget. The final configuration remains open. [Paired combination results](#paired-isolation-graph-and-neighbor-results) · [Isolation Graph method](../exploration/02-2-Self-Supervised-Training.md) · [Validator evidence](../exploration/02-3-Validator.md)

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

At 50 alerts per source day, selected Isolation Graph reached eight of nine CERT cases and 45 of 81 events. The standalone neighbor also reached eight cases and hit 55 events. On ATLAS, selected Isolation Graph found 22 of 37 labeled nodes across all four scenarios. On THEIA, both Isolation Graph configurations missed all 104 labeled events at the budget. The paired comparison below adds a separately trained R-off model on each native sample. The earlier three-fold experiment supplies additional CERT evidence. [Matched CERT results](../exploration/02-2-Self-Supervised-Training.md#cert-development-results)

The rows share evaluation windows and have different fitting histories and tuning allowances. The M1 rows reuse the original frozen scores on the same evaluation rows. Isolation Graph's selected row uses earlier labels to choose an epoch and a cross-relation scoring weight. The selected weight was zero on SPEDIA, THEIA and ATLAS. Cross-relation branch prediction still ran during training. ATLAS tuning used one positive node among 14,266, distinct from the evaluation positives. These are single-seed results on previously examined windows. The final model and benchmark freeze remain open.

The aggregate source is `runs/m2-isolation-graph-native-auroc-v1/comparison.json` with `m1-comparison.json` under each dataset. Fixed-history TGN scores come from `runs/m1-fixed-preprocessing-comparison-v1/comparison.json`. Keep raw scores and annotations in authorized local storage.

## Paired Isolation Graph and neighbor results

Does adding either neighbor score to IG improve AUROC or the review queue? All six combinations used the same fixed structural, temporal and context history, seed 42, chronological replay, 64 trees per relation and sample boundaries. R-off trained on same-relation routing questions only. R-on also trained on cross-relation questions. The validator inputs were identical across R arms. The standalone neighbor and anchored N-only use overlapping timing and context evidence with different reference intervals. N-only is the anchor score before any R or structural adjustment. [Validator definitions](../exploration/02-3-Validator.md)

IG alone uses raw branch surprise. For combinations, the run converted IG surprise to a negative log upper-tail probability using scores from the same checkpoint on the earlier pre-evaluation interval. It then averaged this priority with the standalone neighbor priority, or averaged all three priorities when including N-only. Each component has equal weight. The third variation therefore gives two of three shares to neighbor-derived evidence.

Each cell gives evaluation AUROC in percent for **R-off / R-on**. The primary comparison uses the fixed fifth epoch and the default scoring weights (ordinary only for R-off and equal branch weights for R-on). The tuned comparison selects each arm’s IG checkpoint from epochs 1, 3 and 5 on earlier AUROC. R-on also searches five cross-relation score weights. The selected IG score stays fixed across all three validator variations. The fusion weights were set before comparing outcomes.

| IG setting | Inputs after fixed preprocessing | CERT | SPEDIA | THEIA | ATLAS nodes |
| --- | --- | ---: | ---: | ---: | ---: |
| Fixed | IG | 89.27 / 97.41 | 94.84 / 81.07 | 65.26 / 70.88 | 99.11 / 95.75 |
| Fixed | IG + neighbor | 96.36 / 97.59 | 88.23 / 78.33 | 65.36 / 66.82 | 99.02 / 95.86 |
| Fixed | IG + neighbor + N-only | 96.16 / 97.12 | 85.93 / 77.93 | 65.34 / 66.06 | 98.03 / 95.34 |
| Tuned | IG | 91.80 / 95.53 | 97.52 / 94.48 | 65.26 / 63.77 | 99.04 / 99.13 |
| Tuned | IG + neighbor | 96.53 / 97.30 | 88.02 / 87.36 | 65.36 / 63.87 | 99.15 / 98.75 |
| Tuned | IG + neighbor + N-only | 96.26 / 96.97 | 85.90 / 85.29 | 65.34 / 64.85 | 98.51 / 97.48 |

The shared budget was 50 alerts per source day. The standalone neighbor reached 8/9 CERT cases and 55/81 labeled events. With fixed R-on IG, adding the neighbor retained all 33 original event hits and added 19 (15 file, one logon and three device). Adding N-only replaced 62 queue entries, gained six labeled events, lost one and reached one additional case, for 8/9 cases and 57/81 events. With tuned R-on IG, adding the neighbor reached the same eight cases and raised event hits from 45 to 57. Adding N-only kept eight cases and yielded 56 hits.

All six configurations placed 50 labeled SPEDIA events in the 50-alert queue under either checkpoint rule. None placed a labeled THEIA event in its 50 alerts. On ATLAS, tuned R-off IG alone found 25/37 labeled nodes across all four scenarios. Adding the neighbor raised node AUROC from 99.04% to 99.15% and found 16 nodes in four scenarios. Adding N-only found four nodes in one scenario. Tuned R-on IG alone found 22 nodes in four scenarios. Only one positive node was available for ATLAS tuning. These single-seed results use previously examined development samples.

The four datasets ran concurrently. Each matched pair of IG fits supplied all three variations. The rebuilt R-on models reproduced the earlier default and selected IG score arrays exactly, and the rebuilt anchored N-only arrays matched the archived scores. The local aggregate `runs/m3-ig-neighbor-nonly-native-v1/comparison.json` records AUROC, average precision, alert hits, selected settings, CERT case exchanges and score hashes. Each dataset directory holds both checkpoints per arm, earlier calibration scores and the frozen combination rankings.

## Final combination checks

1. Use the paired neighbor results above as the reference for a comparison with the full Chow–Liu score. Use the frozen default as the primary Isolation Graph input and report the selected score separately when the design allows earlier labeled tuning.
2. Use the same evaluation rows, time cutoffs and queue budget. Compare each combination with its two standalone components. Report case and event changes, including which relation benefits and which alerts are displaced.
3. Check whether adding cross-relation evidence improves the retained design with matched R-on and R-off fits. Retain the separate March CERT check and repeat seeds before relying on a development gain. Freeze the final configurations, tuning allowance and held-forward evaluation. [Final benchmark](../benchmarking/04-2-Model-Benchmark.md)

## Reproduce the active runs

Use Python 3.13 and the prepared inputs in the [M1 setup](01-Competitor-Reproduction.md#development-benchmark-setup). All native commands accept `cert`, `spedia`, `theia` and `atlas`. Use fresh output directories.

```sh
python -B tools/run_m2_isolation_native.py cert --use-r --output runs/isolation-graph-repeat/cert/on
python -B tools/run_m2_isolation_native.py cert --no-use-r --output runs/isolation-graph-repeat/cert/off
python -B tools/run_m3_isolation_combinations.py cert --off runs/isolation-graph-repeat/cert/off \
  --on runs/isolation-graph-repeat/cert/on --output runs/isolation-graph-repeat/cert/combinations
python -B tools/run_m1_fixed_tgn.py cert --output runs/fixed-history-tgn-repeat/cert
python -B tools/run_m2_native_neighbor.py cert --output runs/standalone-neighbor-repeat/cert
python -B tools/run_m2_shared_neighbor_samples.py --dataset cert --use-r --output runs/chow-liu-on/cert
python -B tools/run_m2_shared_neighbor_samples.py --dataset cert --no-use-r --output runs/chow-liu-off/cert
```

Pass `--anchored` to the Chow–Liu runner for its N, R and S variants. The [validator record](../exploration/02-3-Validator.md) specifies the matched controls. The [M1 report](01-Competitor-Reproduction.md#compare-on-the-shared-task) gives the standard TGN and baseline commands. Earlier combinations are available as [past experiments](../past-experiments/README.md).

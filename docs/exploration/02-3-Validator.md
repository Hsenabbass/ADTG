# 2.3 — Neighbor and Chow–Liu validators

[Issue #46](https://github.com/Hsenabbass/ADTG/issues/46) closed December 4, 2026. This issue records the standalone 32-neighbor and Chow–Liu validator experiments. The standalone neighbor supplied the CERT queue control. The shared and anchored variants tested what additional cues contributed. [Paired IG and validator results](../milestones/02-Component-Exploration.md#paired-isolation-graph-and-neighbor-results)

## Standalone 32-neighbor

The validator uses the temporal and context families from [fixed history preprocessing](02-1-Preprocessing.md). Those fields include pooled and other-relation history. Fit a reference bank on earlier observations, score by the mean distance to the 32 nearest examples, and convert the distance to an upper-tail priority using a later calibration interval. On CERT, the standard fold reference uses four bank days and three calibration days. A relation uses its own bank with at least 128 rows and its own calibration with at least 30 rows. With less support, use the pooled reference. At day close, select 50 alerts across relations using deterministic event-key ties. [Implementation](../../tools/m2_validator_arrival.py)

Across the three standard CERT weeks the standalone neighbor reached 15 of 24 fold-case appearances, corresponding to 13 of 22 distinct cases, and hit 101 of 268 labeled events. The capped native comparisons have their own frozen reference boundaries. [Native manifest](../../manifests/m1-native-development-v1.json)

## Chow–Liu graph

The shared-neighbor graph retrieves one set of 32 neighbors by timing and context. It measures timing and context distance on that same set, then compares pair unfamiliarity and optional cross-relation incompatibility with those neighbors. Fit relationships among the cues on a later interval and calibrate priority on the subsequent interval. Compare the graph with its joint-distance control under the same retrieval and references. [Shared-neighbor implementation](../../tools/m2_shared_neighbor_graph.py) · [Graph implementation](../../tools/m2_tscr_graph.py)

The anchored design uses a broad neighbor score (N) and can add cross-relation incompatibility (R) and pair unfamiliarity (S). Try joint timing and context retrieval first, then a supported single-family view. An extra cue needs at least eight relevant neighbors for a local measurement. Fit a graph allowing R to depend on N and S to depend on N or R. An edge needs at least 30 paired values, mutual information of at least 0.02, and a consistent correlation sign on the full fitting period and both chronological halves. The additional score rewards unusually large residuals after conditioning on the parent. A missing parent uses supported marginal calibration and an unsupported cue contributes zero. For example, a calibrated upper-tail probability of 0.01 adds about 1.61, while 0.20 adds zero. [Anchored implementation](../../tools/m2_anchored_neighbor_graph.py)

| Output | With ordinary TGN training | With cross-relation TGN training |
| --- | --- | --- |
| `n_only` | N | N |
| `n_r` | N | N plus the supported R adjustment |
| `n_r_s` | N plus the supported S adjustment | N plus the supported R and S adjustments |

Use identical N-only arrays as a control across the two training arms. Compare N plus R against N-only before interpreting the extra structural adjustment. The TGN compatibility features in these validator runs come from the validator's own TGN. A combination with Isolation Graph needs a separate matched check.

## Latest validator evidence

Each cell gives AUROC and alert hits at 50 alerts per source day. Hits are labeled events except on ATLAS, where they are distinct labeled nodes. The samples are the same development windows described in the [model comparison](../milestones/02-Component-Exploration.md#latest-native-sample-results).

| Ranking | CERT | SPEDIA | THEIA | ATLAS |
| --- | ---: | ---: | ---: | ---: |
| Standalone 32-neighbor | 95.68% · 55 | 73.29% · 50 | 61.44% · 0 | 91.43% · 6 |
| Shared-neighbor joint-distance control | 87.37% · 18 | 70.25% · 50 | 51.77% · 0 | 96.77% · 0 |
| Shared-neighbor Chow–Liu R-off | 86.06% · 7 | 64.82% · 50 | 47.23% · 0 | 88.23% · 2 |
| Shared-neighbor Chow–Liu R-on | 84.06% · 6 | 58.38% · 50 | 47.23% · 0 | 89.28% · 2 |
| Anchored N-only | 95.39% · 49 | 77.20% · 49 | 63.73% · 0 | 89.19% · 6 |
| Anchored N plus R | 95.37% · 49 | 65.54% · 49 | 63.73% · 0 | 89.19% · 7 |

The archived anchored pilot's N-only arrays matched across R arms. On ATLAS, adding R found one more node and one more scenario than anchored N-only. On SPEDIA it lowered AUROC by 11.66 percentage points with the same hits. The reference-window audit reproduced the original neighbor scores and showed that changing the bank and calibration intervals explains most of the gap between standalone and anchored N-only. The current anchored revision still needs a matched evaluation. Local aggregate evidence is in `runs/m2-shared32-native-v1/comparison.json`, `runs/m2-anchored32-native-v1/comparison.json` and `runs/m2-n-only-neighbor-audit-v1/comparison.json`.

## Reproduction

Run the [native commands](../milestones/02-Component-Exploration.md#reproduce-the-active-runs) for the capped samples. For the standard CERT folds use `tools/run_m2_tscr.py` with either `--shared-neighbors` or `--anchored` and an explicit R switch. The native runner packs the fixed-history TGN features. The standard-fold runner uses the standard TGN features for compatibility and fixed histories in the validator.

```sh
python -B tools/check_m2_neighbor.py
python -B tools/run_m2_tscr.py --pair october --anchored --use-r --output runs/anchored-on/october
python -B tools/run_m2_tscr.py --pair october --anchored --no-use-r --output runs/anchored-off/october
```

Add `--runs runs` to the neighbor check when the original three-fold caches are available. The [past experiments](../past-experiments/README.md) preserve earlier validator comparisons and their code.

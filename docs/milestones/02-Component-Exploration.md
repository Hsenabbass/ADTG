# M2 — Component exploration

Updated December 4, 2026. The active components support the final Isolation Graph comparisons. The earlier alternatives are summarized under [past experiments](../past-experiments/README.md).

| Component | Current decision | Evidence |
| --- | --- | --- |
| Preprocessing | Use fixed structural, temporal and context histories. | [History contract and fixed-history TGN results](../exploration/02-1-Preprocessing.md) |
| Self-supervised training | Use Isolation Graph as the lead model and standard ADTG TGN R-off and R-on as references. | [Isolation Graph construction and matched results](../exploration/02-2-Self-Supervised-Training.md) |
| Validation | Use the standalone 32-neighbor as the reference. Compare the shared-neighbor and anchored versions of the Chow–Liu graph. | [Validator contracts and latest controls](../exploration/02-3-Validator.md) |

Across the three standard CERT development weeks at seed 42, Isolation Graph R-on reached 15 of 24 fold-case appearances and hit 75 of 268 labeled events. The standalone neighbor reached the same number of appearances and hit 101 events. The two methods reached different cases. Compare combinations on the unchanged queue budget and verify those exchanges before choosing the final configuration. [Matched CERT results](../exploration/02-2-Self-Supervised-Training.md#cert-development-results) · [M3 handoff](03-Model-Development.md)

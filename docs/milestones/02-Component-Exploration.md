# M2 — Component exploration

Closed December 4, 2026. The project owner accepted all three issues. Fixed history and Isolation Graph carry forward to M3. The validators remain experiments. The earlier alternatives are summarized under [past experiments](../past-experiments/README.md).

| Component | Current decision | Evidence |
| --- | --- | --- |
| Preprocessing | Use fixed structural, temporal and context histories. | [History contract and fixed-history TGN results](../exploration/02-1-Preprocessing.md) |
| Self-supervised training | Use Isolation Graph as the lead model and standard ADTG TGN R-off and R-on as references. | [Isolation Graph construction and matched results](../exploration/02-2-Self-Supervised-Training.md) |
| Validation | Record the standalone neighbor, shared-neighbor Chow–Liu and anchored variants as experiments. The standalone neighbor supplied the CERT control. | [Validator contracts and latest controls](../exploration/02-3-Validator.md) |

Across the three standard CERT development weeks at seed 42, Isolation Graph R-on reached 15 of 24 fold-case appearances and hit 75 of 268 labeled events. The standalone neighbor reached the same number of appearances and hit 101 events. The three-fold record reports the same detected cases in each week. The later capped-sample study tested their combined scores at the same queue budget. [Matched CERT results](../exploration/02-2-Self-Supervised-Training.md#cert-development-results) · [M3 handoff](03-Model-Development.md)

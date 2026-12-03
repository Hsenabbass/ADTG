# 2.3 — Validator

Use the standalone **32-neighbor validator** as the CERT default and the comparison baseline for each new dataset. It reads the temporal and context fields from the fixed M2.1 history. It scores each event at arrival without a TGN checkpoint or a second review pass. [M2.1 history contract](02-1-Preprocessing.md#evidence-at-arrival) · [Validator implementation](../../tools/m2_validator_arrival.py)

## M3 handoff

The neighbor is the sole M2.3 selection. Retire the other validators and review policies from the candidate list, including forest promotions, Gaussian or centroid transition reviews, endpoint voting and TGN score blends or restart fallbacks. The earlier tests found tradeoffs that depended on the dataset, the period or the review objective. Future validator exploration starts with new ideas evaluated against this baseline.

At 50 alerts per source day on the three standard CERT weeks, the neighbor hit 101 of 268 labeled events and reached 13 of 22 distinct cases. Across 203 additional development dates it hit 582 of 2,123 labeled events and reached 27 of 48 distinct cases. For comparison, forest promotions on those 203 dates increased hits to 599 at the same case count. A ten-slot transition review reached 32 cases with 561 hits. These are development results. The baseline designation for new datasets makes no claim about which model will win there.

## Fit, score and queue

1. Build a temporal and context feature row from the event’s marks and strictly earlier source, target and pair history. Use the dataset’s declared observation start, clock and fixed windows. Call `neighbor_inputs` on M2.1 preprocessing in both fitting and scoring.
2. On CERT, fit on four earlier days, calibrate on the next three, then score the following week. Keep timestamp ties together at split boundaries. A relation gets its own reference bank with at least 128 fitting rows. Otherwise it uses the pooled bank. The fitted transform uses the ranks of supported, varying features and records availability when it varies.
3. For each event, take its mean Euclidean distance to the 32 nearest fitting examples, using all available examples if the bank is smaller. Score that distance by its upper-tail frequency on the calibration rows. A relation uses its own calibration distribution with at least 30 rows and the pooled distribution otherwise. Larger scores receive higher priority.
4. At source-day close, take the top 50 across relations using the existing evaluator’s deterministic event-key tie order. Annotations enter only after the ranking is frozen. [Daily queue implementation](../../tools/file_context_baselines.py)

## Verification

Run `python -B tools/check_m2_neighbor.py` in the M1 environment to check the fixed-history input, sparse relations, chronological boundaries and arrival scoring. With the local development artifacts, add `--runs runs` to verify the evidence and score hashes and replay the three frozen CERT score vectors. The standalone implementation matched all 50,219 August, 49,086 October and 47,548 December scores exactly. [Verification script](../../tools/check_m2_neighbor.py)

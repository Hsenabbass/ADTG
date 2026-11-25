# `src/models` — Detector Base Contract & Classical Baselines

This package implements the shared detector interface (`StreamAnomalyDetector`), causal timestamp-group batching utilities, and the three non-deep baseline tiers specified in [03-2 Evaluation and Comparisons](../../docs/protocol/03-2-Evaluation-and-Comparisons.md) and [03-3 Interface Spec](../../docs/protocol/03-3-Interface-Spec.md).

For full mathematical equations, protocol adaptations, and test verification details, see [04-2 Baselines and Detector Contract](../../docs/baselines/04-2-Baselines-and-Detector-Contract.md).

The proposed model uses [one-hop inputs and sampling](one_hop.py) and a [CPU trainer and frozen scorer](one_hop_training.py). See the [5.3 record](../../docs/models/05-3-Reference-Training-and-Checkpoints.md) for the chosen model, checkpoints and verification. The scope below describes the shared interface and classical baselines.

## Contents

| File | Description |
| :--- | :--- |
| [`base.py`](base.py) | `StreamAnomalyDetector` ABC, canonical schema constants, forbidden-column & sort-order guards, `iter_timestamp_group_batches`, and prediction Parquet helpers. |
| [`edgebank.py`](edgebank.py) | `EdgeBankDetector` — Tier 1 infinite/windowed endpoint-pair memory heuristic. |
| [`midas.py`](midas.py) | `MidasRDetector` — Tier 2 streaming Count-Min Sketch burst detector adapted to strict score-before-update timestamp-group causality. |
| [`iforest.py`](iforest.py) | `IsolationForestDetector` & `CausalHistoryFeatureTracker` — Tier 3 fair non-graph tabular baseline using train-only fitted preprocessing and causal cross-relation summaries. |

## Calling rules and failure records

Pass complete timestamp groups in strictly advancing order, including between calls to `update_state` and `score_and_update`. Repeated/backward timestamps and equal warmup/training boundaries raise an error. `fit` leaves end-of-training history; reset and replay the permitted prefix before a new scoring pass. `reset_state` clears time/history guards but keeps fitted parameters.

`format_predictions_table` and `save_predictions_parquet` preserve failed rows by default, with null scores and explicit reasons. Use `validate_predictions_table` with its strict default before treating any run as eligible for comparison. Saved failure records are not successful runs. Automatic runner failure summaries belong to 4.4.

4.1's stored elapsed features must correspond to the actual replay prefix. Precomputed and dynamic modes are checked for agreement; the complete runner must still verify that no history is missing or from another preparation.

## Quick Reference

```python
import numpy as np
from src.models import (
    EdgeBankDetector,
    IsolationForestDetector,
    MidasRDetector,
    build_predictions_filename,
    format_predictions_table,
    iter_timestamp_group_batches,
    save_predictions_parquet,
)

# Instantiate any of the three classical baselines
detectors = {
    "edgebank": EdgeBankDetector(mode="infinite", scoring="binary"),
    "midas_r": MidasRDetector(num_rows=2, num_buckets=2719, tick_width_seconds=60.0, decay_factor=0.5, seed=42),
    "iforest": IsolationForestDetector(n_estimators=150, rolling_windows_seconds=(3600.0, 86400.0), seed=42),
}

for name, detector in detectors.items():
    # 1. Fit on train (with warmup providing initial history context)
    detector.fit(train_df, warmup=warmup_df)

    # 2. Frozen-checkpoint replay protocol for validation
    detector.reset_state()
    detector.update_state(warmup_df)
    detector.update_state(train_df)

    # 3. Causal timestamp-group batched scoring on validation
    val_scores = np.concatenate([
        detector.score_and_update(batch)
        for batch in iter_timestamp_group_batches(val_df, batch_size=500)
    ])

    # 4. Format and save predictions_<model>_<split>_seed<S>.parquet
    pred_df = format_predictions_table(val_df, val_scores)
    save_predictions_parquet(
        pred_df,
        f"outputs/{build_predictions_filename(name, 'val', seed=42)}",
        expected_event_idx=val_df["event_idx"],
    )
```

## Running Tests

```powershell
python -m pytest tests/test_baselines_causality.py -v
```


4.4 execution: Isolation Forest may reuse checked training features when fitting, but its public scoring path computes causal elapsed times/masks/counts from live replay history. Frozen tree predictions are batched after those features are formed. The shared batch/replay equality checks and a real checkpoint restore passed; see the [integration report](../../docs/baselines/04-4-Integration-and-Runs.md).

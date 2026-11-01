# `src/models` — Detector Base Contract & Classical Baselines

This package implements the shared detector interface (`StreamAnomalyDetector`), causal timestamp-group batching utilities, and the three non-deep baseline tiers specified in [03-2 Evaluation and Comparisons](../../docs/protocol/03-2-Evaluation-and-Comparisons.md) and [03-3 Interface Spec](../../docs/protocol/03-3-Interface-Spec.md).

For full mathematical equations, protocol adaptations, and test verification details, see [04-2 Baselines and Detector Contract](../../docs/baselines/04-2-Baselines-and-Detector-Contract.md).

## Contents

| File | Description |
| :--- | :--- |
| [`base.py`](base.py) | `StreamAnomalyDetector` ABC, canonical schema constants, forbidden-column & sort-order guards, `iter_timestamp_group_batches`, and prediction Parquet helpers. |
| [`edgebank.py`](edgebank.py) | `EdgeBankDetector` — Tier 1 infinite/windowed endpoint-pair memory heuristic. |
| [`midas.py`](midas.py) | `MidasRDetector` — Tier 2 streaming Count-Min Sketch burst detector adapted to strict score-before-update timestamp-group causality. |
| [`iforest.py`](iforest.py) | `IsolationForestDetector` & `CausalHistoryFeatureTracker` — Tier 3 fair non-graph tabular baseline using train-only fitted preprocessing and causal cross-relation summaries. |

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


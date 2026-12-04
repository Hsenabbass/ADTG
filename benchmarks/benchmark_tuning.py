"""Shared validation-only model selection for the two M3 benchmarks."""
import numpy as np
from sklearn.metrics import roc_auc_score

# In preference order for exact ties. The second value is the one-class default.
EPOCHS = (1, 3, 5)
FOREST_TREES = (160, 320, 640)
MIDAS_DECAYS = (0.25, 0.5, 0.75)
GRIDS = {
    "TGN": EPOCHS, "GraphMixer": EPOCHS, "DyGFormer": EPOCHS,
    "Isolation Graph": EPOCHS, "Isolation Forest": FOREST_TREES, "MIDAS-R": MIDAS_DECAYS,
}


def select_setting(model, validation_labels, validation_scores):
    """Select from aligned validation rankings, already aggregated to the metric unit."""
    grid = GRIDS[model]
    labels = np.asarray(validation_labels)
    if labels.ndim != 1 or not labels.size or not np.isin(labels, [0, 1]).all():
        raise ValueError("Expected nonempty binary validation labels")
    if set(validation_scores) != set(grid):
        raise ValueError(f"Expected exactly the registered settings {grid}")
    positive = int(labels.sum())
    two_classes = 0 < positive < len(labels)
    aucs = {}
    for setting in grid:
        scores = np.asarray(validation_scores[setting])
        if scores.shape != labels.shape or not np.isfinite(scores).all():
            raise ValueError("Expected a finite validation score for every evaluation unit")
        aucs[setting] = float(roc_auc_score(labels, scores)) if two_classes else None
    selected = max(grid, key=aucs.get) if two_classes else grid[1]
    return dict(setting=selected, validation_auroc=aucs, positives=positive,
                negatives=len(labels) - positive, single_class_default=not two_classes)

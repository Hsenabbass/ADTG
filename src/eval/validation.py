"""Small shared checks for complete evaluation populations."""
import numpy as np
import pandas as pd


def require_exact_ids(frame, expected, *, context):
    if 'event_idx' not in frame:
        raise ValueError(f'{context}: missing event_idx')
    ids = frame.event_idx
    if (not pd.api.types.is_integer_dtype(ids.dtype) or ids.isna().any()
            or ids.duplicated().any()):
        raise ValueError(f'{context}: event_idx must be unique nonnull integers')
    if set(ids) != set(expected):
        raise ValueError(f'{context}: event membership does not match targets')


def require_valid_scores(frame, expected):
    require_exact_ids(frame, expected, context='Predictions')
    if not {'status', 'error_reason'}.issubset(frame):
        raise ValueError('Predictions require status and error_reason columns')
    col = 'score' if 'score' in frame else 'score_total'
    if col not in frame or not np.isfinite(frame[col].to_numpy(dtype=float)).all():
        raise ValueError('Predictions contain missing or nonfinite scores')
    if 'status' in frame and not frame.status.eq('ok').all():
        raise ValueError('Predictions contain failed or invalid status rows')
    if 'error_reason' in frame and frame.error_reason.notna().any():
        raise ValueError('Successful predictions must have null error_reason')

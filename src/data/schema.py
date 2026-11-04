"""Independent implementation of protocol 03.3's wire schema."""
import numpy as np
import pandas as pd

CANONICAL_DTYPES = {
    'event_idx': 'int64', 'raw_id': 'string', 'timestamp': 'datetime64[ns]',
    'src_id': 'int64', 'dst_id': 'int64', 'relation_id': 'int8',
    'action_id': 'int8', 'split': 'string', 'role_id': 'int32', 'dept_id': 'int32',
}
SCOPES = ('user_session', 'user_device', 'computer_session', 'computer_device',
          'pair_session', 'pair_device')
ELAPSED = tuple('elapsed_' + s + '_seconds' for s in SCOPES)
MASKS = tuple('has_prior_' + s for s in SCOPES)
SORT_KEY = ['timestamp', 'relation_id', 'action_id', 'raw_id']
FORBIDDEN = {'label', 'incident_ids', 'scenario_ids', 'file_tree'}
MISSING_CATEGORY = -1
UNKNOWN_CATEGORY = -2


def validate_events(df, *, require_features=True):
    missing = set(CANONICAL_DTYPES) - set(df)
    if missing or FORBIDDEN.intersection(df):
        raise ValueError(f'Invalid observed columns: missing={missing}; forbidden={FORBIDDEN.intersection(df)}')
    for col, dtype in CANONICAL_DTYPES.items():
        if str(df[col].dtype) != dtype:
            raise ValueError(f'{col}: expected {dtype}, got {df[col].dtype}')
    if df[list(CANONICAL_DTYPES)].isna().any().any():
        raise ValueError('Null canonical event field')
    if df.duplicated(['relation_id', 'raw_id']).any() or df.event_idx.duplicated().any():
        raise ValueError('Duplicate event identity')
    valid = ((df.relation_id == 0) & df.action_id.isin([0, 1])) | ((df.relation_id == 1) & df.action_id.isin([2, 3]))
    if not valid.all():
        raise ValueError('Invalid relation/action pair')
    if (df.src_id < 0).any() or (df.dst_id < 0).any():
        raise ValueError('Negative entity index')
    if not df.split.isin(['warmup', 'train', 'val', 'test']).all():
        raise ValueError('Invalid split')
    ordered = df.sort_values(SORT_KEY, kind='stable').event_idx.to_numpy()
    if not np.array_equal(ordered, df.event_idx.to_numpy()):
        raise ValueError('Noncanonical ordering')
    if len(df) > 1 and not (np.diff(df.event_idx.to_numpy()) > 0).all():
        raise ValueError('event_idx must increase')
    if require_features:
        for elapsed, mask in zip(ELAPSED, MASKS):
            if str(df[elapsed].dtype) != 'float64' or str(df[mask].dtype) != 'bool':
                raise ValueError('Invalid elapsed/mask dtype')
            values, available = df[elapsed].to_numpy(), df[mask].to_numpy()
            if not np.isnan(values[~available]).all():
                raise ValueError('Unavailable elapsed must be null')
            if not (np.isfinite(values[available]) & (values[available] > 0)).all():
                raise ValueError('Available elapsed must be strictly positive')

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


def validate_events(df, *, require_features=True, windows=(3600, 86400)):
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
        required = set(ELAPSED) | set(MASKS)
        counts = [f'count_{s}_{int(w)}s' for w in windows for s in SCOPES]
        required.update(counts)
        if required - set(df):
            raise ValueError(f'Missing causal features: {sorted(required - set(df))}')
        for col in counts:
            if (not pd.api.types.is_integer_dtype(df[col].dtype)
                    or df[col].isna().any() or (df[col] < 0).any()):
                raise ValueError(f'{col}: counts must be nonmissing nonnegative integers')
        for elapsed, mask in zip(ELAPSED, MASKS):
            if str(df[elapsed].dtype) != 'float64' or str(df[mask].dtype) != 'bool':
                raise ValueError('Invalid elapsed/mask dtype')
            values, available = df[elapsed].to_numpy(), df[mask].to_numpy()
            if not np.isnan(values[~available]).all():
                raise ValueError('Unavailable elapsed must be null')
            if not (np.isfinite(values[available]) & (values[available] > 0)).all():
                raise ValueError('Available elapsed must be strictly positive')


def validate_annotations(df, incident_to_scenario):
    expected = {'event_idx', 'label', 'incident_ids', 'scenario_ids'}
    if set(df) != expected:
        raise ValueError('Invalid annotation columns')
    if str(df.event_idx.dtype) != 'int64' or str(df.label.dtype) != 'int8':
        raise ValueError('Invalid annotation identity/label dtype')
    if df.event_idx.isna().any() or df.event_idx.duplicated().any() or not df.label.isin([0, 1]).all():
        raise ValueError('Invalid annotation identity or label')
    for label, incidents, scenarios in zip(df.label, df.incident_ids, df.scenario_ids):
        for values in (incidents, scenarios):
            if (not isinstance(values, (list, np.ndarray))
                    or any(not isinstance(v, str) or not v for v in values)
                    or len(set(values)) != len(values)):
                raise ValueError('Invalid annotation memberships')
        if bool(label) != bool(len(incidents)):
            raise ValueError('Incident membership/label disagreement')
        if any(inc not in incident_to_scenario for inc in incidents):
            raise ValueError('Unknown incident membership')
        if set(scenarios) != {incident_to_scenario[inc] for inc in incidents}:
            raise ValueError('Incident/scenario membership disagreement')

"""Issue 4.1: independent raw-format fixtures plus optional existing-adapter integration."""
import copy
import csv
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import pyarrow.parquet as pq
from src.data.features import TrainOnlyPreprocessor, compute_causal_features, count_columns
from src.data.loaders import load_annotations, load_development, load_events
from src.data.pipeline import (WARMUP_END, assign_splits, build_pipeline,
    prepare_variants, read_annotations, read_sources, sha256, verify_prepared)
from src.data.schema import CANONICAL_DTYPES, ELAPSED, MASKS, validate_events


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        csv.writer(f).writerows(rows)


@pytest.fixture
def source_root(tmp_path):
    root = tmp_path / 'raw'
    logon = [['id', 'date', 'user', 'pc', 'activity']]
    device = [['id', 'date', 'user', 'pc', 'file_tree', 'activity']]
    # Simultaneous cross-relation observations, chronological partners, cold starts.
    dates = pd.date_range('2010-01-02 08:00:00', '2010-07-01 08:00:00', freq='D')
    for i, t in enumerate(dates):
        user = 'A' if i % 2 == 0 else 'B'
        pc = 'P' if i % 3 else 'Q'
        if i >= 160:
            user, pc = 'NEW', 'NEW_PC'
        logon.append([f'ID{i:04d}', t.strftime('%m/%d/%Y %H:%M:%S'), user, pc,
                      'Logon' if i % 2 == 0 else 'Logoff'])
        # Same raw ID allowed in another stream. Contains identity field, later excluded.
        device.append([f'ID{i:04d}', t.strftime('%m/%d/%Y %H:%M:%S'), user, pc,
                       'R:\\' + user, 'Connect' if i % 2 == 0 else 'Disconnect'])
    write_csv(root / 'logon.csv', logon)
    write_csv(root / 'device.csv', device)
    write_csv(root / 'LDAP/2009-12.csv', [['user_id', 'role', 'department'],
              ['A', 'Analyst', 'D'], ['B', 'Engineer', ''], ['NEW', 'FutureRole', 'FutureDept']])
    write_csv(root / 'answers/insiders.csv', [['dataset','scenario','details','user','start','end'],
        ['5.2','1','r5.2-1-A.csv','A','',''], ['5.2','2','r5.2-2-A.csv','A','','']])
    answer = ['device', *device[152][:4], *device[152][4:]]
    write_csv(root / 'answers/r5.2-1/r5.2-1-A.csv', [answer])
    write_csv(root / 'answers/r5.2-2/r5.2-2-A.csv', [answer])
    return root


def test_raw_ingestion_and_mappings(source_root):
    raw, _, audit = read_sources(source_root)
    assert len(raw) == 362
    assert not raw.duplicated(['relation_id', 'raw_id']).any()
    assert (raw.groupby('user').src_id.nunique() == 1).all()
    assert sorted(raw.src_id.unique().tolist()) == [0, 1, 2]
    assert sorted(raw.dst_id.unique().tolist()) == [0, 1, 2]
    assert audit['ldap']['unmatched_event_users'] == 0
    assert 'file_tree' not in raw
    assert raw.loc[raw.user == 'B', 'department'].isna().all()


@pytest.mark.parametrize('mutation', ['duplicate', 'timestamp', 'action', 'ldap_join', 'ldap_duplicate'])
def test_bad_raw_inputs_fail_without_silent_cleaning(source_root, mutation):
    if mutation.startswith('ldap'):
        path = source_root / 'LDAP/2009-12.csv'
        rows = list(csv.reader(path.open()))
        if mutation == 'ldap_join': rows = rows[:2]
        else: rows.append(rows[1])
    else:
        path = source_root / 'logon.csv'
        rows = list(csv.reader(path.open()))
        if mutation == 'duplicate': rows.append(rows[1])
        elif mutation == 'timestamp': rows[1][1] = 'not a timestamp'
        else: rows[1][-1] = 'Connect'
    write_csv(path, rows)
    with pytest.raises((ValueError, KeyError)):
        read_sources(source_root)


@pytest.mark.parametrize('window', [3600, 86400])
def test_strict_group_features_against_independent_oracle(source_root, window):
    raw, _, _ = read_sources(source_root)
    f = compute_causal_features(raw, windows=(window,))
    for i in [0, 1, 2, 3, 20, 51, 200, len(f)-1]:
        row = raw.iloc[i]
        prior = raw[raw.timestamp < row.timestamp]
        for scope in range(6):
            rel = scope % 2
            p = prior[prior.relation_id == rel]
            if scope < 2: p = p[p.src_id == row.src_id]
            elif scope < 4: p = p[p.dst_id == row.dst_id]
            else: p = p[(p.src_id == row.src_id) & (p.dst_id == row.dst_id)]
            assert f.iloc[i][MASKS[scope]] == (len(p) > 0)
            if len(p):
                assert f.iloc[i][ELAPSED[scope]] == (row.timestamp - p.timestamp.max()).total_seconds()
            else: assert pd.isna(f.iloc[i][ELAPSED[scope]])
            # Includes the exact t-W boundary; excludes all events at t.
            expected = int((p.timestamp >= row.timestamp-pd.Timedelta(seconds=window)).sum())
            assert f.iloc[i][count_columns((window,))[scope]] == expected
    assert not f.iloc[1].has_prior_user_session  # Session at same timestamp is invisible.


def test_features_do_not_depend_on_future_or_batch_boundaries(source_root):
    raw, _, _ = read_sources(source_root)
    full = compute_causal_features(raw)
    boundary = 50  # The fixture has two events per complete timestamp group.
    prefix = compute_causal_features(raw.iloc[:boundary])
    pd.testing.assert_frame_equal(prefix, full.iloc[:boundary])
    changed = raw.copy()
    changed.loc[changed.index >= boundary, 'src_id'] = 123456
    changed.loc[changed.index >= boundary, 'dst_id'] = 654321
    f = compute_causal_features(changed)
    pd.testing.assert_frame_equal(f.iloc[:boundary], full.iloc[:boundary])


def test_split_rounding_advances_whole_group_and_pilot_rule(source_root):
    raw, _, _ = read_sources(source_root)
    full = assign_splits(raw)
    assert (full[full.timestamp < WARMUP_END].split == 'warmup').all()
    assert (full.groupby('timestamp').split.nunique() == 1).all()
    post = full[full.split != 'warmup']
    target = (70*len(post)+99)//100
    assert (post.split == 'train').sum() >= target
    variants, end = prepare_variants(raw)
    pilot, pre = variants['pilot']
    assert end == pd.Timestamp('2010-03-09')
    assert pilot.timestamp.max() < end
    assert set(pilot.split) == {'warmup', 'train', 'val'}
    assert set(pilot.src_id) == set(raw[raw.timestamp < end].src_id)
    assert pre['fit_count'] == int((pilot.split == 'train').sum())


def test_train_only_preprocessing_and_missing_unknown(source_root):
    raw, _, _ = read_sources(source_root)
    raw = compute_causal_features(assign_splits(raw))
    train = raw[raw.split == 'train']
    a = TrainOnlyPreprocessor().fit(train)
    frozen = copy.deepcopy(a.record)
    assert 'FutureRole' not in frozen['category_vocabulary']['role']
    encoded = a.encode_context(raw)
    assert (encoded.loc[raw.user == 'B', 'dept_id'] == -1).all()
    assert (encoded.loc[raw.user == 'NEW', 'role_id'] == -2).all()
    held = raw[raw.split == 'test'].copy()
    held['role'] = 'EXTREME_FUTURE'
    held.loc[:, list(ELAPSED)] = 1e15
    assert np.isfinite(a.transform_continuous(held)).all()
    a.encode_context(held)
    assert a.record == frozen
    with pytest.raises(ValueError): TrainOnlyPreprocessor().fit(raw)


def test_annotations_exact_join_and_multiple_memberships(source_root):
    raw, _, _ = read_sources(source_root)
    a, _, audit = read_annotations(source_root, raw)
    assert int(a.label.sum()) == 1
    assert len(a.loc[a.label == 1].iloc[0].incident_ids) == 2
    assert audit['represented_incidents'] == 2
    assert audit['selected_answer_memberships'] == 2
    assert 'label' not in raw
    # A valid ID paired with the wrong computer must fail the join verification.
    path = source_root / 'answers/r5.2-1/r5.2-1-A.csv'
    rows = list(csv.reader(path.open()))
    rows[0][4] = 'WRONG_PC'
    write_csv(path, rows)
    with pytest.raises(ValueError): read_annotations(source_root, raw)


def test_artifacts_roundtrip_manifest_determinism_and_test_gate(source_root, tmp_path):
    paths = [tmp_path / 'out1', tmp_path / 'out2']
    manifests = [build_pipeline(source_root, p, verify_expected_counts=False) for p in paths]
    a, b = manifests
    assert a['artifacts'] == b['artifacts']
    assert a['datasets'] == b['datasets']
    root = paths[0]
    assert verify_prepared(root, include_test=True)['test_artifacts_checked']
    dev = load_development(root)
    assert set(dev) == {'warmup', 'train', 'val'}
    for frame in dev.values():
        assert not {'label','incident_ids','scenario_ids','file_tree'}.intersection(frame)
        assert {c: str(frame[c].dtype) for c in CANONICAL_DTYPES} == CANONICAL_DTYPES
    ann = load_annotations(root, 'val')
    assert set(ann) == {'event_idx', 'label', 'incident_ids', 'scenario_ids'}
    schema = pq.read_schema(root / a['datasets']['full']['partitions']['warmup']['annotations_file'])
    assert str(schema.field('incident_ids').type) == 'list<element: string>' or str(schema.field('incident_ids').type) == 'list<item: string>'
    for fn in [load_events, load_annotations]:
        with pytest.raises(PermissionError): fn(root, 'test')
    assert len(load_events(root, 'test', allow_test=True)) > 0
    with pytest.raises(FileExistsError): build_pipeline(source_root, root, verify_expected_counts=False)
    event_path = root / a['datasets']['full']['partitions']['val']['events_file']
    with event_path.open('ab') as f: f.write(b'bad')
    with pytest.raises(ValueError, match='checksum'): load_events(root, 'val')


def test_41_is_independent_of_models_and_eval():
    import ast
    for path in (Path(__file__).parents[1] / 'src/data').glob('*.py'):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or '').startswith(('src.models','src.eval'))


def test_existing_adapter_integration(source_root, tmp_path):
    models = pytest.importorskip('src.models')
    root = tmp_path / 'prepared'
    build_pipeline(source_root, root, verify_expected_counts=False)
    d = load_development(root, dataset='pilot')
    models.validate_observed_event_dataframe(d['train'], require_full_schema=True)
    for model in [models.EdgeBankDetector(), models.MidasRDetector(),
                  models.IsolationForestDetector(n_estimators=8, use_precomputed_elapsed=False)]:
        model.fit(d['train'], warmup=d['warmup'])
        model.reset_state()
        model.update_state(d['warmup'])
        model.update_state(d['train'])
        s = model.score_and_update(d['val'])
        assert len(s) == len(d['val']) and np.isfinite(s).all()


def test_canonical_tiebreak_uses_action_then_raw_id(source_root):
    p = source_root / 'logon.csv'
    rows = list(csv.reader(p.open()))
    t = rows[1][1]
    rows.extend([['ZZZ', t, 'A', 'P', 'Logon'],
                 ['AAA', t, 'A', 'P', 'Logon'],
                 ['000', t, 'A', 'P', 'Logoff']])
    # Deliberately scramble source record order; ordering must come from the key.
    write_csv(p, [rows[0], *reversed(rows[1:])])
    raw, _, _ = read_sources(source_root)
    g = raw[raw.timestamp == pd.to_datetime(t, format='%m/%d/%Y %H:%M:%S')]
    assert list(zip(g.relation_id, g.action_id, g.raw_id)) == [
        (0, 0, 'AAA'), (0, 0, 'ID0000'), (0, 0, 'ZZZ'),
        (0, 1, '000'), (1, 2, 'ID0000')]
    np.testing.assert_array_equal(raw.event_idx, np.arange(len(raw)))


@pytest.mark.parametrize('kind', ['events', 'annotations'])
@pytest.mark.parametrize('wrong', ['train', 'test', 'pilot', 'escape'])
def test_loaders_reject_wrong_manifest_paths_before_opening(source_root, tmp_path, monkeypatch, kind, wrong):
    root = tmp_path / 'prepared'
    manifest = build_pipeline(source_root, root, verify_expected_counts=False)
    rel = ('../outside.parquet' if wrong == 'escape' else
           manifest['datasets']['pilot' if wrong == 'pilot' else 'full']['partitions'][
               'val' if wrong == 'pilot' else wrong][kind + '_file'])
    manifest['datasets']['full']['partitions']['val'][kind + '_file'] = rel
    (root / 'manifests/split_manifest_v1.json').write_text(json.dumps(manifest))
    def unexpected_read(*args, **kwargs):
        pytest.fail('Wrong partition must be rejected before opening its Parquet')
    monkeypatch.setattr(pd, 'read_parquet', unexpected_read)
    loader = load_events if kind == 'events' else load_annotations
    with pytest.raises(ValueError, match='requested dataset/split'):
        loader(root, 'val')


@pytest.mark.parametrize('fault', ['membership', 'split', 'counts_missing', 'counts_negative',
                                  'counts_fractional', 'label', 'scenario', 'annotation_order'])
def test_loaders_reject_invalid_content_even_with_matching_checksum(source_root, tmp_path, fault):
    root = tmp_path / 'prepared'
    manifest = build_pipeline(source_root, root, verify_expected_counts=False)
    kind = 'annotations' if fault in ('label', 'scenario', 'annotation_order') else 'events'
    # Full validation contains the fixture's positive observation.
    part = manifest['datasets']['full']['partitions']['val']
    rel = part[kind + '_file']
    path = root / rel
    frame = pd.read_parquet(path)
    col = 'count_user_session_3600s'
    if fault == 'membership': frame.loc[0, 'event_idx'] = -1
    elif fault == 'split': frame['split'] = pd.Series('train', index=frame.index, dtype='string')
    elif fault == 'counts_missing': frame = frame.drop(columns=col)
    elif fault == 'counts_negative': frame.loc[0, col] = -1
    elif fault == 'counts_fractional': frame[col] = frame[col].astype(float) + 0.5
    elif fault == 'label': frame.loc[0, 'label'] = 2
    elif fault == 'scenario':
        positive = frame.index[frame.label == 1][0]
        frame.at[positive, 'scenario_ids'] = ['wrong-scenario']
    else: frame = frame.iloc[::-1]
    frame.to_parquet(path, index=False)
    manifest['artifacts'][rel]['sha256'] = sha256(path)
    (root / 'manifests/split_manifest_v1.json').write_text(json.dumps(manifest))
    loader = load_events if kind == 'events' else load_annotations
    with pytest.raises(ValueError): loader(root, 'val')


def test_declared_custom_windows_roundtrip(source_root, tmp_path):
    root = tmp_path / 'custom'
    manifest = build_pipeline(source_root, root, verify_expected_counts=False, windows=(7200,))
    assert manifest['datasets']['full']['rolling_windows_seconds'] == [7200]
    frame = load_events(root, 'val')
    validate_events(frame, windows=(7200,))
    assert 'count_user_session_7200s' in frame


def test_exact_full_and_pilot_split_boundaries():
    times = [pd.Timestamp('2010-01-02')] * 2
    for day, size in enumerate([5, 5, 5, 3, 2], start=9):
        times.extend([pd.Timestamp(2010, 1, day)] * size)
    events = pd.DataFrame({'timestamp': times})
    full = assign_splits(events)
    assert full.split.value_counts().to_dict() == {'train': 15, 'val': 3, 'test': 2, 'warmup': 2}
    pilot = assign_splits(events, pilot=True)
    assert pilot.split.value_counts().to_dict() == {'train': 15, 'val': 5, 'warmup': 2}


@pytest.mark.parametrize('window', [3600, 86400])
def test_count_window_includes_left_edge_but_not_current_group(window):
    base = pd.Timestamp('2010-01-02')
    offsets = [0, 1, window + 1, window + 1, window + 2]
    events = pd.DataFrame({'timestamp': [base + pd.Timedelta(seconds=s) for s in offsets],
                           'src_id': [0]*5, 'dst_id': [0]*5, 'relation_id': [0]*5})
    frame = compute_causal_features(events, windows=(window,))
    for scope in ('user', 'computer', 'pair'):
        assert frame[f'count_{scope}_session_{window}s'].tolist() == [0, 1, 1, 1, 2]
        assert frame[f'count_{scope}_device_{window}s'].tolist() == [0]*5
        assert frame.loc[2, f'elapsed_{scope}_session_seconds'] == window

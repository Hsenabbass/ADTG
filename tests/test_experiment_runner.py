"""Integration boundaries and preserved failure records; real test data is never used."""
import json
import joblib
import numpy as np
import pandas as pd
import pytest

from src.eval.runner import run_detector_evaluation
from src.models import EdgeBankDetector, IsolationForestDetector
from tests.fixtures.synthetic_stream import generate_synthetic_stream


@pytest.fixture
def stream(): return generate_synthetic_stream(num_events=400, seed=2026)


def run(stream, model=None, **kwargs):
    target = kwargs.pop('target_df', stream.val)
    ann = stream.annotations[stream.annotations.event_idx.isin(target.event_idx)].copy()
    return run_detector_evaluation(model or EdgeBankDetector(), model_name='edge',
        train_df=kwargs.pop('train_df', stream.train), target_df=target,
        annotations_df=ann, warmup_df=kwargs.pop('warmup_df', stream.warmup), **kwargs)


@pytest.mark.parametrize('fault', ['future', 'equal', 'missing_prefix', 'missing_train',
                                  'overlap', 'wrong_split', 'mixed_namespace'])
def test_bad_replay_rejected_before_fit(stream, fault):
    warm, train, target = stream.warmup.copy(), stream.train.copy(), stream.val.copy()
    if fault == 'future': warm['timestamp'] = train.timestamp.iloc[-1] + pd.Timedelta(days=1)
    elif fault == 'equal': warm.loc[warm.index[-1], 'timestamp'] = train.timestamp.iloc[0]
    elif fault == 'missing_prefix': warm = warm.iloc[1:]
    elif fault == 'missing_train': train = train.iloc[:-1]
    elif fault == 'overlap': train.loc[train.index[-1], 'event_idx'] = target.event_idx.iloc[0]
    elif fault == 'wrong_split': target['split'] = 'test'
    else:
        warm.attrs['preparation'] = {'sha256': 'one', 'dataset': 'full'}
        train.attrs['preparation'] = {'sha256': 'one', 'dataset': 'pilot'}
    model = EdgeBankDetector()
    model.fit = lambda *a, **kw: pytest.fail('Preflight must reject before fitting')
    with pytest.raises(ValueError): run(stream, model, warmup_df=warm, train_df=train, target_df=target)


@pytest.mark.parametrize('phase', ['fit', 'replay', 'score', 'nonfinite'])
def test_failures_preserve_all_targets_and_summary(stream, tmp_path, phase):
    model = EdgeBankDetector()
    def broken(*args, **kwargs): raise RuntimeError('controlled failure')
    if phase == 'fit': model.fit = broken
    elif phase == 'replay': model.update_state = broken
    elif phase == 'score': model.score_and_update = broken
    else: model.score_and_update = lambda batch: np.full(len(batch), np.inf)
    pred, result, _ = run(stream, model, output_dir=tmp_path)
    assert len(pred) == len(stream.val)
    assert pred.status.eq('error').all()
    assert pred.error_reason.notna().all()
    assert result['run_status']['valid_for_primary_comparison'] is False
    assert result['metrics']['ap_overall'] is None
    saved = pd.read_parquet(tmp_path/'predictions_edge_val_seed42.parquet')
    pd.testing.assert_frame_equal(pred, saved)
    assert json.loads((tmp_path/'evaluation_edge_val_seed42.json').read_text())['run_status']['status'] == 'failed'


def test_restored_checkpoint_replays_validation_without_refitting(stream, tmp_path):
    model = EdgeBankDetector(scoring='inverse_count')
    run(stream, model)
    path = tmp_path/'model.joblib'; joblib.dump(model, path)
    restored = joblib.load(path)
    restored.fit = lambda *a, **k: pytest.fail('Test must not refit')
    pred, result, _ = run(stream, restored, target_df=stream.test, split='test',
                         fit_detector=False, checkpoint_id='selected', additional_prefix_dfs=(stream.val,))
    expected = EdgeBankDetector(scoring='inverse_count')
    for frame in (stream.warmup, stream.train, stream.val): expected.update_state(frame)
    np.testing.assert_array_equal(pred.score, expected.score_and_update(stream.test))
    assert result['checkpoint_id'] == 'selected'
    with pytest.raises(ValueError): run(stream, target_df=stream.test, split='test')


def test_unfitted_forest_rejects_scoring(stream):
    with pytest.raises(RuntimeError, match='fitted'):
        IsolationForestDetector(n_estimators=8).score_and_update(stream.val)


def test_actual_manifest_identity_and_membership_are_required(source_root, tmp_path):
    from src.data.pipeline import build_pipeline, sha256
    from src.data.loaders import load_development, load_annotations
    root = tmp_path/'prepared'; manifest = build_pipeline(source_root, root, verify_expected_counts=False)
    parts = load_development(root, dataset='pilot')
    identity = {'sha256': sha256(root/'manifests/split_manifest_v1.json'), 'dataset': 'pilot',
                'partitions': manifest['datasets']['pilot']['partitions']}
    def execute(context):
        return run_detector_evaluation(EdgeBankDetector(), model_name='edge', train_df=parts['train'],
            target_df=parts['val'], warmup_df=parts['warmup'],
            annotations_df=load_annotations(root, 'val', dataset='pilot'), split_manifest=context)
    _, result, _ = execute(identity)
    assert result['split_manifest'] == identity
    assert result['config']['manifest_verified'] is True
    bad = {**identity, 'dataset': 'full'}
    with pytest.raises(ValueError): execute(bad)
    bad = {**identity, 'sha256': 'wrong'}
    with pytest.raises(ValueError): execute(bad)


# Reuse the existing raw-format fixture rather than another data generator.
from tests.test_data_pipeline import source_root


def test_experiment_timeout_preserves_invalid_artifacts(source_root, tmp_path, monkeypatch):
    import subprocess
    import sys
    from src.data.pipeline import build_pipeline
    from src.eval.experiments import main
    root, output = tmp_path/'prepared', tmp_path/'runs'
    build_pipeline(source_root, root, verify_expected_counts=False)
    monkeypatch.setattr(sys, 'argv', ['experiments', '--prepared-root', str(root), '--output-root', str(output)])
    def timeout(*args, **kwargs): raise subprocess.TimeoutExpired('worker', 7200)
    monkeypatch.setattr(subprocess, 'run', timeout)
    with pytest.raises(RuntimeError, match='Failed'): main()
    run = output/'pilot/edgebank_seed42'
    assert pd.read_parquet(run/'predictions_edgebank_val_seed42.parquet').status.eq('error').all()
    assert json.loads((run/'evaluation_edgebank_val_seed42.json').read_text())['run_status']['valid_for_primary_comparison'] is False

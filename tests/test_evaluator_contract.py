"""Regression checks for settled M3 selection, complete inputs and cost records."""
import json
import threading
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.eval import (compute_daily_triage_metrics_for_k, evaluate_predictions,
                      run_paired_block_bootstrap, ResourceTracker, run_detector_evaluation)
from src.models import EdgeBankDetector
from tests.fixtures.synthetic_stream import generate_synthetic_stream


def tables():
    events = pd.DataFrame({'event_idx': [0, 1], 'timestamp': pd.to_datetime(['2010-01-10']*2),
                           'relation_id': [0, 1]})
    annotations = pd.DataFrame({'event_idx': [0, 1], 'label': [0, 1],
                                'incident_ids': [[], ['incident-A']], 'scenario_ids': [[], ['scenario-1']]})
    predictions = pd.DataFrame({'event_idx': [0, 1], 'score': [1., 1.],
                                'status': ['ok', 'ok'], 'error_reason': [None, None]})
    return events, annotations, predictions


def test_deterministic_primary_incidents_relations_and_bootstrap():
    events, ann, pred = tables()
    df = events.merge(ann).merge(pred)
    metrics = compute_daily_triage_metrics_for_k(df, budget_k=1)
    assert metrics['micro_precision_at_k'] == 0
    assert metrics['incident_recall_at_k'] == 0
    assert metrics['expected_random_ties']['micro_precision_at_k'] == .5
    assert metrics['expected_random_ties']['incident_recall_at_k'] == .5
    assert metrics['by_relation_from_shared_budget']['session']['selected_alerts'] == 1
    assert metrics['by_relation_from_shared_budget']['device']['selected_alerts'] == 0
    assert metrics['per_day'][0]['precision'] == 0
    assert compute_daily_triage_metrics_for_k(df.drop(columns='incident_ids'), budget_k=1)['incident_recall_at_k'] is None
    better = pred.copy(); better['score'] = [0., 1.]
    result = run_paired_block_bootstrap({1: pred, 2: pred, 3: pred},
        {3: better, 2: better, 1: better}, ann, events_df=events,
        budget_k=1, n_replicates=2000, block_length_days=1)
    assert result['delta_micro_precision_at_k']['observed_delta'] == -1
    assert result['delta_micro_precision_at_k']['ci_95'] == [-1, -1]
    assert result['delta_ap_overall']['observed_delta'] == -.5


@pytest.mark.parametrize('fault', ['missing_pred', 'extra_pred', 'duplicate_pred', 'status',
    'reason', 'nan', 'missing_ann', 'extra_ann', 'duplicate_ann', 'bad_label', 'float_ids',
    'missing_status', 'missing_reason'])
def test_evaluation_and_bootstrap_reject_incomplete_or_failed_inputs(fault):
    events, ann, pred = tables()
    if fault == 'missing_pred': pred = pred.iloc[:1]
    elif fault == 'extra_pred': pred = pd.concat([pred, pred.iloc[:1].assign(event_idx=99)])
    elif fault == 'duplicate_pred': pred = pd.concat([pred, pred.iloc[:1]])
    elif fault == 'status': pred.loc[0, 'status'] = 'error'
    elif fault == 'reason': pred.loc[0, 'error_reason'] = 'failed'
    elif fault == 'nan': pred.loc[0, 'score'] = np.nan
    elif fault == 'missing_ann': ann = ann.iloc[:1]
    elif fault == 'extra_ann': ann = pd.concat([ann, ann.iloc[:1].assign(event_idx=99)])
    elif fault == 'duplicate_ann': ann = pd.concat([ann, ann.iloc[:1]])
    elif fault == 'bad_label': ann.loc[0, 'label'] = 2
    elif fault == 'float_ids': ann['event_idx'] = ann.event_idx.astype(float) + .1
    elif fault == 'missing_status': pred = pred.drop(columns='status')
    else: pred = pred.drop(columns='error_reason')
    with pytest.raises(ValueError):
        evaluate_predictions(pred, ann, events_df=events, strict=True)
    with pytest.raises(ValueError):
        run_paired_block_bootstrap(pred, pred, ann, events_df=events, n_replicates=2)


def test_memory_sampling_and_unavailable_rss(monkeypatch):
    import src.eval.runner as runner
    amount = [5.]
    seen = threading.Event()
    def rss():
        if amount[0] == 50.: seen.set()
        return amount[0]
    monkeypatch.setattr(runner, '_current_process_rss_mb', rss)
    tracker = ResourceTracker()
    with tracker.measure_training():
        amount[0] = 50.
        assert seen.wait(1), 'Sampling should see allocations during fitting'
        amount[0] = 5.
    assert tracker.train_peak_ram_mb == 50.
    with tracker.measure_training(): pass
    assert tracker.num_epochs == 2
    monkeypatch.setattr(runner, '_current_process_rss_mb', lambda: None)
    unavailable = ResourceTracker().to_dict()
    assert unavailable['peak_ram_mb'] is None
    assert unavailable['ram_unavailable_reason']


def test_gpu_peak_does_not_inherit_previous_run(monkeypatch):
    import src.eval.runner as runner
    peak = [999_000_000]
    cuda = SimpleNamespace(is_initialized=lambda: True, is_available=lambda: True,
        synchronize=lambda: None, memory_allocated=lambda: 2_000_000,
        memory_reserved=lambda: 2_000_000, max_memory_allocated=lambda: peak[0],
        max_memory_reserved=lambda: peak[0], reset_peak_memory_stats=lambda: peak.__setitem__(0, 2_000_000))
    monkeypatch.setattr(runner, '_torch', SimpleNamespace(cuda=cuda))
    tracker = ResourceTracker()
    assert tracker.peak_vram_mb == 2
    with tracker.measure_target_inference(1): peak[0] = 3_000_000
    assert tracker.peak_vram_mb == 3


def test_saved_cost_records_are_completed(tmp_path):
    bundle = generate_synthetic_stream(num_events=200, seed=42)
    ann = bundle.annotations[bundle.annotations.event_idx.isin(bundle.val.event_idx)]
    _, evaluation, tracker = run_detector_evaluation(EdgeBankDetector(), train_df=bundle.train,
        warmup_df=bundle.warmup, target_df=bundle.val, annotations_df=ann,
        model_name='edge', train_applicable=False, output_dir=tmp_path)
    saved = json.loads((tmp_path/'evaluation_edge_val_seed42.json').read_text())
    assert saved['resources']['excluded_io_and_eval_sec'] > 0
    assert saved['resources'] == evaluation['resources']
    assert saved['resources']['excluded_io_and_eval_sec'] == tracker.excluded_io_and_eval_sec
    assert 'decomposed_scores' not in saved
    assert saved['evaluation_settings']['triage_primary_tie_handling'].startswith('deterministic')

"""Bounded M4 development runs; never opens the real test partition."""
import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data.loaders import load_development, load_annotations, load_events
from src.data.pipeline import sha256, write_json
from src.models import EdgeBankDetector, MidasRDetector, IsolationForestDetector, format_predictions_table, save_predictions_parquet
from src.eval.runner import run_detector_evaluation, get_git_commit_hash, evaluate_predictions, save_evaluation_json
from src.eval.bootstrap import summarize_multi_seed_runs

SEEDS = [42, 43, 44]
SETTINGS = {
    'edgebank': {'mode': 'infinite', 'scoring': 'binary', 'key_mode': 'directed_pair'},
    'midas_r': {'num_rows': 2, 'num_buckets': 2719, 'tick_width_seconds': 60., 'decay_factor': .5},
    'iforest': {'n_estimators': 150, 'max_samples': 'auto', 'contamination': 'auto',
                'rolling_windows_seconds': [3600., 86400.], 'categorical_encoding': 'one_hot',
                'missing_elapsed_strategy': 'zero', 'use_precomputed_elapsed': True, 'n_jobs': 1}}


def worker(args):
    path = args.prepared_root/'manifests/split_manifest_v1.json'
    manifest = json.loads(path.read_text())
    identity = {'sha256': sha256(path), 'dataset': args.dataset,
                'partitions': manifest['datasets'][args.dataset]['partitions']}
    started = time.perf_counter()
    parts = load_development(args.prepared_root, dataset=args.dataset)
    annotations = load_annotations(args.prepared_root, 'val', dataset=args.dataset)
    loading_seconds = time.perf_counter() - started
    cls = {'edgebank': EdgeBankDetector, 'midas_r': MidasRDetector, 'iforest': IsolationForestDetector}[args.model]
    config = dict(SETTINGS[args.model])
    if args.model != 'edgebank': config['seed'] = args.seed
    model = cls(**config)
    pred, evaluation, _ = run_detector_evaluation(model, train_df=parts['train'],
        warmup_df=parts['warmup'], target_df=parts['val'], annotations_df=annotations,
        model_name=args.model, seed=args.seed, batch_size=500,
        train_applicable=args.model == 'iforest', split_manifest=identity,
        protocol_version=manifest['protocol_version'], data_version=manifest['data_version'],
        checkpoint_id=f'{args.model}_seed{args.seed}', output_dir=args.output_root,
        config={'dataset': args.dataset, 'validation_trials': 1, 'parameter_search': False})
    if not evaluation['run_status']['valid_for_primary_comparison']:
        raise RuntimeError('Run failed; see saved predictions and evaluation')
    model.reset_state()  # Store fitted parameters, not a polluted validation state.
    started = time.perf_counter()
    joblib.dump(model, args.output_root/'fitted_model.joblib', compress=3)
    evaluation['resources']['checkpoint_write_sec'] = time.perf_counter() - started
    evaluation['resources']['initial_loading_sec'] = loading_seconds
    evaluation['resources']['shared_data_preparation_sec'] = manifest['preparation_seconds']
    evaluation['fitted_model_sha256'] = sha256(args.output_root/'fitted_model.joblib')
    save_evaluation_json(evaluation, args.output_root/f'evaluation_{args.model}_val_seed{args.seed}.json')
    write_json(args.output_root/'artifacts.json', {p.name: sha256(p)
               for p in args.output_root.iterdir() if p.suffix in ('.parquet', '.json', '.joblib')})
    print(json.dumps({'dataset': args.dataset, 'model': args.model, 'seed': args.seed,
                      'events': len(pred), 'ap': evaluation['metrics']['ap_overall']}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--dataset', choices=['pilot', 'full'], default='full')
    parser.add_argument('--model', choices=list(SETTINGS), default='edgebank')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.worker:
        args.output_root.mkdir(parents=True, exist_ok=False)
        worker(args)
        return
    args.output_root.mkdir(parents=True, exist_ok=False)
    manifest_path = args.prepared_root/'manifests/split_manifest_v1.json'
    plan = {'manifest_sha256': sha256(manifest_path), 'code_commit': get_git_commit_hash(),
            'python': platform.python_version(), 'seeds': SEEDS, 'settings': SETTINGS,
            'validation_trials_per_method': 1, 'parameter_search': False,
            'time_cap_seconds_per_run': 7200, 'batch_size': 500,
            'held_out_test_access': False, 'pilot_purpose': 'mechanics/resources only; no AP selection'}
    write_json(args.output_root/'run_plan.json', plan)  # Before any run/metric.
    jobs = [('pilot', name, 42, False) for name in SETTINGS]
    jobs += [('full', name, seed, False) for name in SETTINGS
             for seed in ([42] if name == 'edgebank' else SEEDS)]
    jobs += [('full', 'edgebank', 42, True)]  # Fresh-process reproducibility check.
    results = []
    for dataset, name, seed, repeat in jobs:
        directory = args.output_root/dataset/(f'{name}_seed{seed}' + ('_repeat' if repeat else ''))
        directory.parent.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, '-B', '-m', 'src.eval.experiments', '--worker',
                   '--prepared-root', str(args.prepared_root), '--output-root', str(directory),
                   '--dataset', dataset, '--model', name, '--seed', str(seed)]
        print(f'Starting {dataset}/{directory.name}', flush=True)
        try:
            completed = subprocess.run(command, timeout=7200)
            passed = completed.returncode == 0
        except subprocess.TimeoutExpired:
            passed = False
            directory.mkdir(parents=True, exist_ok=True)
            write_json(directory/'timeout.json', {'valid_for_primary_comparison': False, 'reason': '7200 second cap'})
            events = load_events(args.prepared_root, 'val', dataset=dataset)
            annotations = load_annotations(args.prepared_root, 'val', dataset=dataset)
            pred = format_predictions_table(events, np.full(len(events), np.nan),
                error_reason=['worker exceeded 7200 second cap']*len(events))
            save_predictions_parquet(pred, directory/f'predictions_{name}_val_seed{seed}.parquet')
            manifest = json.loads(manifest_path.read_text())
            evaluate_predictions(pred, annotations, events_df=events, model_name=name, seed=seed,
                split_manifest={'sha256': plan['manifest_sha256'], 'dataset': dataset},
                config=SETTINGS[name], resources={'reason': 'worker timed out; child costs unavailable'},
                output_json_path=directory/f'evaluation_{name}_val_seed{seed}.json')
        results.append({'dataset': dataset, 'model': name, 'seed': seed,
                        'repeat': repeat, 'passed': passed, 'directory': str(directory.relative_to(args.output_root))})
        write_json(args.output_root/'run_status.json', results)
        if not passed: raise RuntimeError(f'Failed {directory}; preserve evidence before a new run plan')
    original = args.output_root/'full/edgebank_seed42/predictions_edgebank_val_seed42.parquet'
    repeated = args.output_root/'full/edgebank_seed42_repeat/predictions_edgebank_val_seed42.parquet'
    pd.testing.assert_frame_equal(pd.read_parquet(original), pd.read_parquet(repeated))
    summaries = {}
    for name in SETTINGS:
        seeds = [42] if name == 'edgebank' else SEEDS
        evaluations = {seed: json.loads((args.output_root/f'full/{name}_seed{seed}/evaluation_{name}_val_seed{seed}.json').read_text())
                       for seed in seeds}
        summaries[name] = summarize_multi_seed_runs(evaluations, is_deterministic_model=name == 'edgebank')
    write_json(args.output_root/'summary.json', summaries)
    write_json(args.output_root/'reproduction.json', {'fresh_process_predictions_identical': True,
               'independent_teammate_reproduction': 'pending; not replaced by this check'})
    print('All planned development runs and fresh-process reproduction passed.', flush=True)


if __name__ == '__main__': main()

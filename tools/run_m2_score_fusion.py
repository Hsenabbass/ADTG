#!/usr/bin/env python3
"""Compare a calibrated forest–TGN score blend on one fixed CERT fold."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits
import torch

from file_context import sha256
from file_context_baselines import dump
from file_context_tgn import LEARNING_RATE
from m2_tgn_forest_head import TGNForestCandidate
from prepare_m1_splits import DAILY_BUDGET, PAIRS, VERSION, WEEK, source_time, timestamp
from run_m1_baselines import load_fold
from run_m2_forest_hybrids import ROOT, evaluate, freeze_scores
import three_relation_study as study


def calibration_start(times, train_start, validation_start, validation_timestamp):
    """Reserve the final source-clock week of training for unlabeled calibration."""
    if np.searchsorted(times, validation_timestamp) != validation_start:
        raise ValueError('The observations do not match the fixed validation cutoff')
    start = int(np.searchsorted(times, validation_timestamp - WEEK, side='left'))
    if not train_start < start < validation_start:
        raise ValueError('The fixed fold needs nonempty fit and calibration periods')
    return start


def empirical_percentiles(calibration, scores):
    """Use an earlier reference distribution, with midpoint ties and tails at 0 and 1."""
    if (calibration.ndim != 1 or not len(calibration) or scores.ndim != 1
            or not np.isfinite(calibration).all() or not np.isfinite(scores).all()):
        raise ValueError('Expected finite score vectors and a nonempty calibration period')
    ordered = np.sort(calibration)
    below = np.searchsorted(ordered, scores, side='left')
    at_or_below = np.searchsorted(ordered, scores, side='right')
    return (below + at_or_below) / (2 * len(ordered))


def fit_components(candidate, prepared, output):
    """Fit fresh components and return both score vectors in the original export order."""
    genuine, _, _, _, _, (first, stop, end) = prepared.work
    columns = (genuine.clock_marks, *genuine.histories)
    forest_folder, tgn_folder = (output / name for name in ('forest-typed-only', 'tgn'))
    forest_folder.mkdir()
    tgn_folder.mkdir()
    forest = candidate.new_forests()['typed_only']
    fit_rows = np.argsort(prepared.export_rows)[first:stop]
    forest.fit(np.column_stack([block[fit_rows].numpy() for block in columns]))
    forest_scores = -forest.score_samples(np.column_stack([block[stop:].numpy() for block in columns]))
    forest_checkpoint = forest_folder / 'forest.joblib'
    joblib.dump(forest, forest_checkpoint)

    tgn_scores, tgn_fit = study.fit_tgn(candidate.tgn_method, tgn_folder, prepared.work)
    order = prepared.export_rows[stop:] - stop
    np.testing.assert_array_equal(np.sort(order), np.arange(end - stop))
    scores = {}
    for name, raw in (('forest-typed-only', forest_scores), ('tgn', tgn_scores)):
        aligned = np.empty_like(raw)
        aligned[order] = raw
        scores[name] = aligned
    fits = {'forest-typed-only': {'checkpoint': forest_checkpoint.name,
                                  'checkpoint_sha256': sha256(forest_checkpoint),
                                  'trees': forest.n_estimators, 'samples_per_tree': int(forest.max_samples_)},
            'tgn': {**tgn_fit, 'checkpoint_sha256': sha256(tgn_folder / tgn_fit['checkpoint'])}}
    return scores, fits


def run(data, pair, output, *, r_on=True):
    if not output.resolve().is_relative_to((ROOT / 'runs').resolve()):
        raise ValueError('Save CERT predictions under the ignored runs directory')
    manifest_path = data / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if manifest['version'] != VERSION or manifest['source_day_alert_budget'] != DAILY_BUDGET:
        raise ValueError('Expected the frozen M1 CERT split and alert budget')
    record = manifest['pairs'][pair]
    observed, times, first, validation = load_fold(data, record)
    validation_timestamp = timestamp(record['validation']['start_inclusive'])
    fit_stop = calibration_start(times, first, validation, validation_timestamp)
    calibration_rows = validation - fit_stop
    validation_rows = len(times) - validation
    output.mkdir(parents=True, exist_ok=False)
    candidate = TGNForestCandidate(r_on=r_on)
    code = Path(__file__).resolve().parent
    contract = {'pair': pair, 'manifest_sha256': sha256(manifest_path),
                'warmup_rows': first, 'fit_rows': fit_stop - first, 'calibration_rows': calibration_rows,
                'validation_rows': validation_rows,
                'calibration_start_inclusive': source_time(validation_timestamp - WEEK),
                'validation_start_inclusive': record['validation']['start_inclusive'],
                'tgn_method': candidate.tgn_method, 'r_weight': candidate.r_weight,
                'epochs': study.EPOCHS, 'seed': study.SEED, 'learning_rate': LEARNING_RATE,
                'checkpoint': 'final epoch', 'calibration': 'pooled empirical percentile with midpoint ties',
                'score_order': 'higher is more anomalous', 'weights': {'forest-typed-only': 0.5, 'tgn': 0.5},
                'daily_budget': DAILY_BUDGET, 'annotations': 'after score freeze',
                'code_sha256': {name: sha256(code / name) for name in (Path(__file__).name, 'm2_tgn_forest_head.py',
                                 'three_relation_study.py', 'matched_r_training.py', 'typed_evidence.py',
                                 'typed_history_counts.py', 'run_m1_baselines.py', 'run_m2_forest_hybrids.py')}}
    dump(output / 'contract.json', contract)
    print(f'{pair}: {fit_stop - first:,} fit, {calibration_rows:,} calibration, {validation_rows:,} validation',
          flush=True)
    prepared = candidate.prepare(observed, times, first, fit_stop)
    raw, fits = fit_components(candidate, prepared, output)
    del observed, prepared

    percentiles, diagnostics = {}, {}
    for name, scores in raw.items():
        calibration, scores = scores[:calibration_rows], scores[calibration_rows:]
        percentiles[name] = empirical_percentiles(calibration, scores)
        minimum, maximum = float(calibration.min()), float(calibration.max())
        diagnostics[name] = {'calibration_minimum': minimum, 'calibration_maximum': maximum,
                             'validation_below_minimum': int(np.sum(scores < minimum)),
                             'validation_above_maximum': int(np.sum(scores > maximum))}
        calibration_path = output / name / 'calibration-scores.npy'
        np.save(calibration_path, calibration, allow_pickle=False)
        fits[name]['calibration_scores_sha256'] = sha256(calibration_path)
        fits[name]['score_sha256'] = freeze_scores(output, name, scores, validation_rows)
    blended = sum(percentiles.values()) * 0.5
    (output / 'score-fusion').mkdir()
    fits['score-fusion'] = {'score_sha256': freeze_scores(output, 'score-fusion', blended, validation_rows)}
    dump(output / 'fits.json', fits)

    models = evaluate(data, record, output, fits)
    dump(output / 'results.json', {'contract_sha256': sha256(output / 'contract.json'),
                                   'fits_sha256': sha256(output / 'fits.json'), 'calibration': diagnostics,
                                   'models': models})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pair', choices=tuple(PAIRS), required=True)
    parser.add_argument('--data', type=Path, default=ROOT / 'local_data/m1-development-v1')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--r-off', dest='r_on', action='store_false', help='fit the ordinary TGN without the R loss')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1):
        run(**vars(args))


if __name__ == '__main__':
    main()

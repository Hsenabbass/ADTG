#!/usr/bin/env python3
"""Fit and evaluate the two Isolation Forest hybrids on one fixed CERT fold."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import torch

from file_context import sha256
from file_context_baselines import dump
from file_context_order import ACTIONS
from file_context_tgn import LEARNING_RATE
import m2_forest_sampler as sampler
from m2_tgn_forest_head import PreparedTGN, TGNForestCandidate, capture_forest_features, prepare_observations
import matched_r_training as tgn
from prepare_m1_splits import DAILY_BUDGET, PAIRS, VERSION
from run_m1_baselines import load_fold, read_export, score_metrics
import three_relation_study as study


ROOT = Path(__file__).resolve().parents[1]


def freeze_scores(output, name, scores, expected_rows):
    if scores.shape != (expected_rows,) or not np.isfinite(scores).all():
        raise ValueError(f'Invalid validation scores for {name}')
    path = output / name / 'scores.npy'
    np.save(path, scores, allow_pickle=False)
    return sha256(path)


def assert_same_ordinary(before, after):
    np.testing.assert_array_equal(before.ordinary_valid, after.ordinary_valid)
    np.testing.assert_array_equal(before.ordinary.endpoints, after.ordinary.endpoints)
    tensors = ((before.ordinary.clock_marks, *before.ordinary.histories),
               (after.ordinary.clock_marks, *after.ordinary.histories))
    if any(not torch.equal(a, b) for a, b in zip(*tensors, strict=True)):
        raise ValueError('The R switch or donor policy changed ordinary contrast fields')


def assert_matched_tapes(control, guided, *, compare_ordinary=True):
    fields = ('virtual', 'recipients', 'inverse', 'counts', 'age', 'action', 'targets', 'endpoints')
    if compare_ordinary:
        fields = (*fields, 'ordinary')
    for left, right in zip(control, guided, strict=True):
        for first, second in zip(left, right, strict=True):
            if not torch.equal(first.nodes, second.nodes):
                raise ValueError('The sampler arms use different replay dependencies')
            for a, b in zip(first.waves, second.waves, strict=True):
                for key in fields:
                    x, y = getattr(a, key), getattr(b, key)
                    if (x is None) != (y is None) or (x is not None and not torch.equal(x, y)):
                        raise ValueError(f'The sampler arms use different wave {key}')


def fit_heads(candidate, prepared, network, aligned, output, arm, validation_rows):
    frozen = candidate.freeze_encoder(prepared.work[0], network)
    features = capture_forest_features(prepared, frozen, validation_scores=aligned)
    train_rows, val_rows = slice(0, features.fit_rows), slice(features.fit_rows, None)
    fits = {}
    for name, forest in candidate.new_forests().items():
        with_memory = name == 'with_memory'
        if not with_memory and candidate.r_on:
            continue
        model_name = f'forest-memory-{arm}' if with_memory else 'forest-typed-only'
        stage = output / model_name
        stage.mkdir()
        begin = perf_counter()
        forest.fit(features.matrix(train_rows, include_memory=with_memory))
        validation = features.matrix(val_rows, include_memory=with_memory)
        scores = -forest.score_samples(validation)
        path = stage / 'forest.joblib'
        joblib.dump(forest, path)
        np.testing.assert_array_equal(scores, -joblib.load(path).score_samples(validation))
        fits[model_name] = {'score_sha256': freeze_scores(output, model_name, scores, validation_rows),
                            'checkpoint_sha256': sha256(path), 'fit_and_score_seconds': perf_counter() - begin,
                            'feature_columns': validation.shape[1], 'memory_columns': features.memory.shape[1]
                            if with_memory else 0, 'type': 'isolation-forest', 'trees': forest.n_estimators,
                            'samples_per_tree': int(forest.max_samples_),
                            'encoder_source': arm if with_memory else None}
        print(f'{model_name}: scores frozen', flush=True)
    return fits


def evaluate(data, record, output, fits):
    info = record['validation']
    keys = ['relation', 'id']
    observed = read_export(data, info['observations'], usecols=keys, dtype=str)
    annotations = read_export(data, info['labels'], usecols=keys, dtype=str)
    index = observed.set_index(keys).index
    labels = index.isin(annotations.set_index(keys).index)
    if not index.is_unique or labels.sum() != info['labeled_events']:
        raise ValueError('The validation annotation population changed')
    results = {}
    for name, fit in fits.items():
        path = output / name / 'scores.npy'
        if sha256(path) != fit['score_sha256']:
            raise ValueError(f'Frozen score checksum mismatch for {name}')
        values = np.load(path, allow_pickle=False)
        metrics, _ = score_metrics(data, record, values, DAILY_BUDGET)
        result = results[name] = {**metrics, 'auroc': float(roc_auc_score(labels, values))}
        overall = result['overall']
        print(f"{name}: AUROC {result['auroc']:.4%}, AP {overall['average_precision']:.4%}, "
              f"{overall['event_hits']} hits, {overall['case_hits']}/{overall['cases']} cases", flush=True)
    return results


def run(data, pair, output, *, guide_ordinary=False, guide_r=True, guided_fraction=1.0):
    off = sampler.ForestSamplerConfig(r_on=False, guide_ordinary=guide_ordinary, guided_fraction=guided_fraction)
    on = sampler.ForestSamplerConfig(guide_ordinary=guide_ordinary, guide_r=guide_r, guided_fraction=guided_fraction)
    if not output.resolve().is_relative_to((ROOT / 'runs').resolve()):
        raise ValueError('Save CERT predictions under the ignored runs directory')
    manifest_path = data / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if manifest['version'] != VERSION or manifest['source_day_alert_budget'] != DAILY_BUDGET:
        raise ValueError('Expected the frozen M1 CERT split and alert budget')
    record = manifest['pairs'][pair]
    output.mkdir(parents=True, exist_ok=False)
    observed, times, first, stop = load_fold(data, record)
    validation_rows = len(times) - stop
    code = Path(__file__).resolve().parent
    contract = {'pair': pair, 'manifest_sha256': sha256(manifest_path), 'split_rows': [first, stop - first, validation_rows],
                'epochs': study.EPOCHS, 'seed': study.SEED, 'learning_rate': LEARNING_RATE, 'r_weight': tgn.R_WEIGHT,
                'daily_budget': DAILY_BUDGET, 'checkpoint': 'final epoch', 'annotations': 'after score freeze',
                'guide_ordinary': guide_ordinary, 'guide_r': guide_r, 'guided_fraction': guided_fraction,
                'code_sha256': {name: sha256(code / name) for name in (Path(__file__).name, 'm2_forest_sampler.py',
                                 'm2_tgn_forest_head.py', 'three_relation_study.py', 'matched_r_training.py',
                                 'typed_evidence.py', 'typed_history_counts.py', 'run_m1_baselines.py')}}
    dump(output / 'contract.json', contract)
    print(f'{pair}: {stop - first:,} training events, {validation_rows:,} validation events', flush=True)
    index, events, query, fields, shape, order = prepare_observations(observed, times, first, stop)
    genuine = study.examples(index, query, fields)
    del observed
    references = sampler.rarity_references(index, events, query, genuine, first) if guide_r else ()
    ordinary_references = sampler.ordinary_rarity_references(index, events, genuine, first) if guide_ordinary else ()
    for ref in (*references, *ordinary_references):
        ref.forest.fit(ref.reference)
    print('Planning contrasts with the selected warmup rarity forests.', flush=True)
    plans, audit = sampler.matched_plans(index, events, query, fields, genuine, first, stop, references,
                                       config=on, ordinary_references=ordinary_references)
    off_plans, off_audit = sampler.matched_plans(index, events, query, fields, genuine, first, stop,
                                               config=off, ordinary_references=ordinary_references)
    plans.update(off_plans)
    del index, fields, query
    if references:
        path = output / 'rarity-forests.joblib'
        joblib.dump({ref.relation: (ref.columns, ref.forest) for ref in references}, path)
        audit['warmup_reference_rows'] = {ref.relation: len(ref.reference) for ref in references}
        audit['rarity_forest_sha256'] = sha256(path)
    if ordinary_references:
        path = output / 'ordinary-rarity-forests.joblib'
        joblib.dump({ref.relation: ref.forest for ref in ordinary_references}, path)
        audit['ordinary_warmup_reference_rows'] = {ref.relation: len(ref.reference) for ref in ordinary_references}
        audit['ordinary_rarity_forest_sha256'] = sha256(path)
        audit['r_off_ordinary'] = off_audit['ordinary']
    dump(output / 'donor-audit.json', audit)
    control, ordinary = on.arms[0], off.arms[0]
    assert_same_ordinary(plans[ordinary], plans[control])
    training = {arm: sampler.training_tape(events, shape, first, stop, plans, arm) for arm in (*on.arms, *off.arms)}
    for group in (on.arms, off.arms):
        if len(group) == 2:
            a, b = group
            np.testing.assert_array_equal(plans[a].r_relation, plans[b].r_relation)
            np.testing.assert_array_equal(plans[a].ordinary_valid, plans[b].ordinary_valid)
            if not guide_ordinary:
                assert_same_ordinary(plans[a], plans[b])
            assert_matched_tapes(training[a], training[b], compare_ordinary=not guide_ordinary)
    print(f"R plan admitted {audit['accepted']:,} targets and changes {audit['changed_donors']:,} donors", flush=True)
    targets = np.where(events[-1] < stop, -1, events[-1])
    scoring = tgn.tape((*events[:-1], targets), (0, first, stop, len(times)), shape[0], shape[1],
                       len(ACTIONS), first, None)
    networks = sampler.new_models(genuine, config=off) | sampler.new_models(genuine, config=on)
    fits = {}
    for arm in (*on.arms, *off.arms):
        tape = training.pop(arm)
        name = f'tgn-{arm}'
        stage = output / name
        stage.mkdir()
        print(f'Fitting {name}', flush=True)
        candidate = TGNForestCandidate(r_on=arm in on.arms)
        work = (genuine, plans[arm], tape, scoring, shape, (first, stop, len(times)))
        scores, fit = study.fit_tgn(candidate.tgn_method, stage, work, network=networks[arm])
        if fit['r_weight'] != candidate.r_weight:
            raise ValueError(f'Unexpected R loss for {name}')
        aligned = np.empty_like(scores)
        aligned[order[stop:] - stop] = scores
        fit['score_sha256'] = freeze_scores(output, name, aligned, validation_rows)
        fit['checkpoint_sha256'] = sha256(stage / fit['checkpoint'])
        dump(stage / 'fit.json', fit)
        fits[name] = fit
        if arm in (control, ordinary):
            prepared = PreparedTGN(work, events, order)
            fits.update(fit_heads(candidate, prepared, networks[arm], aligned, output,
                                  'r-on' if candidate.r_on else 'r-off', validation_rows))
            del prepared
        del tape, work

    neural = [fits[f'tgn-{arm}'] for arm in (*on.arms, *off.arms)]
    if len({fit['initialization_sha256'] for fit in neural}) != 1:
        raise ValueError('The TGN fits started from different weights')
    for group in (on.arms, off.arms):
        if len(group) == 2:
            a, b = (fits[f'tgn-{arm}']['trace'] for arm in group)
            for left, right in zip(a, b, strict=True):
                if any(left[key] != right[key] for key in ('targets', 'ordinary', 'cross', 'optimizer_steps')):
                    raise ValueError('Matched sampler fits used different target counts or schedules')
    dump(output / 'fits.json', fits)
    models = evaluate(data, record, output, fits)
    dump(output / 'results.json', {'contract_sha256': sha256(output / 'contract.json'), 'models': models,
                                   'fits_sha256': sha256(output / 'fits.json'), 'sampler': audit})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pair', choices=tuple(PAIRS), required=True)
    parser.add_argument('--data', type=Path, default=ROOT / 'local_data/m1-development-v1')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--guide-ordinary', action='store_true', help='guide ordinary endpoint and context contrasts')
    parser.add_argument('--no-guide-r', dest='guide_r', action='store_false',
                        help='use the standard donor selection for R contrasts')
    parser.add_argument('--guided-fraction', default=1.0, type=float,
                        help='probability of assigning each eligible contrast to guidance (default: 1)')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1):
        run(**vars(args))


if __name__ == '__main__':
    main()

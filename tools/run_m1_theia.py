#!/usr/bin/env python3
"""Run the M1 comparison on the fixed chronological THEIA development split."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from file_context import sha256
from file_context_baselines import dump
from file_context_classical import grouped_keys, midas_scope


DATA = Path('Data/THEIA/E3/darpa_theia_0to24')
OUTPUT = Path('runs/m1-theia-v1')
FIT, VALIDATION, TEST, END = 3_463_037, 3_863_161, 7_071_174, 8_416_187
DAY = 86_400_000
BUDGET = 50
SEED = 42
EPOCHS = 10
CHECKPOINTS = (5, 10)
GRAPH_JOBS = ('graphmixer-off', 'graphmixer-on', 'dygformer-off', 'dygformer-on')
TGN_JOBS = ('adtg-tgn-off', 'adtg-tgn-on')
JOBS = ('midas-r', 'isolation-forest', *GRAPH_JOBS, *TGN_JOBS, 'unseen-endpoint')


@dataclass(frozen=True)
class DevelopmentSplit:
    boundaries: tuple[int, int, int, int]
    epochs: int
    checkpoints: tuple[int, ...]


THEIA_SPLIT = DevelopmentSplit((FIT, VALIDATION, TEST, END), EPOCHS, CHECKPOINTS)


@dataclass(frozen=True)
class Observations:
    time: np.ndarray
    source: np.ndarray
    target: np.ndarray
    relation: np.ndarray
    node_types: np.ndarray
    relation_names: tuple[int | str, ...]

    @property
    def nodes(self):
        return len(self.node_types)


def load_data(data):
    edges = pd.read_csv(data / 'edges.csv', usecols=['src', 'dst', 'syscall', 'time', 'malicious'],
                        dtype={'src': 'int32', 'dst': 'int32', 'syscall': 'int8', 'malicious': bool})
    types = pd.read_csv(data / 'attributed_nodes.csv', usecols=['type'], dtype='int8')['type'].to_numpy()
    time = edges['time'].to_numpy(dtype=np.int64)
    y = edges['malicious'].to_numpy()
    operations, relation = np.unique(edges['syscall'], return_inverse=True)
    source, target = (edges[field].to_numpy() + 1 for field in ('src', 'dst'))
    if (len(y) != END or np.any(np.diff(time) < 0)
            or tuple(time[[VALIDATION, TEST - 1]]) != (620_948_648, 788_692_250)
            or any(time[i - 1] >= time[i] for i in (FIT, VALIDATION, TEST))
            or (y[:VALIDATION].sum(), y[VALIDATION:TEST].sum(), y[TEST:].sum()) != (0, 107, 104)
            or len(operations) != 8 or len(np.unique(relation[FIT:VALIDATION])) != len(operations)
            or min(source.min(), target.min()) < 1 or max(source.max(), target.max()) > len(types)):
        raise ValueError('THEIA input differs from the agreed split')
    return Observations(time, source, target, relation.astype(np.int8), np.r_[-1, types],
                        tuple(map(int, operations))), y


def metrics(y, score, time):
    if len(score) != len(y) or not np.isfinite(score).all():
        raise ValueError('Missing or nonfinite scores on the declared population')
    arrival = np.arange(len(time))
    days = time // DAY
    order = np.lexsort((arrival, -score, days))
    boundaries = np.r_[0, np.flatnonzero(np.diff(days[order])) + 1, len(order)]
    hit_counts = [int(y[order[a:min(a + BUDGET, b)]].sum())
                  for a, b in zip(boundaries[:-1], boundaries[1:], strict=True)]
    return {'auroc': float(roc_auc_score(y, score)), 'average_precision': float(average_precision_score(y, score)),
            'hits_at_50_per_day': sum(hit_counts), 'hits_each_day': hit_counts,
            'alerts': int(np.minimum(np.diff(boundaries), BUDGET).sum()), 'positives': int(y.sum())}


def midas(data, *, split=THEIA_SPLIT):
    _, validation, test, end = split.boundaries
    n = len(data.relation_names)
    src = data.source.astype(np.int64)
    dst = data.target.astype(np.int64)
    maximum = np.zeros(end)
    for key in (src * data.nodes + dst, src, dst):
        groups = grouped_keys(data.time, key * n + data.relation)
        np.maximum(maximum, midas_scope(groups, data.time[0], 3_600_000, 0.5), out=maximum)
    return maximum[validation:test], maximum[test:], {'tick_ms': 3_600_000, 'decay': 0.5}


def novelty(data):
    seen = np.zeros(data.nodes, dtype=bool)
    seen[data.source[:VALIDATION]] = True
    seen[data.target[:VALIDATION]] = True
    scores = (~(seen[data.source[VALIDATION:]] & seen[data.target[VALIDATION:]])).astype(np.float32)
    return scores[:TEST - VALIDATION], scores[TEST - VALIDATION:], {}


def run_job(name, folder, data, labels):
    wall = perf_counter()
    stage = folder / name
    stage.mkdir(exist_ok=True)
    print(f'{name}: started', flush=True)
    if name == 'midas-r':
        val_scores, test_scores, fit = midas(data)
    elif name == 'unseen-endpoint':
        val_scores, test_scores, fit = novelty(data)
    elif name == 'isolation-forest':
        from m1_theia_evidence import fit_forest
        val_scores, test_scores, fit = fit_forest(data, stage)
    elif name in GRAPH_JOBS:
        from m1_theia_graph import fit_graph
        val_scores, test_scores, fit = fit_graph(data, labels[VALIDATION:TEST], name, stage)
    else:
        from m1_theia_tgn import fit_tgn
        val_scores, test_scores, fit = fit_tgn(data, labels[VALIDATION:TEST], name, stage)
    fit['validation_auroc'] = float(roc_auc_score(labels[VALIDATION:TEST], val_scores))
    fit['test'] = metrics(labels[TEST:], test_scores, data.time[TEST:])
    fit['wall_seconds'] = perf_counter() - wall
    for key, scores in (('validation', val_scores), ('test', test_scores)):
        path = stage / f'{key}-scores.npy'
        np.save(path, scores, allow_pickle=False)
        fit[f'{key}_sha256'] = sha256(path)
    temporary = stage / 'result.tmp'
    dump(temporary, fit)
    temporary.replace(stage / 'result.json')
    print(f'{name}: finished {fit["test"]}', flush=True)


def collect(output, data):
    observations, labels = load_data(data)
    contract_path = output / 'contract.json'
    contract = json.loads(contract_path.read_text())
    for file, key in (('edges.csv', 'edge_csv_sha256'), ('attributed_nodes.csv', 'node_csv_sha256')):
        if sha256(data / file) != contract[key]:
            raise ValueError(f'Dataset checksum mismatch for {file}')
    results = {}
    for name in JOBS:
        path = output / name / 'result.json'
        if not path.exists():
            continue
        fit = json.loads(path.read_text())
        for key in ('validation', 'test'):
            if sha256(path.parent / f'{key}-scores.npy') != fit[f'{key}_sha256']:
                raise ValueError(f'Score checksum mismatch for {name}')
        validation = np.load(path.parent / 'validation-scores.npy', mmap_mode='r', allow_pickle=False)
        test = np.load(path.parent / 'test-scores.npy', mmap_mode='r', allow_pickle=False)
        if (roc_auc_score(labels[VALIDATION:TEST], validation) != fit['validation_auroc']
                or metrics(labels[TEST:], test, observations.time[TEST:]) != fit['test']):
            raise ValueError(f'Frozen metrics differ from the saved scores for {name}')
        results[name] = fit
    for family in ('graphmixer', 'dygformer', 'adtg-tgn'):
        pair = [results.get(f'{family}-{arm}') for arm in ('off', 'on')]
        if all(pair) and pair[0]['initialization_sha256'] != pair[1]['initialization_sha256']:
            raise ValueError(f'{family} arms used different initializations')
        for row in filter(None, pair):
            if row['selected_epoch'] not in CHECKPOINTS or len(row['trace']) != EPOCHS:
                raise ValueError(f'{family} used a different checkpoint schedule')
            candidates = [row['trace'][epoch - 1] for epoch in CHECKPOINTS]
            selected = min(candidates, key=lambda item: (-item['validation_auroc'], item['epoch']))
            if (row['selected_epoch'], row['validation_auroc']) != (selected['epoch'], selected['validation_auroc']):
                raise ValueError(f'{family} used a different checkpoint selection rule')
            if any(epoch['r_swaps'] != (row['r_swaps'] or 0) for epoch in row['trace']):
                raise ValueError(f'{family} used inconsistent R coverage')
        if family == 'adtg-tgn' and all(pair):
            for off, on in zip(pair[0]['trace'], pair[1]['trace'], strict=True):
                if any(off[key] != on[key] for key in ('targets', 'ordinary', 'optimizer_steps')):
                    raise ValueError('ADTG TGN R altered the ordinary fit population')
    dump(output / 'results.json', {'contract_sha256': sha256(contract_path), 'models': results})
    print(f'{len(results)}/{len(JOBS)} score sets verified in {output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', choices=(*JOBS, 'collect'))
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.job == 'collect':
        collect(args.output, args.data)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    d, labels = load_data(args.data)
    contract = {'dataset': 'ProvCTDG THEIA E3 v1.0.0.0',
                'edge_csv_sha256': sha256(args.data / 'edges.csv'),
                'node_csv_sha256': sha256(args.data / 'attributed_nodes.csv'),
                'split_indices': [FIT, VALIDATION, TEST, END], 'syscalls': list(d.relation_names),
                'timestamp_unit': 'integer milliseconds', 'seed': SEED, 'epochs': EPOCHS,
                'validation_checkpoints': list(CHECKPOINTS), 'daily_budget': BUDGET,
                'alert_ties': 'earliest source row within each 24-hour dataset-clock day'}
    path = args.output / 'contract.json'
    if not path.exists():
        dump(path, contract)
    elif json.loads(path.read_text()) != contract:
        raise ValueError('The dataset or comparison contract changed')
    if (args.output / args.job / 'result.json').exists():
        raise ValueError('This job is already complete')
    with threadpool_limits(limits=1):
        run_job(args.job, args.output, d, labels)


if __name__ == '__main__':
    main()

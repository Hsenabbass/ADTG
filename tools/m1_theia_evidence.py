"""Build typed history features for the shared-node M1 comparisons."""

import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from file_context import sha256
from file_context_baselines import dump
from run_m1_theia import DAY, SEED, THEIA_SPLIT
from typed_evidence import MARGIN, Query, RelationEvidence


MILLISECONDS = 1000
BATCH = 32_768
TREES_PER_STAGE = 32
TREE_SAMPLE = 2048


def query_at(data, first, stop):
    return Query(data.time[first:stop], data.source[first:stop], data.target[first:stop])


def relation_history(data, relation, stop):
    rows = np.flatnonzero(data.relation[:stop] == relation)
    name = data.relation_names[relation]
    frame = pd.DataFrame({'time': data.time[rows], 'user_key': data.source[rows].astype(np.int64),
                          'host_key': data.target[rows].astype(np.int64), 'activity': relation, 'id': rows})
    origin = int(data.time[0]) - MARGIN * MILLISECONDS
    span = int(data.time[stop - 1]) - origin + 1
    return RelationEvidence(name, frame, (relation,), data.nodes, origin, span, time_scale=MILLISECONDS,
                            compact_pairs=True)


def focal(time, relations, n_relations):
    phase = (time % DAY) / DAY * 2 * np.pi
    return np.column_stack((np.sin(phase), np.cos(phase), np.eye(n_relations, dtype=np.float32)[relations]
                            )).astype(np.float32)


def build_evidence(data, location, *, split=THEIA_SPLIT):
    FIT, _, _, END = split.boundaries
    location.mkdir(exist_ok=True)
    origins = [Path(__file__), Path(__file__).with_name('typed_evidence.py'),
               Path(__file__).with_name('typed_history_counts.py')]
    contract = {'input_contract': sha256(location.parent / 'contract.json'), 'first': FIT, 'stop': END,
                'code': {p.name: sha256(p) for p in origins}}
    manifest = location / 'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text()) != contract:
            raise ValueError('The saved feature blocks use a different evidence contract')
        return
    for i, name in enumerate(data.relation_names):
        print(f'Typed evidence: building operation {name}', flush=True)
        layer = relation_history(data, i, END)
        path = location / f'relation-{i}.npy'
        matrix = np.lib.format.open_memmap(path, mode='w+', dtype=np.float32, shape=(END - FIT, len(layer.fields)))
        for lo in range(FIT, END, BATCH):
            hi = min(END, lo + BATCH)
            matrix[lo - FIT:hi - FIT] = layer.summarize(query_at(data, lo, hi)).values
        matrix.flush()
        del matrix, layer
    temporary = manifest.with_suffix('.tmp')
    dump(temporary, contract)
    temporary.replace(manifest)
    print('Typed evidence: all blocks ready', flush=True)


def evidence_arrays(location, n_relations):
    return tuple(np.load(location / f'relation-{r}.npy', mmap_mode='c', allow_pickle=False)
                 for r in range(n_relations))


def fit_forest(data, output, *, split=THEIA_SPLIT):
    FIT, VALIDATION, TEST, END = split.boundaries
    location = output.parent / 'evidence'
    build_evidence(data, location, split=split)
    n_relations = len(data.relation_names)
    evidence = evidence_arrays(location, n_relations)

    def matrix(lo, hi):
        marks = focal(data.time[lo:hi], data.relation[lo:hi], n_relations)
        return np.column_stack((marks, *(m[lo - FIT:hi - FIT] for m in evidence)))

    started = perf_counter()
    forest = IsolationForest(max_samples=TREE_SAMPLE, random_state=SEED, warm_start=True, n_jobs=1)
    training = matrix(FIT, VALIDATION)
    for stage in range(1, split.epochs + 1):
        forest.set_params(n_estimators=stage * TREES_PER_STAGE)
        forest.fit(training)
    del training
    joblib.dump(forest, output / 'forest.joblib')
    print(f'Isolation Forest: fit {forest.n_estimators} trees in {perf_counter() - started:.1f}s', flush=True)
    scores = np.empty(END - VALIDATION, dtype=np.float64)
    for lo in range(VALIDATION, END, BATCH):
        hi = min(END, lo + BATCH)
        scores[lo - VALIDATION:hi - VALIDATION] = -forest.score_samples(matrix(lo, hi))
        if (lo - VALIDATION) // BATCH % 16 == 0:
            print(f'Isolation Forest: scored {hi - VALIDATION:,}/{END - VALIDATION:,}', flush=True)
    return scores[:TEST - VALIDATION], scores[TEST - VALIDATION:], {'trees': forest.n_estimators,
                                                                  'max_samples': TREE_SAMPLE}

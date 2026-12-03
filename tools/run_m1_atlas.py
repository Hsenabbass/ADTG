#!/usr/bin/env python3
"""Audit and run the fixed M1 ATLASv2 EDR development comparison."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import duckdb
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from file_context import sha256
from file_context_baselines import dump
from run_m1_theia import BUDGET, DAY, EPOCHS, GRAPH_JOBS, SEED, TGN_JOBS, DevelopmentSplit, Observations, midas


DATA = Path('Data/ATLASv2/EDR')
RUN = Path('runs/m1-atlas-v1')
SMOKE = Path('runs/m1-atlas-smoke-v1')
DAY_ROWS = (453_074, 512_486, 455_979, 529_020, 694_070, 58_511)
NODE_ROWS = {'file': 569_643, 'netflow': 27_357, 'subject': 66_897}
CASES = {f'{family}{i}' for family, count in (('s', 4), ('m', 6)) for i in range(1, count + 1)}
FAMILIES = (('midas-r',), ('isolation-forest',), GRAPH_JOBS[:2], GRAPH_JOBS[2:], TGN_JOBS)
JOBS = tuple(job for family in FAMILIES for job in family)
MODEL_FILES = ('run_m1_atlas.py', 'run_m1_theia.py', 'm1_theia_evidence.py', 'm1_theia_graph.py',
               'm1_theia_tgn.py', 'm1_cert_learned.py', 'm1_cert_r.py', 'matched_r_training.py',
               'three_relation_study.py', 'typed_evidence.py', 'typed_history_counts.py', 'file_context_classical.py')


def utc_midnight(day):
    return int(datetime(2022, 7, day, tzinfo=timezone.utc).timestamp()) * 1000


def read_export(root, *, annotations=True):
    manifest_path = root / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if (manifest['format_version'], manifest['database']) != (1, 'atlasv2_edr'):
        raise ValueError('Expected the PIDSMaker ATLASv2 EDR export')
    tables = {}
    for table, info in manifest['tables'].items():
        paths = sorted((root / table).glob('*.parquet'))
        if [p.name for p in paths] != info['files']:
            raise ValueError(f'Parquet files differ from the manifest for {table}')
        tables[table] = paths
    if set(tables) != {'event_table', *(f'{kind}_node_table' for kind in NODE_ROWS)}:
        raise ValueError('Unexpected set of ATLAS Parquet tables')
    with duckdb.connect(config={'threads': 2}) as db:
        for table, files in tables.items():
            db.read_parquet([str(p) for p in files]).create_view(table)
        union = ' UNION ALL '.join(
            f"SELECT index_id, node_uuid, hash_id, {kind} AS kind FROM {name}_node_table"
            for kind, name in enumerate(NODE_ROWS)
        )
        db.execute(f'CREATE TEMP VIEW nodes AS {union}')
        catalog = db.execute('SELECT index_id, node_uuid, kind FROM nodes ORDER BY index_id').fetchnumpy()
        index_id, uuid, kind = (catalog[key] for key in ('index_id', 'node_uuid', 'kind'))
        if (not np.array_equal(index_id, np.arange(sum(NODE_ROWS.values())))
                or not np.array_equal(np.bincount(kind), list(NODE_ROWS.values()))
                or len(set(uuid)) != len(uuid)
                or tuple(manifest['tables'][f'{k}_node_table']['num_rows'] for k in NODE_ROWS) != tuple(NODE_ROWS.values())):
            raise ValueError('Unexpected ATLAS node catalog')
        events, distinct_ids, mismatches = db.execute('''
            SELECT count(*), count(DISTINCT e.event_uuid),
                count(*) FILTER (WHERE s.hash_id IS NULL OR t.hash_id IS NULL
                    OR e.src_node IS DISTINCT FROM s.hash_id OR e.dst_node IS DISTINCT FROM t.hash_id
                    OR e.operation IS NULL OR e.timestamp_rec IS NULL)
            FROM event_table e
            LEFT JOIN nodes s ON s.index_id = CAST(e.src_index_id AS BIGINT)
            LEFT JOIN nodes t ON t.index_id = CAST(e.dst_index_id AS BIGINT)
        ''').fetchone()
        if (events, distinct_ids, mismatches) != (sum(DAY_ROWS), sum(DAY_ROWS), 0):
            raise ValueError('Event IDs or endpoint joins failed the ATLAS audit')
        event_columns = db.execute('''
            SELECT timestamp_rec, CAST(src_index_id AS INTEGER) + 1 AS source,
                CAST(dst_index_id AS INTEGER) + 1 AS target, operation
            FROM event_table
            ORDER BY timestamp_rec, lower(event_uuid), event_uuid
        ''').fetchnumpy()
        stamps, source, target, operation = (event_columns[key] for key in
                                             ('timestamp_rec', 'source', 'target', 'operation'))
    if events != manifest['tables']['event_table']['num_rows']:
        raise ValueError('ATLAS event count differs from the manifest')
    time = stamps // 1_000_000
    cuts = np.searchsorted(time, [utc_midnight(day) for day in range(15, 22)])
    if tuple(np.diff(cuts)) != DAY_ROWS or (cuts[0], cuts[-1]) != (0, events):
        raise ValueError('ATLAS UTC day populations differ from the declared split')
    validation, test = map(int, cuts[3:5])
    fit = int(np.searchsorted(time, time[validation - 400_000]))
    names, relation = np.unique(operation, return_inverse=True)
    if len(names) != 21 or len(np.unique(relation[fit:validation])) != len(names):
        raise ValueError('Expected all 21 ATLAS operations in the fitting window')
    observations = Observations(time, source, target, relation.astype(np.int8),
                                np.r_[np.int8(-1), kind.astype(np.int8)], tuple(map(str, names)))
    split = DevelopmentSplit((fit, validation, test, events), EPOCHS, (EPOCHS,))
    files = [manifest_path, *(path for files in tables.values() for path in files)]
    if not annotations:
        return observations, split, None, None, {str(p.relative_to(root)): sha256(p) for p in sorted(files)}
    paths = sorted((root / 'ground_truth').glob('atlasv2_edr_*.csv'))
    if {p.stem.removeprefix('atlasv2_edr_') for p in paths} != CASES:
        raise ValueError('Expected all ten ATLAS scenario files')
    raw_labels = {}
    for path in paths:
        with path.open(newline='') as stream:
            raw_labels[path.stem.removeprefix('atlasv2_edr_')] = [
                (uuid, int(index_id)) for uuid, _, index_id in csv.reader(stream)
            ]
    labels = {}
    subject = tuple(NODE_ROWS).index('subject')
    for case, rows in raw_labels.items():
        for node_uuid, index in rows:
            if not 0 <= index < len(uuid) or node_uuid != uuid[index] or kind[index] != subject:
                raise ValueError(f'Ground truth for {case} does not resolve to a process node')
        labels[case] = set(index + 1 for _, index in rows)
    labeled_nodes = set().union(*labels.values())
    seen_before_test = set(np.unique(np.r_[source[:test], target[:test]]))
    seen_test = set(np.unique(np.r_[source[test:], target[test:]]))
    if (sum(map(len, raw_labels.values())) != 89 or sum(map(len, labels.values())) != 48
            or len(labeled_nodes) != 48 or labeled_nodes & seen_before_test or not labeled_nodes <= seen_test):
        raise ValueError('Unexpected ATLAS scenario coverage or pre-test label overlap')
    audit = {
        'events_by_utc_day': {f'2022-07-{day}': count for day, count in enumerate(DAY_ROWS, 15)},
        'node_rows': NODE_ROWS, 'test_nodes': len(seen_test), 'label_rows': 89, 'labeled_test_nodes': 48,
        'labeled_nodes_by_case': {case: len(nodes) for case, nodes in labels.items()},
        'distinct_nanoseconds_merged_by_millisecond_clock': int(np.unique(stamps).size - np.unique(time).size),
    }
    return observations, split, labels, audit, {str(p.relative_to(root)): sha256(p) for p in sorted([*files, *paths])}


def smoke_subset(data, split, labels):
    _, validation, test, end = split.boundaries
    time = data.time
    labeled = np.array(sorted(set().union(*labels.values())))
    first_label = test + int(np.flatnonzero(np.isin(data.source[test:], labeled)
                                          | np.isin(data.target[test:], labeled))[0])
    fit = int(np.searchsorted(time, time[validation - 6000]))
    start = int(np.searchsorted(time, time[fit - 4000]))
    val_stop = np.searchsorted(time, time[validation + 999], side='right')
    test_start = np.searchsorted(time, time[max(test, first_label - 1000)])
    test_stop = np.searchsorted(time, time[min(end - 1, first_label + 1999)], side='right')
    prefix = np.arange(start, validation)
    val_rows = np.arange(validation, val_stop)
    test_rows = np.arange(test_start, test_stop)
    relations = np.unique(data.relation[fit:validation])
    prefix, val_rows, test_rows = (rows[np.isin(data.relation[rows], relations)]
                                  for rows in (prefix, val_rows, test_rows))
    rows = np.r_[prefix, val_rows, test_rows]
    nodes = np.unique(np.r_[0, data.source[rows], data.target[rows]])
    source, target = (np.searchsorted(nodes, endpoints[rows]).astype(np.int32)
                      for endpoints in (data.source, data.target))
    observed = set(np.r_[nodes[source[-len(test_rows):]], nodes[target[-len(test_rows):]]])
    cases = {case: set(map(int, np.searchsorted(nodes, sorted(ids & observed))))
             for case, ids in labels.items() if ids & observed}
    view = Observations(time[rows], source, target, np.searchsorted(relations, data.relation[rows]).astype(np.int8),
                        data.node_types[nodes], tuple(data.relation_names[i] for i in relations))
    edges = (int(np.searchsorted(prefix, fit)), len(prefix), len(prefix) + len(val_rows), len(rows))
    return view, DevelopmentSplit(edges, 1, (1,)), cases


def contract_for(root, smoke):
    data, split, labels, audit, hashes = read_export(root)
    if smoke:
        data, split, labels = smoke_subset(data, split, labels)
    contract = {
        'dataset': 'PIDSMaker ATLASv2 EDR', 'smoke': smoke, 'dataset_sha256': hashes, 'source_audit': audit,
        'code_sha256': {file: sha256(Path(__file__).with_name(file)) for file in MODEL_FILES},
        'package_versions': {package: version(package) for package in ('duckdb', 'numpy', 'pandas',
                                                                      'scikit-learn', 'torch')},
        'split': asdict(split), 'operations': list(data.relation_names), 'seed': SEED, 'daily_budget': BUDGET,
        'timestamp_unit': 'UTC epoch milliseconds, floored from source nanoseconds',
        'node_score': 'maximum incident event score over the test period',
        'alert_ties': 'earliest event in source timestamp and UUID order within each UTC day',
        'labeled_nodes_by_case': {case: len(nodes) for case, nodes in labels.items()},
    }
    # Compare the serialized representation both before running and when resuming.
    return data, split, labels, json.loads(json.dumps(contract))


def atlas_metrics(data, test, labels, scores):
    if scores.shape != (len(data.time) - test,) or not np.isfinite(scores).all():
        raise ValueError('Missing or nonfinite ATLAS test scores')
    source, target = data.source[test:], data.target[test:]
    node_scores = np.full(data.nodes, -np.inf)
    for nodes in (source, target):
        np.maximum.at(node_scores, nodes, scores)
    labeled = np.array(sorted(set().union(*labels.values())))
    seen = np.isfinite(node_scores)
    if not seen[labeled].all():
        raise ValueError('A labeled process has no scored incident edge')
    positive = np.isin(np.flatnonzero(seen), labeled)
    days = data.time[test:] // DAY
    order = np.lexsort((np.arange(len(scores)), -scores, days))
    bounds = np.r_[0, np.flatnonzero(np.diff(days[order])) + 1, len(order)]
    alerts = np.concatenate([order[lo:min(hi, lo + BUDGET)] for lo, hi in zip(bounds[:-1], bounds[1:], strict=True)])
    hit_nodes = set(np.r_[source[alerts], target[alerts]]) & set(labeled)
    hit_cases = [case for case, nodes in labels.items() if nodes & hit_nodes]
    return {
        'node_auroc': float(roc_auc_score(positive, node_scores[seen])),
        'node_average_precision': float(average_precision_score(positive, node_scores[seen])),
        'test_nodes': int(seen.sum()), 'positive_nodes': len(labeled),
        'alert_events_with_labeled_endpoint': int((np.isin(source[alerts], labeled) | np.isin(target[alerts], labeled)).sum()),
        'labeled_nodes_hit': len(hit_nodes), 'cases_hit': hit_cases, 'cases_total': len(labels),
        'case_recall': len(hit_cases) / len(labels), 'alerts': len(alerts),
    }


def atomic_dump(path, payload):
    temporary = path.with_suffix('.tmp')
    dump(temporary, payload)
    temporary.replace(path)


def run_job(job, output, data, split, labels):
    stage = output / job
    stage.mkdir(exist_ok=True)
    started = perf_counter()
    if job == 'midas-r':
        validation, test, result = midas(data, split=split)
    elif job == 'isolation-forest':
        from m1_theia_evidence import fit_forest
        validation, test, result = fit_forest(data, stage, split=split)
    elif job in GRAPH_JOBS:
        from m1_theia_graph import fit_graph
        validation, test, result = fit_graph(data, None, job, stage, split=split)
    else:
        from m1_theia_evidence import build_evidence
        from m1_theia_tgn import fit_tgn
        build_evidence(data, output / 'evidence', split=split)
        validation, test, result = fit_tgn(data, None, job, stage, split=split)
    result['wall_seconds'] = perf_counter() - started
    first, val_start, test_start, _ = split.boundaries
    if validation.shape != (test_start - val_start,) or not np.isfinite(validation).all():
        raise ValueError('Missing or nonfinite ATLAS validation scores')
    result['test'] = atlas_metrics(data, test_start, labels, test)
    swaps = result.get('r_swaps')
    result['swap_coverage'] = None if swaps is None else swaps / (val_start - first)
    for key, scores in (('validation', validation), ('test', test)):
        path = stage / f'{key}-scores.npy'
        np.save(path, scores, allow_pickle=False)
        result[f'{key}_sha256'] = sha256(path)
    atomic_dump(stage / 'result.json', result)
    print(f'{job} completed in {result["wall_seconds"]:.1f}s', flush=True)


def read_result(output, job, data, split, labels):
    stage = output / job
    result = json.loads((stage / 'result.json').read_text())
    first, validation, test, end = split.boundaries
    for key, count in (('validation', test - validation), ('test', end - test)):
        path = stage / f'{key}-scores.npy'
        scores = np.load(path, mmap_mode='r', allow_pickle=False)
        if sha256(path) != result[f'{key}_sha256'] or scores.shape != (count,) or not np.isfinite(scores).all():
            raise ValueError(f'{job} has invalid {key} scores')
    if atlas_metrics(data, test, labels, scores) != result['test']:
        raise ValueError(f'{job} metrics differ from frozen scores')
    if job in (*GRAPH_JOBS, *TGN_JOBS):
        swaps = result['r_swaps']
        trace = result['trace']
        if (result['selected_epoch'] != split.epochs or len(trace) != split.epochs
                or any(row['r_swaps'] != (swaps or 0) or 'validation_auroc' in row for row in trace)
                or (swaps is None) != job.endswith('-off')):
            raise ValueError(f'{job} has an invalid checkpoint schedule or R counts')
        if swaps is not None:
            by_relation = result['swap_by_relation']
            accepted = (sum(sum(entry['accepted'].values()) for entry in by_relation.values())
                        if job in TGN_JOBS else
                        sum(pair['accepted'] for entry in by_relation.values() for pair in entry.values()))
            if accepted != swaps or result['swap_coverage'] != swaps / (validation - first):
                raise ValueError(f'{job} swap audit differs from the epoch counts')
    return result


def collect(output, data, split, labels):
    results = {job: read_result(output, job, data, split, labels) for job in JOBS}
    for family in ('graphmixer', 'dygformer', 'adtg-tgn'):
        off, on = (results[f'{family}-{arm}'] for arm in ('off', 'on'))
        if off['initialization_sha256'] != on['initialization_sha256']:
            raise ValueError(f'{family} arms used different initializations')
        if family == 'adtg-tgn':
            for a, b in zip(off['trace'], on['trace'], strict=True):
                if any(a[key] != b[key] for key in ('targets', 'ordinary', 'optimizer_steps')):
                    raise ValueError('ADTG TGN R altered the ordinary training population')
    atomic_dump(output / 'results.json', {'contract_sha256': sha256(output / 'contract.json'), 'models': results})
    print(f'{len(results)}/{len(JOBS)} score sets verified in {output}', flush=True)


def launch_worker(job, data, output, smoke, *, save_log=False):
    command = [sys.executable, '-u', __file__, 'worker', '--data', str(data), '--output', str(output),
               '--job', job]
    if smoke:
        command.append('--smoke')
    if not save_log:
        subprocess.run(command, check=True)
        return 0
    with (output / f'{job}.log').open('a') as log:
        return subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode


def run_parallel(pending, data, output, smoke):
    def run_family(family):
        failures = []
        for job in family:
            if job in pending:
                sys.stdout.write(f'{job}: starting\n')
                sys.stdout.flush()
                status = launch_worker(job, data, output, smoke, save_log=True)
                sys.stdout.write(f'{job}: exit {status}\n')
                sys.stdout.flush()
                if status:
                    failures.append(job)
        return failures

    with ThreadPoolExecutor(max_workers=len(FAMILIES)) as pool:
        failed = [job for family in pool.map(run_family, FAMILIES) for job in family]
    if failed:
        raise SystemExit(f'Check the worker logs in {output} for unfinished jobs: {", ".join(failed)}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('audit', 'smoke', 'run', 'collect', 'worker'))
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--smoke', action='store_true', help='Use the smoke run contract')
    parser.add_argument('--job', choices=JOBS)
    parser.add_argument('--parallel', action='store_true', help='Run model families concurrently')
    args = parser.parse_args()
    smoke = args.action == 'smoke' or args.smoke
    output = args.output or (SMOKE if smoke else RUN)
    prepared = contract_for(args.data, smoke)
    if args.action == 'audit':
        print(json.dumps(prepared[-1], indent=2))
        return
    data, split, labels, contract = prepared
    del prepared
    contract_path = output / 'contract.json'
    if args.action in ('collect', 'worker'):
        if json.loads(contract_path.read_text()) != contract:
            raise ValueError('The ATLAS dataset or comparison contract changed')
        if args.action == 'collect':
            collect(output, data, split, labels)
        elif args.job is None:
            parser.error('worker requires --job')
        else:
            with threadpool_limits(limits=1):
                run_job(args.job, output, data, split, labels)
        return
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if contract_path.exists():
            if json.loads(contract_path.read_text()) != contract:
                raise ValueError('The ATLAS dataset or comparison contract changed')
        else:
            atomic_dump(contract_path, contract)
        pending = []
        for job in JOBS:
            if (output / job / 'result.json').exists():
                read_result(output, job, data, split, labels)
                print(f'{job}: verified existing scores', flush=True)
            else:
                pending.append(job)
        if args.parallel and set(pending) & {'isolation-forest', *TGN_JOBS}:
            from m1_theia_evidence import build_evidence
            build_evidence(data, output / 'evidence', split=split)
        del data, split, labels
        if args.parallel:
            run_parallel(pending, args.data, output, smoke)
        else:
            for job in pending:
                print(f'{job}: starting', flush=True)
                launch_worker(job, args.data, output, smoke)
        data, split, labels, current = contract_for(args.data, smoke)
        if current != contract:
            raise ValueError('The ATLAS dataset or comparison contract changed')
        collect(output, data, split, labels)


if __name__ == '__main__':
    main()

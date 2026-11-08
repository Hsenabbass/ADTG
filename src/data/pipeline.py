"""Prepare CERT r5.2; invoke with python -m src.data.pipeline --help."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import tempfile
import time
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from .features import DEFAULT_WINDOWS, TrainOnlyPreprocessor, compute_causal_features
from .schema import CANONICAL_DTYPES, SORT_KEY, validate_events, validate_annotations

PROTOCOL_VERSION = '03-Main-2026-11-04'
WARMUP_START = pd.Timestamp('2010-01-02')
WARMUP_END = pd.Timestamp('2010-01-09')
SOURCE_FORMAT = '%m/%d/%Y %H:%M:%S'
EXPECTED = {'logon': 1810070, 'device': 836984, 'labels': 3300, 'incidents': 99,
            'represented_incidents': 97, 'users': 2000, 'computers': 2004}
ANNOTATION_SCHEMA = pa.schema([('event_idx', pa.int64()), ('label', pa.int8()),
                              ('incident_ids', pa.list_(pa.string())),
                              ('scenario_ids', pa.list_(pa.string()))])


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')


def membership_sha256(ids):
    # Platform-independent, ordered little-endian signed 64-bit membership digest.
    return hashlib.sha256(np.asarray(ids, dtype='<i8').tobytes()).hexdigest()


def read_sources(root):
    root = Path(root)
    frames, sources, audits = [], [], {}
    for name, relation, actions in [('logon', 0, {'Logon': 0, 'Logoff': 1}),
                                    ('device', 1, {'Connect': 2, 'Disconnect': 3})]:
        path = root / f'{name}.csv'
        expected = ['id', 'date', 'user', 'pc'] + (['file_tree'] if name == 'device' else []) + ['activity']
        with path.open(newline='', encoding='utf-8-sig') as f:
            if next(csv.reader(f)) != expected:
                raise ValueError(f'Unexpected {name} CSV header')
        raw = pd.read_csv(path, dtype='string', keep_default_na=False, encoding='utf-8-sig')
        required = ['id', 'date', 'user', 'pc', 'activity']
        if raw[required].eq('').any().any():
            raise ValueError(f'Empty required field in {name}')
        exact_duplicates = int(raw.duplicated().sum())
        duplicate_ids = int(raw.id.duplicated().sum())
        if duplicate_ids:
            raise ValueError(f'{name}: duplicate IDs={duplicate_ids}, exact duplicate records={exact_duplicates}; no rows discarded')
        if not raw.activity.isin(actions).all():
            raise ValueError(f'Unexpected action in {name}')
        timestamps = pd.to_datetime(raw.date, format=SOURCE_FORMAT, errors='raise')
        if timestamps.isna().any():
            raise ValueError('Invalid timestamp')
        f = pd.DataFrame({'raw_id': raw.id, 'timestamp': timestamps,
                          'user': raw.user, 'pc': raw.pc,
                          'relation_id': np.int8(relation),
                          'action_id': raw.activity.map(actions).astype('int8')})
        frames.append(f)
        sources.append(path)
        audits[name] = {'rows': len(raw), 'exact_duplicates': exact_duplicates,
                        'duplicate_identity_keys': duplicate_ids,
                        'actions': {k: int(v) for k, v in raw.activity.value_counts().items()}}
    events = pd.concat(frames, ignore_index=True).sort_values(SORT_KEY, kind='stable').reset_index(drop=True)
    if (events.timestamp < WARMUP_START).any():
        raise ValueError('Events precede protocol warmup start')
    events['event_idx'] = np.arange(len(events), dtype=np.int64)
    # First-occurrence factorization makes prefixes stable when future entities change.
    for source, target in [('user', 'src_id'), ('pc', 'dst_id')]:
        codes, names = pd.factorize(events[source], sort=False)
        events[target] = codes.astype('int64')
        if (codes < 0).any():
            raise ValueError('Missing entity identity')
        audits[target] = {'unique_entities': len(names), 'mapping_order': 'first observed in canonical stream'}
    ldap_path = root / 'LDAP' / '2009-12.csv'
    ldap = pd.read_csv(ldap_path, dtype='string', keep_default_na=False, encoding='utf-8-sig')
    if not {'user_id', 'role', 'department'}.issubset(ldap):
        raise ValueError('LDAP missing required columns')
    if ldap.user_id.eq('').any() or ldap.user_id.duplicated().any():
        raise ValueError('LDAP duplicate or empty user identity')
    joined = events.merge(ldap[['user_id', 'role', 'department']], left_on='user', right_on='user_id',
                          how='left', validate='many_to_one', sort=False)
    if joined.user_id.isna().any():
        raise ValueError('Event user missing from December 2009 LDAP')
    joined = joined.drop(columns=['user_id'])
    for col in ['role', 'department']:
        joined[col] = joined[col].replace('', pd.NA)
    sources.append(ldap_path)
    audits['ldap'] = {'rows': len(ldap), 'unmatched_event_users': 0,
                      'missing_department_rows': int(ldap.department.eq('').sum())}
    return joined, sources, audits


def assign_splits(events, *, pilot=False):
    out = events.copy()
    warm = out.timestamp < WARMUP_END
    n_warm = int(warm.sum())
    n = len(out) - n_warm
    if not n_warm or not n:
        raise ValueError('Empty warmup or post-warmup population')
    ts = out.timestamp.to_numpy(dtype='datetime64[ns]')
    splits = np.full(len(out), 'test', dtype=object)
    splits[:n_warm] = 'warmup'
    positions = [n_warm + (70*n + 99)//100] if pilot else [n_warm + (70*n + 99)//100, n_warm + (85*n + 99)//100]
    ends = []
    for p in positions:
        # p is an exclusive end; timestamp at p-1 determines the whole group.
        end = int(np.searchsorted(ts, ts[p-1], side='right'))
        ends.append(end)
    splits[n_warm:ends[0]] = 'train'
    splits[ends[0]:len(out) if pilot else ends[1]] = 'val'
    out['split'] = pd.Series(splits, index=out.index, dtype='string')
    names = ['warmup', 'train', 'val'] if pilot else ['warmup', 'train', 'val', 'test']
    if any(not (out.split == s).any() for s in names):
        raise ValueError('Empty chronological partition')
    if (out.groupby('timestamp', sort=False).split.nunique() != 1).any():
        raise ValueError('Timestamp group crosses split boundary')
    return out


def read_annotations(root, events):
    """Exact log-type/raw-ID joins; metadata checks; preserve every membership."""
    root = Path(root)
    insiders_path = root / 'answers' / 'insiders.csv'
    insider = pd.read_csv(insiders_path, dtype='string', keep_default_na=False)
    insider = insider[insider.dataset == '5.2']
    if insider.details.duplicated().any() or insider.empty:
        raise ValueError('Invalid r5.2 incident index')
    index = insider.set_index('details')
    answer_paths = sorted((root / 'answers').glob('r5.2-*/*.csv'))
    if {p.name for p in answer_paths} != set(index.index):
        raise ValueError('Incident CSVs and insiders.csv do not agree')
    # Only small answer rows are indexed. Raw logs remain the authoritative population.
    memberships = {}
    all_incidents, map_incident_scenario = [], {}
    selected_memberships = 0
    for path in answer_paths:
        meta = index.loc[path.name]
        inc = path.stem
        scen = 'r5.2-' + str(meta.scenario)
        if not inc.startswith(scen + '-'):
            raise ValueError('Incident/scenario filename mismatch')
        all_incidents.append(inc)
        map_incident_scenario[inc] = scen
        with path.open(newline='', encoding='utf-8-sig') as f:
            for row in csv.reader(f):
                if not row or row[0] not in ('logon', 'device'):
                    continue
                if len(row) < 6:
                    raise ValueError('Malformed selected answer row')
                relation = 0 if row[0] == 'logon' else 1
                key = (relation, row[1])
                t = pd.to_datetime(row[2], format=SOURCE_FORMAT, errors='raise')
                value = (t, row[3], row[4])
                if key in memberships and memberships[key]['metadata'] != value:
                    raise ValueError('Conflicting annotation metadata')
                entry = memberships.setdefault(key, {'metadata': value, 'incidents': set(), 'scenarios': set()})
                entry['incidents'].add(inc)
                entry['scenarios'].add(scen)
                selected_memberships += 1
    raw_index = pd.MultiIndex.from_frame(events[['relation_id', 'raw_id']])
    for key, entry in memberships.items():
        if key not in raw_index:
            raise ValueError(f'Answer event absent from raw stream: {key}')
        i = raw_index.get_loc(key)
        raw = events.iloc[i]
        if (raw.timestamp, raw.user, raw.pc) != entry['metadata']:
            raise ValueError(f'Answer/raw metadata mismatch: {key}')
    n = len(events)
    labels = np.zeros(n, dtype=np.int8)
    incs, scens = [[] for _ in range(n)], [[] for _ in range(n)]
    for key, entry in memberships.items():
        i = raw_index.get_loc(key)
        labels[i] = 1
        incs[i], scens[i] = sorted(entry['incidents']), sorted(entry['scenarios'])
    annot = pd.DataFrame({'event_idx': events.event_idx, 'label': labels,
                          'incident_ids': incs, 'scenario_ids': scens})
    represented = sorted({v for values in incs for v in values})
    audit = {'incident_instances_total': len(all_incidents),
             'distinct_selected_labels': len(memberships),
             'selected_answer_memberships': selected_memberships,
             'represented_incidents': len(represented),
             'unrepresented_incidents': sorted(set(all_incidents) - set(represented)),
             'incident_to_scenario': map_incident_scenario,
             'join_metadata_mismatches': 0, 'unmatched_answer_events': 0}
    return annot, [insiders_path, *answer_paths], audit


def prepare_variants(raw, windows=DEFAULT_WINDOWS):
    full = assign_splits(raw)
    # Resolve the protocol's two-month interval before examining any annotations.
    pilot_end = WARMUP_END + pd.DateOffset(months=2)
    pilot_raw = raw[raw.timestamp < pilot_end].copy().reset_index(drop=True)
    target_mask = pilot_raw.timestamp >= WARMUP_END
    if not (full.loc[full.timestamp.between(WARMUP_END, pilot_end, inclusive='left'), 'split'] == 'train').all():
        raise ValueError('Two-month pilot does not fit global training; record a protocol revision')
    if not target_mask.any():
        raise ValueError('Empty pilot interval')
    pilot = assign_splits(pilot_raw, pilot=True)
    # Both variants start at the same prefix. Raw causal features do not depend on labels/splits.
    featured = compute_causal_features(full, windows)
    pilot_featured = featured.iloc[:len(pilot)].copy()
    pilot_featured['split'] = pilot['split'].to_numpy()
    pilot_featured['split'] = pilot_featured['split'].astype('string')
    variants = {}
    for name, frame in [('full', featured), ('pilot', pilot_featured)]:
        pre = TrainOnlyPreprocessor(windows).fit(frame[frame.split == 'train'])
        frame = pre.encode_context(frame)
        frame = frame.drop(columns=['user', 'pc'])
        for col, dtype in CANONICAL_DTYPES.items():
            frame[col] = frame[col].astype(dtype)
        frame = frame[list(CANONICAL_DTYPES) + [c for c in frame if c not in CANONICAL_DTYPES]]
        validate_events(frame, windows=windows)
        variants[name] = (frame, pre.record)
    return variants, pilot_end


def _partition_summary(events, annotations):
    labels = annotations.label.to_numpy()
    result = {'events': len(events), 'positives': int(labels.sum()),
              'background': int(len(events)-labels.sum()),
              'prevalence': float(labels.mean()) if len(labels) else None,
              'start_inclusive': str(events.timestamp.min()),
              'last_timestamp_inclusive': str(events.timestamp.max()),
              'event_idx_min': int(events.event_idx.min()), 'event_idx_max': int(events.event_idx.max()),
              'membership_sha256': membership_sha256(events.event_idx),
              'active_users': int(events.src_id.nunique()), 'active_computers': int(events.dst_id.nunique()),
              'incidents': sorted({x for cell in annotations.incident_ids for x in cell}),
              'scenarios': sorted({x for cell in annotations.scenario_ids for x in cell}),
              'by_relation': {}}
    result['incident_count'], result['scenario_count'] = len(result['incidents']), len(result['scenarios'])
    for r, name in [(0, 'SESSION_EVENT'), (1, 'DEVICE_EVENT')]:
        m = events.relation_id.to_numpy() == r
        result['by_relation'][name] = {'events': int(m.sum()), 'positives': int(labels[m].sum()),
            'incident_count': len({x for cell in annotations.loc[m, 'incident_ids'] for x in cell})}
    return result


def build_pipeline(input_root, output_root, *, verify_expected_counts=True, windows=DEFAULT_WINDOWS):
    started = time.perf_counter()
    root, output = Path(input_root).resolve(), Path(output_root).resolve()
    if output.exists():
        raise FileExistsError('Output already exists; use a new version directory. Nothing overwritten.')
    raw, source_paths, audit = read_sources(root)
    # Splits, pilot, features and preprocessing are constructed without loading answers.
    variants, pilot_end = prepare_variants(raw, windows)
    annotations, answer_paths, label_audit = read_annotations(root, raw)
    if verify_expected_counts:
        observed = {'logon': audit['logon']['rows'], 'device': audit['device']['rows'],
                    'labels': label_audit['distinct_selected_labels'],
                    'incidents': label_audit['incident_instances_total'],
                    'represented_incidents': label_audit['represented_incidents'],
                    'users': raw.src_id.nunique(), 'computers': raw.dst_id.nunique()}
        if observed != EXPECTED:
            raise ValueError(f'Full-release audit failed: expected={EXPECTED}, observed={observed}')
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=output.name + '.preparing-', dir=output.parent))
    try:
        manifest = {'manifest_version': 1, 'protocol_version': PROTOCOL_VERSION,
            'data_version': 'cert_r5.2_session_device_v1', 'expected_counts_enforced': verify_expected_counts,
            'ordering': SORT_KEY, 'raw_id_order': 'Unicode code point lexicographic; no locale',
            'timestamp_policy': 'naive source calendar; timezone unspecified; no UTC conversion',
            'warmup': {'start_inclusive': str(WARMUP_START), 'end_exclusive': str(WARMUP_END)},
            'pilot_rule': {'start_inclusive': str(WARMUP_END), 'end_exclusive': str(pilot_end),
                           'duration': 'two calendar months via DateOffset(months=2)',
                           'target_fractions': [0.7, 0.3], 'all_observed_users_retained': True},
            'global_target_fractions': [0.7, 0.15, 0.15],
            'boundary_rule': 'ceil cumulative event position; advance to end of timestamp group',
            'event_idx_namespace': 'global canonical stream, preserved in pilot',
            'preprocessing_namespace': 'independent full/pilot train-only category encodings and statistics',
            'input_files': [{'path': p.relative_to(root).as_posix(), 'bytes': p.stat().st_size,
                             'sha256': sha256(p)} for p in [*source_paths, *answer_paths]],
            'input_audit': audit, 'annotation_audit': label_audit,
            'code_files': {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob('*.py'))},
            'environment': {'python': platform.python_version(), 'numpy': np.__version__,
                            'pandas': pd.__version__, 'pyarrow': pa.__version__},
            'datasets': {}, 'artifacts': {}}
        for source, dest in [('user', 'src_id'), ('pc', 'dst_id')]:
            mapping = raw[[source, dest]].drop_duplicates().sort_values(dest)
            path = stage / 'mappings' / f'{source}_mapping.parquet'
            path.parent.mkdir(exist_ok=True)
            mapping.to_parquet(path, index=False)
        annotation_index = annotations.set_index('event_idx', drop=False)
        for name, (events, preprocessing) in variants.items():
            entry = {'partitions': {}, 'membership_total': len(events),
                     'rolling_windows_seconds': list(windows),
                     'preprocessing': f'preprocessing/{name}_train.json'}
            write_json(stage / entry['preprocessing'], preprocessing)
            for split, subset in events.groupby('split', sort=False, observed=True):
                ann = annotation_index.loc[subset.event_idx.to_numpy()].reset_index(drop=True)
                subset = subset.reset_index(drop=True)
                location = ('holdout' if split == 'test' else 'development')
                event_rel = f'{location}/{name}/events/{split}.parquet'
                ann_rel = f'{location}/{name}/annotations/{split}.parquet'
                for rel in [event_rel, ann_rel]:
                    (stage / rel).parent.mkdir(parents=True, exist_ok=True)
                subset.to_parquet(stage / event_rel, index=False, compression='zstd')
                pq.write_table(pa.Table.from_pandas(ann, schema=ANNOTATION_SCHEMA, preserve_index=False),
                               stage / ann_rel, compression='zstd')
                summary = _partition_summary(subset, ann)
                summary.update(events_file=event_rel, annotations_file=ann_rel)
                entry['partitions'][str(split)] = summary
            train_inc = set(entry['partitions']['train']['incidents'])
            val_inc = set(entry['partitions']['val']['incidents'])
            test_inc = set(entry['partitions'].get('test', {}).get('incidents', []))
            entry['incident_overlap'] = {'train_val': sorted(train_inc & val_inc),
                'train_test': sorted(train_inc & test_inc), 'val_test': sorted(val_inc & test_inc)}
            entry['validation_selection_allowed'] = bool(entry['partitions']['val']['positives'] and entry['partitions']['val']['background'])
            entry['purpose'] = ('detection study subject to label coverage' if name == 'full'
                                else 'pipeline/resource pilot; fixed schedule if validation lacks either class')
            manifest['datasets'][name] = entry
        for p in sorted(stage.rglob('*')):
            if p.is_file():
                manifest['artifacts'][p.relative_to(stage).as_posix()] = {'sha256': sha256(p), 'bytes': p.stat().st_size}
        manifest['preparation_seconds'] = time.perf_counter() - started
        write_json(stage / 'manifests/split_manifest_v1.json', manifest)
        # Reopen and validate every written artifact before publishing the directory.
        verify_prepared(stage, include_test=True)
        os.replace(stage, output)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return manifest


def read_partition(root, manifest, dataset, split, kind):
    """Read one canonical artifact and check its declared partition, not just its bytes."""
    root = Path(root).resolve()
    entry = manifest['datasets'][dataset]
    if split not in entry['partitions']:
        raise ValueError(f'No {split} partition for {dataset}')
    part = entry['partitions'][split]
    rel = part[f'{kind}_file']
    location = 'holdout' if split == 'test' else 'development'
    expected = f'{location}/{dataset}/{kind}/{split}.parquet'
    if rel != expected:
        raise ValueError('Artifact path does not match requested dataset/split')
    path = (root / rel).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Artifact path escapes preparation directory')
    if sha256(path) != manifest['artifacts'][rel]['sha256']:
        raise ValueError('Artifact checksum mismatch')
    frame = pd.read_parquet(path)
    if kind == 'events':
        validate_events(frame, windows=entry.get('rolling_windows_seconds', DEFAULT_WINDOWS))
        if not (frame.split == split).all():
            raise ValueError('Incorrect split column')
        if (str(frame.timestamp.min()) != part['start_inclusive']
                or str(frame.timestamp.max()) != part['last_timestamp_inclusive']):
            raise ValueError('Partition timestamp mismatch')
    else:
        validate_annotations(frame, manifest['annotation_audit']['incident_to_scenario'])
        if int(frame.label.sum()) != part['positives']:
            raise ValueError('Label count mismatch')
    if len(frame) != part['events'] or membership_sha256(frame.event_idx) != part['membership_sha256']:
        raise ValueError('Partition membership mismatch')
    return frame


def verify_prepared(output_root, *, include_test=False):
    root = Path(output_root)
    manifest = json.loads((root / 'manifests/split_manifest_v1.json').read_text())
    checked = 0
    for rel, info in manifest['artifacts'].items():
        if not include_test and rel.startswith('holdout/'):
            continue
        p = root / rel
        if not p.resolve().is_relative_to(root.resolve()):
            raise ValueError('Artifact path escapes preparation directory')
        if not p.is_file() or sha256(p) != info['sha256']:
            raise ValueError(f'Artifact checksum mismatch: {rel}')
    for dataset, entry in manifest['datasets'].items():
        all_ids, prev_last = [], None
        for split in ['warmup', 'train', 'val', 'test']:
            if split not in entry['partitions'] or (split == 'test' and not include_test):
                continue
            part = entry['partitions'][split]
            events = read_partition(root, manifest, dataset, split, 'events')
            ann = read_partition(root, manifest, dataset, split, 'annotations')
            if not np.array_equal(events.event_idx, ann.event_idx):
                raise ValueError('Annotation alignment mismatch')
            if prev_last is not None and prev_last >= events.timestamp.iloc[0]:
                raise ValueError('Timestamp group split or backwards partition')
            prev_last = events.timestamp.iloc[-1]
            all_ids.append(events.event_idx.to_numpy())
            checked += len(events)
        ids = np.concatenate(all_ids)
        if (len(ids) != len(np.unique(ids)) or not np.all(np.diff(ids) == 1)
                or ids[0] != 0 or (include_test and len(ids) != entry['membership_total'])):
            raise ValueError('Partitions are not disjoint complete contiguous membership')
    return {'verified_rows_across_full_and_pilot': checked, 'test_artifacts_checked': include_test}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', type=Path, required=True,
                        help='Extracted folder containing logon.csv, device.csv, LDAP/, answers/')
    parser.add_argument('--output-root', type=Path, required=True,
                        help='New local output directory; existing directories are never overwritten')
    args = parser.parse_args()
    manifest = build_pipeline(args.input_root, args.output_root)
    print(json.dumps({name: {split: {'events': p['events'], 'positives': p['positives']}
                            for split, p in data['partitions'].items()}
                      for name, data in manifest['datasets'].items()}, indent=2))
    print('Prepared and readback-verified:', args.output_root)


if __name__ == '__main__':
    main()

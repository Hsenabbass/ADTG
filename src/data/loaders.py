"""Explicit split access. Development loads only model-facing warmup/train/val."""
import json
from pathlib import Path
import pandas as pd
from .pipeline import sha256
from .schema import validate_events


def _read(root, dataset, split, kind, *, allow_test=False):
    root = Path(root)
    if dataset not in ('full', 'pilot') or split not in ('warmup', 'train', 'val', 'test'):
        raise ValueError('Unknown dataset or split')
    if split == 'test' and not allow_test:
        raise PermissionError('Test access requires explicit allow_test=True after choices are frozen')
    manifest = json.loads((root / 'manifests/split_manifest_v1.json').read_text())
    record = manifest['datasets'][dataset]['partitions'][split]
    rel = record[f'{kind}_file']
    path = (root / rel).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('Artifact path escapes preparation directory')
    if sha256(path) != manifest['artifacts'][rel]['sha256']:
        raise ValueError('Artifact checksum mismatch')
    frame = pd.read_parquet(path)
    if kind == 'events':
        validate_events(frame)
    return frame


def load_development(root, *, dataset='full'):
    """Model-facing tables only: no annotations and no test data are read."""
    return {s: _read(root, dataset, s, 'events') for s in ('warmup', 'train', 'val')}


def load_events(root, split, *, dataset='full', allow_test=False):
    return _read(root, dataset, split, 'events', allow_test=allow_test)


def load_annotations(root, split, *, dataset='full', allow_test=False):
    """Evaluator-only entry point. Never pass this result to a detector."""
    return _read(root, dataset, split, 'annotations', allow_test=allow_test)

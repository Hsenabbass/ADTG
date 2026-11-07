"""Explicit split access. Development loads only model-facing warmup/train/val."""
import json
from pathlib import Path
from .pipeline import read_partition, sha256


def _read(root, dataset, split, kind, *, allow_test=False):
    root = Path(root)
    if dataset not in ('full', 'pilot') or split not in ('warmup', 'train', 'val', 'test'):
        raise ValueError('Unknown dataset or split')
    if split == 'test' and not allow_test:
        raise PermissionError('Test access requires explicit allow_test=True after choices are frozen')
    manifest_path = root / 'manifests/split_manifest_v1.json'
    manifest = json.loads(manifest_path.read_text())
    frame = read_partition(root, manifest, dataset, split, kind)
    frame.attrs['preparation'] = {'sha256': sha256(manifest_path), 'dataset': dataset}
    return frame


def load_development(root, *, dataset='full'):
    """Model-facing tables only: no annotations and no test data are read."""
    return {s: _read(root, dataset, s, 'events') for s in ('warmup', 'train', 'val')}


def load_events(root, split, *, dataset='full', allow_test=False):
    return _read(root, dataset, split, 'events', allow_test=allow_test)


def load_annotations(root, split, *, dataset='full', allow_test=False):
    """Evaluator-only entry point. Never pass this result to a detector."""
    return _read(root, dataset, split, 'annotations', allow_test=allow_test)

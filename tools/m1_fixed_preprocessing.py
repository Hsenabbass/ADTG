"""Pack the fixed typed-history features for the native TGN comparisons."""

from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
import torch

from file_context_baselines import dump
from m2_preprocessing import HISTORY_FAMILIES, Mark, Settings, TypedPreprocessing
from m2_study_inputs import cert_marks, focal_marks
from typed_evidence import Query

BATCH = 4096
PROVENANCE_WINDOWS = (60_000, 300_000, 3_600_000, 14_400_000)


def encode(values):
    values = torch.from_numpy(np.ascontiguousarray(values)).float()
    observed = torch.isfinite(values)
    return torch.stack((torch.where(observed, values, 0), observed), dim=2).flatten(start_dim=1)


class Columns:
    def __init__(self, count, width):
        self.data = np.empty((count, width), dtype=np.float16)
        self.shape = (count, 2 * width)

    def __getitem__(self, rows):
        if isinstance(rows, torch.Tensor):
            rows = rows.numpy()
        return encode(self.data[rows])


class Replacements:
    def __init__(self, rows, width):
        self.rows = rows
        self.values = Columns(len(rows), width)

    def __getitem__(self, rows):
        where = np.searchsorted(self.rows, rows)
        if not np.array_equal(self.rows[where], rows):
            raise ValueError("No donor evidence for a requested fit row")
        return self.values[where]


@dataclass
class Examples:
    base: torch.Tensor
    packed: Columns
    widths: tuple
    endpoints: np.ndarray
    first: int = 0

    @property
    def clock_marks(self):
        return SimpleNamespace(shape=(len(self.base), self.base.shape[1] + self.widths[0]))

    @property
    def histories(self):
        return tuple(SimpleNamespace(shape=(len(self.base), width)) for width in self.widths[1:])

    def read(self, rows):
        index = rows - self.first
        if len(index) and int(index.min()) < 0:
            raise ValueError("Attempted to score a warmup row")
        pooled, *relations = self.packed[index].split(self.widths, dim=1)
        return torch.cat((self.base[index], pooled), dim=1), tuple(relations)


def adapter(sample):
    events = sample.events
    names = tuple(map(str, sample.index.names))
    schema = SimpleNamespace(names=names, users=sample.index.users, hosts=sample.index.hosts)
    if sample.dataset == "cert":
        marks = cert_marks(sample.index, events, sample.fields)
        marks_for = lambda fields, q: focal_marks(fields)
        settings = Settings(int(events[0][0]))
    elif sample.dataset == "spedia":
        from run_m1_spedia import load_observations
        from m1_native_samples import SPEDIA

        _, actions, _ = load_observations(SPEDIA)
        marks = tuple(Mark("activity", name, events[2][events[1] == i],
                           tuple(j for j, (r, _) in enumerate(actions) if r == name))
                      for i, name in enumerate(names))
        marks_for = lambda fields, q: {"activity": fields[:, 4:].argmax(axis=1)}
        settings = Settings(int(events[0][0]))
    else:
        kinds = sample.native.node_types

        def marks_for(fields, q):
            return {"source_type": kinds[q.user], "target_type": kinds[q.computer]}

        observed = marks_for(sample.fields, sample.query)
        vocab = {key: tuple(np.unique(values[:sample.stop]).astype(int)) for key, values in observed.items()}
        marks = []
        for i, name in enumerate(names):
            for key, values in observed.items():
                rows = values[events[1] == i]
                marks.append(Mark(key, name, np.where(np.isin(rows, vocab[key]), rows, np.nan), vocab[key]))
        settings = Settings(int(events[0][0]), PROVENANCE_WINDOWS, ticks_per_second=1000, calendar=False)
    return TypedPreprocessing(schema, events, settings, marks), marks_for


def feature_layout(schema, names):
    relation_ids = {name: j + 1 for j, name in enumerate(names)}
    grouped = [[] for _ in range(len(names) + 1)]
    for family, columns in enumerate(schema):
        for col, name in enumerate(columns):
            parts = name.split("/")
            key = parts[1] if parts[0] == "previous" else parts[0]
            grouped[relation_ids.get(key, 0)].append((family, col))
    layout = []
    for grouped_columns in grouped:
        layout.append(tuple((i, np.array([col for family, col in grouped_columns if family == i], dtype=np.int64))
                            for i in range(len(HISTORY_FAMILIES)) if any(family == i for family, _ in grouped_columns)))
    return tuple(layout)


def materialize(sample, pipeline, field_marks, layout, f, q, kinds, ends, first, name):
    widths = tuple(sum(len(selected) for _, selected in section) for section in layout)
    packed = Columns(len(q.time), sum(widths))
    starts = np.r_[0, np.cumsum(widths)]
    for start in range(0, len(q.time), BATCH):
        stop = min(start + BATCH, len(q.time))
        rows = slice(start, stop)
        query = q.take(rows)
        _, values = pipeline.summarize_history(query, kinds[rows], field_marks(f[rows], query))
        for first_column, last_column, features in zip(starts[:-1], starts[1:], layout, strict=True):
            packed.data[rows, first_column:last_column] = np.concatenate(
                [values[family][:, cols] for family, cols in features], axis=1)
        if stop == len(q.time) or stop // 65_536 > start // 65_536:
            print(sample.dataset, "fixed", name, f"{stop:,}/{len(q.time):,} rows", flush=True)
    return Examples(torch.from_numpy(f), packed, tuple(2 * width for width in widths), ends, first)


def fixed_features(sample, plan, stage):
    pipeline, mark_values = adapter(sample)
    kinds = sample.events[1]
    first, stop = sample.first, sample.stop
    q = sample.query.take(slice(first, first + 1))
    schema, one = pipeline.summarize_history(q, kinds[first:first + 1], mark_values(sample.fields[first:first + 1], q))
    layout = feature_layout(schema, pipeline.names)
    assert sum(len(cols) for section in layout for _, cols in section) == sum(map(len, schema))
    assert all(np.isfinite(one[i]).any() for i in range(2))
    dump(stage / "features.json", {"families": HISTORY_FAMILIES, "windows_ticks": pipeline.settings.windows,
                                   "observation_start": pipeline.settings.observation_start,
                                   "storage_dtype": "float16", "model_dtype": "float32",
                                   "availability": "value and availability bit interleaved",
                                   "R_swap": "one named relation block; focal fields and pooled history preserved",
                                   "columns": {name: [schema[i][j] for i, ix in section for j in ix]
                                               for name, section in zip(("pooled", *pipeline.names), layout, strict=True)}})
    q = sample.query.take(slice(first, None))
    ends = np.column_stack((q.user, q.computer + sample.index.users))
    genuine = materialize(sample, pipeline, mark_values, layout, sample.fields[first:], q, kinds[first:],
                          ends, first, "observed")
    fit = slice(first, stop)
    f = plan.ordinary.clock_marks.numpy()
    ordinary_q = Query(sample.events[0][fit], plan.ordinary.endpoints[:, 0],
                       plan.ordinary.endpoints[:, 1] - sample.index.users)
    ordinary = materialize(sample, pipeline, mark_values, layout, f, ordinary_q, kinds[fit],
                           plan.ordinary.endpoints, 0, "ordinary")
    r_rows = np.flatnonzero(plan.r_relation >= 0)
    replacements = tuple(Replacements(np.flatnonzero(plan.r_relation == i), sum(len(cols) for _, cols in section))
                         for i, section in enumerate(layout[1:]))
    for start in range(0, len(r_rows), BATCH):
        targets = r_rows[start:start + BATCH]
        anchor = first + targets
        donor = plan.r_endpoints[targets]
        q = Query(sample.events[0][anchor], donor[:, 0], donor[:, 1] - sample.index.users)
        _, values = pipeline.summarize_history(q, kinds[anchor], mark_values(sample.fields[anchor], q))
        for i in np.unique(plan.r_relation[targets]):
            yes = plan.r_relation[targets] == i
            block = replacements[i]
            ix = np.searchsorted(block.rows, targets[yes])
            block.values.data[ix] = np.concatenate([values[family][yes][:, cols]
                                                    for family, cols in layout[i + 1]], axis=1)
    print(sample.dataset, "fixed", f"{len(r_rows):,} R rows", flush=True)
    # Each model-facing read follows the baseline's target order. No all-missing field is
    # converted to an observed zero; the paired availability bits survive encoding.
    fields, histories = genuine.read(np.array([first, sample.test]))
    assert torch.isfinite(fields).all() and all(torch.isfinite(b).all() for b in histories)
    return genuine, replace(plan, ordinary=ordinary, r_fields=replacements)

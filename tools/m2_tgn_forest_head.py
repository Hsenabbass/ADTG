"""Composable ADTG TGN and Isolation Forest heads for the M2 candidate."""

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import IsolationForest
import torch

import matched_r_training as tgn
import three_relation_study as study
from file_context import SOURCES
from file_context_order import ACTIONS
from file_context_tgn import BLOCK_EDGES
from typed_evidence import EvidenceIndex, Query


class SnapshotTGN(tgn.RelationTGN):
    """Expose the relation memories read just before an observed event update."""

    def __init__(self, examples):
        super().__init__(examples, len(ACTIONS))
        self.snapshots = None

    def relation_blocks(self, memory, endpoints, evidence):
        blocks = super().relation_blocks(memory, endpoints, evidence)
        if self.snapshots is not None:
            self.snapshots.append(torch.cat(tuple(block[:, :2 * tgn.HIDDEN] for block in blocks), dim=1))
        return blocks


@dataclass(frozen=True)
class PreparedTGN:
    work: tuple
    events: tuple[np.ndarray, ...]
    export_rows: np.ndarray


@dataclass(frozen=True)
class ForestFeatures:
    typed: tgn.Examples
    memory: torch.Tensor
    fit_rows: int
    validation_tgn_scores: np.ndarray

    def matrix(self, rows, *, include_memory):
        blocks = (self.typed.clock_marks, *self.typed.histories)
        if include_memory:
            blocks = (*blocks, self.memory)
        return np.column_stack([block[rows].numpy() for block in blocks])


def prepare_observations(observed, times, first, validation):
    """Index the shared CERT observations and keep their source export permutation."""
    if (len(observed) != len(times) or not 0 < first < validation < len(times)
            or np.any(np.diff(times) < 0)
            or any(times[i - 1] >= times[i] for i in (first, validation))):
        raise ValueError("Use three nonempty, chronological CERT periods with intact timestamp groups")
    rows = np.arange(len(times))
    if not np.array_equal(observed.index.to_numpy(), rows):
        raise ValueError("Expected zero-based rows in the frozen CERT observation export")
    logs = {name: observed.loc[observed["relation"] == name].rename(columns={"timestamp": "time"})
            for name in SOURCES}
    index = EvidenceIndex(logs, ACTIONS)
    events = tgn.observed_edges(index, ACTIONS, int(times[-1]) + 1)
    source_rows = np.concatenate([frame.index.to_numpy() for frame in logs.values()])
    if len(source_rows) != len(times):
        raise ValueError("An observation uses a relation outside the CERT candidate schema")
    order = source_rows[np.argsort(times[source_rows], kind="stable")]
    if (not np.array_equal(events[0], times[order]) or not np.array_equal(events[0], times)
            or not np.array_equal(np.asarray(SOURCES)[events[1]], observed["relation"].to_numpy()[order])):
        raise ValueError("The TGN replay order disagrees with the frozen observations")

    events = (*events[:-1], rows)
    query = Query(events[0], events[3], events[4] - index.users)
    fields = study.focal_fields(index, events)
    shape = index.users + index.hosts, len(index.names), tgn.HIDDEN
    return index, events, query, fields, shape, order


def prepare_candidate(observed, times, first, validation, *, r_on):
    """Build the ordinary CERT TGN replay and keep the source export permutation."""
    index, events, query, fields, shape, order = prepare_observations(observed, times, first, validation)
    genuine = study.examples(index, query, fields)
    plan = study.make_plan(index, events, query, fields, first, validation, r_enabled=r_on)
    args = (shape[0], shape[1], len(ACTIONS), first)
    rows = events[-1]
    training = tgn.tape((*events[:-1], np.where(rows < first, -1, rows)), (0, first, validation), *args, plan)
    scoring = tgn.tape((*events[:-1], np.where(rows < validation, -1, rows)),
                       (0, first, validation, len(times)), *args, None)
    return PreparedTGN((genuine, plan, training, scoring, shape, (first, validation, len(times))), events, order)


def replay_blocks(events, cuts, shape):
    times = events[0]
    n_nodes, n_relations, _ = shape
    last = np.full(n_nodes * n_relations, -1, dtype=np.int64)
    for lo, stop in zip(cuts[:-1], cuts[1:], strict=True):
        while lo < stop:
            hi = min(lo + BLOCK_EDGES, stop)
            if hi < stop:
                hi = int(np.searchsorted(times, times[hi - 1], side="right"))
            section = tuple(field[lo:hi] for field in events)
            yield tgn.make_block(section, n_nodes, n_relations, len(ACTIONS), last, cuts[1], None)
            lo = hi


@torch.no_grad()
def capture_forest_features(prepared, frozen_encoder, *, validation_scores=None):
    """Build export-order features from strictly earlier state of a frozen encoder."""
    if (frozen_encoder.training or frozen_encoder.snapshots is not None
            or any(value.requires_grad for value in frozen_encoder.parameters())):
        raise ValueError("Use a frozen encoder with capture inactive")
    genuine, _, _, _, shape, (first, validation, stop) = prepared.work
    events, order = prepared.events, prepared.export_rows
    events = (*events[:-1], np.where(events[-1] < first, -1, events[-1]))
    n_rows = stop - first
    state = torch.zeros(shape)
    scores = np.full(n_rows, np.nan, dtype=np.float64)
    memory = np.empty((n_rows, 2 * shape[1] * shape[2]), dtype=np.float32)
    frozen_encoder.snapshots = []
    try:
        for block in replay_blocks(events, (0, first, validation, stop), shape):
            updated, logits, _, _ = frozen_encoder.process(block, state, genuine)
            for (targets, values), snapshot in zip(logits, frozen_encoder.snapshots, strict=True):
                rows = order[targets.numpy()] - first
                if (np.any((rows < 0) | (rows >= n_rows)) or np.isfinite(scores[rows]).any()
                        or len(rows) != len(snapshot)):
                    raise ValueError("A TGN snapshot disagrees with its declared target rows")
                scores[rows] = -values.numpy()
                memory[rows] = snapshot.numpy()
            frozen_encoder.snapshots.clear()
            state.index_copy_(0, block.nodes, updated)
    finally:
        frozen_encoder.snapshots = None
    if not np.isfinite(scores).all() or not np.isfinite(memory).all():
        raise ValueError("Frozen TGN replay produced missing or nonfinite values")
    fit_rows = validation - first
    if validation_scores is not None:
        np.testing.assert_array_equal(scores[fit_rows:], validation_scores)

    positions = np.argsort(order)[first:]
    typed = tgn.Examples(genuine.clock_marks[positions], tuple(block[positions] for block in genuine.histories),
                         genuine.endpoints[positions])
    return ForestFeatures(typed, torch.from_numpy(memory), fit_rows, scores[fit_rows:])


@dataclass(frozen=True)
class TGNForestCandidate:
    """Select the TGN objective and construct matching unfitted forest heads."""

    r_on: bool = True

    @property
    def tgn_method(self):
        return "r_tgn" if self.r_on else "plain_tgn"

    @property
    def r_weight(self):
        return study.R_WEIGHTS[self.tgn_method]

    def prepare(self, observed, times, first, validation):
        return prepare_candidate(observed, times, first, validation, r_on=self.r_on)

    def new_encoder(self, examples):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(study.SEED)
            return SnapshotTGN(examples)

    def freeze_encoder(self, examples, fitted_encoder):
        """Copy the current run's encoder weights for memory capture."""
        frozen = self.new_encoder(examples)
        frozen.load_state_dict(fitted_encoder.state_dict())
        return frozen.requires_grad_(False).eval()

    def new_forests(self):
        settings = {"n_estimators": study.EPOCHS * study.TREES_PER_STAGE, "max_samples": study.TREE_SAMPLE,
                    "random_state": study.SEED, "n_jobs": 1}
        return {"typed_only": IsolationForest(**settings), "with_memory": IsolationForest(**settings)}

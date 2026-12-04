"""Train and evaluate the compatibility readout shared by the native Chow–Liu validators."""


import numpy as np
import torch
from torch import nn

import matched_r_training as tgn
import three_relation_study as study
from file_context import DAY
from file_context import ACTIONS
from prepare_m1_splits import timestamp
from run_m2_tscr import CompatibilityTGN, field_index
from typed_evidence import Query

from m1_fixed_preprocessing import BATCH, adapter, fixed_features
from m2_tscr_graph import MIN_ROWS
from m1_native_samples import (
    CERT, SPEDIA, columns_digest, native_contract, new_sample, original_plan, read, require_sample, tapes,
)
import run_m1_spedia as spedia


def splits(sample):
    time = sample.events[0]
    if sample.dataset == "cert":
        start = timestamp(read(CERT / "manifest.json")["pairs"]["october"]["validation"]["start_inclusive"])
        fit, graph, calibration = np.searchsorted(time, start - DAY * np.array([7, 4, 2]))
    elif sample.dataset == "spedia":
        graph = sample.stop
        fit = np.searchsorted(time, time[graph - 12_000])
        calibration = np.searchsorted(time, time[(graph + sample.test) // 2])
    else:
        fit, graph, calibration = [np.searchsorted(time, time[sample.test - n])
                                   for n in (35_000, 20_000, 10_000)]
    assert sample.first < fit < graph < calibration < sample.test < sample.end
    for k in (fit, graph, calibration, sample.test):
        assert time[k - 1] < time[k]
    return tuple(map(int, (fit, graph, calibration)))


def recency_matched(sample, plan):
    n = len(sample.index.names)
    counts = np.zeros((n, n), dtype=np.int64)
    possible = np.zeros_like(counts)
    for r, name in enumerate(sample.index.names):
        offsets = np.flatnonzero(plan.r_relation == r)
        if not len(offsets):
            continue
        rows = sample.first + offsets
        anchor = sample.query.take(rows)
        borrowed = plan.r_endpoints[offsets]
        donor = Query(anchor.time, borrowed[:, 0], borrowed[:, 1] - sample.index.users)
        layer = sample.index.relations[name]
        age = field_index(sample.index, name, "elapsed")
        known = field_index(sample.index, name, "known")
        a, b = layer.summarize(anchor).values, layer.summarize(donor).values
        same_age = np.floor(a[:, age] / np.log(2)) == np.floor(b[:, age] / np.log(2))
        keep = (a[:, known] > 0) & (b[:, known] > 0) & same_age
        relation = sample.events[1][rows]
        possible[:, r] = np.bincount(relation, minlength=n)
        counts[:, r] = np.bincount(relation[keep], minlength=n)
        plan.r_relation[offsets[~keep]] = -1
    assert int(counts.sum()) == int((plan.r_relation >= 0).sum())
    assert np.all(counts.diagonal() == 0)
    return counts, possible


def checked_boundaries(sample, contract):
    stages = splits(sample)
    if [sample.first, *stages, sample.test, sample.end] != contract["fit_boundaries"]:
        raise ValueError(f"{sample.dataset} native sample stage boundaries changed")
    return stages


def checked_training_pairs(sample, plan, contract):
    counts, possible = recency_matched(sample, plan)
    if counts.tolist() != contract["accepted_r_by_relation"]:
        raise ValueError(f"{sample.dataset} matched R training population changed")
    return counts, possible


def check_columns(columns, contract):
    if columns_digest(columns) != contract["columns_sha256"]:
        raise ValueError("Fixed preprocessing columns changed")


def mark_mapping(sample):
    if sample.dataset == "cert":
        return 4, [sample.index.names.index(name) for name, _ in ACTIONS]
    if sample.dataset == "spedia":
        _, actions, _ = spedia.load_observations(SPEDIA)
        return 4, [sample.index.names.index(name) for name, _ in actions]
    return 2, list(range(sample.actions))


class FixedCompatibilityTGN(CompatibilityTGN):
    def __init__(self, genuine, sample, features, counts):
        tgn.RelationTGN.__init__(self, genuine, sample.actions)
        self.mark_first, relations = mark_mapping(sample)
        self.mark_last = sample.fields.shape[1]
        assert len(relations) == sample.actions
        mark_width = self.mark_last - self.mark_first
        self.heads = nn.ModuleList([
            nn.Sequential(nn.Linear(mark_width + 2*tgn.HIDDEN + h.shape[1], 24), nn.ReLU(), nn.Linear(24, 1))
            for h in genuine.histories
        ])
        self.known = [2 * features[str(name)].index(f"{name}/pair/log_last_age") + 1
                      for name in sample.index.names]
        self.register_buffer("action_relations", torch.tensor(relations))
        self.register_buffer("trained_pairs", torch.from_numpy(counts >= MIN_ROWS))
        self.read_r = False
        reference = sample.fields[:, self.mark_first:self.mark_first + len(relations)]
        np.testing.assert_array_equal(np.asarray(relations)[np.argmax(reference, axis=1)], sample.events[1])

    def head(self, focal, history, relation):
        return self.heads[relation](torch.cat((focal[:, self.mark_first:self.mark_last], history), dim=1)).squeeze(1)

    def availability(self, focal, histories):
        marks = focal[:, self.mark_first:self.mark_first + len(self.action_relations)]
        relation = self.action_relations[marks.argmax(dim=1)]
        prior = torch.stack([block[:, col] > 0 for block, col in zip(histories, self.known, strict=True)], dim=1)
        return self.trained_pairs[relation] & prior


def train_arm(name, model, work, sample, stage):
    stage.mkdir()
    raw, fit = study.fit_tgn("r_tgn" if name == "on" else "plain_tgn", stage, work,
                            n_actions=sample.actions, network=model)
    dump(stage / "fit.json", fit)
    print(sample.dataset, name, "TGN finished", flush=True)
    return raw, fit


def relation_cue(model, work, start, end):
    genuine, _, _, scoring, shape, _ = work
    model.read_r = True
    model.eval()
    state = torch.zeros(shape)
    for prefix in scoring[:2]:
        tgn.replay_path(model, state, prefix)
    result = tgn.replay_path(model, state, scoring[2], genuine, start, end)
    for lo in range(start, end, BATCH):
        hi = min(lo + BATCH, end)
        availability = model.availability(*genuine.read(np.arange(lo, hi))).any(dim=1).numpy()
        result[lo-start:hi-start][~availability] = np.nan
    model.read_r = False
    return result

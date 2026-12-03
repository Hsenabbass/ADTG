"""Run the pinned graph encoders with integer-clock neighbor reads."""

import os
from pathlib import Path
import sys
from time import perf_counter
from types import MethodType

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
from torch import nn

from file_context_matched_r import digest
from run_m1_baselines import BATCH, LEARNING_RATE, TGB, UPSTREAM
from run_m1_theia import SEED, THEIA_SPLIT


SOURCE_ROOT = Path(__file__).resolve().parents[1] / 'local_outputs/m1-competitors/sources'
sys.path.extend(str(SOURCE_ROOT / source) for source in (UPSTREAM, TGB))

from m1_cert_learned import compatibility, make_model as make_cert_model
from m1_cert_r import EdgeHistory, R_WEIGHT, auxiliary_loss, build_swap_plan


class MillisecondHistory:
    sample_neighbor_strategy = 'recent'

    def __init__(self, data):
        self.time = np.r_[0, data.time]
        self.source = np.r_[0, data.source].astype(np.int32)
        self.target = np.r_[0, data.target].astype(np.int32)
        stride = len(data.time) + 1
        ids = np.arange(1, stride, dtype=np.int32)
        self.rows = EdgeHistory(np.r_[data.source, data.target], np.tile(ids, 2), stride)

    def get_historical_neighbors(self, nodes, times, num_neighbors):
        strict_cutoff = np.searchsorted(self.time[1:], times, side='left') + 1
        edges = self.rows.latest(nodes, strict_cutoff, num_neighbors)
        neighbors = np.where(self.source[edges] == nodes[:, None], self.target[edges], self.source[edges])
        return neighbors, edges, self.time[edges]

    def get_all_first_hop_neighbors(self, node_ids, node_interact_times):
        # The configured DyGFormer truncates each history to 31 past interactions.
        return self.get_historical_neighbors(node_ids, node_interact_times, 31)


class CodedEdgeEmbedding(nn.Module):
    def __init__(self, projection, codes):
        super().__init__()
        self.projection = projection
        self.codes = torch.from_numpy(codes)

    def __getitem__(self, ids):
        return self.projection[self.codes[ids].long()]


class ConstantNodeEmbedding(nn.Module):
    def __init__(self, linear):
        super().__init__()
        self.linear = linear

    def __getitem__(self, ids):
        return self.linear.bias.expand(*ids.shape, -1)


def pad_millisecond_sequences(self, node_ids, node_interact_times, nodes_neighbor_ids_list,
                              nodes_edge_ids_list, nodes_neighbor_times_list, patch_size, max_input_sequence_length):
    if patch_size != 1 or max_input_sequence_length != 32:
        raise ValueError('Expected the M1 DyGFormer configuration')
    neighbors, edges, stamps = nodes_neighbor_ids_list, nodes_edge_ids_list, nodes_neighbor_times_list
    lengths = (np.count_nonzero(edges, axis=1) if isinstance(edges, np.ndarray)
               else np.asarray([len(row) for row in edges]))
    width = 1 + lengths.max(initial=0)
    arrays = [np.zeros((len(node_ids), width), dtype=np.int64) for _ in range(3)]
    arrays[0][:, 0], arrays[2][:, 0] = node_ids, node_interact_times
    if isinstance(edges, np.ndarray):
        shift = np.arange(width - 1)
        col = np.minimum(edges.shape[1] - lengths[:, None] + shift, edges.shape[1] - 1)
        valid = shift < lengths[:, None]
        for padded, source in zip(arrays, (neighbors, edges, stamps), strict=True):
            padded[:, 1:] = np.where(valid, np.take_along_axis(source, col, axis=1), 0)
    else:
        for i, count in enumerate(lengths):
            for padded, source in zip(arrays, (neighbors, edges, stamps), strict=True):
                padded[i, 1:count + 1] = source[i]
    return tuple(arrays)


def time_in_seconds(module, args, kwargs):
    return args, {'timestamps': kwargs['timestamps'] / 1000.0}


def make_model(name, sampler, codes, n_relations):
    marks = np.r_[np.zeros((1, n_relations), dtype=np.float32), np.eye(n_relations, dtype=np.float32)]
    model = make_cert_model(name, np.zeros((1, 1), dtype=np.float32), marks, sampler)
    backbone = model[0]
    backbone.node_raw_features = ConstantNodeEmbedding(backbone.node_raw_features.linear)
    backbone.edge_raw_features = CodedEdgeEmbedding(backbone.edge_raw_features, codes)
    backbone.time_encoder.register_forward_pre_hook(time_in_seconds, with_kwargs=True)
    if name == 'DyGFormer':
        backbone.pad_sequences = MethodType(pad_millisecond_sequences, backbone)
    return model


def score(model, data, first, stop):
    result = np.empty(stop - first, dtype=np.float32)
    model.eval()
    with torch.inference_mode():
        for lo in range(first, stop, BATCH):
            hi = min(lo + BATCH, stop)
            marks = model[0].edge_raw_features[torch.arange(lo + 1, hi + 1)]
            result[lo - first:hi - first] = -compatibility(
                model, data.source[lo:hi], data.target[lo:hi], data.time[lo:hi], marks).numpy()
            if (lo - first) % 400_000 == 0 and lo > first:
                print(f'  scored {hi - first:,}/{stop - first:,}', flush=True)
    return result


def fit_graph(data, labels, arm, output, *, split=THEIA_SPLIT):
    FIT, VALIDATION, TEST, END = split.boundaries
    if labels is None and len(split.checkpoints) != 1:
        raise ValueError('Unlabeled validation requires a single fixed checkpoint')
    torch.set_num_threads(int(os.environ.get('THEIA_TORCH_THREADS', 2)))
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    dropout_rng = torch.Generator().manual_seed(SEED + 1)
    name = 'GraphMixer' if arm.startswith('graphmixer') else 'DyGFormer'
    r_on = arm.endswith('-on')
    codes = np.r_[np.int8(0), data.relation + 1]
    sampler = MillisecondHistory(data)
    model = make_model(name, sampler, codes, len(data.relation_names))
    initial = digest(*(w.detach().numpy() for w in model.state_dict().values()))
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    objective = nn.BCEWithLogitsLoss()
    support = np.unique(data.target[FIT:VALIDATION])
    supports = {int(kind): support[data.node_types[support] == kind]
                for kind in np.unique(data.node_types[support])}
    plan = None
    if r_on:
        plan = build_swap_plan(name, data.relation.astype(np.int64), data.source, data.target,
                               data.time, codes, FIT, VALIDATION, 20 if name == 'GraphMixer' else 31,
                               SEED, relation_names=data.relation_names, node_types=data.node_types,
                               time_scale=1000)
    swaps = int(plan.admitted.sum()) if plan is not None else 0
    print(f'{arm}: {swaps:,} accepted R swaps', flush=True)
    trace = []
    for epoch in range(1, split.epochs + 1):
        begin = perf_counter()
        model.train()
        accepted, total_loss = 0, 0.0
        for lo in range(FIT, VALIDATION, BATCH):
            hi = min(lo + BATCH, VALIDATION)
            source, target, time = data.source[lo:hi], data.target[lo:hi], data.time[lo:hi]
            count = len(time)
            context = model[0].edge_raw_features[torch.arange(lo + 1, hi + 1)]
            perturb = rng.integers(0, 3, size=count)
            alternate_target = target.copy()
            target_type = data.node_types[target]
            for kind, options in supports.items():
                changed = (perturb == 0) & (target_type == kind)
                alternate_target[changed] = rng.choice(options, size=int(changed.sum()))
            alternate_time = np.where(perturb == 2, rng.integers(data.time[FIT], data.time[VALIDATION - 1] + 1,
                                                               size=count), time)
            permuted = context[torch.from_numpy(rng.permutation(count))]
            alternate_context = torch.where(torch.from_numpy((perturb == 1)[:, None]), permuted, context)
            genuine = compatibility(model, source, target, time, context)
            contrast = compatibility(model, source, alternate_target, alternate_time, alternate_context)
            predictions = torch.cat((genuine, contrast)).sigmoid()
            loss = objective(predictions, torch.cat((torch.ones_like(genuine), torch.zeros_like(contrast))))
            total_loss += loss.detach().item() * count
            if plan is not None:
                extra, eligible = auxiliary_loss(model, name, compatibility, plan, lo, hi, source, target, time,
                                                 context, genuine, dropout_rng)
                if extra is not None:
                    loss = loss + R_WEIGHT * extra
                    accepted += eligible
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if (lo - FIT) % 100_000 == 0 and lo > FIT:
                print(f'{arm}: epoch {epoch}, {hi - FIT:,}/{VALIDATION - FIT:,} targets', flush=True)
        if accepted != swaps or not np.isfinite(total_loss):
            raise ValueError('Incomplete or nonfinite graph training epoch')
        row = {'epoch': epoch, 'loss': total_loss / (VALIDATION - FIT), 'r_swaps': accepted,
               'fit_seconds': perf_counter() - begin}
        trace.append(row)
        print(f'{arm}: epoch {epoch} fit in {row["fit_seconds"]:.1f}s', flush=True)
        if epoch in split.checkpoints:
            torch.save(model.state_dict(), output / f'epoch-{epoch}.pt')
    coverage = plan.coverage if plan is not None else None
    del plan
    best = -np.inf
    for epoch in split.checkpoints:
        print(f'{arm}: scoring full validation for epoch {epoch}', flush=True)
        model.load_state_dict(torch.load(output / f'epoch-{epoch}.pt', weights_only=True))
        value_scores = score(model, data, VALIDATION, TEST)
        if labels is not None:
            value = float(roc_auc_score(labels, value_scores))
            trace[epoch - 1]['validation_auroc'] = value
            if value <= best:
                continue
            best = value
        selected_epoch, selected_scores = epoch, value_scores
    model.load_state_dict(torch.load(output / f'epoch-{selected_epoch}.pt', weights_only=True))
    print(f'{arm}: scoring full test with epoch {selected_epoch}', flush=True)
    test_scores = score(model, data, TEST, END)
    return selected_scores, test_scores, {'initialization_sha256': initial, 'selected_epoch': selected_epoch,
                                         'r_swaps': swaps if r_on else None, 'trace': trace,
                                         'swap_by_relation': coverage,
                                         'r_weight': R_WEIGHT if r_on else 0.0}

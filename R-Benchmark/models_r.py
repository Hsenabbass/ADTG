"""CPU model adapters for the paired cross-relation benchmark."""
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from run_m1_baselines import TGB, UPSTREAM

for revision in (UPSTREAM, TGB):
    source = ROOT / "local_outputs/m1-competitors/sources" / revision
    if not source.is_dir():
        raise FileNotFoundError(f"Install the pinned source tree at {source}")
    sys.path.append(str(source))

from m1_cert_learned import compatibility, make_model
from m1_cert_r import BatchHistory, R_WEIGHT, auxiliary_loss, build_swap_plan
from models.MemoryModel import MemoryModel
from models.modules import ContextualLinkPredictor
from utils.DataLoader import EmbeddingWithProjection

WIDTH = {"TGN": 10, "GraphMixer": 20, "DyGFormer": 31}


class JoinedHistory:
    """Translate TGN's joint query into the two checked endpoint reads."""
    sample_neighbor_strategy = "recent"

    def __init__(self, batch):
        self.batch = batch

    def get_historical_neighbors(self, node_ids, node_interact_times, num_neighbors):
        sides = np.split(node_ids, 2)
        times = np.split(node_interact_times, 2)
        reads = [self.batch.get_historical_neighbors(ids, clock, num_neighbors)
                 for ids, clock in zip(sides, times, strict=True)]
        return tuple(np.concatenate(parts) for parts in zip(*reads, strict=True))


class PostuvanTGN(MemoryModel):
    @property
    def neighbor_sampler(self):
        return self.embedding_module.neighbor_sampler

    def set_neighbor_sampler(self, sampler):
        super().set_neighbor_sampler(JoinedHistory(sampler) if isinstance(sampler, BatchHistory) else sampler)


def create_model(name, nodes, marks, history, *, tgn_type=PostuvanTGN):
    if name not in WIDTH:
        raise ValueError(f"Unknown benchmark model {name}")
    if name != "TGN":
        return make_model(name, nodes, marks, history)
    dim = 50
    backbone = tgn_type(EmbeddingWithProjection(nodes, dim), EmbeddingWithProjection(marks, dim),
                           history, time_feat_dim=dim, model_name="TGN", num_layers=1, num_heads=2)
    return nn.Sequential(backbone, ContextualLinkPredictor(dim, dim, dim, dim, 1))


def prepare_r(name, relations, src, dst, times, marks, start, stop, seed, *, r_on, relation_names,
              node_types=None, time_scale=1):
    if r_on:
        return build_swap_plan(name, relations, src, dst, times, marks, start, stop, WIDTH[name],
                               seed, relation_names=relation_names, node_types=node_types, time_scale=time_scale)


def logits(model, src, dst, times, context, edge_ids=None):
    backbone, head = model
    if isinstance(backbone, PostuvanTGN):
        left, right = backbone.compute_src_dst_node_temporal_embeddings(
            src, dst, times, edge_ids=edge_ids, edges_are_positive=edge_ids is not None,
            num_neighbors=WIDTH["TGN"])
        return head(left, right, context).squeeze(-1)
    return compatibility(model, src, dst, times, context)


def training_loss(model, name, plan, first, src, dst, times, context, negative, dropout_rng):
    """Compute one chronological batch loss and advance TGN on genuine edges once."""
    contrast = logits(model, *negative)
    genuine = logits(model, src, dst, times, context)
    scores = torch.cat((genuine, contrast)).sigmoid()
    targets = torch.cat((torch.ones_like(genuine), torch.zeros_like(contrast)))
    loss = nn.functional.binary_cross_entropy_with_logits(scores, targets)
    last = first + len(src)
    accepted = 0
    if plan is not None:
        extra, accepted = auxiliary_loss(model, name, logits, plan, first, last, src, dst, times,
                                         context, genuine, dropout_rng)
        if extra is not None:
            loss = loss + R_WEIGHT * extra
    if isinstance(model[0], PostuvanTGN):
        # Positive replay stores differentiable raw messages for the next batch.
        # Keep this extra forward from changing the ordinary dropout stream.
        with torch.random.fork_rng(devices=[]):
            logits(model, src, dst, times, context, np.arange(first + 1, last + 1))
    return loss, accepted

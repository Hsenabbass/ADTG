"""Fit Poštuvan's released TGN on the frozen CERT observation streams."""

from time import perf_counter

import numpy as np
import torch
from torch import nn

from models.MemoryModel import MemoryModel, MessageAggregator
from models.modules import ContextualLinkPredictor
from utils.DataLoader import EmbeddingWithProjection

from m1_cert_learned import history, inputs
from run_m1_baselines import BATCH, EPOCHS, SEED


LEARNING_RATE = 0.0001
DIMENSION = 50
NEIGHBORS = 10


class LatestMessageAggregator(MessageAggregator):
    """Read the native latest message without inserting missing entries."""

    def aggregate_messages(self, node_ids, node_raw_messages):
        ids, messages, stamps = [], [], []
        for node in np.unique(node_ids):
            queue = node_raw_messages.get(node)
            if queue:
                message, stamp = queue[-1]
                ids.append(node)
                messages.append(message)
                stamps.append(stamp)
        return np.array(ids), torch.stack(messages) if messages else torch.Tensor([]), np.array(stamps)


def timestamp_batches(times, first, stop):
    while first < stop:
        end = min(first + BATCH, stop)
        if end < stop:
            end = int(np.searchsorted(times, times[end - 1], side="right"))
        yield slice(first, end)
        first = end


def fit_postuvan(pair, observed, times, train_start, val_start, output):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    started = perf_counter()
    src, dst, times, nodes, marks = inputs(observed, times)
    edge_ids = np.arange(1, len(times) + 1, dtype=np.int64)
    warmup = list(timestamp_batches(times, 0, train_start))
    train = list(timestamp_batches(times, train_start, val_start))
    validation = list(timestamp_batches(times, val_start, len(times)))
    train_history = history(src, dst, times, val_start)
    full_history = history(src, dst, times, len(times))
    node_features = EmbeddingWithProjection(np.repeat(nodes, DIMENSION, axis=1), DIMENSION)
    edge_features = EmbeddingWithProjection(marks, DIMENSION)
    backbone = MemoryModel(node_features, edge_features, train_history, time_feat_dim=DIMENSION,
                           model_name="TGN", num_layers=1, num_heads=2, dropout=0.1)
    backbone.message_aggregator = LatestMessageAggregator()
    head = ContextualLinkPredictor(DIMENSION, DIMENSION, DIMENSION, DIMENSION, 1)
    model = nn.Sequential(backbone, head)
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=LEARNING_RATE)
    objective = nn.BCEWithLogitsLoss()
    hosts = np.unique(dst[train_start:val_start])
    preparation = perf_counter() - started

    def embeddings(source, target, stamps, ids):
        return backbone.compute_src_dst_node_temporal_embeddings(
            source, target, stamps, edge_ids=ids, edges_are_positive=ids is not None,
            num_neighbors=NEIGHBORS)

    @torch.no_grad()
    def prefix(batches):
        for rows in batches:
            embeddings(src[rows], dst[rows], times[rows], edge_ids[rows])

    started = perf_counter()
    trace = []
    for epoch in range(1, EPOCHS + 1):
        begin = perf_counter()
        backbone.memory_bank.__init_memory_bank__()
        model.eval()
        prefix(warmup)
        model.train()
        loss_sum = 0.0
        for step, rows in enumerate(train, 1):
            source, target, stamps, ids = src[rows], dst[rows], times[rows], edge_ids[rows]
            count = len(ids)
            perturb = rng.integers(0, 3, size=count)
            alternative_targets = np.where(perturb == 0, rng.choice(hosts, size=count), target)
            alternative_times = np.where(perturb == 2, rng.integers(times[train_start],
                                                                times[val_start - 1] + 1, size=count), stamps)
            context = edge_features[torch.from_numpy(ids)]
            permuted = context[torch.from_numpy(rng.permutation(count))]
            alternative_context = torch.where(torch.from_numpy(perturb[:, None] == 1), permuted, context)
            # The native TGN computes contrasts before genuine events write memory.
            alt_src, alt_dst = embeddings(source, alternative_targets, alternative_times, None)
            genuine_src, genuine_dst = embeddings(source, target, stamps, ids)
            genuine = head(genuine_src, genuine_dst, context).squeeze(-1)
            contrast = head(alt_src, alt_dst, alternative_context).squeeze(-1)
            # Preserve the released trainer's sigmoid followed by BCEWithLogitsLoss.
            predictions = torch.cat((genuine, contrast)).sigmoid()
            loss = objective(predictions, torch.cat((torch.ones_like(genuine), torch.zeros_like(contrast))))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            backbone.memory_bank.detach_memory_bank()
            loss_sum += loss.item() * count
            if step % 500 == 0:
                print(f"Poštuvan TGN {pair}: epoch {epoch}/{EPOCHS}, "
                      f"{rows.stop - train_start:,}/{val_start - train_start:,} targets", flush=True)
        trace.append({"epoch": epoch, "targets": val_start - train_start,
                      "loss": loss_sum / (val_start - train_start), "seconds": perf_counter() - begin})
        if not np.isfinite(trace[-1]["loss"]):
            raise ValueError(f"Nonfinite loss for Poštuvan TGN {pair}")
        print(f"Poštuvan TGN {pair}: epoch {epoch}/{EPOCHS} complete in {trace[-1]['seconds']:.1f}s",
              flush=True)
    fitting = perf_counter() - started

    # Checkpoints contain learned parameters and reset memory. Rebuild state
    # from the observation prefix under the final frozen parameters.
    backbone.memory_bank.__init_memory_bank__()
    checkpoint = output / "checkpoint.pt"
    torch.save({"epoch": EPOCHS, "model": model.state_dict()}, checkpoint)
    restored = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if restored["epoch"] != EPOCHS:
        raise ValueError("Wrong epoch in the restored Poštuvan TGN checkpoint")
    model.load_state_dict(restored["model"])
    model.eval()
    backbone.set_neighbor_sampler(full_history)
    started = perf_counter()
    prefix(warmup)
    prefix(train)
    replay_seconds = perf_counter() - started
    started = perf_counter()
    scores = np.empty(len(times) - val_start, dtype=np.float32)
    with torch.no_grad():
        for rows in validation:
            ids = edge_ids[rows]
            left, right = embeddings(src[rows], dst[rows], times[rows], ids)
            logits = head(left, right, edge_features[torch.from_numpy(ids)]).squeeze(-1)
            scores[rows.start - val_start:rows.stop - val_start] = -logits.numpy()
    return scores, {"feature_and_history_preparation_seconds": preparation,
                    "parameter_fit_seconds": fitting, "frozen_prefix_replay_seconds": replay_seconds,
                    "validation_scoring_seconds": perf_counter() - started,
                    "stream_replay_and_validation_scoring_seconds": None, "training_trace": trace}

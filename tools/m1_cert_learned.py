"""Use the pinned GraphMixer and DyGFormer baselines on CERT observations."""

from time import perf_counter
from types import MethodType

import numpy as np
import pandas as pd
import torch
from torch import nn

from models.DyGFormer import DyGFormer
from models.GraphMixer import GraphMixer
from models.modules import ContextualLinkPredictor
from utils.DataLoader import Data, EmbeddingWithProjection
from utils.utils import get_neighbor_sampler

from file_context import SOURCES
from file_context_matched_r import digest
from file_context_order import ACTIONS
from prepare_m1_splits import MARKS
from run_m1_baselines import BATCH, EPOCHS, LEARNING_RATE, SEED, THREADS


GRAPHMIXER_NEIGHBORS = 20
GRAPHMIXER_TIME_GAP = 2_000


class ConstantNodeGraphMixer(GraphMixer):
    """Evaluate the native GraphMixer formula for its zero raw node inputs."""

    def compute_node_temporal_embeddings(self, node_ids, node_interact_times,
                                         num_neighbors=20, time_gap=2000):
        neighbors, edges, times = self.neighbor_sampler.get_historical_neighbors(
            node_ids, node_interact_times, num_neighbors
        )
        edge_features = self.edge_raw_features[torch.from_numpy(edges)]
        lag = torch.from_numpy(node_interact_times[:, None] - times).float()
        time_features = self.time_encoder(timestamps=lag)
        time_features[torch.from_numpy(neighbors == 0)] = 0
        tokens = self.projection_layer(torch.cat((edge_features, time_features), dim=-1))
        for mixer in self.mlp_mixers:
            tokens = mixer(input_tensor=tokens)
        node = self.node_raw_features[torch.from_numpy(node_ids)]
        # Every projected neighbor (including padding) equals the same bias.
        # The native softmax weights sum to one, then mean divides by time_gap.
        node = node + node / time_gap
        return self.output_layer(torch.cat((tokens.mean(dim=1), node), dim=1))


def count_appearances(self, src_padded_nodes_neighbor_ids, dst_padded_nodes_neighbor_ids):
    src, dst = src_padded_nodes_neighbor_ids, dst_padded_nodes_neighbor_ids
    shared = src[:, :, None] == dst[:, None, :]
    src_count = np.stack(((src[:, :, None] == src[:, None, :]).sum(axis=2),
                          shared.sum(axis=2)), axis=-1).astype(np.float32)
    dst_count = np.stack((shared.sum(axis=1),
                          (dst[:, :, None] == dst[:, None, :]).sum(axis=2)),
                         axis=-1).astype(np.float32)
    src_count[src == 0] = 0
    dst_count[dst == 0] = 0
    return torch.from_numpy(src_count), torch.from_numpy(dst_count)


def inputs(observed, times, *, action_schema=ACTIONS, mark_columns=MARKS):
    users, user_ids = pd.factorize(observed["user"])
    hosts, host_ids = pd.factorize(observed["pc"])
    src, dst = users + 1, hosts + len(user_ids) + 1
    # The upstream sampler and padding use float32 timestamps. An offset
    # preserves individual source seconds on these development folds.
    times = times - times[0]
    if times[-1] >= 2**24:
        raise ValueError("The upstream float32 history arrays cannot represent every second")
    nodes = np.zeros((len(user_ids) + len(host_ids) + 1, 1), dtype=np.float32)
    action_ids = {key: j for j, key in enumerate(action_schema)}
    actions = np.fromiter((action_ids[key] for key in zip(observed["relation"], observed["activity"])),
                          dtype=np.int64, count=len(observed))
    marks = np.zeros((len(times) + 1, len(action_schema) + len(mark_columns)), dtype=np.float32)
    marks[np.arange(1, len(times) + 1), actions] = 1
    for j, name in enumerate(mark_columns, len(action_schema)):
        marks[1:, j] = observed[name].astype(str).eq("True").to_numpy()
    return src, dst, times, nodes, marks


def history(src, dst, times, stop):
    return get_neighbor_sampler(
        data=Data(src[:stop], dst[:stop], times[:stop], np.arange(1, stop + 1), np.ones(stop)),
        sample_neighbor_strategy="recent",
    )


def make_model(name, nodes, marks, sampler):
    dim = 60 if name == "GraphMixer" else 50
    # Match the upstream zero node-feature input width and trainable projection.
    node_features = EmbeddingWithProjection(np.repeat(nodes, dim, axis=1), dim)
    edge_features = EmbeddingWithProjection(marks, dim)
    common = {"node_raw_features": node_features, "edge_raw_features": edge_features,
              "neighbor_sampler": sampler, "time_feat_dim": dim, "device": "cpu"}
    if name == "GraphMixer":
        backbone = ConstantNodeGraphMixer(**common, num_tokens=GRAPHMIXER_NEIGHBORS,
                                          num_layers=2, dropout=0.4)
    else:
        backbone = DyGFormer(**common, channel_embedding_dim=20, patch_size=1,
                             num_layers=1, num_heads=2, dropout=0.1, max_input_sequence_length=32)
        encoder = backbone.neighbor_co_occurrence_encoder
        encoder.count_nodes_appearances = MethodType(count_appearances, encoder)
    head = ContextualLinkPredictor(dim, dim, dim, dim, 1)
    return nn.Sequential(backbone, head)


def compatibility(model, source, target, times, context):
    backbone, head = model
    options = {"num_neighbors": GRAPHMIXER_NEIGHBORS, "time_gap": GRAPHMIXER_TIME_GAP} if isinstance(
        backbone, GraphMixer
    ) else {}
    left, right = backbone.compute_src_dst_node_temporal_embeddings(source, target, times, **options)
    return head(left, right, context).squeeze(-1)


def score_model(model, src, dst, times, stop):
    model[0].set_neighbor_sampler(history(src, dst, times, len(times)))
    model.eval()
    scores = np.empty(len(times) - stop, dtype=np.float32)
    with torch.no_grad():
        for lo in range(stop, len(times), BATCH):
            hi = min(lo + BATCH, len(times))
            context = model[0].edge_raw_features[torch.arange(lo + 1, hi + 1)]
            logits = compatibility(model, src[lo:hi], dst[lo:hi], times[lo:hi], context)
            scores[lo - stop:hi - stop] = -logits.numpy()
    return scores


def fit_model(name, pair, observed, times, start, stop, output, *, r_on=False, configure_threads=True,
              preserve_positions=True, expected_coverage=None, action_schema=ACTIONS, mark_columns=MARKS,
              relation_names=SOURCES, validation_metric=None):
    if configure_threads:
        torch.set_num_threads(THREADS)
        torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    began = perf_counter()
    src, dst, times, nodes, marks = inputs(observed, times, action_schema=action_schema, mark_columns=mark_columns)
    training_history = history(src, dst, times, stop)
    model = make_model(name, nodes, marks, training_history)
    initial = digest(*(value.detach().numpy() for value in model.state_dict().values()))
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    objective = nn.BCEWithLogitsLoss()
    host_support = np.unique(dst[start:stop])
    plan = None
    r_details = {}
    if r_on:
        from m1_cert_r import R_WEIGHT, auxiliary_loss, build_swap_plan

        relation_codes = {name: i for i, name in enumerate(relation_names)}
        relations = observed["relation"].map(relation_codes).to_numpy(dtype=np.int64)
        width = GRAPHMIXER_NEIGHBORS if name == "GraphMixer" else model[0].max_input_sequence_length - 1
        plan = build_swap_plan(name, relations, src, dst, times, marks, start, stop, width, SEED,
                               preserve_positions=preserve_positions, relation_names=relation_names)
        if expected_coverage is not None and plan.coverage != expected_coverage:
            raise ValueError(f"{name} {pair}: training swap coverage differs from the audited plan")
        r_details = {"swap_coverage": plan.coverage, "r_weight": R_WEIGHT}
        dropout_rng = torch.Generator().manual_seed(SEED + 1)
        print(f"{name} {pair}: admitted {plan.admitted.sum():,}/{stop - start:,} R swaps", flush=True)
    preparation = perf_counter() - began

    began = perf_counter()
    trace = []
    checkpoint = output / "checkpoint.pt"
    selected_epoch = EPOCHS
    best_metric = -np.inf
    selected_scores = None
    for epoch in range(1, EPOCHS + 1):
        started = perf_counter()
        model.train()
        loss_sum = 0.0
        r_rows = r_loss_sum = 0
        for batch, lo in enumerate(range(start, stop, BATCH), 1):
            hi = min(lo + BATCH, stop)
            count = hi - lo
            users, hosts, clock = src[lo:hi], dst[lo:hi], times[lo:hi]
            context = model[0].edge_raw_features[torch.arange(lo + 1, hi + 1)]
            perturb = rng.integers(0, 3, size=count)
            change_host, change_context, change_time = (perturb == i for i in range(3))
            alternate_hosts = np.where(change_host, rng.choice(host_support, size=count), hosts)
            alternate_times = np.where(change_time, rng.integers(times[start], times[stop - 1] + 1,
                                                                  size=count), clock)
            permuted = context[torch.from_numpy(rng.permutation(count))]
            alternate_context = torch.where(torch.from_numpy(change_context[:, None]), permuted, context)
            genuine = compatibility(model, users, hosts, clock, context)
            contrast = compatibility(model, users, alternate_hosts, alternate_times, alternate_context)
            # The pinned trainer passes sigmoid outputs into BCEWithLogitsLoss.
            predictions = torch.cat((genuine, contrast)).sigmoid()
            loss = objective(predictions, torch.cat((torch.ones_like(genuine), torch.zeros_like(contrast))))
            ordinary_loss = loss
            if plan is not None:
                extra, eligible = auxiliary_loss(model, name, compatibility, plan, lo, hi,
                                                 users, hosts, clock, context, genuine, dropout_rng)
                if extra is not None:
                    loss = loss + R_WEIGHT * extra
                    r_rows += eligible
                    r_loss_sum += extra.item() * eligible
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += ordinary_loss.item() * count
            if batch % 500 == 0:
                print(f"{name} {pair}: epoch {epoch}/{EPOCHS}, {hi - start:,}/{stop - start:,} targets",
                      flush=True)
        trace.append({"epoch": epoch, "loss": loss_sum / (stop - start), "seconds": perf_counter() - started})
        if not np.isfinite(trace[-1]["loss"]):
            raise ValueError(f"Nonfinite loss for {name} {pair}")
        if plan is not None:
            if r_rows != plan.admitted.sum() or not np.isfinite(r_loss_sum):
                raise ValueError(f"Incorrect R coverage or nonfinite R loss for {name} {pair}")
            trace[-1].update(r_swaps=int(r_rows), r_loss=r_loss_sum / r_rows if r_rows else None)
        if validation_metric is not None:
            scores = score_model(model, src, dst, times, stop)
            model[0].set_neighbor_sampler(training_history)
            value = float(validation_metric(scores))
            if not np.isfinite(value):
                raise ValueError("The validation checkpoint metric must be finite")
            trace[-1]["selection_metric"] = value
            if value > best_metric:
                best_metric, selected_epoch, selected_scores = value, epoch, scores
                torch.save({"epoch": epoch, "model": model.state_dict()}, checkpoint)
        print(f"{name} {pair}: epoch {epoch}/{EPOCHS} complete in {trace[-1]['seconds']:.1f}s", flush=True)
    fitting = perf_counter() - began
    if validation_metric is None:
        torch.save({"epoch": selected_epoch, "model": model.state_dict()}, checkpoint)
    restored = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if restored["epoch"] != selected_epoch:
        raise ValueError("Unexpected checkpoint epoch")
    model.load_state_dict(restored["model"])

    began = perf_counter()
    scores = score_model(model, src, dst, times, stop)
    if selected_scores is not None:
        np.testing.assert_array_equal(scores, selected_scores)
    return scores, {
        "feature_and_history_preparation_seconds": preparation,
        "parameter_fit_seconds": fitting,
        "validation_scoring_seconds": perf_counter() - began,
        "stream_replay_and_validation_scoring_seconds": None,
        "initialization_sha256": initial, "selected_epoch": selected_epoch,
        "training_trace": trace, **r_details,
    }

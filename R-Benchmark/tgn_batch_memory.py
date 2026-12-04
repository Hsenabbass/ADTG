import numpy as np
import torch

from models_r import PostuvanTGN


class BatchMemory:
    """Index freshly updated memory rows by the original node IDs."""

    def __init__(self, nodes, values):
        self.nodes = nodes
        self.values = values

    def __getitem__(self, ids):
        return self.values[torch.from_numpy(np.searchsorted(self.nodes, ids.numpy()))]


class CachedHistory:
    def __init__(self, arrays):
        self.arrays = arrays

    def get_historical_neighbors(self, **query):
        return self.arrays


class CompactTGN(PostuvanTGN):
    """Use the upstream one-layer TGN with memory updates scoped to its reads."""

    def compute_src_dst_node_temporal_embeddings(
        self, src_node_ids, dst_node_ids, node_interact_times, edge_ids,
        edges_are_positive=True, num_neighbors=20,
    ):
        sampler = self.neighbor_sampler
        endpoints = np.concatenate((src_node_ids, dst_node_ids))
        clock = np.tile(node_interact_times, 2)
        arrays = sampler.get_historical_neighbors(endpoints, clock, num_neighbors)
        self._query_nodes = np.union1d(endpoints, arrays[0])
        self.embedding_module.neighbor_sampler = CachedHistory(arrays)
        try:
            return super().compute_src_dst_node_temporal_embeddings(
                src_node_ids, dst_node_ids, node_interact_times, edge_ids,
                edges_are_positive, num_neighbors,
            )
        finally:
            self.embedding_module.neighbor_sampler = sampler

    def get_updated_memories(self, node_ids, node_raw_messages):
        nodes = self._query_nodes
        bank = self.memory_bank
        pending, messages, times = self.message_aggregator.aggregate_messages(nodes, node_raw_messages)
        values = bank.node_memories.detach()[torch.from_numpy(nodes)]
        if len(pending):
            ids = torch.from_numpy(pending)
            stamps = torch.from_numpy(times).float()
            if not torch.all(bank.node_last_updated_times[ids] <= stamps):
                raise ValueError("TGN queried a pending memory update from the past")
            positions = torch.from_numpy(np.searchsorted(nodes, pending))
            updated = self.memory_updater.memory_updater(messages, values[positions])
            values = values.index_copy(0, positions, updated)
        return BatchMemory(nodes, values), None

    def detach_batch(self, src, dst):
        bank = self.memory_bank
        bank.node_memories.detach_()
        for node in np.union1d(src, dst):
            bank.node_raw_messages[node] = [
                (value.detach(), stamp) for value, stamp in bank.node_raw_messages[node]
            ]

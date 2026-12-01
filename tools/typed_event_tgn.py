"""A strict-prefix TGN-id on a typed user–computer interaction graph."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


@dataclass
class EventGraph:
    time: np.ndarray
    source: np.ndarray
    destination: np.ndarray
    action: np.ndarray
    file_index: np.ndarray
    node_count: int


def event_graph(logs, actions):
    """Represent each observation by one directed, typed temporal edge."""
    n_users = max(int(frame["user_key"].max()) for frame in logs.values()) + 1
    n_hosts = max(int(frame["host_key"].max()) for frame in logs.values()) + 1
    kinds = {}
    for source, frame in logs.items():
        codes = {action: i for i, (kind, action) in enumerate(actions) if kind == source}
        encoded = frame["activity"].map(codes)
        if encoded.isna().any():
            raise ValueError(f"Unknown action in {source}")
        kinds[source] = encoded.to_numpy(dtype=np.int64)
    time = np.concatenate([frame["time"].to_numpy() for frame in logs.values()])
    order = np.argsort(time, kind="stable")
    sources = np.concatenate([frame["user_key"].to_numpy() for frame in logs.values()])
    hosts = np.concatenate([frame["host_key"].to_numpy() for frame in logs.values()])
    file_indices = np.concatenate([
        np.arange(len(frame)) if name == "file" else np.full(len(frame), -1, dtype=np.int64)
        for name, frame in logs.items()
    ])
    return EventGraph(time[order], sources[order], hosts[order] + n_users,
                      np.concatenate(list(kinds.values()))[order], file_indices[order], n_users + n_hosts)


@dataclass
class Wave:
    source: torch.Tensor
    destination: torch.Tensor
    recipients: torch.Tensor
    inverse: torch.Tensor
    counts: torch.Tensor
    features: torch.Tensor
    elapsed: torch.Tensor
    file_rows: torch.Tensor
    file_indices: torch.Tensor


@dataclass
class Block:
    nodes: torch.Tensor
    waves: list[Wave]


def timestamp_waves(source, destination, times, last_seen):
    """Assign independent timestamp groups to waves while preserving each node's history."""
    groups = np.r_[0, np.flatnonzero(np.diff(times)) + 1, len(times)].tolist()
    u, v, t = source.tolist(), destination.tolist(), times.tolist()
    levels = [0] * len(last_seen)
    wave = np.empty(len(times), dtype=np.int64)
    elapsed = np.empty((2, len(times)), dtype=np.float32)
    for first, stop in zip(groups, groups[1:]):
        stamp = t[first]
        if stop == first + 1:
            a, b = u[first], v[first]
            level = 1 + max(levels[a], levels[b])
            wave[first] = level
            elapsed[0, first] = 0 if last_seen[a] < 0 else (stamp - last_seen[a]) / 3600
            elapsed[1, first] = 0 if last_seen[b] < 0 else (stamp - last_seen[b]) / 3600
            last_seen[a] = last_seen[b] = stamp
            levels[a] = levels[b] = level
        else:
            touched = set(u[first:stop]) | set(v[first:stop])
            level = 1 + max(levels[node] for node in touched)
            wave[first:stop] = level
            for row in range(first, stop):
                a, b = u[row], v[row]
                elapsed[0, row] = 0 if last_seen[a] < 0 else (stamp - last_seen[a]) / 3600
                elapsed[1, row] = 0 if last_seen[b] < 0 else (stamp - last_seen[b]) / 3600
            for node in touched:
                last_seen[node] = stamp
                levels[node] = level
    return wave, elapsed


def block(graph, first, stop, last_seen, action_count):
    source = graph.source[first:stop]
    destination = graph.destination[first:stop]
    wave, elapsed = timestamp_waves(source, destination, graph.time[first:stop], last_seen)
    nodes, local = np.unique(np.r_[source, destination], return_inverse=True)
    u, v = np.split(local, 2)
    order = np.argsort(wave, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(wave[order])) + 1, len(wave)]
    one_hot = np.eye(action_count, dtype=np.float32)[graph.action[first:stop]]
    waves = []
    for a, b in zip(starts, starts[1:]):
        rows = order[a:b]
        u_rows, v_rows = u[rows], v[rows]
        receivers, inverse, counts = np.unique(
            np.r_[u_rows, v_rows], return_inverse=True, return_counts=True
        )
        targets = graph.file_index[first + rows]
        file_rows = np.flatnonzero(targets >= 0)
        waves.append(Wave(
            torch.from_numpy(u_rows), torch.from_numpy(v_rows),
            torch.from_numpy(receivers), torch.from_numpy(inverse),
            torch.from_numpy(counts.astype(np.float32)).unsqueeze(1),
            torch.from_numpy(one_hot[rows]),
            torch.from_numpy(elapsed[:, rows].reshape(-1, 1)),
            torch.from_numpy(file_rows), torch.from_numpy(targets[file_rows]),
        ))
    return Block(torch.from_numpy(nodes), waves)


def build_schedule(graph, splits, block_size, action_count):
    """Build one chronological block stream per period, without breaking timestamp ties."""
    last_seen = [-1] * graph.node_count
    result = []
    for first, end in zip(splits, splits[1:]):
        blocks = []
        while first < end:
            stop = min(first + block_size, end)
            if stop < end:
                stop = int(np.searchsorted(graph.time, graph.time[stop - 1], side="right"))
            if stop > end:
                raise ValueError("Period boundary bisects a timestamp group")
            blocks.append(block(graph, first, stop, last_seen, action_count))
            first = stop
        result.append(blocks)
    return result


class TGNIdentity(nn.Module):
    """Standard identity-message, mean-aggregate TGN with a GRU memory update."""

    def __init__(self, memory_size, time_size, action_count, focal_size):
        super().__init__()
        self.memory_size = memory_size
        self.clock = nn.Linear(1, time_size)
        with torch.no_grad():
            self.clock.weight[:, 0] = torch.logspace(0, -4, time_size)
            self.clock.bias.zero_()
        self.update = nn.GRUCell(2 * memory_size + time_size + action_count, memory_size)
        self.decoder = nn.Sequential(nn.Linear(2 * memory_size + focal_size, 24),
                                     nn.ReLU(), nn.Linear(24, 1))

    def process(self, spec, state, focal=None):
        memory = state.index_select(0, spec.nodes)
        scores, indices = [], []
        for wave in spec.waves:
            source = memory.index_select(0, wave.source)
            dest = memory.index_select(0, wave.destination)
            if focal is not None and wave.file_indices.numel():
                inputs = torch.cat((source[wave.file_rows], dest[wave.file_rows],
                                    focal[wave.file_indices]), dim=1)
                scores.append(self.decoder(inputs).squeeze(1))
                indices.append(wave.file_indices)
            elapsed = self.clock(wave.elapsed).cos()
            messages = torch.cat((torch.cat((source, dest)), torch.cat((dest, source)), elapsed,
                                  torch.cat((wave.features, wave.features))), dim=1)
            averaged = messages.new_zeros((len(wave.recipients), messages.shape[1]))
            averaged = averaged.index_add(0, wave.inverse, messages) / wave.counts
            updated = self.update(averaged, memory.index_select(0, wave.recipients))
            memory = memory.index_copy(0, wave.recipients, updated)
        return memory, scores, indices


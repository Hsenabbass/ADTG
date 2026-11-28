"""Forecast the next observed action and waiting-time bin on a directed pair."""

from bisect import bisect_right

import numpy as np
import torch
from torch import nn

from src.models.history import ACTIONS, NS, SCOPES
from src.models.history_inputs import _calendar
from src.models.one_hop import RELATION_NAMES, OneHopConfig, OneHopReplay

# Geometric bins distinguish short and long intervals on a relative scale.
GAP_EDGES = tuple(2**i for i in range(22))
N_ACTIONS = sum(map(len, ACTIONS))
N_BINS = len(GAP_EDGES) + 1
GROUP_WIDTH = 3 + 3 * N_ACTIONS
WIDTH = 5 + len(RELATION_NAMES) * (6 + len(SCOPES) * GROUP_WIDTH)


def forecast_example(replay, event):
    """The distribution is anchored immediately after the pair's previous timestamp group."""
    replay.require_target(event, event.split)
    earlier = []
    for relation in range(len(RELATION_NAMES)):
        pair, _, _ = replay._scope_prefixes(event.pair, relation, event.time)
        if pair.count:
            earlier.append(pair.at(pair.count - 1).time)
    x = np.zeros(WIDTH, dtype=np.float32)
    if not earlier:
        return x, event.action, -1
    anchor = max(earlier)
    x[:5] = (1, *_calendar(anchor))
    offset = 5
    for relation in RELATION_NAMES:
        block = replay._relation(anchor + 1, event.pair, relation)
        x[offset:offset + 6] = block.elapsed
        offset += 6
        for group in block.groups:
            x[offset:offset + 3] = group.scalars
            offset += 3
            if len(group.rows):
                ages = group.rows[:, len(SCOPES)]
                actions = group.rows[:, -N_ACTIONS:]
                x[offset:offset + N_ACTIONS] = actions.mean(axis=0)
                x[offset + N_ACTIONS:offset + 2*N_ACTIONS] = ages @ actions / len(ages)
                # Multi-hot most recent actions, including all equally aged retained edges.
                x[offset + 2*N_ACTIONS:offset + 3*N_ACTIONS] = actions[ages == ages.min()].max(axis=0)
            offset += 3*N_ACTIONS
    gap = bisect_right(GAP_EDGES, (event.time - anchor) / NS)
    return x, event.action, gap


class NextActionTime:
    def __init__(self, seed, guard):
        self.guard = guard
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.network = nn.Sequential(nn.Linear(WIDTH, 64), nn.ReLU(),
                                         nn.Linear(64, N_ACTIONS * N_BINS))

    def bind(self, frames):
        self.replay = OneHopReplay(frames["warmup"], frames["train"], frames.get("val"),
                                   config=OneHopConfig(latest=16))

    def reset_state(self):
        self.replay.reset()

    def update_state(self, batch):
        self.replay._seek(self.replay.checked_batch_end(batch, self.guard))

    def examples(self, stop):
        while self.replay.committed < stop:
            for event in self.replay.next_group():
                yield forecast_example(self.replay, event)
            self.replay.commit()

    def losses(self, x, action, gap):
        logits = self.network(x).reshape(-1, N_ACTIONS, N_BINS)
        joint = logits.flatten(1).log_softmax(1).reshape_as(logits)
        observed_action = joint[torch.arange(len(x)), action]
        observed_bin = observed_action.gather(1, gap.clamp(min=0)[:, None]).squeeze(1)
        return -torch.where(gap >= 0, observed_bin, observed_action.logsumexp(1))

    @torch.inference_mode()
    def score_and_update(self, batch):
        start = self.replay.committed
        stop = self.replay.checked_batch_end(batch, self.guard)
        try:
            x, action, gap = zip(*self.examples(stop))
            return self.losses(torch.from_numpy(np.stack(x)), torch.tensor(action),
                               torch.tensor(gap)).numpy().astype(np.float64)
        except Exception:
            self.replay._seek(start)
            raise

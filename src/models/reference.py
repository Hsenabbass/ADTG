"""Gate E separated-view temporal attention and event-only reference score."""

from dataclasses import dataclass
from math import sqrt

import torch
from torch import nn

from src.models.history import SCOPES
from src.models.history_inputs import VIEWS


@dataclass(frozen=True, slots=True)
class EncoderConfig:
    width: int = 64
    heads: int = 4
    score_width: int = 64
    norm_eps: float = 1e-5
    views: tuple[str, ...] = VIEWS

    def __post_init__(self):
        if min(self.width, self.heads, self.score_width) <= 0 or self.width % self.heads:
            raise ValueError("Encoder width must be positive and divisible by the head count")
        if not 0 < self.norm_eps < 1:
            raise ValueError("Layer normalization epsilon must be between zero and one")
        if not self.views or tuple(view for view in VIEWS if view in self.views) != self.views:
            raise ValueError("Supply a nonempty canonical subset of views")


class MultiHeadMessage(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.head_width = width // heads
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.output = nn.Linear(width, width)

    def forward(self, anchor, neighbors, valid):
        n, k, d = neighbors.shape
        q = self.query(anchor).reshape(n, self.heads, self.head_width)
        keys = self.key(neighbors).reshape(n, k, self.heads, self.head_width).transpose(1, 2)
        values = self.value(neighbors).reshape(n, k, self.heads, self.head_width).transpose(1, 2)
        mask = valid[:, None, :]
        any_valid = mask.any(dim=-1, keepdim=True)
        scores = (q.unsqueeze(2) * keys).sum(dim=-1) / sqrt(self.head_width)
        scores = scores.masked_fill(~mask, -torch.inf)
        scores = torch.where(any_valid, scores, 0.0)
        weights = torch.softmax(scores, dim=-1).masked_fill(~mask, 0.0)
        message = (weights.unsqueeze(-1) * values).sum(dim=2).reshape(n, d)
        return self.output(message).masked_fill(~any_valid[:, 0], 0.0)


class TemporalLayer(nn.Module):
    def __init__(self, anchor_fields, neighbor_fields, config):
        super().__init__()
        d = config.width
        self.anchor = nn.Linear(anchor_fields, d)
        self.neighbor = nn.Linear(neighbor_fields, d)
        self.attention = MultiHeadMessage(d, config.heads)
        self.norm1 = nn.LayerNorm(d, eps=config.norm_eps)
        self.norm2 = nn.LayerNorm(d, eps=config.norm_eps)
        self.ffn = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d))

    def forward(self, anchor_fields, neighbor_fields, indices, mask):
        anchor = self.anchor(anchor_fields)
        if neighbor_fields.shape[0]:
            messages = self.neighbor(neighbor_fields)
            # Pad with a zero row after the real projections.
            messages = torch.cat((messages, messages.new_zeros((1, messages.shape[1]))))
            neighbors = messages.index_select(0, indices.flatten()).reshape(*indices.shape, -1)
            attention = self.attention(anchor, neighbors, mask)
        else:
            attention = torch.zeros_like(anchor)
        y = self.norm1(anchor + attention)
        return self.norm2(y + self.ffn(y))


def _one_hot(index, size):
    return tuple(int(i == index) for i in range(size))


def _edge_fields(node, view, *, summary):
    attributes = node.fields[view]
    if summary:
        attributes += node.summary_fields[view]
    return attributes + _one_hot(node.relation, 2) + _one_hot(node.scope, len(SCOPES))


def _tensor(rows, width, reference):
    if not rows:
        return reference.new_empty((0, width))
    return reference.new_tensor(rows)


def _flatten(groups, device):
    """Flatten ragged neighbor lists and build padded indices with a validity mask."""
    rows = [node for group in groups for node in group]
    pad = len(rows)
    width = max(1, max(map(len, groups), default=0))
    indices = []
    start = 0
    for group in groups:
        end = start + len(group)
        indices.append(list(range(start, end)) + [pad] * (width - len(group)))
        start = end
    indexed = torch.tensor(indices, device=device, dtype=torch.long).reshape(len(groups), width)
    return rows, indexed, indexed != pad


class ViewEncoder(nn.Module):
    def __init__(self, current_fields, edge_fields, summary_fields, config):
        super().__init__()
        metadata = 2 + len(SCOPES)
        historical = edge_fields + 3 * summary_fields + metadata
        self.current = nn.Linear(current_fields + 2, config.width)
        self.history = TemporalLayer(historical, historical, config)
        self.root = TemporalLayer(summary_fields + metadata,
                                  config.width + edge_fields + metadata, config)

    def forward(self, current, roots, parents, children, root_links, parent_links, view):
        ref = self.current.weight
        current = self.current(_tensor(current, self.current.in_features, ref))
        root_fields = [
            node.summary_fields[view] + _one_hot(node.relation, 2) + _one_hot(node.scope, len(SCOPES))
            for node in roots
        ]
        if parents:
            parent_inputs = _tensor([_edge_fields(node, view, summary=True) for node in parents],
                                    self.history.anchor.in_features, ref)
            child_inputs = _tensor([_edge_fields(node, view, summary=True) for node in children],
                                   self.history.neighbor.in_features, ref)
            history = self.history(parent_inputs, child_inputs, *parent_links)
            relative = _tensor([_edge_fields(node, view, summary=False) for node in parents],
                               self.root.neighbor.in_features - ref.shape[0], ref)
            messages = torch.cat((history, relative), dim=-1)
        else:
            messages = ref.new_empty((0, self.root.neighbor.in_features))
        roots = self.root(_tensor(root_fields, self.root.anchor.in_features, ref),
                          messages, *root_links)
        return current, roots


class ReferenceEncoder(nn.Module):
    """Shared relation weights within each view and one event compatibility logit."""

    def __init__(self, vocabularies, window_count, *, config=EncoderConfig(), seed=42):
        super().__init__()
        self.vocabularies = vocabularies
        self.config = config
        categories = 6 + sum(map(len, vocabularies))
        current_widths = (2, 4, categories)
        edge_widths = (4, 8, categories)
        summaries = (2, window_count + 4, 2)
        d = config.width
        slots = len(SCOPES) * len(VIEWS)
        current_size = len(VIEWS) * (d + 1)
        history_size = slots * (d + 1)
        with torch.random.fork_rng(devices=[]):
            generator = torch.Generator(device="cpu").manual_seed(seed)
            self.views = nn.ModuleList(
                ViewEncoder(c, e, s, config)
                for c, e, s in zip(current_widths, edge_widths, summaries)
            )
            self.cross_query = nn.Linear(current_size + history_size, d)
            self.cross_attention = MultiHeadMessage(d, config.heads)
            self.slot_tags = nn.Parameter(torch.empty(slots, d))
            self.head = nn.Sequential(nn.Linear(current_size + 2 * history_size + d + 1,
                                                config.score_width),
                                      nn.ReLU(), nn.Linear(config.score_width, 1))
            for layer in self.modules():
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight, generator=generator)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)
            nn.init.xavier_uniform_(self.slot_tags, generator=generator)

    def forward(self, examples):
        if not examples:
            return self.slot_tags.new_empty((0,))
        if any(example.vocabularies != self.vocabularies for example in examples):
            raise ValueError("Input category vocabulary differs from the fitted reference")
        encoded = [example.features(self.config.views) for example in examples]
        roots = [node for _, _, _, histories in encoded for scopes in histories for node in scopes]
        device = self.slot_tags.device
        parents, *root_links = _flatten([node.children for node in roots], device)
        children, *parent_links = _flatten([node.children for node in parents], device)
        scope_mask = torch.tensor([node.available for node in roots], device=device, dtype=torch.bool)
        current_vectors, history_vectors, history_masks = [], [], []
        n, d = len(examples), self.config.width
        for view, (name, encoder) in enumerate(zip(VIEWS, self.views)):
            if name in self.config.views:
                inputs = [current[view] + _one_hot(rel, 2) for current, _, rel, _ in encoded]
                current, history = encoder(inputs, roots, parents, children,
                                           root_links, parent_links, view)
                valid = scope_mask
            else:
                current = self.slot_tags.new_zeros((n, d))
                history = self.slot_tags.new_zeros((len(roots), d))
                valid = torch.zeros_like(scope_mask)
            current_vectors.append(current)
            history_vectors.append(history.masked_fill(~valid[:, None], 0.0)
                                   .reshape(n, 2, len(SCOPES), d))
            history_masks.append(valid.reshape(n, 2, len(SCOPES)))

        view_bits = self.slot_tags.new_tensor([name in self.config.views for name in VIEWS]).expand(n, -1)
        current = torch.cat((*current_vectors, view_bits), dim=-1)
        histories = torch.cat(history_vectors, dim=2)
        masks = torch.cat(history_masks, dim=2)
        joined = torch.cat((histories.flatten(2), masks.to(current.dtype)), dim=-1)
        query = self.cross_query(torch.cat((current, joined[:, 0]), dim=-1))
        other_valid = masks[:, 1]
        other = (histories[:, 1] + self.slot_tags).masked_fill(~other_valid[..., None], 0.0)
        cross = self.cross_attention(query, other, other_valid)
        score_input = torch.cat((current, joined[:, 0], joined[:, 1], cross,
                                 other_valid.any(dim=1, keepdim=True).to(current.dtype)), dim=-1)
        return self.head(score_input).squeeze(-1)

"""Gate E pre-projection features and order-independent input identity."""

from dataclasses import dataclass, replace
from functools import lru_cache
from math import cos, log1p, pi, sin
from struct import Struct

from src.models.history import ACTIONS, NS, Event, RelationHistory

VIEWS = ("S", "T", "C")
_FLOAT32 = Struct("<f")


def _float32(value):
    # Compare the same rounded inputs the approved float32 path will tensorize.
    return _FLOAT32.unpack(_FLOAT32.pack(value))[0]


def _log_count(count):
    return _float32(log1p(count))


@lru_cache(maxsize=8192)
def _calendar(time):
    day_ns = 86400 * NS
    day = time % day_ns
    # Unix epoch began on Thursday. Use Monday as day zero.
    week = (time + 3 * day_ns) % (7 * day_ns)
    return tuple(_float32(f(2 * pi * fraction))
                 for fraction in (day / day_ns, week / (7 * day_ns))
                 for f in (sin, cos))


def _age(cutoff, previous):
    if previous is None:
        return 0.0, True
    return _float32(log1p((cutoff - previous) / (3600 * NS))), False


def _one_hot(value, vocab):
    return tuple(int(value == item) for item in vocab)


def _attributes(event, vocabularies):
    return _attribute_fields(event.relation, event.action, event.role, event.department, vocabularies)


@lru_cache(maxsize=4096)
def _attribute_fields(relation, action, role, department, vocabularies):
    categories = tuple(
        code if code in vocab or code == -1 else -2
        for code, vocab in zip((role, department), vocabularies)
    )
    return (
        _one_hot(action, ACTIONS[relation])
        + _one_hot(categories[0], vocabularies[0] + (-1, -2))
        + _one_hot(categories[1], vocabularies[1] + (-1, -2))
    )


@lru_cache(maxsize=32768)
def _summary_features(summary, cutoff, mask):
    structure = (_log_count(summary.count), _log_count(summary.distinct)) if mask[0] else ()
    temporal = (
        tuple(map(_log_count, summary.rolling)) + _age(cutoff, summary.first) + _age(cutoff, summary.last)
        if mask[1] else ()
    )
    context = tuple(map(_log_count, summary.actions)) if mask[2] else ()
    return structure, temporal, context


def _join(left, right):
    return tuple(a + b for a, b in zip(left, right))


@dataclass(frozen=True, slots=True)
class FeatureNode:
    """One anchor and its messages. Fields are ordered S, T, C."""

    fields: tuple
    summary_fields: tuple
    relation: int
    scope: int
    available: bool
    children: tuple["FeatureNode", ...] = ()

    def visible(self, indices):
        children = tuple(sorted(child.visible(indices) for child in self.children)) if self.children else ()
        return (
            self.relation, self.scope, self.available,
            tuple((self.fields[i], self.summary_fields[i]) for i in indices),
            children,
        )


def _record_summary_fields(record, mask):
    cached = record._summary_fields.get(mask)
    if cached is not None:
        return cached
    summaries = ((), (), ())
    for summary in record.summaries:
        summaries = _join(summaries, _summary_features(summary, record.event.time, mask))
    record._summary_fields[mask] = summaries
    return summaries


def _node(record, context, parent_pair, parent_time, scope, vocabularies, mask):
    event = record.event
    pair = context.endpoints(event)
    structure = tuple(a == b for reference in (parent_pair, context.target_pair)
                      for a, b in zip(pair, reference))
    fields = (
        structure if mask[0] else (),
        (_calendar(event.time) + _age(parent_time, event.time) + _age(event.time, record.previous)
         if mask[1] else ()),
        _attributes(event, vocabularies) if mask[2] else (),
    )
    summaries = _record_summary_fields(record, mask)
    children = tuple(
        _node(child, context, pair, event.time,
              _relative_scope(child.event.pair, event.pair), vocabularies, mask)
        for child in record.children
    )
    return FeatureNode(fields, summaries, context.relation, scope, True, children)


def _relative_scope(pair, parent):
    if pair == parent:
        return 0
    return 1 if pair[0] == parent[0] else 2


def _encode_context(context, vocabularies, mask):
    key = vocabularies, mask
    cached = context._features.get(key)
    if cached is not None:
        return cached
    scopes = tuple(
        FeatureNode(
            ((), (), ()), _summary_features(scope.summary, context.cutoff, mask),
            context.relation, i, scope.summary.available,
            tuple(_node(record, context, context.target_pair, context.cutoff, i, vocabularies, mask)
                  for record in scope.records),
        )
        for i, scope in enumerate(context.scopes)
    )
    if len(context._features) < 8:
        context._features[key] = scopes
    return scopes


@dataclass(frozen=True, slots=True)
class ModelInput:
    """A current event plus two independently replaceable relation slots."""

    event: Event
    own: RelationHistory
    other: RelationHistory
    vocabularies: tuple[tuple[int, ...], tuple[int, ...]]

    @classmethod
    def build(cls, replay, event):
        return cls(
            event, replay.context(event, event.relation),
            replay.context(event, 1 - event.relation), replay.categories,
        )

    def replace_context(self, slot, context):
        if slot not in ("own", "other"):
            raise ValueError("Unknown relation slot")
        if (context.relation != getattr(self, slot).relation
                or context.target_pair != self.event.pair or context.cutoff != self.event.time):
            raise ValueError("Replacement does not fit the recipient slot")
        return replace(self, **{slot: context})

    def features(self, views=VIEWS):
        """Return masked current features and [own, other] trees for tensorization."""
        mask = _view_mask(views)
        current = (
            (1, 1) if mask[0] else (),
            _calendar(self.event.time) if mask[1] else (),
            _attributes(self.event, self.vocabularies) if mask[2] else (),
        )
        histories = tuple(_encode_context(context, self.vocabularies, mask)
                          for context in (self.own, self.other))
        return current, mask, self.event.relation, histories

    def visible(self, views=VIEWS, *, joint=False):
        return _visible(self.features(views), joint)

    def comparison_keys(self, views, match_joint):
        current, mask, relation, histories = self.features(views)
        contexts = (self.own, self.other)
        return _keys(lambda joint: (
            current, mask, relation,
            tuple(_context_visible(context, scopes, self.vocabularies, mask, joint)
                  for context, scopes in zip(contexts, histories)),
        ), match_joint)

    def context_keys(self, slot, views, match_joint):
        """Compare only the replaced branch when the other inputs are fixed."""
        mask = _view_mask(views)
        context = getattr(self, slot)
        scopes = _encode_context(context, self.vocabularies, mask)
        return _keys(lambda joint: _context_visible(context, scopes, self.vocabularies, mask, joint),
                     match_joint)


def _view_mask(views):
    if len(set(views)) != len(views) or not set(views) <= set(VIEWS):
        raise ValueError("Unknown or repeated view")
    return tuple(view in views for view in VIEWS)


def _keys(signature, match_joint):
    return (signature(False), signature(True)) if match_joint else (signature(False),)


def _visible(features, joint):
    current, mask, relation, histories = features
    return current, mask, relation, tuple(_visible_scopes(s, mask, joint) for s in histories)


def _context_visible(context, scopes, vocabularies, mask, joint):
    key = vocabularies, mask, joint
    cached = context._visible.get(key)
    if cached is not None:
        return cached
    visible = _visible_scopes(scopes, mask, joint)
    if len(context._visible) < 16:
        context._visible[key] = visible
    return visible


def _visible_scopes(scopes, mask, joint):
    indices = tuple(i for i, enabled in enumerate(mask) if enabled)
    paths = (indices,) if joint else tuple((i,) for i in indices)
    return tuple(tuple(node.visible(path) for node in scopes) for path in paths)

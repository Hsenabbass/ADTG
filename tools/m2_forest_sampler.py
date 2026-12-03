"""Matched forest-guided sampling for ordinary and cross-relation ADTG contrasts."""

from dataclasses import dataclass, replace
import hashlib

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.utils.validation import check_is_fitted
import torch

from file_context_order import ACTIONS
from m2_donor_activity import bounded_activity_choice
import matched_r_training as model
import three_relation_study as study
from typed_evidence import Query, SCOPES


TREES = 128
SAMPLES_PER_TREE = 512
DONOR_BATCH = 8_192
ORDINARY_RECENT = 8
ORDINARY_GUIDANCE_STREAM = 0
R_GUIDANCE_STREAM = 1
R_OFF_ARM = 'r-off'
R_ON_ARMS = ('first-admitted', 'forest-guided')
R_OFF_GUIDED_ARM = 'r-off-ordinary-guided'
ADAPTIVE_ARM = 'adaptive-activity'
R_ON_GUIDED_ARMS = (R_ON_ARMS[1], 'ordinary-guided', 'all-guided', ADAPTIVE_ARM)


@dataclass(frozen=True)
class ForestSamplerConfig:
    """Choose the R objective and which training contrasts use forest guidance."""

    r_on: bool = True
    guide_ordinary: bool = False
    guide_r: bool = True
    guided_fraction: float = 1.0

    def __post_init__(self):
        if not 0 <= self.guided_fraction <= 1:
            raise ValueError('The guided fraction must be between 0 and 1')

    @property
    def r_weight(self) -> float:
        return model.R_WEIGHT if self.r_on else 0.0

    @property
    def arms(self) -> tuple[str, ...]:
        if not self.r_on:
            return (R_OFF_ARM, R_OFF_GUIDED_ARM) if self.guide_ordinary else (R_OFF_ARM,)
        if self.guide_ordinary:
            return R_ON_ARMS[0], 'all-guided' if self.guide_r else 'ordinary-guided'
        return R_ON_ARMS if self.guide_r else R_ON_ARMS[:1]


@dataclass(frozen=True)
class RarityReference:
    relation: str
    columns: np.ndarray
    reference: np.ndarray
    forest: IsolationForest


@dataclass(frozen=True)
class OrdinaryReference:
    relation: str
    reference: np.ndarray
    forest: IsolationForest


def feature_matrix(focal, histories):
    return np.column_stack((focal, *histories))


def ordinary_rarity_references(index, events, genuine, fit_start):
    """Define whole-event forests for each focal relation using only warmup events."""
    references = []
    for source, name in enumerate(index.names):
        rows = np.flatnonzero(events[1][:fit_start] == source)
        if len(rows) < 2:
            raise ValueError(f'Warmup has too few focal events for {name}')
        values = example_matrix(genuine, rows)
        forest = IsolationForest(n_estimators=TREES, max_samples=min(SAMPLES_PER_TREE, len(rows)),
                                 random_state=study.SEED, n_jobs=1)
        references.append(OrdinaryReference(name, values, forest))
    return tuple(references)


def rarity_references(index, events, query, genuine, fit_start, *, allow_unsupported=False):
    """Define warmup inputs and unfitted forest estimators for each relation."""
    references = []
    for relation, (name, history) in enumerate(index.relations.items()):
        # Global history-window support is identical for both pairs at a target cutoff.
        columns = np.array([i for i, field in enumerate(history.fields) if field.dimension != 'support'])
        candidates = np.flatnonzero(events[1][:fit_start] != relation)
        rows = candidates[history.activity(query.take(candidates)).sum(axis=1) > 0]
        if len(rows) < 2 or not len(columns):
            if allow_unsupported:
                references.append(None)
                continue
            raise ValueError(f'Warmup has too little non-focal history support for {name}')
        features = genuine.histories[relation].numpy()[np.ix_(rows, columns)]
        forest = IsolationForest(n_estimators=TREES, max_samples=min(SAMPLES_PER_TREE, len(rows)),
                                 random_state=study.SEED, n_jobs=1)
        references.append(RarityReference(name, columns, features, forest))
    return tuple(references)


def new_models(genuine, n_actions=len(ACTIONS), *, config=ForestSamplerConfig()):
    """Construct a fresh TGN per configured arm from the same seeded weights."""
    networks = {}
    with torch.random.fork_rng(devices=[]):
        for arm in config.arms:
            torch.manual_seed(study.SEED)
            networks[arm] = model.RelationTGN(genuine, n_actions)
    return networks


def example_matrix(examples, rows):
    focal, histories = examples.read(rows)
    return feature_matrix(focal.numpy(), [block.numpy() for block in histories])


def endpoint_proposals(layer, query, standard, users, changed_side):
    """Propose earlier partners of the retained endpoint in the focal relation."""
    recent = layer.recent(query, SCOPES[1 - changed_side], ORDINARY_RECENT)
    partners = (layer.user, layer.computer)[changed_side][np.maximum(recent, 0)]
    original = (query.user, query.computer)[changed_side]
    offset = users if changed_side else 0
    distinct = (recent >= 0) & (partners != original[:, None]) & (partners + offset != standard[:, changed_side, None])
    earlier = np.tril(np.ones((ORDINARY_RECENT, ORDINARY_RECENT), dtype=bool), k=-1)
    repeated = (partners[:, :, None] == partners[:, None, :]) & earlier[None, :, :]
    row, slot = np.nonzero(distinct & ~np.any(repeated & distinct[:, None, :], axis=2))
    if np.any(layer.time[recent[row, slot]] >= query.time[row]):
        raise ValueError('Endpoint proposal used a tied or future event')
    user, computer = query.user[row], query.computer[row]
    if changed_side == 0:
        user = partners[row, slot]
    else:
        computer = partners[row, slot]
    return row, Query(query.time[row], user, computer)


def context_proposals(query, original, standard, marks, first_seen):
    """Return distinct previously observed signatures of the same focal relation."""
    available = (first_seen[None, :] < query.time[:, None])
    differs = np.any(marks[None, :, :] != original[:, None, :], axis=2)
    differs &= np.any(marks[None, :, :] != standard[:, None, :], axis=2)
    row, slot = np.nonzero(available & differs)
    return row, marks[slot]


def better_proposals(rows, gaps, standard_gap):
    """Keep the incumbent on ties, then prefer the first equally close proposal."""
    better = np.flatnonzero(gaps < standard_gap[rows])
    order = better[np.lexsort((better, gaps[better], rows[better]))]
    _, first = np.unique(rows[order], return_index=True)
    return order[first]


def guidance_mask(size, fraction, stream):
    """Assign each fitting row once using a stream independent of contrast generation."""
    rng = np.random.default_rng(np.random.SeedSequence(study.SEED, spawn_key=(stream,)))
    return rng.random(size) < fraction


def guide_ordinary(index, events, query, fields, genuine, first, stop, plan, references, guided_rows):
    """Rerank candidates without changing ordinary availability, kind, or endpoint role."""
    fit = query.take(slice(first, stop))
    relation = events[1][first:stop]
    baseline = plan.ordinary
    genuine_endpoints = model.endpoint_matrix(index, fit)
    changed = baseline.endpoints != genuine_endpoints
    if np.any(changed.all(axis=1)):
        raise ValueError('Ordinary structure must change exactly one endpoint')
    focal_marks = baseline.clock_marks.clone()
    histories = tuple(block.clone() for block in baseline.histories)
    endpoints = baseline.endpoints.copy()
    audit = {}
    for source, (name, layer) in enumerate(index.relations.items()):
        forest = references[source].forest
        source_rows = plan.ordinary_valid & (relation == source)
        source_marks = fields[events[1] == source, 4:]
        signatures, first_rows = np.unique(source_marks, axis=0, return_index=True)
        first_seen = layer.time[first_rows]
        audit[name] = {}
        for kind, mask, side in (('user', changed[:, 0], 0), ('computer', changed[:, 1], 1),
                                 ('context', ~changed.any(axis=1), None)):
            selected = np.flatnonzero(source_rows & mask)
            alternatives = guided_alternatives = improvements = replacements = 0
            standard_gap_sum = guided_gap_sum = 0.0
            batch = max(1, DONOR_BATCH // max(ORDINARY_RECENT, len(signatures)))
            for start in range(0, len(selected), batch):
                rows = selected[start:start + batch]
                observed = fit.take(rows)
                original = fields[first + rows]
                genuine_rarity = forest.score_samples(example_matrix(genuine, first + rows))
                standard_rarity = forest.score_samples(example_matrix(baseline, rows))
                standard_gap = np.abs(genuine_rarity - standard_rarity)
                standard_gap_sum += float(standard_gap.sum())
                if side is None:
                    candidate_rows, marks = context_proposals(observed, original[:, 4:],
                                                               baseline.clock_marks[rows, 4:].numpy(),
                                                               signatures, first_seen)
                    candidate_fields = original[candidate_rows].copy()
                    candidate_fields[:, 4:] = marks
                    candidate_histories = [block[first + rows[candidate_rows]].numpy()
                                           for block in genuine.histories]
                else:
                    candidate_rows, candidates = endpoint_proposals(layer, observed, baseline.endpoints[rows],
                                                                     index.users, side)
                    candidate_fields = original[candidate_rows]
                    if len(candidate_rows):
                        candidate_histories = [block.values for block in index.summarize(candidates).values()]
                guided_gap = standard_gap.copy()
                if len(candidate_rows):
                    candidate_rarity = forest.score_samples(feature_matrix(candidate_fields, candidate_histories))
                    candidate_gap = np.abs(genuine_rarity[candidate_rows] - candidate_rarity)
                    winners = better_proposals(candidate_rows, candidate_gap, standard_gap)
                    improvements += len(winners)
                    assigned = guided_rows[rows]
                    winners = winners[assigned[candidate_rows[winners]]]
                    offsets = candidate_rows[winners]
                    guided_gap[offsets] = candidate_gap[winners]
                    target = rows[offsets]
                    present = np.unique(candidate_rows)
                    alternatives += len(present)
                    guided_alternatives += int(assigned[present].sum())
                    replacements += len(target)
                    if side is None:
                        focal_marks[target] = torch.from_numpy(candidate_fields[winners])
                    else:
                        endpoints[target] = model.endpoint_matrix(index, candidates.take(winners))
                        for block, option in zip(histories, candidate_histories, strict=True):
                            block[target] = torch.from_numpy(option[winners])
                guided_gap_sum += float(guided_gap.sum())
            count = len(selected)
            audit[name][kind] = {'targets': count, 'targets_with_alternative': alternatives,
                                 'assigned_to_guidance': int(guided_rows[selected].sum()),
                                 'assigned_with_alternative': guided_alternatives,
                                 'targets_with_improvement': improvements,
                                 'changed': replacements,
                                 'control_mean_rarity_gap': standard_gap_sum / count if count else None,
                                 'guided_mean_rarity_gap': guided_gap_sum / count if count else None}
    ordinary = model.Examples(focal_marks, histories, endpoints)
    return replace(plan, ordinary=ordinary), audit


class ForestGuidance:
    """Rank the shared admitted proposal pool by difference in relation-only rarity."""

    def __init__(self, index, query, genuine, references, first, stop, guided_rows, *, activity=None):
        self.index, self.genuine, self.references, self.first = index, genuine, references, first
        self.query = query
        self.guided_rows = guided_rows
        self.activity = activity
        self.control_endpoints = model.endpoint_matrix(index, query.take(slice(first, stop)))
        self.guided_endpoints = self.control_endpoints.copy()
        self.relation = np.full(stop - first, -1, dtype=np.int64)
        self.proposal_count = np.zeros(stop - first, dtype=np.int64)
        self.alternative_available = np.zeros(stop - first, dtype=bool)
        self.improvement_available = np.zeros(stop - first, dtype=bool)
        self.control_gap = np.full(stop - first, np.nan)
        self.guided_gap = np.full(stop - first, np.nan)
        if activity is not None:
            self.adaptive_endpoints = self.control_endpoints.copy()
            self.adaptive_gap = np.full(stop - first, np.nan)
            self.activity_supported = np.zeros(stop - first, dtype=bool)
            self.activity_partial = np.zeros(stop - first, dtype=bool)
            self.activity_forest_match = np.zeros(stop - first, dtype=bool)
            self.activity_adaptive_match = np.zeros(stop - first, dtype=bool)
            self.activity_forest_distance = np.zeros(stop - first)
            self.activity_adaptive_distance = np.zeros(stop - first)
        self.pool_hash = hashlib.sha256()

    def observe(self, source, relation, rows, proposals, donors):
        if source == relation or not len(rows):
            raise ValueError('Forest guidance requires an admitted non-focal relation')
        history = self.index.relations[self.index.names[relation]]
        reference = self.references[relation]
        targets, control, inverse = np.unique(rows, return_index=True, return_inverse=True)
        if np.any(self.relation[targets] >= 0):
            raise ValueError('A training row requested multiple R replacements')
        original = self.genuine.histories[relation].numpy()[self.first + targets - getattr(self.genuine, 'first', 0)]
        if reference is not None:
            forest, columns = reference.forest, reference.columns
            genuine_rarity = -forest.score_samples(original[:, columns])
        endpoints = model.endpoint_matrix(self.index, donors)
        distance = np.full(len(rows), np.inf)
        for start in range(0, len(rows), DONOR_BATCH):
            section = slice(start, start + DONOR_BATCH)
            feature = history.summarize(donors.take(section)).values
            target = inverse[section]
            visible = np.any(original[target] != feature, axis=1)
            selected = np.flatnonzero(visible)
            if len(selected):
                distance[start + selected] = 0
                if reference is not None:
                    rarity = -forest.score_samples(feature[np.ix_(selected, columns)])
                    distance[start + selected] = np.abs(genuine_rarity[target[selected]] - rarity)

        eligible = np.flatnonzero(np.isfinite(distance))
        self.pool_hash.update(np.column_stack((rows[eligible], proposals[eligible],
                                              endpoints[eligible])).tobytes())
        # Sort by focal row, then rarity distance, then the original proposal order.
        rank = eligible[np.lexsort((proposals[eligible], distance[eligible], rows[eligible]))]
        selected = rank[np.r_[True, rows[rank][1:] != rows[rank][:-1]]] if len(rank) else rank
        if (not np.array_equal(rows[selected], targets) or not np.isfinite(distance[control]).all()
                or np.any(distance[selected] > distance[control])):
            raise ValueError('Forest guidance changed R eligibility or lost the original donor')
        different = np.any(endpoints[eligible] != endpoints[control[inverse[eligible]]], axis=1)
        self.alternative_available[targets] = np.bincount(inverse[eligible[different]], minlength=len(targets)) > 0
        self.proposal_count[targets] = np.bincount(inverse[eligible], minlength=len(targets))
        self.improvement_available[targets] = distance[selected] < distance[control]
        if self.activity is not None:
            use = self.guided_rows[targets]
            adaptive = selected
            if reference is not None:
                original_query = self.query.take(self.first + targets)
                mismatch, delta, covered = self.activity.descriptor(layer=history, original=original_query,
                      donors=donors, inverse=inverse, use=use[inverse] & np.isfinite(distance))
                adaptive = bounded_activity_choice(rows, inverse, proposals, np.isfinite(distance), distance,
                                                   control, selected, mismatch, delta, covered)
                self.activity_supported[targets] = covered[selected]
                self.activity_partial[targets] = mismatch[adaptive] > 0
                self.activity_forest_match[targets] = mismatch[selected] == 0
                self.activity_adaptive_match[targets] = mismatch[adaptive] == 0
                self.activity_forest_distance[targets] = delta[selected]
                self.activity_adaptive_distance[targets] = delta[adaptive]
            adaptive = np.where(use, adaptive, control)
            self.adaptive_endpoints[targets] = endpoints[adaptive]
            if reference is not None:
                self.adaptive_gap[targets] = distance[adaptive]
        selected = np.where(self.guided_rows[targets], selected, control)
        self.relation[targets] = relation
        self.control_endpoints[targets] = endpoints[control]
        self.guided_endpoints[targets] = endpoints[selected]
        if reference is not None:
            self.control_gap[targets], self.guided_gap[targets] = distance[control], distance[selected]

    def materialize(self, control, fit, focal_relations, *, adaptive=False, compact=False):
        if (not np.array_equal(control.r_relation, self.relation)
                or not np.array_equal(control.r_endpoints, self.control_endpoints)):
            raise ValueError('Captured proposal pool disagrees with the standard R plan')
        endpoints = self.adaptive_endpoints if adaptive else self.guided_endpoints
        gap = self.adaptive_gap if adaptive else self.guided_gap
        changed = np.any(self.control_endpoints != endpoints, axis=1)
        fields = list(control.r_fields)
        donor_query = Query(fit.time, endpoints[:, 0], endpoints[:, 1] - self.index.users)
        coverage = {}
        for relation, (name, history) in enumerate(self.index.relations.items()):
            selected = np.flatnonzero((self.relation == relation) & changed)
            if compact:
                rows = np.flatnonzero(self.relation == relation)
                fields.append(IndexedReplacement(rows, torch.from_numpy(history.summarize(donor_query.take(rows)).values)
                                                 if len(rows) else torch.empty((0, len(history.fields)))))
            elif len(selected):
                fields[relation] = fields[relation].clone()
                for start in range(0, len(selected), DONOR_BATCH):
                    rows = selected[start:start + DONOR_BATCH]
                    fields[relation][rows] = torch.from_numpy(history.summarize(donor_query.take(rows)).values.copy())
            coverage[name] = {}
            for source, focal in enumerate(self.index.names):
                if source == relation:
                    continue
                eligible = (focal_relations == source) & (self.relation == relation)
                count = int(eligible.sum())
                observed = eligible & np.isfinite(gap)
                coverage[name][focal] = {
                    'assigned': control.audit[focal]['r_assigned'][name], 'accepted': count,
                    'visible_proposals': int(self.proposal_count[eligible].sum()),
                    'targets_with_alternative_pair': int((self.alternative_available & eligible).sum()),
                    'assigned_to_guidance': int((self.guided_rows & eligible).sum()),
                    'assigned_with_alternative_pair': int((self.guided_rows & self.alternative_available & eligible).sum()),
                    'targets_with_improvement': int((self.improvement_available & eligible).sum()),
                    'changed_donors': int((changed & eligible).sum()),
                    'control_mean_rarity_gap': float(self.control_gap[observed].mean()) if observed.any() else None,
                    'guided_mean_rarity_gap': float(gap[observed].mean()) if observed.any() else None,
                }
        accepted = self.relation >= 0
        audit = {'fit_targets': len(self.relation), 'accepted': int(accepted.sum()),
                 'assigned_to_guidance': int((self.guided_rows & accepted).sum()),
                 'targets_with_alternative_pair': int(self.alternative_available.sum()),
                 'assigned_with_alternative_pair': int((self.guided_rows & self.alternative_available).sum()),
                 'targets_with_improvement': int(self.improvement_available.sum()),
                 'changed_donors': int(changed.sum()), 'by_replacement_then_focal': coverage,
                 'eligible_pool_sha256': self.pool_hash.hexdigest()}
        return replace(control, r_endpoints=endpoints, r_fields=tuple(fields)), audit

    def activity_audit(self, focal_relations):
        selected = self.activity_supported
        changed = np.any(self.adaptive_endpoints != self.guided_endpoints, axis=1)

        def summarize(mask):
            supported = selected & mask
            differences = changed & supported
            return {'admitted': int(mask.sum()), 'covered_guided': int(supported.sum()),
                    'changed_from_forest': int(differences.sum()),
                    'changed_to_partial': int((differences & self.activity_partial).sum()),
                    'forest_complete_matches': int((supported & self.activity_forest_match).sum()),
                    'adaptive_complete_matches': int((supported & self.activity_adaptive_match).sum()),
                    'forest_mean_activity_distance': float(self.activity_forest_distance[supported].mean())
                    if supported.any() else None,
                    'adaptive_mean_activity_distance': float(self.activity_adaptive_distance[supported].mean())
                    if supported.any() else None}

        if np.any(changed & ~selected):
            raise ValueError('Activity matching changed a donor outside covered guidance rows')
        return {**summarize(self.relation >= 0), 'by_relation_pair': {
            f'{focal}->{replacement}': summarize((focal_relations == i) & (self.relation == j))
            for i, focal in enumerate(self.index.names) for j, replacement in enumerate(self.index.names)
            if i != j and np.any((focal_relations == i) & (self.relation == j))}}


@dataclass(frozen=True)
class IndexedReplacement:
    """Store an R block only for the rows which actually read that relation."""

    rows: np.ndarray
    values: torch.Tensor

    def __getitem__(self, rows):
        positions = np.searchsorted(self.rows, rows)
        if (positions >= len(self.rows)).any() or not np.array_equal(self.rows[positions], rows):
            raise IndexError('R read outside the selected rows for a relation')
        return self.values[positions]


def check_references(index, references, kind):
    if references is None or tuple(ref.relation for ref in references) != tuple(index.names):
        raise ValueError(f'{kind} rarity references must match the ordered relation schema')
    for ref in references:
        check_is_fitted(ref.forest)


def matched_plans(index, events, query, fields, genuine, first, stop, references=None, *,
                  config=ForestSamplerConfig(), ordinary_references=None):
    """Prepare a standard plan and the requested matched guidance variant."""
    guide = None
    if config.guide_ordinary:
        check_references(index, ordinary_references, 'Ordinary')
    if config.r_on and config.guide_r:
        check_references(index, references, 'R')
        guided_rows = guidance_mask(stop - first, config.guided_fraction, R_GUIDANCE_STREAM)
        guide = ForestGuidance(index, query, genuine, references, first, stop, guided_rows)
    control = study.make_plan(index, events, query, fields, first, stop,
                              observe_matches=guide.observe if guide else None, r_enabled=config.r_on)
    guided = control
    audit = {'fit_targets': stop - first, 'accepted': int((control.r_relation >= 0).sum()), 'changed_donors': 0}
    if guide is not None:
        guided, audit = guide.materialize(control, query.take(slice(first, stop)), events[1][first:stop])
    if config.guide_ordinary:
        guided_rows = guidance_mask(stop - first, config.guided_fraction, ORDINARY_GUIDANCE_STREAM)
        guided, audit['ordinary'] = guide_ordinary(index, events, query, fields, genuine, first, stop,
                                                   guided, ordinary_references, guided_rows)
    plans = {config.arms[0]: control}
    if len(config.arms) > 1:
        plans[config.arms[1]] = guided
    return plans, dict(audit, r_weight=config.r_weight, guided_fraction=config.guided_fraction)


def training_tape(events, shape, first, stop, plans, arm, n_actions=len(ACTIONS)):
    """Use only the dependencies present in the configured comparison."""
    if arm not in plans:
        raise ValueError(f'Unknown donor policy {arm}')
    group = ((R_OFF_ARM, R_OFF_GUIDED_ARM) if arm in (R_OFF_ARM, R_OFF_GUIDED_ARM)
             else (R_ON_ARMS[0], *R_ON_GUIDED_ARMS))
    others = [plans[name] for name in group if name in plans and name != arm]
    if len(others) > 1:
        raise ValueError('Pass plans from one matched sampler comparison')
    other = others[0] if others else None
    targets = np.where(events[-1] < first, -1, events[-1])
    return model.tape((*events[:-1], targets), (0, first, stop), shape[0], shape[1], n_actions,
                      first, plans[arm], alternate_r_endpoints=other.r_endpoints if other else None,
                      alternate_ordinary_endpoints=other.ordinary.endpoints if other else None)

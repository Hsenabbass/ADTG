"""Training-only objectives for the recorded TGN. Arrival scoring uses its original readout."""

from dataclasses import dataclass

import torch

import matched_r_training as tgn
from typed_evidence import SCOPES


@dataclass(frozen=True)
class Objective:
    r_on: bool
    ordinary_rank: bool = False
    r_mode: str = "absolute"
    confidence: str | None = None
    endpoint_mode: str | None = None
    prior_relation: bool = False
    prior_clock: bool = False
    preserve_relation_mass: bool = False
    reverse_confidence: bool = False
    joint_marks: bool = False


OBJECTIVES = {
    "ordinary": Objective(False),
    "standard-r": Objective(True),
    "ordinary-rank": Objective(False, ordinary_rank=True),
    "ordinary-rank-r": Objective(True, ordinary_rank=True),
    "r-rank": Objective(True, r_mode="rank"),
    "r-interaction": Objective(True, r_mode="interaction"),
    "anchored-r-rank": Objective(True, r_mode="anchored-rank"),
    "anchored-r-interaction": Objective(True, r_mode="anchored-interaction"),
    "mark-confidence": Objective(False, confidence="ordinary"),
    "mark-confidence-r": Objective(True, confidence="ordinary"),
    "weighted-mark-paired-r": Objective(True, r_mode="rank", confidence="ordinary"),
    "lag-confidence-r": Objective(True, confidence="cross"),
    "joint-mark": Objective(False, confidence="ordinary", joint_marks=True),
    "joint-mark-r": Objective(True, confidence="ordinary", joint_marks=True),
    "reverse-mark": Objective(False, confidence="ordinary", reverse_confidence=True),
    "reverse-mark-r": Objective(True, confidence="ordinary", reverse_confidence=True),
    "balanced-mark": Objective(False, confidence="ordinary", preserve_relation_mass=True),
    "balanced-mark-r": Objective(True, confidence="ordinary", preserve_relation_mass=True),
    "endpoint-rank": Objective(False, endpoint_mode="rank"),
    "endpoint-rank-r": Objective(True, endpoint_mode="rank"),
    "endpoint-interaction": Objective(False, endpoint_mode="interaction"),
    "endpoint-interaction-r": Objective(True, endpoint_mode="interaction"),
    "prior-clock": Objective(False, prior_clock=True),
    "prior-clock-r": Objective(True, prior_clock=True),
    "prior-relation": Objective(False, prior_relation=True),
    "prior-relation-r": Objective(True, prior_relation=True),
}


def centered_pair(positive, negative):
    """Use the existing binary penalty to fit 2 softplus(-(positive - negative)/2)."""
    half_margin = (positive - negative) / 2
    return half_margin, -half_margin


def anchored_penalty(pairs):
    """Retain three quarters of the standard R loss and one quarter of the conditional exercise."""
    if not pairs:
        return None, 0, 0
    raw = [(p, n) for p, n, _, _ in pairs]
    conditional = [(a, b) for _, _, a, b in pairs]
    original, count, ordered = tgn.penalty(raw)
    if all(p is a and n is b for p, n, a, b in pairs):
        return original, count, ordered
    interaction, _, _ = tgn.penalty(conditional)
    return .75 * original + .25 * interaction, count, ordered


class ObjectiveTGN(tgn.RelationTGN):
    def __init__(self, examples, n_actions, objective, first, confidence=None, history_scopes=None, *, warmup_means=()):
        super().__init__(examples, n_actions)
        self.objective = objective
        self.confidence = confidence
        if objective.confidence and confidence is None:
            raise ValueError("This objective requires audited confidence weights")
        if objective.joint_marks:
            self.confidence = {**confidence, "ordinary":confidence["joint"]}
        if objective.reverse_confidence:
            self.confidence = {**confidence, objective.confidence: 2 - confidence[objective.confidence]}
        self.references = ()
        needs_reference = objective.r_mode in ("interaction", "anchored-interaction") or objective.endpoint_mode == "interaction"
        if needs_reference:
            if first > 0:
                if warmup_means:
                    raise ValueError("Specify the earlier rows or their means only once")
                warmup_means = tuple(block[:first].mean(dim=0) for block in examples.histories)
            if warmup_means:
                for block, avg in zip(examples.histories, warmup_means, strict=True):
                    if avg.shape != block.shape[1:] or not torch.isfinite(avg).all():
                        raise ValueError("Invalid earlier reference for a relation block")
                self.references = tuple(torch.cat((avg.new_zeros(2*tgn.HIDDEN), avg)) for avg in warmup_means)
        if objective.endpoint_mode == "interaction" and self.references:
            if history_scopes is None:
                raise ValueError("Endpoint conditioning needs the scorer's typed role schema")
            self.role_fields = tuple(tuple(torch.tensor(
                [side == 0] * tgn.HIDDEN + [side == 1] * tgn.HIDDEN + [s == SCOPES[side] for s in scopes]
            ) for scopes in history_scopes) for side in range(2))

    def ordinary_training_pair(self, positive, real_blocks, selected, altered, altered_blocks, wave):
        p, n = super().ordinary_training_pair(positive, real_blocks, selected, altered, altered_blocks, wave)
        if not self.objective.endpoint_mode or (self.objective.endpoint_mode == "interaction" and not self.references):
            return p, n
        changed = wave.ordinary[selected] != wave.endpoints[selected]
        for side in range(2):
            rows = torch.where(changed[:, side] & ~changed[:, 1-side])[0]
            if not len(rows):
                continue
            a, b = p[rows], n[rows]
            if self.objective.endpoint_mode == "interaction":
                real, fake = [], []
                for i, mask in enumerate(self.role_fields[side]):
                    real.append(torch.where(mask, real_blocks[i][selected[rows.numpy()]], self.references[i]))
                    fake.append(torch.where(mask, altered_blocks[i][rows], self.references[i]))
                a = a - self.compatibility(altered[rows], real)
                b = b - self.compatibility(altered[rows], fake)
            x, y = centered_pair(a, b)
            p, n = p.index_copy(0, rows, x), n.index_copy(0, rows, y)
        return p, n

    def r_training_pair(self, focal, swapped, relation, original, positive):
        positive, negative = super().r_training_pair(focal, swapped, relation, original, positive)
        if self.objective.r_mode == "absolute":
            return positive, negative
        if self.objective.r_mode == "anchored-rank":
            return positive, negative, *centered_pair(positive,negative)
        if self.objective.r_mode in ("interaction", "anchored-interaction"):
            if not self.references:
                if self.objective.r_mode == "anchored-interaction":
                    return positive, negative, positive, negative
                return positive, negative
            raw = positive, negative
            # Hold the event fields and candidate block fixed. Only its surrounding histories change.
            background = [reference.expand(len(focal), -1) for reference in self.references]
            background[relation] = original
            reference_positive = self.compatibility(focal, background)
            background[relation] = swapped[relation]
            reference_negative = self.compatibility(focal, background)
            positive = positive - reference_positive
            negative = negative - reference_negative
            if self.objective.r_mode == "anchored-interaction":
                return (*raw, *centered_pair(positive, negative))
        return centered_pair(positive, negative)

    def process(self, block, state, genuine=None, fit=None, plan=None, weight=0.0):
        update, logits, ordinary, cross = super().process(block, state, genuine, fit, plan, weight)
        if self.objective.ordinary_rank:
            ordinary = [centered_pair(pos, neg) for pos, neg in ordinary]
        if plan is not None and self.objective.confidence and (self.objective.confidence != "cross" or weight):
            branch = self.objective.confidence
            weights = self.confidence[branch]
            indices = []
            for wave in block.waves:
                rows = wave.targets.numpy() - fit
                if branch == "ordinary":
                    selections = [rows[plan.ordinary_valid[rows]]]
                else:
                    selections = [rows[plan.r_relation[rows] == i] for i in range(self.relations)]
                indices.extend(selected for selected in selections if len(selected))
            pairs = ordinary if branch == "ordinary" else cross
            weighted = [(a, b, weights[rows]) for (a, b), rows in zip(pairs, indices, strict=True)]
            if self.objective.preserve_relation_mass:
                groups = self.confidence["relation"]
                weighted = [(*pair, groups[rows]) for pair, rows in zip(weighted, indices, strict=True)]
            if branch == "ordinary":
                ordinary = weighted
            else:
                cross = weighted
        return update, logits, ordinary, cross

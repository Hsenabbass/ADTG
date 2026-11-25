"""Label-free coverage and difficulty accounting for the proposed R exercise."""

from collections import Counter
from dataclasses import dataclass

from src.models.history import NS, SCOPES
from src.models.one_hop import RELATION_NAMES


@dataclass(slots=True)
class _PairedValues:
    pairs: int = 0
    original_sum: int = 0
    replacement_sum: int = 0
    absolute_gap_sum: int = 0
    replacement_higher: int = 0
    replacement_lower: int = 0

    def record(self, original, replacement):
        self.pairs += 1
        self.original_sum += original
        self.replacement_sum += replacement
        self.absolute_gap_sum += abs(replacement - original)
        self.replacement_higher += int(replacement > original)
        self.replacement_lower += int(replacement < original)

    def report(self, scale=1):
        denominator = self.pairs * scale or None
        return {
            "pairs": self.pairs,
            "mean_original": self.original_sum / denominator if denominator else None,
            "mean_replacement": self.replacement_sum / denominator if denominator else None,
            "mean_absolute_gap": self.absolute_gap_sum / denominator if denominator else None,
            "replacement_higher": self.replacement_higher,
            "replacement_lower": self.replacement_lower,
        }


class OneHopCrossAudit:
    """Aggregate per-epoch R diagnostics without retaining events, scores, or model inputs."""

    def __init__(self):
        self._outcomes = Counter()
        self._attempts = Counter()
        self._pairs = {(relation, scope): (_PairedValues(), _PairedValues(), _PairedValues())
                       for relation in RELATION_NAMES for scope in SCOPES}
        self._margin_sum = Counter()
        self._scored = Counter()
        self._positive_margins = Counter()

    def record(self, plan):
        relation = RELATION_NAMES[plan.event.relation]
        self._outcomes[relation, plan.family, plan.swap.search.outcome] += 1
        self._attempts[relation] += plan.swap.search.attempts
        if plan.swap.input is None:
            return
        slot = next(i for i, block in enumerate(plan.genuine.relations) if block.name != relation)
        original = plan.genuine.relations[slot]
        replacement = plan.swap.input.relations[slot]
        for i, scope in enumerate(SCOPES):
            volume, retained, age = self._pairs[relation, scope]
            volume.record(original.prefix_counts[i], replacement.prefix_counts[i])
            retained.record(len(original.groups[i].rows), len(replacement.groups[i].rows))
            original_latest, replacement_latest = original.latest_times[i], replacement.latest_times[i]
            if original_latest is not None and replacement_latest is not None:
                cutoff = plan.event.time
                age.record(cutoff - original_latest, cutoff - replacement_latest)

    def record_margin(self, event_relation, margin):
        relation = RELATION_NAMES[event_relation]
        self._scored[relation] += 1
        self._margin_sum[relation] += margin
        self._positive_margins[relation] += int(margin > 0)

    def report(self):
        report = {}
        for relation in RELATION_NAMES:
            by_family = {}
            outcomes = Counter()
            for (kind, family, outcome), count in sorted(self._outcomes.items()):
                if kind == relation:
                    by_family.setdefault(family, {})[outcome] = count
                    outcomes[outcome] += count
            targets = outcomes.total()
            event_eligible = targets - outcomes["event_ineligible"]
            search_targets = event_eligible - outcomes["empty_context"]
            accepted = outcomes["accepted"]
            scopes = {}
            for scope in SCOPES:
                volume, retained, age = self._pairs[relation, scope]
                scopes[scope] = {
                    "occupied_matches": age.pairs,
                    "empty_matches": accepted - age.pairs,
                    "prefix_count": volume.report(),
                    "retained_count": retained.report(),
                    "latest_age_seconds": age.report(scale=NS),
                }
            scored = self._scored[relation]
            report[relation] = {
                "targets": targets,
                "event_eligible_targets": event_eligible,
                "search_targets": search_targets,
                "accepted": accepted,
                "candidate_attempts": self._attempts[relation],
                "fraction_of_targets": accepted / targets if targets else None,
                "fraction_of_event_eligible": accepted / event_eligible if event_eligible else None,
                "fraction_of_search_targets": accepted / search_targets if search_targets else None,
                "outcomes_by_event_family": by_family,
                "accepted_pairs_by_scope": scopes,
                "scored_pairs": scored,
                "mean_genuine_minus_swap_logit": self._margin_sum[relation] / scored if scored else None,
                "genuine_ranked_higher": self._positive_margins[relation],
            }
        return report

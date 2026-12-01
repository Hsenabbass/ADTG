"""Audit and repair causal endpoint-swap availability without changing R donors."""

import numpy as np
import torch

import matched_r_training as original
from typed_evidence import FOCAL_NAMES, Query

STRUCTURE_WEIGHT = 0.25
MARKS = tuple(FOCAL_NAMES.index(name) for name in
              ("file_open", "to_removable_media", "from_removable_media"))


def most_recent_different(relation, query, anchor_side):
    """Find the latest strictly earlier row on an anchor with a different partner."""
    scoped = relation.scopes[anchor_side]
    keys = relation.keys(query)[anchor_side]
    endpoints = (relation.user, relation.computer)
    anchor, partner = (endpoints[side][scoped.rows] for side in (anchor_side, 1 - anchor_side))
    wanted = (query.user, query.computer)[1 - anchor_side]
    begin, stop = scoped.bounds(keys, query.time)
    new_run = np.r_[True, (anchor[1:] != anchor[:-1]) | (partner[1:] != partner[:-1])]
    previous = np.maximum.accumulate(np.where(new_run, np.arange(len(anchor)), 0)) - 1
    position = stop - 1
    safe = np.maximum(position, 0)
    candidate = np.where(partner[safe] == wanted, previous[safe], position)
    return np.where(candidate >= begin, scoped.rows[np.maximum(candidate, 0)], -1)


def compare_to_oracle(relation, query, donors, seed, max_queries=96):
    rng = np.random.default_rng(seed)
    selected = rng.choice(len(query.time), min(max_queries, len(query.time)), replace=False)
    for side in (0, 1):
        key, other = (relation.user, relation.computer) if side == 0 else (relation.computer, relation.user)
        anchor, partner = (query.user, query.computer) if side == 0 else (query.computer, query.user)
        for q in selected:
            prior = np.flatnonzero((key == anchor[q]) & (other != partner[q]) &
                                   (relation.time < query.time[q]))
            if len(prior):
                ordered = np.lexsort((relation.id[prior], relation.time[prior]))
                expected = prior[ordered[-1]]
            else:
                expected = -1
            if donors[side][q] != expected:
                raise ValueError(f"Distinct-partner search differs from enumeration at {q}, role {side}")
    return int(len(selected) * 2)


def replay_bounded_preferences(index, fit, genuine, old, start):
    """Recover the unchanged random preferences and verify the archived sampler decisions."""
    relation = index.relations["file"]
    rng = np.random.default_rng(original.SEED)
    intended = rng.integers(0, 2, len(fit.time)).astype(bool)
    alternatives = [k for k, role in enumerate(index.names) if role != "file"]
    rng.choice(alternatives, len(fit.time))
    bounded = np.zeros((len(fit.time), 2), dtype=bool)
    current = genuine.clock_marks.numpy()
    original_structure = np.any(old.ordinary.endpoints != genuine.endpoints[start:start + len(fit.time)], axis=1)
    focal_rows = np.arange(len(fit.time))
    for a in range(0, len(fit.time), original.PAIR_CHUNK):
        row = focal_rows[a:a + original.PAIR_CHUNK]
        query = fit.take(row)
        previous = original.select_predecessors(index, query, "pair", rng)
        safe = np.maximum(previous, 0)
        has_u, has_v = relation.user[safe] == query.user[:, None], relation.computer[safe] == query.computer[:, None]
        share_user = (previous >= 0) & has_u & ~has_v
        share_computer = (previous >= 0) & ~has_u & has_v
        bounded[row] = np.column_stack((share_user.any(axis=1), share_computer.any(axis=1)))
        spatial, first = original.first_valid(share_user | share_computer)
        mark = np.maximum(original.select_predecessors(index, query, "mark", rng), 0)
        changed = np.any(current[mark][:, :, MARKS] != current[start + row][:, None, MARKS], axis=2)
        contextual, first_mark = original.first_valid(changed & (relation.time[mark] < query.time[:, None]))
        choose = spatial & (intended[row] | ~contextual)
        np.testing.assert_array_equal(spatial | contextual, old.ordinary_valid[row])
        np.testing.assert_array_equal(choose, original_structure[row])
        selected = previous[np.arange(len(row)), first][choose]
        expected = np.column_stack((relation.user[selected], index.users + relation.computer[selected]))
        np.testing.assert_array_equal(expected, old.ordinary.endpoints[row[choose]])
        use_mark = contextual & ~choose
        selected_mark = mark[np.arange(len(row)), first_mark][use_mark]
        np.testing.assert_array_equal(current[selected_mark][:, MARKS],
                                      old.ordinary.clock_marks.numpy()[row[use_mark]][:, MARKS])
    return intended, bounded, original_structure


def structural_coverage(fit, structural, endpoints, n_users):
    changed_user = structural & (endpoints[:, 0] != fit.user)
    changed_host = structural & (endpoints[:, 1] != n_users + fit.computer)
    np.testing.assert_array_equal(changed_user ^ changed_host, structural)
    return {
        "structural_examples": int(structural.sum()),
        "user_replacements": int(changed_user.sum()),
        "computer_replacements": int(changed_host.sum()),
        "distinct_focal_users": int(len(np.unique(fit.user[structural]))),
        "distinct_focal_computers": int(len(np.unique(fit.computer[structural]))),
        "distinct_alternative_users": int(len(np.unique(endpoints[changed_user, 0]))),
        "distinct_alternative_computers": int(len(np.unique(endpoints[changed_host, 1]))),
    }


def repair(index, query, genuine, start, stop, old):
    fit = query.take(slice(start, stop))
    relation = index.relations["file"]
    intended, bounded, previous_structural = replay_bounded_preferences(index, fit, genuine, old, start)
    donor = tuple(most_recent_different(relation, fit, side) for side in (0, 1))
    exhaustive = np.column_stack([side >= 0 for side in donor])
    if np.any(bounded & ~exhaustive):
        raise ValueError("The strict-prefix search omitted an earlier observed pair")
    checks = compare_to_oracle(relation, fit, donor, original.SEED)
    # Preserve every accepted endpoint swap; repair only failures among rows that requested structure.
    replace = intended & ~bounded.any(axis=1) & exhaustive.any(axis=1) & old.ordinary_valid
    rows = np.flatnonzero(replace)
    if not len(rows):
        raise ValueError("The exact partner search found no repairs on the common fit population")
    prefer_user_anchor = np.random.default_rng(original.SEED + 1).integers(0, 2, len(fit.time)).astype(bool)
    use_user_anchor = exhaustive[:, 0] & (prefer_user_anchor | ~exhaustive[:, 1])
    source_rows = np.where(use_user_anchor, *donor)[rows]
    if np.any(source_rows < 0) or np.any(relation.time[source_rows] >= fit.time[rows]):
        raise ValueError("An alternative has no strictly earlier source row")
    new_query = Query(fit.time[rows], relation.user[source_rows], relation.computer[source_rows])
    marks = old.ordinary.clock_marks.clone()
    marks[rows] = genuine.clock_marks[start + rows]
    endpoints = old.ordinary.endpoints.copy()
    endpoints[rows] = original.endpoint_matrix(index, new_query)
    blocks = tuple(b.clone() for b in old.ordinary.histories)
    for block, layer in zip(blocks, index.summarize(new_query).values(), strict=True):
        block[rows] = torch.from_numpy(layer.values.copy())
    ordinary = original.Examples(marks, blocks, endpoints)
    structure = previous_structural | replace
    if not np.all(np.logical_xor(endpoints[rows, 0] == fit.user[rows],
                                 endpoints[rows, 1] == index.users + fit.computer[rows])):
        raise ValueError("An endpoint swap must preserve exactly one participant")
    deltas = {
        "fit_targets": len(fit.time),
        "ordinary_targets": int(old.ordinary_valid.sum()),
        "targets_requesting_structure": int(intended.sum()),
        "bounded_alternative": int(bounded.any(axis=1).sum()),
        "full_alternative": int(exhaustive.any(axis=1).sum()),
        "missed_by_bounded_search": int((exhaustive.any(axis=1) & ~bounded.any(axis=1)).sum()),
        "no_alternative_in_prefix": int((~exhaustive.any(axis=1)).sum()),
        "availability_by_anchor": {
            role: {"bounded": int(bounded[:, j].sum()), "full": int(exhaustive[:, j].sum())}
            for j, role in enumerate(("user", "computer"))
        },
        "original": structural_coverage(fit, previous_structural, old.ordinary.endpoints, index.users),
        "repaired": structural_coverage(fit, structure, endpoints, index.users),
        "repairs": len(rows),
        "oracle_role_queries": checks,
    }
    return original.TrainingPlan(ordinary, old.ordinary_valid, old.r_endpoints,
                                 old.r_relation, old.r_fields, old.audit), structure, deltas


def kind_weights(structure, valid):
    n = int(valid.sum())
    s = int((structure & valid).sum())
    c = n - s
    if not s or not c or np.any(structure & ~valid):
        raise ValueError("The weighted objective requires both negative types")
    return (STRUCTURE_WEIGHT * n / s, (1 - STRUCTURE_WEIGHT) * n / c)

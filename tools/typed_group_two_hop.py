"""Select two-hop paths from one temporal pool using the saved grouping methods."""

from pathlib import Path

import numpy as np

import typed_history_groups as groups
import typed_history_retrieval as incident
import typed_two_hop_history as paths

METHODS = tuple(method for method in groups.ARMS if method != paths.ROLE_COHORT)


def soft_rank(second, root, second_path, similarity):
    peer = second.partner[np.maximum(second_path, 0)]
    score = similarity[root[:, None], peer]
    priority = np.where(second_path >= 0, -score, np.inf)
    best = np.argsort(priority, axis=1, kind="stable")[:, :paths.SLOTS]
    return np.sort(best, axis=1)


def transform(prepared, indexed, actions, val, labels, cache):
    """Build each pool once and reuse the existing path representation in every arm."""
    histories, origin, span, times, endpoints = indexed
    shape = (len(times), 2, paths.SLOTS, 3)
    target_names = ("all", "annotated", "rule_negative")
    coverage = {name: [dict(queries=0, with_pool=0, with_full_slots=0, pool_paths=0, slots=0)
                       for _ in groups.ROLES] for name in target_names}
    guidance = {
        method: {name: [dict(replaced=0, token_changes=0, queries_changed=0) for _ in groups.ROLES]
                 for name in target_names}
        for method in METHODS
    }
    outputs = {
        method: np.lib.format.open_memmap(Path(cache) / f"{method}-paths.npy", mode="w+",
                                         dtype=np.float32, shape=shape)
        for method in ("unguided", *METHODS)
    }
    # Target rows before the first fit week do not contribute to a loss or checkpoint metric.
    first = prepared[0][0][0]
    for array in outputs.values():
        array[:first] = 0
    labels = tuple(np.asarray(mask, dtype=bool) for mask in labels)
    for lo, hi, snapshot in prepared[0]:
        if lo == hi:
            continue
        degree = groups.degrees(snapshot.types)
        active = tuple(d.sum(axis=1) > 0 for d in degree)
        matching = {}
        for method in METHODS:
            membership = groups.memberships(method, snapshot, degree, active)
            matching[method] = tuple(incident.partner_match(p, method == "mixed_membership") for p in membership)
        for start in range(lo, hi, paths.CHUNK):
            stop = min(hi, start + paths.CHUNK)
            now = times[start:stop]
            row = np.arange(start, stop)
            validation = row >= val
            masks = [validation]
            for label in labels:
                mask = np.zeros(len(row), dtype=bool)
                mask[validation] = label[row[validation] - val]
                masks.append(mask)
            for side in (0, 1):
                first, second = histories[side], histories[1 - side]
                root, counterpart = endpoints[side][start:stop], endpoints[1 - side][start:stop]
                p1, p2 = paths.candidate_paths(first, second, root, counterpart, now, origin, span)
                populated = p2 >= 0
                if np.any(populated & (first.partner[p1] == counterpart[:, None])):
                    raise ValueError("Candidate used the other target endpoint as the bridge")
                if np.any(populated & (second.partner[np.maximum(p2, 0)] == root[:, None])):
                    raise ValueError("Candidate returned to the target anchor")
                pool_size = populated.sum(axis=1)
                slots = np.minimum(pool_size, paths.SLOTS)
                baseline = paths.path_tokens(first, second, p1[:, :paths.SLOTS], p2[:, :paths.SLOTS],
                                             now, len(actions))
                outputs["unguided"][start:stop, side] = baseline
                for name, mask in zip(target_names, masks, strict=True):
                    diagnostics = coverage[name][side]
                    diagnostics["queries"] += int(mask.sum())
                    diagnostics["with_pool"] += int((pool_size[mask] > 0).sum())
                    diagnostics["with_full_slots"] += int((pool_size[mask] >= paths.SLOTS).sum())
                    diagnostics["pool_paths"] += int(pool_size[mask].sum())
                    diagnostics["slots"] += int(slots[mask].sum())
                for method, match in matching.items():
                    rank = soft_rank if method == "mixed_membership" else paths.rank_guided
                    selected = rank(second, root, p2, match[side])
                    a = np.take_along_axis(p1, selected, axis=1)
                    b = np.take_along_axis(p2, selected, axis=1)
                    np.testing.assert_array_equal((b >= 0).sum(axis=1), slots)
                    tokens = paths.path_tokens(first, second, a, b, now, len(actions))
                    outputs[method][start:stop, side] = tokens
                    changes = ((selected >= paths.SLOTS) & (b >= 0)).sum(axis=1)
                    different = np.any(tokens != baseline, axis=2).sum(axis=1)
                    for name, mask in zip(target_names, masks, strict=True):
                        diagnostics = guidance[method][name][side]
                        diagnostics["replaced"] += int(changes[mask].sum())
                        diagnostics["queries_changed"] += int((changes[mask] > 0).sum())
                        diagnostics["token_changes"] += int(different[mask].sum())
    for array in outputs.values():
        array.flush()
    return coverage, guidance


def check_soft_selection():
    from types import SimpleNamespace

    history = SimpleNamespace(partner=np.r_[np.ones(8, dtype=np.int64), 2, 2])
    p2 = np.array([[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, -1]])
    membership = np.array([[0.75, 0.25], [0.25, 0.75], [0.9, 0.1]])
    q = membership @ membership.T
    np.testing.assert_array_equal(soft_rank(history, np.array([0]), p2, q), [[0, 1, 2, 3, 4, 5, 8, 9]])
    np.testing.assert_array_equal(soft_rank(history, np.array([0]), p2, q * 0), [np.arange(8)])

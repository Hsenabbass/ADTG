"""Verify typed evidence, relation-local replay, and a balanced alignment task."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import file_context_order as earlier
import matched_r_training as train
from typed_evidence import EvidenceIndex, Query, file_focal


def frame(prefix, rows):
    data = pd.DataFrame(rows, columns=("time", "user", "pc", "activity"))
    data["id"] = [f"{prefix}-{j}" for j in range(len(rows))]
    data["to_removable_media"] = "False"
    data["from_removable_media"] = "False"
    return data


def fixture():
    logs = {
        "file": frame("f", [(100, "A", "X", "File Open"), (120, "A", "X", "File Write"),
                             (180, "A", "Y", "File Open"), (220, "B", "Z", "File Write"),
                             (300, "A", "X", "File Open"), (301, "A", "X", "File Open")]),
        "logon": frame("l", [(90, "A", "X", "Logon"), (150, "B", "Z", "Logon"),
                            (180, "A", "X", "Logoff"), (300, "A", "X", "Logon")]),
        "device": frame("d", [(91, "A", "X", "Connect"), (155, "B", "Z", "Connect"),
                             (220, "A", "X", "Disconnect"), (300, "A", "X", "Connect")]),
    }
    return logs


def verify_prefix():
    logs = fixture()
    source = EvidenceIndex(logs, earlier.ACTIONS)
    target = source.query(source.logs["file"])
    one = target.take([4])
    history = source.relations["logon"]
    prior = history.recent(one, "pair_key", 4)
    np.testing.assert_array_equal(prior, [[2, 0, -1, -1]])
    np.testing.assert_array_equal(history.take(prior[prior >= 0]).time, [180, 90])
    fields = source.summarize(one)
    np.testing.assert_allclose(fields["file"].columns["file/user_key/prior_partners"], [np.log(3)])
    np.testing.assert_allclose(fields["logon"].columns["logon/pair_key/elapsed"], [np.log1p(120)])

    # Add an endpoint that first appears after the query. Typed IDs and earlier features must remain stable.
    more = dict(logs)
    more["file"] = pd.concat([logs["file"], frame("future", [(350, "0", "0", "File Write")])],
                             ignore_index=True)
    later = EvidenceIndex(more, earlier.ACTIONS)
    for key, current in source.logs.items():
        right = later.logs[key].iloc[:len(current)]
        for scope in ("user_key", "host_key"):
            np.testing.assert_array_equal(current[scope], right[scope])
    for key, value in later.summarize(later.query(later.logs["file"]).take([4])).items():
        np.testing.assert_array_equal(value.values, fields[key].values)
    return source


def verify_relation_states(source):
    query = source.query(source.logs["file"])
    prepared = train.materialize(source, query, file_focal(source.logs["file"]).values)
    torch.manual_seed(train.SEED)
    model = train.RelationTGN(prepared, len(earlier.ACTIONS))
    model.eval()
    edges = train.observed_edges(source, earlier.ACTIONS, 302)
    n_nodes = source.users + source.hosts
    shape = (n_nodes, len(source.names), train.HIDDEN)

    def compare(event_list, block_size):
        scheduled = train.tape(event_list, [0, len(event_list[0])], n_nodes, len(source.names),
                               len(earlier.ACTIONS), 0, None, block_size)[0]
        state = torch.zeros(shape)
        scores = train.replay_path(model, state, scheduled, prepared, 0, len(query.time))
        return scores, state

    wave, memory = compare(edges, 4096)
    exact, serial_state = compare(edges, 1)
    np.testing.assert_allclose(wave, exact, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(memory, serial_state, rtol=1e-6, atol=1e-6)
    # A changed same-timestamp device event cannot alter the focal file score or other relation's state.
    changed = list(edges)
    mask = (edges[0] == 300) & (edges[1] == source.names.index("device"))
    changed[2] = edges[2].copy()
    changed[2][mask] = earlier.ACTIONS.index(("device", "Disconnect"))
    shifted, new_memory = compare(changed, 1)
    np.testing.assert_array_equal(shifted[:5], exact[:5])
    torch.testing.assert_close(new_memory[:, :2], serial_state[:, :2], rtol=0, atol=0)
    assert not torch.equal(new_memory[:, 2], serial_state[:, 2])
    assert abs(float(shifted[5] - exact[5])) > 1e-7


def verify_donor_states():
    logs = fixture()
    logs["logon"] = pd.concat([
        logs["logon"],
        frame("donor", [(300, "B", "Z", "Logoff")]),
    ], ignore_index=True)
    source = EvidenceIndex(logs, earlier.ACTIONS)
    focal = file_focal(source.logs["file"])
    genuine = train.materialize(source, focal.query, focal.values)
    user = genuine.endpoints[:, 0].copy()
    computer = genuine.endpoints[:, 1].copy()
    earlier_donor = source.relations["logon"].take(np.array([1]))
    user[4:] = earlier_donor.user[0]
    computer[4:] = earlier_donor.computer[0] + source.users
    query = Query(focal.query.time, user, computer - source.users)
    evidence = list(genuine.histories)
    rel = source.names.index("logon")
    evidence[rel] = torch.from_numpy(source.relations["logon"].summarize(query).values.copy())
    relation = np.full(len(user), -1, dtype=np.int64)
    relation[4:] = rel
    plan = train.TrainingPlan(genuine, np.ones(len(user), dtype=bool), np.column_stack((user, computer)),
                              relation, tuple(evidence), {})
    torch.manual_seed(train.SEED)
    model = train.RelationTGN(genuine, len(earlier.ACTIONS))
    model.eval()
    events = train.observed_edges(source, earlier.ACTIONS, 302)
    n_nodes = source.users + source.hosts
    shape = (n_nodes, len(source.names), train.HIDDEN)

    @torch.no_grad()
    def contrast(edge_list, block_size):
        blocks = train.tape(edge_list, [0, 0, len(edge_list[0])], n_nodes, len(source.names),
                            len(earlier.ACTIONS), 0, plan, block_size)[1]
        state = torch.zeros(shape)
        result = []
        for block in blocks:
            updated, _, _, cross = model.process(block, state, genuine, fit=0, plan=plan, weight=train.R_WEIGHT)
            state.index_copy_(0, block.nodes, updated)
            result.extend(negative.numpy() for _, negative in cross)
        return np.concatenate(result), state

    wave, future = contrast(events, 4096)
    serial, oracle = contrast(events, 1)
    np.testing.assert_allclose(wave, serial, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(future, oracle, rtol=1e-6, atol=1e-6)
    mask = ((events[0] == 300) & (events[1] == rel) & (events[3] == earlier_donor.user[0]))
    changed = list(events)
    changed[2] = events[2].copy()
    changed[2][mask] = earlier.ACTIONS.index(("logon", "Logon"))
    shifted, _ = contrast(changed, 4096)
    np.testing.assert_array_equal(shifted[:1], wave[:1])
    assert abs(float(shifted[1] - wave[1])) > 1e-7


def verify_balanced_alignment():
    """Keep both history marginals fixed while changing their joint alignment."""
    base = torch.zeros((4, 1))
    # Both context blocks contain the same individual inputs in the positive and negative populations.
    own = torch.tensor([[0.0], [1.0], [0.0], [1.0]])
    other = own.clone()
    swapped = 1 - other
    torch.testing.assert_close(other.sort(dim=0).values, swapped.sort(dim=0).values)
    example = train.Examples(base, (own, other), np.zeros((4, 2), dtype=np.int64))
    relation_prefix = torch.zeros((4, 2 * train.HIDDEN))
    own = torch.cat((relation_prefix, own), dim=1)
    other = torch.cat((relation_prefix, other), dim=1)
    swapped = torch.cat((relation_prefix, swapped), dim=1)
    scores = {}
    for label, weight in (("r_off", 0.0), ("r_on", train.R_WEIGHT)):
        torch.manual_seed(train.SEED)
        model = train.RelationTGN(example, len(earlier.ACTIONS))
        optimizer = torch.optim.Adam(model.parameters(), lr=0.025)
        for _ in range(150):
            genuine = model.compatibility(base, (own, other))
            ordinary = model.compatibility(torch.ones_like(base), (own, other))
            contrasted = model.compatibility(base, (own, swapped))
            ordinary_loss, _, _ = train.penalty([(genuine, ordinary)])
            cross_loss, _, _ = train.penalty([(genuine, contrasted)])
            optimizer.zero_grad(set_to_none=True)
            (ordinary_loss + weight * cross_loss).backward()
            optimizer.step()
        with torch.no_grad():
            gaps = model.compatibility(base, (own, other)) - model.compatibility(base, (own, swapped))
        scores[label] = {"positive_gaps": int((gaps > 0).sum()), "mean_gap": float(gaps.mean()),
                         "min_gap": float(gaps.min())}
    if scores["r_on"]["min_gap"] <= 1 or scores["r_on"]["mean_gap"] <= scores["r_off"]["mean_gap"]:
        raise ValueError("The balanced alignment probe did not distinguish the R loss")
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    verify_relation_states(verify_prefix())
    verify_donor_states()
    result = {
        "suffix_invariant_typed_keys": True,
        "strict_cutoff_and_distinct_partners": True,
        "wave_matches_serial_replay": True,
        "tied_event_isolation": True,
        "relation_local_state_isolation": True,
        "contrast_donor_strict_cutoff_and_wave_equivalence": True,
        "balanced_alignment": verify_balanced_alignment(),
    }
    text = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(text)
    print(text, end="")

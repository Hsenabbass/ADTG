"""Scan the outward paths independently, including ties, donor swaps and initialization."""

from math import log1p
from random import Random

import numpy as np
import torch

from src.models.history import NS
from src.models.one_hop import OneHopConfig, OneHopReplay, OneHopSampler
from src.models.one_hop_training import OneHopDetector
from tests.test_history_and_contrasts import direct_scopes, partitions, row


def expected(prefix, pair, rid, cutoff):
    fields = []
    for scope, parents in enumerate(direct_scopes(prefix, pair, rid, cutoff)[1:], start=1):
        if parents:
            parent = parents[-1]
            candidates = direct_scopes(prefix, parent.pair, rid, parent.time)[3 - scope]
            if candidates:
                child = candidates[-1]
                fields.extend([1, np.float32(log1p((parent.time-child.time)/(3600*NS)))])
                fields.extend(int(a == child.action) for a in range(4))
                continue
        fields.extend([0]*6)
    return tuple(fields)


def test_paths_and_swaps_match_independent_strict_prefix_scan():
    rng = Random(42)
    rows = [row(0, 0, 0, 0, split="warmup")]
    rows.extend(row(1+i//4, rng.randrange(4), rng.randrange(4), rng.randrange(4), raw=f"edge-{i}")
                for i in range(160))
    warm, train, _ = partitions(rows)
    replay = OneHopReplay(warm, train, config=OneHopConfig(two_hop=True, latest=16))
    sampler = OneHopSampler(replay)
    prefix = []
    altered = set()
    nonempty_donors = set()
    while group := replay.next_group():
        for event in group:
            if event.split != "train":
                continue
            plan = sampler.plan(event)
            for rid, block in enumerate(plan.genuine.relations):
                assert block.paths == expected(prefix, event.pair, rid, event.time)
            if plan.alteration.event:
                target = plan.alteration.event
                for rid, block in enumerate(plan.alteration.input.relations):
                    assert block.paths == expected(prefix, target.pair, rid, target.time)
                altered.add(plan.family)
            if plan.swap.input:
                own, other = event.relation, 1 - event.relation
                assert plan.swap.input.relations[own] is plan.genuine.relations[own]
                paths = plan.swap.input.relations[other].paths
                assert paths == expected(prefix, plan.swap.donor_pair, other, event.time)
                if any(paths):
                    nonempty_donors.add(other)
        prefix.extend(group)
        replay.commit()
    assert altered == {"S", "T", "C"} and nonempty_donors == {0, 1}


def test_common_weights_and_original_function_at_initialization():
    baseline = OneHopDetector()
    candidate = OneHopDetector(history=OneHopConfig(two_hop=True))
    warm, train, _ = partitions([
        row(0, 7, 8, 2, split="warmup"), row(1, 0, 8, 3), row(2, 0, 9, 0),
    ])
    examples = []
    for detector in (baseline, candidate):
        replay = OneHopReplay(warm, train, config=detector.history)
        replay.commit()
        replay.commit()
        examples.append(replay.build(replay.next_group()[0]))
    assert any(examples[1].relations[1].paths)
    old, new = [d._new_model(replay.categories) for d in (baseline, candidate)]
    for name, param in old.named_parameters():
        updated = dict(new.named_parameters())[name]
        if name == "head.0.weight":
            assert updated.shape[1] - param.shape[1] == 24
            assert not torch.count_nonzero(updated[:, param.shape[1]:])
            updated = updated[:, :param.shape[1]]
        torch.testing.assert_close(updated, param, rtol=0, atol=0)
    assert "two_hop" not in baseline.get_config()["history"]
    torch.testing.assert_close(new([examples[1]]), old([examples[0]]))
    new([examples[1]]).sum().backward()
    assert torch.count_nonzero(new.head[0].weight.grad[:, -24:]) > 0

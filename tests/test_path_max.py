"""Independent path scan and end-to-end checks for the optional pooled path encoder."""

from dataclasses import replace
from math import log1p
from random import Random

import numpy as np
import torch

from src.models.history import NS
from src.models.one_hop import OneHopConfig, OneHopReplay, OneHopSampler
from src.models.one_hop_training import OneHopDetector, OneHopTraining
from tests.test_history_and_contrasts import direct_scopes, partitions, row


def scan(prefix, pair, relation, cutoff):
    result = []
    for scope, edges in enumerate(direct_scopes(prefix, pair, relation, cutoff)[1:], 1):
        seen, group = set(), []
        for parent in reversed(edges[-16:]):
            node = parent.computer if scope == 1 else parent.user
            if node in seen:
                continue
            seen.add(node)
            scopes = direct_scopes(prefix, parent.pair, relation, parent.time)
            for child in scopes[3-scope][-4:]:
                assert child.time < parent.time < cutoff and child.user != pair[0] and child.computer != pair[1]
                prev = scopes[0][-1] if scopes[0] else None
                values = [log1p((cutoff-parent.time)/(3600*NS)),
                          int(parent.action%2 == 0), int(parent.action%2 == 1),
                          int(child.action%2 == 0), int(child.action%2 == 1),
                          log1p((parent.time-child.time)/(3600*NS)), log1p(len(scopes[0])),
                          log1p((parent.time-prev.time)/(3600*NS)) if prev else 0., float(bool(prev))]
                group.append(tuple(map(np.float32, values)))
            if len(seen) == 2:
                break
        assert len(group) <= 8
        result.append(tuple(group))
    return tuple(result)


def fixture():
    rng = Random(42)
    rows = [row(0, 1, 1, 2, split="warmup")]
    rows += [row(1+i//4, rng.randrange(4), rng.randrange(4), rng.randrange(4), raw=f"p{i}")
             for i in range(220)]
    rows += [row(57, 0, 1, 0, split="val"), row(57, 0, 1, 2, split="val")]
    return partitions(rows)


def test_pooled_paths_match_raw_scan_including_donors_and_altered_targets():
    warm, train, val = fixture()
    replay = OneHopReplay(warm, train, val, config=OneHopConfig(latest=16, path_max=True))
    sampler = OneHopSampler(replay)
    prefix, donors, max_rows = [], 0, 0
    while group := replay.next_group():
        for e in group:
            if e.split != "train":
                continue
            plan = sampler.plan(e)
            for rid, block in enumerate(plan.genuine.relations):
                assert block.path_groups == scan(prefix, e.pair, rid, e.time)
                max_rows = max(max_rows, *(len(rows) for rows in block.path_groups))
            if plan.alteration.input:
                a = plan.alteration.event
                for rid, block in enumerate(plan.alteration.input.relations):
                    assert block.path_groups == scan(prefix, a.pair, rid, a.time)
            if plan.swap.input:
                rid = 1-e.relation
                assert plan.swap.input.relations[rid].path_groups == scan(prefix, plan.swap.donor_pair, rid, e.time)
                assert plan.swap.input.relations[e.relation] is plan.genuine.relations[e.relation]
                donors += 1
        prefix.extend(group)
        replay.commit()
    assert donors and max_rows == 8


def test_pooled_paths_zero_init_permutation_and_frozen_restore():
    warm, train, val = fixture()
    config = OneHopConfig(latest=16,path_max=True)
    replay = OneHopReplay(warm,train,val,config=config)
    replay._seek(len(warm)+len(train))
    examples = [replay.build(e) for e in replay.next_group()]
    new = OneHopDetector(history=config,training=OneHopTraining(epochs=2,block_targets=16))
    model = new._new_model(replay.categories)
    old = OneHopDetector()._new_model(replay.categories)
    torch.testing.assert_close(old(examples), model(examples))
    g = examples[0].relations[0]
    repeated = replace(g,path_groups=tuple(rows[::-1]+rows for rows in g.path_groups))
    assert g.visible() == repeated.visible()
    torch.testing.assert_close(model._pool_paths([g],1),model._pool_paths([repeated],1))
    new.fit(train,warmup=warm)
    assert new.model.head[0].weight[:, -32:].abs().sum() > 0
    assert not torch.equal(new.model.path_encoder[0].weight,model.path_encoder[0].weight)
    restored = OneHopDetector.restore(new.checkpoint())
    restored.bind_replay(warm,train,val)
    restored.update_state(warm)
    restored.update_state(train)
    assert np.isfinite(restored.score_and_update(val)).all()

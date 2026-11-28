from dataclasses import replace
from types import SimpleNamespace

import torch

from src.models.one_hop import OneHopConfig, OneHopReplay, OneHopSampling
from src.models.one_hop import _spaced_distances
from src.models.one_hop_training import OneHopDetector, OneHopTraining
from src.models.peer_context import peer_profile
from tests.test_history_and_contrasts import donor_fixture, partitions, row


def test_peer_profile_uses_one_vote_per_actor_and_distinguishes_missing():
    def peer(user, role, dept):
        return SimpleNamespace(user=user, role=role, department=dept)
    prior = [peer(1,4,3),peer(1,2,3),peer(2,2,-1)]
    assert peer_profile(prior,(2,3)) == (2.5/3,2/64,1.5/2,1/64,1.5/2,1/64)
    assert peer_profile(prior,(-2,3))[:2] == (.5,0)


def test_zero_query_preserves_reference_and_joint_path_restore():
    warm, train, _ = partitions(donor_fixture())
    base = OneHopDetector(history=OneHopConfig(latest=16))
    cfg = OneHopConfig(latest=16,peer_context=True,query_pool=True)
    replay = OneHopReplay(warm,train,config=cfg)
    model = OneHopDetector(history=cfg)._new_model(replay.categories)
    replay._seek(len(warm))
    sample = [replay.build(e) for e in replay.next_group()]
    torch.testing.assert_close(model(sample),base._new_model(replay.categories)(sample))
    model(sample).sum().backward()
    assert model.edge_query.weight.grad is not None
    cfg = replace(cfg,path_attention=True,path_max=True)
    detector = OneHopDetector(history=cfg,training=OneHopTraining(epochs=1),
                              sampling=OneHopSampling(context_probability=1.))
    detector.fit(train,warmup=warm)
    restored = OneHopDetector.restore(detector.checkpoint())
    assert restored.history == detector.history and restored.model.path_attention


def test_peer_context_matches_causal_scan_for_changed_pair_and_donor_cutoff():
    warm, train, _ = partitions([
        row(0, 1, 8, 0, role=1, department=2, split="warmup"),
        row(1, 2, 8, 0, role=2, department=2, split="warmup"),
        row(2, 1, 8, 1, role=2, department=3, split="warmup"),
        row(3, 1, 9, 0, role=2, department=3, split="warmup"),
        row(4, 2, 9, 2, role=1, department=3, split="warmup"),
        row(5, 3, 9, 0, role=2, department=3),
        row(5, 4, 9, 0, role=2, department=3),
    ])
    replay = OneHopReplay(warm, train, config=OneHopConfig(peer_context=True))
    replay._seek(len(warm))
    target = replay.next_group()[0]
    for pair in ((3, 9), (3, 8), (1, 8)):
        for end in (target.time, replay._times[2]):
            for rid, name in enumerate(("session", "device")):
                earlier = [e for e in replay._events if e.time < end and e.relation == rid
                           and e.user != pair[0] and e.computer == pair[1]]
                want = peer_profile(earlier[-64:], (2, 3))
                actual = replay._relation(target.time, pair, name, history_end=end, attributes=(2, 3))
                assert actual.peer == want
    real = replay.build(target)
    altered = replay._build(replace(target, role=1, department=2))
    assert real.relations[0].peer == (.75, 1/64, .75, 1/64, .75, 1/64)
    assert altered.relations[0].peer == (.25, 1/64, .25, 1/64, .25, 1/64)


def test_conditional_pool_preserves_groups_and_can_change_preference():
    from src.models.one_hop_training import OneHopScorer

    messages = torch.tensor([[1., 0.], [0., 1.], [1., 0.], [0., 1.]])
    ids = torch.tensor([0, 0, 2, 2])
    queries = torch.tensor([[2., 0.], [4., 4.], [0., 2.]])
    result = OneHopScorer._attention(messages, ids, queries, 3)
    expected = torch.softmax(torch.tensor([2., 0.]) / 2**.5, dim=0)
    torch.testing.assert_close(result[0], expected)
    torch.testing.assert_close(result[1], torch.zeros(2))
    torch.testing.assert_close(result[2], expected.flip(0))


def test_spaced_history_never_exceeds_capacity_or_repeats_an_event():
    for limit in (1, 2, 3, 8, 16, 32):
        for available in range(8 * limit + 1):
            offsets = _spaced_distances(available, limit)
            assert sorted(set(offsets), reverse=True) == list(offsets)
            assert len(offsets) == min(limit, available)
            assert all(1 <= d <= available for d in offsets)
            recent = min((limit + 1) // 2, available)
            assert set(range(1, recent + 1)).issubset(offsets)
            if available and limit > 1:
                assert max(offsets) == available

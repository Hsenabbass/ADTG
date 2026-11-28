from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.models.partner_allocation import PartnerAllocation, window_bounds
from tools.partner_clock import DAY, clock_probabilities, kernel_counts


def posting(times, pairs):
    return SimpleNamespace(times=times, events=[SimpleNamespace(user=u, computer=v) for u, v in pairs])


def test_endpoints_and_tied_prefix_are_anonymous():
    def values(u, v, other_u, other_v):
        a = posting([1, 2, 3, 5, 5], [(u, v), (u, other_v), (u, v), (u, other_v), (u, other_v)])
        d = posting([1, 3, 4], [(u, v), (u, v), (other_u, v)])
        index = PartnerAllocation({(0, u): a}, {(0, v): d})
        return index.features(0, (u, v), 5)
    out = values(1, 2, 3, 4)
    assert out == values(35, 6, 73, 2)
    assert out[:3] == out[6:9] == (2/3, 1/3, 3/8)
    assert out[3:6] == out[9:] == (0., 0., 0.)
    times = [1, 2, 3, 3, 4, 5, 6, 7, 8, 9, 10]
    assert window_bounds(times, len(times), 0, 8) == (4, 11)
    assert window_bounds(times, len(times), 8, 72) == (0, 2)


def test_clock_counts_exclude_target_group_and_quarantine_and_wrap_midnight():
    times = np.array([23*3600, DAY, DAY, DAY+3600, 2*DAY])
    hours = times // 3600 % 24
    frame = pd.DataFrame({"r": [0]*5})
    for lag in (0, DAY):
        mass, n = kernel_counts(frame, ["r"], times, hours, lag)
        for i, t in enumerate(times):
            past = hours[(times < t-lag) & (times >= t-84*DAY)]
            distance = (past-hours[i]) % 24
            assert n[i] == len(past)
            assert mass[i] == np.where(distance == 0,.5,np.isin(distance,[1,23])*.25).sum()


def test_pair_clock_captures_crossed_context_with_equal_marginals():
    # Two actors and two destinations have equal morning/evening frequencies.
    # Each pair historically occupies just one of the two periods.
    q, p = clock_probabilities(np.full((3,3),.5), np.array([20., 0., 0.]),
                               np.array([20,20,0]), np.full(3,1/3), 2.)
    assert p[0] > q[0] and p[1] < q[1] and p[2] == q[2]


def test_third_party_paths_exclude_direct_pair_and_identify_isolated_components():
    from tools.probe_bipartite_support import PriorGraph

    # u0 -> r1 -> u1 -> r0 is the only alternative path.
    edges = [(0,1), (1,1), (1,0), (2,2)]
    graph = PriorGraph(edges)
    assert graph.support(0,0) == (1, .25, False, False)
    assert PriorGraph(edges + [(0,0)]).support(0,0) == graph.support(0,0)
    assert graph.support(2,2) == (0, 0., False, True)
    assert graph.support(7,7) == (0, 0., False, False)
    # An additional actor is reachable even though it makes no new path to r0.
    assert PriorGraph(edges + [(3,1)]).support(0,0) == (1, 1/6, True, False)


def test_one_hop_donor_uses_its_own_prefix_and_preserves_current_relation():
    from src.models.one_hop import OneHopConfig, OneHopReplay
    from tests.test_history_and_contrasts import partitions, row

    warm, train, _ = partitions([row(t,u,v,a,split="warmup") for t,u,v,a in [
        (1,1,2,0), (2,1,2,2), (3,3,4,2), (4,3,5,2), (5,3,4,3)]]
        + [row(10,1,2,0)])
    replay = OneHopReplay(warm,train,config=OneHopConfig(partner_allocation=True))
    replay._seek(len(warm))
    event, = replay.next_group()
    original = replay.build(event)
    cutoff = warm.timestamp.iloc[3].value
    mixed = replay.with_history_features(original,event,"device",(3,4),cutoff)
    assert mixed.allocation[:12] == original.allocation[:12]
    assert mixed.allocation[12:] == replay.allocation_index.features(1,(3,4),cutoff)
    assert mixed.allocation[12:] != replay.allocation_index.features(1,(3,4),event.time)

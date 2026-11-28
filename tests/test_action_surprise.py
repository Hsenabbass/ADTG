from math import log

import numpy as np
import pytest

from src.models.action_surprise import ActionSurpriseDetector
from tests.test_history_and_contrasts import partitions, row


def test_cold_start_and_personal_backoff():
    _, train, _ = partitions([row(1, 1, 1, 0), row(2, 1, 2, 0), row(3, 2, 1, 2)])
    model = ActionSurpriseDetector()
    support = []
    scores = model.score_and_update(train, audit=support)
    global_logon = 2 / 5
    population = (1 + 10 * global_logon) / 11
    user = (1 + 10 * population) / 11
    population_connect = (10 * (1 / 6)) / 12
    np.testing.assert_allclose(scores, [-log(1/4), -log(user), -log(population_connect)])
    assert support == [(True, True, 0, 0), (False, True, 1, 0), (True, True, 0, 0)]
    model.reset_state()
    np.testing.assert_array_equal(scores, model.score_and_update(train))


def test_simultaneous_commit_session_boundaries_and_support():
    _, train, _ = partitions([row(0, 1, 1, 0), row(0, 1, 1, 2),
                              row(900, 1, 1, 2), row(910, 1, 1, 1),
                              row(920, 1, 1, 0), row(1820, 1, 1, 2)])
    model = ActionSurpriseDetector()
    support = []
    scores = model.score_and_update(train, audit=support)
    assert scores[0] == scores[1] == pytest.approx(log(4))
    assert support[:2] == [(True, True, 0, 0)] * 2
    assert model.pairs[((1, 1), (-2, -1, 0))] == [1, 0, 1, 0]
    assert model.pairs[((1, 1), (1, 2, 1))] == [0, 0, 1, 0]
    assert model.pairs[((1, 1), (1, 2, 2))] == [0, 1, 0, 0]
    assert model.pairs[((1, 1), (-1, 1, 0))] == [1, 0, 0, 0]
    assert model.pairs[((1, 1), (1, 0, 0))] == [0, 0, 1, 0]
    with pytest.raises(ValueError, match="advance strictly"):
        model.score_and_update(train.iloc[-1:])
    model.reset_state()
    model.update_state(train.iloc[:2])
    np.testing.assert_array_equal(scores[2:], model.score_and_update(train.iloc[2:]))


def test_graph_input_matches_streaming_score_and_recomputes_mixed_history():
    from dataclasses import replace
    import pandas as pd
    import torch
    from src.models.one_hop import OneHopReplay, OneHopConfig
    from src.models.one_hop_training import OneHopDetector

    warm, train, _ = partitions([row(0, 1, 1, 0, split="warmup"), row(0, 1, 1, 2, split="warmup"),
                                 row(10, 2, 2, 0), row(20, 2, 2, 1), row(25, 1, 1, 3),
                                 row(30, 1, 1, 2), row(30, 1, 1, 3), row(900, 1, 1, 2)])
    replay = OneHopReplay(warm, train, config=OneHopConfig(action_surprise=True))
    frame = pd.concat([warm, train])
    oracle = ActionSurpriseDetector()
    expected = oracle.score_and_update(frame)
    while events := replay.next_group():
        for event in events:
            example = replay.build(event)
            assert example.surprise == pytest.approx(expected[event.event_idx])
        if event.event_idx == len(frame) - 1:
            break
        replay.commit()

    # For a session donor, the donor's logoff closes the recipient's device context.
    # The newest recipient device action is Disconnect (last action in the tie).
    oracle.reset_state()
    oracle.update_state(frame.iloc[:-1])
    mixed = replay.with_history_features(example, event, "session", (2, 2))
    def expected_for(target, context):
        return oracle._score((target.time, target.user, target.pair, target.action, context))
    assert mixed.surprise == pytest.approx(expected_for(event, (-1, 3, 0)))
    swapped_device = replay.with_history_features(example, event, "device", (2, 2))
    assert swapped_device.surprise == pytest.approx(expected_for(event, (1, 0, 0)))
    flipped = replace(event, action=3)
    assert replay._build(flipped).surprise == pytest.approx(expected_for(flipped, (1, 3, 2)))
    earlier = replace(event, time=replay._events[3].time, computer=2, user=2)
    oracle.reset_state()
    oracle.update_state(frame.iloc[:3])
    assert replay._build(earlier).surprise == pytest.approx(expected_for(earlier, (0, 0, 0)))

    base = OneHopDetector()._new_model(replay.categories)
    augmented = OneHopDetector(history=replay.config)._new_model(replay.categories)
    torch.testing.assert_close(augmented.head[0].weight[:, :-1], base.head[0].weight, rtol=0, atol=0)
    assert torch.count_nonzero(augmented.head[0].weight[:, -1]) == 0
    torch.testing.assert_close(base([example]), augmented([example]))

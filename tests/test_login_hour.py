from dataclasses import replace
from math import log1p

import pandas as pd
import pytest
import torch

from src.models.login_hour import DAY, HOUR
from src.models.one_hop import OneHopConfig, OneHopReplay
from src.models.one_hop_training import OneHopDetector
from tests.test_history_and_contrasts import partitions, row


def scan(events, user, time, cutoff):
    target = pd.Timestamp(time)
    prior = [e for e in events if e.action == 0 and time - 28*DAY <= e.time < cutoff
             and (pd.Timestamp(e.time).weekday() >= 5) == (target.weekday() >= 5)]
    personal = [e for e in prior if e.user == user]

    def near(items):
        offsets = [abs(e.time % DAY - time % DAY) for e in items]
        return sum(min(d, DAY-d) <= HOUR for d in offsets)

    prior_rate = (near(prior) + 1/12) / (len(prior) + 1)
    return (near(personal) + 10*prior_rate) / (len(personal) + 10), log1p(len(personal))


def test_personal_frequency_is_as_of_login_with_ties_wraparound_and_session_donors():
    d = 86400
    rows = [row(0, 1, 1, 0, split="warmup"), row(1, 2, 2, 0, split="warmup")]
    for day in range(1, 35):
        rows.extend([row(day*d+60, 1, 3, 0), row(day*d+86300, 1, 1, 0),
                     row(day*d+10*3600, 2, 2, 0)])
    rows.extend([row(35*d+60, 1, 4, 0), row(35*d+60, 1, 4, 2),
                 row(35*d+70, 1, 3, 0), row(35*d+100, 1, 4, 2),
                 row(35*d+120, 1, 4, 1), row(35*d+121, 1, 4, 3)])
    warm, train, _ = partitions(rows)
    replay = OneHopReplay(warm, train, config=OneHopConfig(login_hour=True))
    events = replay._events
    previous = {}
    while group := replay.next_group():
        for e in group:
            anchor = e if e.action == 0 else previous.get(e.pair)
            want = scan(events, e.user, anchor.time, anchor.time) if anchor and anchor.action == 0 else (0., 0.)
            v = replay.build(e)
            assert v.login_hour == pytest.approx(want)
            if e.action == 2 and e == events[-3]:
                donor = previous[(2,2)]
                assert replay.with_history_features(v, e, "session", (2,2)).login_hour == pytest.approx(
                    scan(events, 2, donor.time, donor.time))
                assert replay.with_history_features(v, e, "device", (2,2)).login_hour == v.login_hour
                earlier = replace(e, action=0, time=e.time-3*DAY)
                assert replay._build(earlier).login_hour == pytest.approx(scan(events, e.user, earlier.time, earlier.time))
        for e in group:
            if e.relation == 0:
                previous[e.pair] = e
        replay.commit()
    base = OneHopDetector()._new_model(replay.categories)
    augmented = OneHopDetector(history=replay.config)._new_model(replay.categories)
    torch.testing.assert_close(base.head[0].weight, augmented.head[0].weight[:, :-2], rtol=0, atol=0)
    assert torch.count_nonzero(augmented.head[0].weight[:, -2:]) == 0

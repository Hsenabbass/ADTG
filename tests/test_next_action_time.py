import numpy as np
import torch

from src.models.next_action_time import NextActionTime, forecast_example, N_ACTIONS, N_BINS
from tests.test_history_and_contrasts import row, partitions


def example(target_time, action, intervening):
    warm, train, _ = partitions([
        row(1, 0, 0, 0, split="warmup"), row(1, 0, 0, 2, split="warmup"),
        row(2, 0, 1, intervening), row(target_time, 0, 0, action),
        row(target_time, 0, 0, 1 if action != 1 else 2),
    ])
    model = NextActionTime(42, lambda: None)
    model.bind({"warmup": warm, "train": train})
    model.replay._seek(len(warm) + 1)
    group = model.replay.next_group()
    x, label, gap = forecast_example(model.replay, next(e for e in group if e.action == action))
    np.testing.assert_equal(x, forecast_example(model.replay, group[-1])[0])
    return x, label, gap


def test_forecast_excludes_current_mark_wait_and_intervening_events():
    a, action_a, gap_a = example(8, 0, 0)
    b, action_b, gap_b = example(20, 3, 2)
    np.testing.assert_array_equal(a,b)
    assert a[0] == 1 and action_a != action_b and gap_a != gap_b


def test_unseen_pair_marginalizes_unknown_wait():
    warm, train, _ = partitions([row(0,0,0,0,split="warmup"),row(1,1,1,2)])
    m = NextActionTime(42, lambda: None)
    m.bind({"warmup":warm,"train":train})
    m.replay._seek(1)
    x, action, gap = forecast_example(m.replay, m.replay.next_group()[0])
    assert not np.any(x) and gap == -1
    tensor = torch.from_numpy(x[None])
    probs = m.network(tensor).softmax(1).reshape(N_ACTIONS,N_BINS)
    torch.testing.assert_close(m.losses(tensor,torch.tensor([action]),torch.tensor([gap]))[0],
                               -probs[action].sum().log())


def test_known_pair_uses_joint_probability_of_observed_action_and_gap():
    x, action, gap = example(8, 2, 0)
    model = NextActionTime(42, lambda: None)
    x = torch.from_numpy(x[None])
    probs = model.network(x).softmax(1).reshape(N_ACTIONS, N_BINS)
    observed = model.losses(x, torch.tensor([action]), torch.tensor([gap]))
    torch.testing.assert_close(observed[0], -probs[action, gap].log())

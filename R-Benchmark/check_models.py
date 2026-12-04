"""Exercise both training arms with synthetic multi-relation interactions."""
import argparse

from models_r import WIDTH, PostuvanTGN, create_model, logits, prepare_r, training_loss
from m1_cert_learned import history
import numpy as np
import torch


def check(name, r_on):
    torch.manual_seed(42)
    random = np.random.default_rng(42)
    size = 400
    users = random.integers(1, 11, size)
    hosts = random.integers(11, 21, size)
    times = np.arange(size, dtype=np.float64)
    relations = random.integers(0, 2, size)
    marks = np.vstack([np.zeros(2), np.eye(2)[relations]]).astype(np.float32)
    model = create_model(name, np.zeros((21, 1), np.float32), marks,
                         history(users, hosts, times, size))
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=0.001)
    dropout = torch.Generator().manual_seed(43)
    stop = size - 16
    plan = prepare_r(name, relations, users, hosts, times, marks, 0, stop, 42,
                     r_on=r_on, relation_names=["a", "b"])
    total = 0
    for first in range(0, stop, 32):
        last = min(first + 32, stop)
        rows = slice(first, last)
        context = model[0].edge_raw_features[torch.arange(first + 1, last + 1)]
        negative = (users[rows], np.roll(hosts[rows], 1), times[rows], context)
        loss, accepted = training_loss(model, name, plan, first, users[rows], hosts[rows],
                                      times[rows], context, negative, dropout)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training loss")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if isinstance(model[0], PostuvanTGN):
            model[0].memory_bank.detach_memory_bank()
        total += accepted
    if r_on and (total == 0 or total != plan.admitted.sum()):
        raise ValueError("Missing or inconsistent R coverage")
    if isinstance(model[0], PostuvanTGN):
        bank = model[0].memory_bank
        for node in np.unique(np.r_[users[:stop], hosts[:stop]]):
            latest = times[:stop][(users[:stop] == node) | (hosts[:stop] == node)].max()
            assert max(stamp for _, stamp in bank.node_raw_messages[node]) == latest
        snapshot = bank.backup_memory_bank()
    model.eval()
    with torch.no_grad():
        context = model[0].edge_raw_features[torch.arange(stop + 1, size + 1)]
        scores = -logits(model, users[stop:], hosts[stop:], times[stop:], context)
    if isinstance(model[0], PostuvanTGN):
        memory, clock, messages = bank.backup_memory_bank()
        torch.testing.assert_close(memory, snapshot[0])
        torch.testing.assert_close(clock, snapshot[1])
        assert messages.keys() == snapshot[2].keys()
        for node, entries in messages.items():
            for (msg, stamp), (prior, prior_stamp) in zip(entries, snapshot[2][node], strict=True):
                torch.testing.assert_close(msg, prior)
                assert stamp == prior_stamp
    if not torch.isfinite(scores).all():
        raise ValueError("Nonfinite evaluation score")
    print(f"{name} R-{'on' if r_on else 'off'}: {total} swaps, {len(scores)} finite scores")
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=WIDTH)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for name in ([args.model] if args.model else WIDTH):
        if torch.equal(check(name, False), check(name, True)):
            raise ValueError(f"{name} produced identical scores across training arms")

"""Compare a frozen actor-and-clock mark predictor with a bounded change alternative."""
from argparse import ArgumentParser
from collections import Counter, defaultdict, deque
from itertools import groupby
import json
import math
from time import perf_counter

import numpy as np

from src.data.loaders import load_events
from tools.compare_partner_allocation import block_labels, budget_results
from tools.overnight_study import OUT, PREPARED, RECORD
from tools.overnight_review import read


class OrdinaryMarks:
    def __init__(self, observations, alphabet):
        self.counts = defaultdict(Counter)
        self.alphabet = alphabet
        for actor, clock, mark in observations:
            for key in self.keys(actor, clock):
                self.counts[key][mark] += 1
        self.totals = {key: sum(values.values()) for key, values in self.counts.items()}

    @staticmethod
    def keys(actor, clock):
        return (), ("actor", actor), ("clock", clock), (actor, clock)

    def prob(self, actor, clock, mark):
        def shrink(key, prior, weight):
            values = self.counts.get(key)
            return prior if values is None else (values[mark] + weight * prior) / (self.totals[key] + weight)
        root, actor_key, clock_key, cell = self.keys(actor, clock)
        background = shrink(root, 1 / self.alphabet, 1)
        actor_p = shrink(actor_key, background, 32)
        clock_p = shrink(clock_key, background, 32)
        return shrink(cell, (actor_p + clock_p) / 2, 32)


def change_evidence(history, current, horizon):
    """Sequential alternative versus ordinary conditional probabilities on a fixed suffix."""
    sequence = [*list(history)[-(horizon-1):], current]
    count = Counter()
    n = 0
    log_ratio = 0.
    for _, group in groupby(sequence, key=lambda x: x[0]):
        same_time = list(group)
        for _, mark, p in same_time:
            alternate = (count[mark] + 8 * p) / (n + 8)
            log_ratio += math.log(alternate / p)
        count.update(x[1] for x in same_time)
        n += len(same_time)
    return log_ratio


def run(origin, size):
    t0 = perf_counter()
    stream = load_events(PREPARED, "train").set_index("event_idx")
    features = np.load(OUT / "sequence_features.npy", mmap_mode="r")
    first, stop, end = read(RECORD / "split_lock.json")[f"overnight_{origin}_{size}k"]["offsets"]
    train, target = stream.iloc[first:stop], stream.iloc[stop:end]
    f = features[train.index[0]:train.index[-1]+1, :3]
    breaks = np.unique(np.quantile(f[f[:, 2] >= 0, 2], [.25, .5, .75]))
    actions = {int(a): i for i, a in enumerate(np.unique(f[:, 1]))}
    def marks(frame):
        rows = features[frame.index[0]:frame.index[-1]+1]
        gaps = np.searchsorted(breaks, rows[:,2], side="right") + 1
        gaps[rows[:,2] < 0] = 0
        return (((int(s) * (len(actions)+1) + actions.get(int(a), len(actions))) * (len(breaks)+2)) + int(g)
                for (s, a), g in zip(rows[:,:2], gaps, strict=True))
    model = OrdinaryMarks(zip(train.src_id, train.timestamp.dt.hour // 4, marks(train), strict=True),
                          16 * (len(actions)+1) * (len(breaks)+2))
    observations = zip(target.timestamp.array.asi8, target.src_id, target.timestamp.dt.hour // 4,
                       marks(target), strict=True)
    history = defaultdict(lambda: deque(maxlen=15))
    score = []
    for time, same_time in groupby(observations, key=lambda x: x[0]):
        pending = []
        for _, actor, clock, mark in same_time:
            p = model.prob(actor, clock, mark)
            value = (time, mark, p)
            score.append((-math.log(p), change_evidence(history[actor], value, 4),
                          change_evidence(history[actor], value, 16)))
            pending.append((actor, value))
        for actor, value in pending:
            history[actor].append(value)
    table = target[["timestamp","relation_id","action_id"]].copy()
    table["day"] = table.timestamp.dt.normalize()
    variants = ("ordinary", "change4", "change16")
    table[[f"{a}_10" for a in variants]] = np.asarray(score)
    table.to_parquet(OUT / f"change_f{origin}_{size}.parquet")
    elapsed = perf_counter()-t0
    table = table.join(block_labels(PREPARED, table.index))
    results = {v: budget_results(table, v, "ordinary", 10) for v in variants}
    report = dict(origin=origin, train=len(train), validation=len(target), elapsed_seconds=elapsed,
                  mean_mark_nll=float(table.ordinary_10.mean()), results=results)
    (RECORD / f"change_f{origin}_{size}.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--origins", type=int, nargs="+", default=[1,2,3])
    parser.add_argument("--size", type=int, default=200)
    args = parser.parse_args()
    for origin in args.origins:
        run(origin, args.size)

"""M1 count and forest baselines on the frozen M3 populations."""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from file_context_classical import grouped_keys, midas_scope
from typed_evidence import MARGIN, RelationEvidence


def candidates(s, name, seed, settings, testing):
    lo, end = (s.test, s.end) if testing else (s.stop, s.test)
    if name == "MIDAS-R":
        scores = {setting: np.zeros(end-lo) for setting in settings}
        for keys in (s.src[:end]*s.nodes+s.dst[:end], s.src[:end], s.dst[:end]):
            groups = grouped_keys(s.time[:end], keys*len(s.index.names)+s.rel[:end])
            for decay in settings:
                v = midas_scope(groups, s.time[0], 3600*s.time_scale, decay)
                np.maximum(scores[decay], v[lo:end], out=scores[decay])
        return scores, {}
    layers = []
    start = int(s.time[0]) - MARGIN*s.time_scale
    for r, relation in enumerate(s.index.names):
        rows = np.flatnonzero(s.rel[:end] == r)
        if not len(rows):
            raise ValueError(f"Missing relation {relation}")
        frame = pd.DataFrame(dict(time=s.time[rows], user_key=s.src[rows],
                                  host_key=s.dst[rows], activity=s.events[2][rows], id=rows))
        actions = (r,) if s.dataset == "atlas" else tuple(
            i for i, (rel, _) in enumerate(s.record["actions"]) if rel == relation)
        layers.append(RelationEvidence(relation, frame, actions, s.nodes, start, int(s.time[end-1])-start+1,
                                       time_scale=s.time_scale, compact_pairs=True))

    def matrix(a, b):
        q = s.query.take(slice(a, b))
        return np.column_stack([s.fields[a:b], *(layer.summarize(q).values for layer in layers)])

    width = s.fields.shape[1] + sum(len(layer.fields) for layer in layers)
    train = np.empty((s.stop, width), np.float32)
    for a in range(0, s.stop, 4096):
        b = min(s.stop, a+4096)
        train[a:b] = matrix(a,b)
    scores = {}
    forest = IsolationForest(max_samples=2048, random_state=seed, warm_start=True, n_jobs=1)
    for size in settings:
        forest.set_params(n_estimators=size).fit(train)
        scores[size] = np.concatenate([-forest.score_samples(matrix(a,min(a+4096,end)))
                                       for a in range(lo,end,4096)])
    return scores, {}

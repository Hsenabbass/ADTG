"""Estimate the usual mix and variation of event types at an actor or directed edge."""
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, gammaln
from scipy.stats import betabinom

DAY = 24 * 3600 * 10**9
SCOPES = (("src_id",), ("dst_id",), ("src_id", "dst_id"))


class Postings:
    def __init__(self, history, categories):
        if not history.timestamp.is_monotonic_increasing or history.timestamp.isna().any():
            raise ValueError("History must contain chronological event times")
        if history[["src_id", "dst_id", "relation_id"]].isna().any().any():
            raise ValueError("History requires observed endpoints and relation types")
        self.times = history.timestamp.to_numpy(dtype="datetime64[ns]").astype(np.int64)
        self.types = len(categories) + 1
        mapping = {v:i for i,v in enumerate(categories)}
        history = history.assign(mark=history.relation_id.map(mapping).fillna(len(categories)).astype(int))
        self.tables = {}
        for keys in SCOPES:
            inds = history.groupby([*keys, "mark"], sort=False, observed=True).indices
            self.tables[keys] = {k:self.times[rows] for k,rows in inds.items()}

    def counts(self, frame, keys, days_before, days_through):
        table = self.tables[keys]
        times = frame.timestamp.to_numpy(dtype="datetime64[ns]").astype(np.int64)
        counts = np.zeros((len(frame), self.types), dtype=np.int64)
        for value, rows in frame.groupby(list(keys), sort=False, observed=True).indices.items():
            key = value if isinstance(value, tuple) else (value,)
            hi = times[rows] - days_through * DAY
            lo = times[rows] - days_before * DAY
            for mark in range(self.types):
                posting = table.get((*key, mark))
                if posting is not None:
                    counts[rows,mark] = posting.searchsorted(hi) - posting.searchsorted(lo)
        return counts


def weekly_cells(train, keys, vocab):
    times = train.timestamp.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    start = int(times[0])
    ends = np.minimum(start + (((times-start)//(7*DAY))+1)*(7*DAY), int(times[-1])+1)
    week = train.assign(timestamp=pd.to_datetime(ends))
    table = week.groupby([*keys, "timestamp", "relation_id"], observed=True).size().unstack(fill_value=0)
    outcomes = table.reindex(columns=vocab, fill_value=0).to_numpy(dtype=float)
    outcomes = np.column_stack((outcomes, np.zeros(len(outcomes))))
    assert int(outcomes.sum()) == len(train)
    return table.reset_index()[[*keys, "timestamp"]], outcomes


def previous_counts(postings, frame, keys):
    own = postings.counts(frame, keys, 112, 28)
    if len(keys) == 1:
        return (own,)
    rest = [postings.counts(frame, side, 112, 28) - own for side in SCOPES[:2]]
    assert all((a >= 0).all() for a in rest)
    return own, *rest


def shrink(counts, prior, strength):
    return (counts + strength * prior) / (counts.sum(axis=1, keepdims=True) + strength)


def proportions(factors, history, population):
    tau = np.exp(factors[0])
    if len(history) == 1:
        return shrink(history[0], population, tau)
    old_pair, old_actor, old_resource = history
    actor = shrink(old_actor, population, tau)
    resource = shrink(old_resource, population, tau)
    w = expit(factors[3])
    return shrink(old_pair, w*actor + (1-w)*resource, np.exp(factors[2]))


def fit_counts(history, counts, population):
    total = counts.sum(axis=1)
    def objective(params):
        q = proportions(params, history, population)
        kappa = np.exp(params[1])
        alpha = kappa*q
        ll = gammaln(kappa) - gammaln(kappa+total) + (gammaln(alpha+counts)-gammaln(alpha)).sum(axis=1)
        return -ll.mean()
    init = [np.log(32), np.log(8)]
    bounds = [(-4, 12)] * 2
    if len(history) > 1:
        init.extend([np.log(32),0])
        bounds += [(-4,12),(-6,6)]
    result = minimize(objective, init, bounds=bounds, method="L-BFGS-B", options={"ftol":1e-9})
    if not result.success:
        result = minimize(objective, result.x, bounds=bounds, method="Powell",
                          options={"ftol":1e-9,"xtol":1e-5})
    if not result.success or not np.isfinite(result.fun) or result.fun > objective(init) + 1e-7:
        raise RuntimeError(f"Invalid count likelihood fit: {result.message}")
    return result.x


def upper_surprise(q, kappa, typed, totals):
    # Conditional on the present draw being the observed type, alpha for it increases by one.
    # Use the lower tail of the complementary count, avoiding 1 minus a rounded CDF near one.
    alpha, other = kappa*q+1, kappa*(1-q)
    pairs, reverse = np.unique(np.column_stack((typed, totals, alpha, other)), axis=0, return_inverse=True)
    hits, n, a, b = pairs.T
    tail = betabinom.cdf(n-hits, n.astype(int), b, a)
    return -np.log(np.clip(tail[reverse], 1e-300, 1.))



@dataclass(frozen=True)
class RelationMix:
    """A checkpoint needs only the vocabulary, population shares and fitted parameters."""

    scope: str
    vocabulary: tuple
    population: tuple
    parameters: tuple

    @property
    def keys(self):
        return SCOPES[0] if self.scope == "actor" else SCOPES[2]

    @classmethod
    def fit(cls, warmup, train, scope="pair"):
        if scope not in ("actor", "pair"):
            raise ValueError("Expected actor or pair scope")
        if train.empty or not train.timestamp.is_monotonic_increasing:
            raise ValueError("Fit events must be nonempty and chronological")
        if not warmup.empty and (not warmup.timestamp.is_monotonic_increasing
                                or warmup.timestamp.iloc[-1] >= train.timestamp.iloc[0]):
            raise ValueError("Warmup must strictly precede the fit interval")
        categories = sorted(train.relation_id.unique().tolist())
        keys = SCOPES[0] if scope == "actor" else SCOPES[2]
        postings = Postings(pd.concat([warmup, train], ignore_index=True), categories)
        frequency = np.r_[[int(train.relation_id.eq(c).sum()) for c in categories], 0]
        population = (frequency+.5) / (len(train)+len(frequency)*.5)
        cells, counts = weekly_cells(train, keys, categories)
        params = fit_counts(previous_counts(postings, cells, keys), counts, population)
        return cls(scope, tuple(categories), tuple(population.tolist()), tuple(params.tolist()))

    def statistics(self, posts, queries):
        old = previous_counts(posts, queries, self.keys)
        recent = posts.counts(queries, self.keys, 7, 0)
        category = pd.Index(self.vocabulary).get_indexer(queries.relation_id)
        loc = np.arange(len(queries)), np.where(category >= 0, category, len(self.vocabulary))
        q = proportions(np.asarray(self.parameters), old, np.asarray(self.population))[loc]
        k, n = recent[loc], recent.sum(axis=1)
        kappa = np.exp(self.parameters[1])
        p = (k + kappa*q) / (n + kappa)
        return pd.DataFrame({"ordinary": -np.log(q), "increase": np.log(p/q),
                             "tail": upper_surprise(q,kappa,k,n)}, index=queries.index)

    def checkpoint(self):
        return asdict(self)

    @classmethod
    def restore(cls, state):
        scope = state["scope"]
        vocab = tuple(state["vocabulary"])
        pop = np.asarray(state["population"], dtype=float)
        params = np.asarray(state["parameters"], dtype=float)
        if (scope not in ("actor", "pair") or not vocab or len(set(vocab)) != len(vocab)
            or len(pop) != len(vocab)+1 or not np.isfinite(pop).all() or not (pop > 0).all()
            or not np.isclose(pop.sum(),1) or not np.isfinite(params).all()
            or len(params) != (2 if scope == "actor" else 4)):
            raise ValueError("Invalid relation-mix checkpoint")
        return cls(scope, vocab, tuple(pop.tolist()),tuple(params.tolist()))


def empirical_tail(calibration, values, raw_tail):
    """Upper empirical tail, counting ties and keeping order between adjacent fit values."""
    calibration = np.asarray(calibration, dtype=np.float64)
    values, raw_tail = np.asarray(values), np.asarray(raw_tail)
    if not len(calibration) or calibration.ndim != 1 or values.shape != raw_tail.shape:
        raise ValueError("Expected one calibration vector and aligned queries")
    if not np.isfinite(calibration).all() or not np.isfinite(values).all() or not np.isfinite(raw_tail).all():
        raise ValueError("Tail calibration requires finite values")
    if (raw_tail < 0).any() or (raw_tail > 1).any():
        raise ValueError("The tie-breaking probability must lie between zero and one")
    reference = np.sort(calibration)
    above_or_equal = len(reference) - np.searchsorted(reference, values, side="left")
    return (above_or_equal + (1 + raw_tail) / 2) / (len(reference) + 1)


def joint_forecast_score(neural, rate_surprise, reference_neural, reference_rate):
    """Use the stronger calibrated signal for each event; the count model can also abstain."""
    neural = np.asarray(neural, dtype=np.float64)
    rate_surprise = np.asarray(rate_surprise, dtype=np.float64)
    if neural.shape != rate_surprise.shape or (rate_surprise < 0).any():
        raise ValueError("Both forecasts must describe the same events with valid score ranges")
    if len(reference_neural) != len(reference_rate):
        raise ValueError("Both reference distributions must cover the same fitting window")
    neural_tail = empirical_tail(reference_neural, neural, 1 - neural)
    predicted_tail = np.exp(-rate_surprise)
    shift_tail = np.maximum(predicted_tail, empirical_tail(reference_rate,rate_surprise,predicted_tail))
    return -np.log(np.minimum(neural_tail, shift_tail))

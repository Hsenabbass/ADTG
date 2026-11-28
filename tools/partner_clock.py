"""Estimate a pair's clock distribution relative to its endpoint marginals without labels."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar

from src.data.loaders import load_events
from src.eval.study_splits import DEVELOPMENT_WINDOWS
from tools.balanced_timing_trial import save

DAY = 86400
WINDOWS = {"july5days": ("2010-07-21", "2010-07-26"),
           "august": ("2010-08-23", "2010-09-06"), "november": ("2010-11-15", "2010-11-29"),
           "confirmation": ("2010-09-27", "2010-10-11")}
TRANSFER = {"july": ("july5days", "august"), "october": ("november",)}
OUT = Path("local_outputs/partner_allocation")


def kernel_counts(frame, keys, times, hours, lag=0):
    """Return historical mass at the observed hour and total events by grouping prefix."""
    mass = np.zeros(len(frame))
    support = np.zeros(len(frame), np.int64)
    for ids in frame.groupby(keys, sort=False, observed=True).indices.values():
        t = times[ids]
        h = hours[ids]
        lower = t - 84 * DAY
        upper = t - lag
        support[ids] = np.searchsorted(t, upper) - np.searchsorted(t, lower)
        for b in np.unique(h):
            select = np.flatnonzero(h == b)
            for offset, weight in ((-1,.25), (0,.5), (1,.25)):
                past = t[h == (b + offset) % 24]
                mass[ids[select]] += weight * (np.searchsorted(past, upper[select]) -
                                               np.searchsorted(past, lower[select]))
    return mass, support


def fit_reference(endpoints, pair_mass, pair_n):
    def risk(w):
        return -np.log(endpoints @ w).mean()

    def gradient(w):
        return -(endpoints / (endpoints @ w)[:, None]).mean(axis=0)

    result = minimize(risk, np.full(3, 1/3), jac=gradient, method="SLSQP",
                      constraints=[dict(type="eq", fun=lambda w: w.sum()-1, jac=lambda w: np.ones(3))],
                      bounds=[(0,1)] * 3, options={"ftol": 1e-10})
    assert result.success
    weights = result.x / result.x.sum()
    q = endpoints @ weights

    def pair_risk(log_prior):
        alpha = np.exp(log_prior)
        return -np.log((pair_mass + alpha*q) / (pair_n + alpha)).mean()

    result = minimize_scalar(pair_risk, bounds=np.log([.25, 4096]), method="bounded")
    assert result.success
    alpha = float(np.exp(result.x)) if result.fun < risk(weights) else None
    return weights, alpha


def clock_probabilities(endpoints, pair_mass, pair_n, weights, alpha):
    q = endpoints @ weights
    p = q if alpha is None else np.where(pair_n==0, q, (pair_mass + alpha*q) / (pair_n + alpha))
    return q, p


def prepare_clock(root, month, *, lag=0, confirmation=False):
    suffix = "clock_lag" if lag else "clock"
    raw = load_events(root, "train")
    fit, first, end = DEVELOPMENT_WINDOWS["train_200k_" + month]
    ranges = {"primary": (first, end)}
    for name in (("confirmation",) if confirmation else TRANSFER[month]):
        bounds = raw.timestamp.searchsorted(pd.to_datetime(WINDOWS[name]))
        assert bounds[0] >= end
        ranges[name] = tuple(bounds)
    # Input contains only the requested prefix and enough history for its earliest target.
    left = raw.timestamp.searchsorted(raw.timestamp.iat[fit] - pd.Timedelta(days=84))
    right = max(hi for _,hi in ranges.values())
    frame = raw.iloc[left:right]
    times = frame.timestamp.to_numpy(dtype="datetime64[s]").astype(np.int64)
    hours = times // 3600 % 24
    pop, n = kernel_counts(frame, ["relation_id"], times, hours, lag)
    pop = (pop + 1/24) / (n + 1)
    references = [pop]
    for name in ["src_id", "dst_id"]:
        mass, n = kernel_counts(frame, ["relation_id", name], times, hours, lag)
        references.append((mass + pop) / (n + 1))
    mass, n = kernel_counts(frame, ["relation_id", "src_id", "dst_id"], times, hours, lag)
    x = np.column_stack(references)
    tr = slice(fit-left, first-left)
    assert len(x[tr]) == 200_000
    weights, alpha = fit_reference(x[tr], mass[tr], n[tr])
    q, p = clock_probabilities(x, mass, n, weights, alpha)
    report = {"endpoint_weights": weights.tolist(), "pair_prior": alpha, "evaluation": {}}
    for key,(a,b) in ranges.items():
        if confirmation and key != "confirmation":
            continue
        subset = slice(a-left, b-left)
        m, v = q[subset], p[subset]
        delta = np.log(v/m)
        assert np.allclose(delta[n[subset] == 0], 0)
        table = pd.DataFrame({"event_idx": frame.event_idx.to_numpy()[subset],
                              "compatibility_ratio": np.clip(delta, -1, 1),
                              "pair_support": n[subset]})
        assert table.event_idx.is_unique
        table.set_index("event_idx").to_parquet(OUT/f"{month}_{key}_{suffix}.parquet")
        report["evaluation"][key] = dict(n=len(m), reference_nll=float(-np.log(m).mean()),
            pair_nll=float(-np.log(v).mean()), improved=float((delta>0).mean()),
            clip_rate=float((abs(delta)>1).mean()))
    if confirmation:
        import json
        previous = json.loads((OUT/f"{month}_{suffix}_fit.json").read_text())
        np.testing.assert_allclose(weights, previous["endpoint_weights"], atol=1e-9)
        np.testing.assert_allclose(alpha, previous["pair_prior"], atol=1e-8)
        save(OUT/f"{month}_{suffix}_confirmation.json", report)
    else:
        save(OUT/f"{month}_{suffix}_fit.json", report)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("month", choices=TRANSFER)
    parser.add_argument("--exclude-last-day", action="store_true")
    parser.add_argument("--confirmation",action="store_true")
    args = parser.parse_args()
    prepare_clock(args.root, args.month, lag=DAY if args.exclude_last_day else 0, confirmation=args.confirmation)

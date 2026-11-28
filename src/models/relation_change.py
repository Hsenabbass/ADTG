"""Learn how often a dyad's type proportions vary and quantify evidence for a current increase."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import betainc, expit, gammaln


def component_loglikelihood(counts, expected, concentration):
    # Both components have the same multinomial coefficient, which cancels in posterior odds.
    fixed = (counts * np.log(expected)).sum(axis=1)
    alpha = concentration * expected
    varying = (gammaln(concentration) - gammaln(concentration + counts.sum(axis=1))
               + (gammaln(alpha + counts) - gammaln(alpha)).sum(axis=1))
    return fixed, varying


def fit_mixture(counts, expected, initial_concentration):
    def loss(params):
        log_k, odds = params
        stable, varying = component_loglikelihood(counts, expected, np.exp(log_k))
        return -np.logaddexp(stable - np.logaddexp(0., odds),
                             varying - np.logaddexp(0., -odds)).mean()
    bounds = [(-4., 12.), (-8., 8.)]
    starts = [(np.log(initial_concentration), 0.), (np.log(8.), -2.)]
    solutions = []
    for start in starts:
        result = minimize(loss, start, bounds=bounds, method="L-BFGS-B", options={"ftol":1e-9})
        if not result.success:
            result = minimize(loss, result.x, bounds=bounds, method="Powell", options={"ftol":1e-9})
        if result.success and np.isfinite(result.fun) and result.fun <= loss(start) + 1e-7:
            solutions.append(result)
    if not solutions:
        raise RuntimeError("Unable to fit the week-level mixture likelihood")
    selected = min(solutions, key=lambda result: result.fun)
    return float(np.exp(selected.x[0])), float(selected.x[1])


def uncertainty_of_increase(counts, expected, marks, concentration, prior_log_odds):
    # Predict the current type from earlier observations, then condition on the one observed event.
    loc = np.arange(len(counts)), marks
    stable, varying = component_loglikelihood(counts, expected, concentration)
    prior = expit(prior_log_odds + varying - stable)
    n = counts.sum(axis=1)
    q = expected[loc]
    k = counts[loc]
    recent = (concentration * q + k) / (concentration + n)
    predictive = (1 - prior)*q + prior*recent
    odds = prior_log_odds + varying - stable + np.log(recent/q)
    changed = expit(odds)
    no_increase = betainc(concentration*q+k+1, concentration*(1-q)+n-k, q)
    uncertainty = expit(-odds) + changed * no_increase
    return np.clip(uncertainty, 1e-300, 1.), predictive

"""Empirical Bayes for Beta-Binomial frequencies.

The population prior Beta(alpha, beta) maximises the marginal likelihood

    prod_i C(n_i, k_i) B(k_i + alpha, n_i - k_i + beta) / B(alpha, beta),

and each player's estimate shrinks to E[p | k, n] = (alpha + k) / (alpha + beta + n),
that is w k/n + (1 - w) alpha/(alpha+beta) with w = n / (n + alpha + beta).
Standard errors come from the observed information (analytic Hessian). If the data show
no over-dispersion the likelihood increases as alpha + beta grows without bound; this is
reported as ``degenerate`` and every player shrinks fully to the pooled frequency.
"""

import math
from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt
from scipy import optimize
from scipy.special import betaln, digamma, polygamma

from pokerlab.opponent.stats import Beta

FloatArray = npt.NDArray[np.float64]
MAX_CONCENTRATION: Final = 1e5


@dataclass(frozen=True)
class HierarchicalFit:
    """Fitted Beta prior of a population, the standard errors of alpha and beta, whether the fit hit
    a boundary, and the number of players."""

    prior: Beta
    se_alpha: float
    se_beta: float
    degenerate: bool
    players: int

    def estimate(self, successes: float, trials: float) -> float:
        """Shrunk posterior mean."""
        return self.prior.posterior(successes, trials).mean


def log_marginal(alpha: float, beta: float, k: FloatArray, n: FloatArray) -> float:
    """Marginal log likelihood without the binomial coefficients."""
    return float(np.sum(betaln(k + alpha, n - k + beta) - betaln(alpha, beta)))


def _gradient(alpha: float, beta: float, k: FloatArray, n: FloatArray) -> FloatArray:
    common = digamma(alpha + beta) - digamma(n + alpha + beta)
    return np.array(
        [
            np.sum(digamma(k + alpha) - digamma(alpha) + common),
            np.sum(digamma(n - k + beta) - digamma(beta) + common),
        ]
    )


def _hessian(alpha: float, beta: float, k: FloatArray, n: FloatArray) -> FloatArray:
    def trigamma(x: FloatArray | float) -> FloatArray:
        result: FloatArray = np.asarray(polygamma(1, np.asarray(x)), dtype=np.float64)
        return result

    common = trigamma(alpha + beta) - trigamma(n + alpha + beta)
    aa = float(np.sum(trigamma(k + alpha) - trigamma(alpha) + common))
    bb = float(np.sum(trigamma(n - k + beta) - trigamma(beta) + common))
    ab = float(np.sum(common))
    return np.array([[aa, ab], [ab, bb]])


def fit(successes: npt.ArrayLike, trials: npt.ArrayLike) -> HierarchicalFit:
    """Maximum marginal likelihood over players; players without trials carry no weight."""
    k = np.asarray(successes, dtype=np.float64)
    n = np.asarray(trials, dtype=np.float64)
    if k.shape != n.shape or k.ndim != 1 or np.any(k < 0) or np.any(k > n):
        raise ValueError("need equal-length vectors with 0 <= k <= n")
    used = n > 0
    k, n = k[used], n[used]
    if k.size < 2:
        raise ValueError("need at least two players with observations")
    pooled = float(np.clip(k.sum() / n.sum(), 1e-6, 1 - 1e-6))

    def objective(x: FloatArray) -> tuple[float, FloatArray]:
        alpha, beta = np.exp(x)
        return (
            -log_marginal(alpha, beta, k, n),
            -_gradient(alpha, beta, k, n) * np.array([alpha, beta]),
        )

    limit = math.log(MAX_CONCENTRATION)
    best = None
    for concentration in (2.0, 20.0, 200.0):
        start = np.log([pooled * concentration, (1 - pooled) * concentration])
        result = optimize.minimize(
            objective,
            start,
            jac=True,
            method="L-BFGS-B",
            bounds=[(-12.0, limit)] * 2,
            options={"ftol": 1e-14, "gtol": 1e-10},
        )
        if best is None or result.fun < best.fun:
            best = result
    assert best is not None
    alpha, beta = (float(v) for v in np.exp(best.x))
    degenerate = alpha + beta >= 0.5 * MAX_CONCENTRATION
    if degenerate:
        prior = Beta(pooled * MAX_CONCENTRATION, (1 - pooled) * MAX_CONCENTRATION)
        return HierarchicalFit(prior, math.nan, math.nan, True, int(k.size))
    information = -_hessian(alpha, beta, k, n)
    covariance = np.linalg.inv(information)
    se = np.sqrt(np.where(np.diag(covariance) > 0, np.diag(covariance), np.nan))
    return HierarchicalFit(Beta(alpha, beta), float(se[0]), float(se[1]), False, int(k.size))

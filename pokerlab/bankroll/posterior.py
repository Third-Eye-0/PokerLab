"""Uncertainty about the win rate.

mu ~ N(m, s^2) with sigma known. Ever-ruin is 1 for mu <= 0 and e^{-2 mu b / sigma^2}
otherwise, so with a = 2 b / sigma^2 the predictive probability is

    Phi(-m / s) + e^{-a m + a^2 s^2 / 2} Phi((m - a s^2) / s),

computed here by quadrature (as specified) and in closed form (as a check).
"""

import math

from scipy import integrate, stats
from scipy.special import log_ndtr

from pokerlab.bankroll.diffusion import WinRate


def posterior(
    observed: float, sigma: float, hands: float, prior: tuple[float, float] | None = None
) -> tuple[float, float]:
    """(mean, sd) of mu after ``hands`` hands with average profit ``observed``.

    ``prior`` is (mean, sd) of a normal prior; without it the prior is flat.
    """
    if sigma <= 0 or hands <= 0:
        raise ValueError("need positive sigma and hands")
    variance = sigma**2 / hands
    if prior is None:
        return observed, math.sqrt(variance)
    mean, sd = prior
    if sd <= 0:
        raise ValueError("the prior standard deviation must be positive")
    weight = sd**2 / (sd**2 + variance)
    return mean + weight * (observed - mean), math.sqrt(weight * variance)


def predictive_ruin(mean: float, sd: float, sigma: float, bankroll: float) -> float:
    """E over mu of the ever-ruin probability, by adaptive quadrature."""
    if sd <= 0 or sigma <= 0 or bankroll < 0:
        raise ValueError("need positive sd and sigma and a non-negative bankroll")
    a = 2 * bankroll / sigma**2
    # Over mu > 0 the integrand is proportional to a normal density with this centre, which
    # lies far below 0 for a large bankroll: it is then a spike at 0. The limits keep the
    # range where it exceeds e^-72 of its largest value there.
    centre = mean - a * sd**2
    reach = 12 * sd
    low = max(0.0, centre - reach)
    high = centre + (reach if centre >= 0 else math.hypot(centre, reach))

    def integrand(mu: float) -> float:
        return math.exp(-a * mu + stats.norm.logpdf(mu, mean, sd))

    total = float(stats.norm.cdf(-mean / sd))
    peak = max(centre, low)
    for left, right in ((low, peak), (peak, high)):
        if right > left:
            total += integrate.quad(integrand, left, right, epsabs=1e-14, epsrel=1e-12, limit=200)[
                0
            ]
    return min(total, 1.0)


def predictive_ruin_closed(mean: float, sd: float, sigma: float, bankroll: float) -> float:
    """The same expectation in closed form (see the module docstring)."""
    a = 2 * bankroll / sigma**2
    tail = math.exp(-a * mean + 0.5 * (a * sd) ** 2 + float(log_ndtr((mean - a * sd**2) / sd)))
    return float(stats.norm.cdf(-mean / sd)) + tail


def hands_for_precision(sigma: float, standard_error: float) -> float:
    """Hands until the standard error of the win rate is ``standard_error``."""
    if sigma <= 0 or standard_error <= 0:
        raise ValueError("need positive sigma and standard error")
    return (sigma / standard_error) ** 2


def hands_to_confirm_winner(rate: WinRate, confidence: float = 0.95) -> float:
    """Hands until, if the observed rate stays mu > 0, P(mu > 0) reaches ``confidence``
    under a flat prior: (z sigma / mu)^2."""
    if rate.mu <= 0 or not 0.5 < confidence < 1:
        raise ValueError("need a positive win rate and confidence in (0.5, 1)")
    return float((stats.norm.ppf(confidence) * rate.sigma / rate.mu) ** 2)


def probability_winner(mean: float, sd: float) -> float:
    """P(mu > 0)."""
    return float(stats.norm.cdf(mean / sd))

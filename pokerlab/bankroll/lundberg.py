"""The Lundberg exponent and bound.

R > 0 solves E[e^{-R X}] = 1; then P(the walk ever loses b) <= e^{-R b}. The expansion
ln E[e^{-r X}] = -mu r + sigma^2 r^2 / 2 + O(r^3) gives R ~ 2 mu / sigma^2. Reference:
Asmussen and Albrecher, Ruin Probabilities, chapter IV.
"""

import math

from scipy import optimize

from pokerlab.bankroll.steps import ExponentialDown, Step


def lundberg_exponent(step: Step) -> float:
    """The positive root of h(r) = ln E[e^{-r X}].

    h is convex with h(0) = 0 and h'(0) = -mean, so a positive root needs a positive mean
    and a positive probability of losing.
    """
    if step.mean <= 0:
        raise ValueError("the Lundberg exponent needs a positive mean")
    limit = step.cgf_limit
    guess = 2.0 * step.mean / step.variance
    upper = guess if guess < limit else limit / 2
    for _ in range(200):
        if step.cgf(upper) > 0:
            break
        upper = 2 * upper if math.isinf(limit) else (upper + limit) / 2
    else:
        raise ValueError("no positive root: the walk cannot lose")
    lower = upper / 2
    while step.cgf(lower) >= 0:
        upper = lower
        lower /= 2
        if lower < 1e-300:
            raise ValueError("the root is too close to zero to resolve")
    return float(optimize.brentq(step.cgf, lower, upper, xtol=1e-15, rtol=1e-14))


def lundberg_bound(exponent: float, bankroll: float) -> float:
    """e^{-R b}, an upper bound on the ruin probability."""
    if exponent <= 0 or bankroll < 0:
        raise ValueError("need a positive exponent and a non-negative bankroll")
    return math.exp(-exponent * bankroll)


def exponential_down_ruin(step: ExponentialDown, bankroll: float) -> float:
    """Exact ruin probability (1 - R / rate) e^{-R b} (see :class:`ExponentialDown`)."""
    r = lundberg_exponent(step)
    return (1 - r / step.rate) * math.exp(-r * bankroll)

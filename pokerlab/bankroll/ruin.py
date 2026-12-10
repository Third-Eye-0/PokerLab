"""Ruin and hitting times of Brownian motion with drift.

u(b), the probability of reaching 0 before the target K (or ever, without target), solves
sigma^2 u'' / 2 + mu u' = 0 with u(0) = 1 and u(K) = 0 (or u(infinity) = 0). The expected
exit time T solves mu T' + sigma^2 T'' / 2 = -1 with T(0) = T(K) = 0. Reference: Karlin
and Taylor, A Second Course in Stochastic Processes, chapter 15.
"""

import math

from pokerlab.bankroll.diffusion import WinRate


def _check(bankroll: float, target: float | None) -> None:
    if bankroll < 0 or not math.isfinite(bankroll):
        raise ValueError("the bankroll must be non-negative")
    if target is not None and not (target > 0 and bankroll <= target):
        raise ValueError("need 0 <= bankroll <= target")


def ruin_probability(rate: WinRate, bankroll: float, target: float | None = None) -> float:
    """P(hit 0), before hitting ``target`` if one is given."""
    _check(bankroll, target)
    a = 2.0 * rate.mu / rate.sigma**2
    if target is None:
        return 1.0 if rate.mu <= 0 else math.exp(-a * bankroll)
    if abs(a * target) < 1e-12:
        return 1.0 - bankroll / target
    if a > 0:
        return (
            math.exp(-a * bankroll) * math.expm1(-a * (target - bankroll)) / math.expm1(-a * target)
        )
    return math.expm1(a * (target - bankroll)) / math.expm1(a * target)


def required_bankroll(rate: WinRate, risk: float) -> float:
    """b with ever-ruin probability ``risk``: sigma^2 ln(1 / risk) / (2 mu)."""
    if not 0 < risk < 1:
        raise ValueError("the risk must be in (0, 1)")
    if rate.mu <= 0:
        raise ValueError("without a positive win rate no bankroll limits the risk of ruin")
    return rate.sigma**2 * math.log(1.0 / risk) / (2.0 * rate.mu)


def expected_exit_time(rate: WinRate, bankroll: float, target: float) -> float:
    """Expected hands until the bankroll reaches 0 or ``target``.

    By optional stopping E[tau] = (K p_K(b) - b) / mu with p_K = 1 - u(b); without drift
    E[tau] = b (K - b) / sigma^2.
    """
    _check(bankroll, target)
    if abs(2.0 * rate.mu * target / rate.sigma**2) < 1e-6:
        return bankroll * (target - bankroll) / rate.sigma**2
    reach = 1.0 - ruin_probability(rate, bankroll, target)
    return (target * reach - bankroll) / rate.mu

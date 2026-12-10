"""Kelly sizing for wealth following geometric Brownian motion.

dW / W = f (mu dt + sigma dW_t) with risked fraction f. The long-run growth rate is
g(f) = f mu - f^2 sigma^2 / 2, maximised at f* = mu / sigma^2. At c f*,
g = (mu^2 / sigma^2) (c - c^2 / 2), and log wealth is a Brownian motion whose probability
of ever falling to ln x is x^{2/c - 1} for 0 < c < 2. Here mu and sigma are the mean and
standard deviation of the return per unit staked per unit time. References: Kelly (1956);
Merton (1969); Thorp (2006).
"""

from pokerlab.bankroll.diffusion import WinRate


def growth(rate: WinRate, fraction: float) -> float:
    """g(f)."""
    return fraction * rate.mu - 0.5 * (fraction * rate.sigma) ** 2


def kelly_fraction(rate: WinRate) -> float:
    """f* = mu / sigma^2, or 0 without a positive edge."""
    return max(rate.mu, 0.0) / rate.sigma**2


def fractional_growth(rate: WinRate, multiple: float) -> float:
    """Growth at ``multiple`` times Kelly."""
    return (rate.mu / rate.sigma) ** 2 * (multiple - multiple**2 / 2)


def drawdown_probability(level: float, multiple: float) -> float:
    """P(wealth ever falls to ``level`` times its start) at ``multiple`` times Kelly.

    At twice Kelly or more log wealth has no upward drift and every level is reached.
    """
    if not 0 < level <= 1 or multiple < 0:
        raise ValueError("need 0 < level <= 1 and a non-negative Kelly multiple")
    if level == 1:
        return 1.0
    if multiple == 0:
        return 0.0
    if multiple >= 2:
        return 1.0
    return float(level ** (2 / multiple - 1))

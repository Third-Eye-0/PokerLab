"""Confidence intervals for equity estimates."""

import math
from dataclasses import dataclass

from scipy import stats


@dataclass(frozen=True)
class Interval:
    """A two-sided confidence interval in the units of the estimate."""

    low: float
    high: float

    @property
    def width(self) -> float:
        """Upper end minus lower end."""
        return self.high - self.low

    def contains(self, value: float, tolerance: float = 1e-12) -> bool:
        """Whether ``value`` lies inside, allowing for floating-point rounding."""
        return self.low - tolerance <= value <= self.high + tolerance


def z_value(level: float) -> float:
    """Two-sided standard normal quantile for a confidence level in (0, 1)."""
    if not 0.0 < level < 1.0:
        raise ValueError("confidence level must be in (0, 1)")
    return float(stats.norm.ppf(0.5 + level / 2))


def wald(estimate: float, se: float, level: float = 0.95) -> Interval:
    """Normal interval ``estimate +/- z * se``, not truncated to [0, 1]."""
    half = z_value(level) * se
    return Interval(estimate - half, estimate + half)


def wilson(p_hat: float, n: int, level: float = 0.95) -> Interval:
    """Wilson score interval (Wilson, 1927) for a proportion ``p_hat`` from ``n`` trials.

    (p + z^2/2n +/- z sqrt(p(1-p)/n + z^2/4n^2)) / (1 + z^2/n).

    It assumes variance p(1-p), exact for 0/1 outcomes. For pot shares in [0, 1] (ties)
    the true variance is smaller, so the interval is conservative.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if not -1e-12 <= p_hat <= 1 + 1e-12:
        raise ValueError("p_hat must be a proportion")
    p = min(max(p_hat, 0.0), 1.0)
    z = z_value(level)
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return Interval(max(0.0, centre - half), min(1.0, centre + half))


def within_true_se(estimate: float, exact: float, n: int, multiple: float = 3.0) -> bool:
    """Whether |estimate - exact| <= multiple * sqrt(exact (1 - exact) / n).

    The acceptance criterion for Monte Carlo runs. The yardstick uses
    the exact value, so it cannot collapse when a sample happens to show no variation. It
    is the standard error of a 0/1 outcome: an upper bound for plain Monte Carlo of a pot
    share with ties, but not for an estimator whose variance exceeds that of plain MC.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0.0 <= exact <= 1.0:
        raise ValueError("the exact value must be a proportion")
    return abs(estimate - exact) <= multiple * math.sqrt(exact * (1 - exact) / n) + 1e-12


def student_t(estimate: float, se: float, degrees: int, level: float = 0.95) -> Interval:
    """Interval ``estimate +/- t(degrees) * se`` for a mean of ``degrees + 1`` replicates."""
    if degrees < 1:
        raise ValueError("need at least one degree of freedom")
    half = float(stats.t.ppf(0.5 + level / 2, degrees)) * se
    return Interval(estimate - half, estimate + half)

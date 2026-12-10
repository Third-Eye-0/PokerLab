"""The bankroll as Brownian motion with drift.

    dB_t = mu dt + sigma dW_t,

the Donsker limit of the random walk B_n = B_0 + X_1 + ... + X_n. Time is measured in
hands and money in big blinds: mu is the mean and sigma the standard deviation of the
profit of one hand. Poker's customary units are bb per 100 hands: mu = w / 100 and
sigma = s / 10 for a win rate w and standard deviation s per 100 hands.
"""

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy import stats


@dataclass(frozen=True)
class WinRate:
    """Per-hand drift and standard deviation in big blinds."""

    mu: float
    sigma: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.mu) and math.isfinite(self.sigma)) or self.sigma <= 0:
            raise ValueError("mu must be finite and sigma positive")

    @staticmethod
    def per_100(win_rate: float, standard_deviation: float) -> "WinRate":
        """From bb/100 and standard deviation per 100 hands."""
        return WinRate(win_rate / 100.0, standard_deviation / 10.0)

    @property
    def bb_per_100(self) -> float:
        """Win rate in big blinds per 100 hands."""
        return 100.0 * self.mu

    @property
    def sd_per_100(self) -> float:
        """Standard deviation of the result of 100 hands, in big blinds."""
        return 10.0 * self.sigma


@dataclass(frozen=True)
class Estimate:
    """Moments of a sample of per-hand profits, with standard errors."""

    rate: WinRate
    hands: int
    mu_se: float
    sigma_se: float
    skewness: float
    excess_kurtosis: float


def estimate(profits: npt.ArrayLike) -> Estimate:
    """Sample mean and standard deviation of per-hand results.

    SE(mu) = sigma / sqrt(n). SE(sigma) uses the delta method with the sample fourth
    moment: sigma sqrt((kurtosis - 1) / (4 n)), valid without assuming normality.
    """
    x = np.asarray(profits, dtype=np.float64)
    if x.ndim != 1 or x.size < 2 or not np.all(np.isfinite(x)):
        raise ValueError("need at least two finite per-hand results")
    sigma = float(np.std(x, ddof=1))
    if sigma <= 0:
        raise ValueError("the results do not vary")
    excess = float(stats.kurtosis(x))
    return Estimate(
        WinRate(float(np.mean(x)), sigma),
        int(x.size),
        sigma / math.sqrt(x.size),
        sigma * math.sqrt(max(excess + 2.0, 0.0) / (4.0 * x.size)),
        float(stats.skew(x)),
        excess,
    )

"""Distributions of the profit X of one step of the bankroll walk.

Each gives its mean, its cumulant generating function in the ruin direction,
h(r) = ln E[e^{-r X}], samples, and the exponentially tilted law
P*(dx) = e^{-R x} P(dx) used for rare events, defined at the root R > 0 of h.
"""

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt
from scipy.special import logsumexp

FloatArray = npt.NDArray[np.float64]


class Step(Protocol):
    """The law of one step."""

    @property
    def mean(self) -> float:
        """Expected profit of one step."""

    @property
    def variance(self) -> float:
        """Variance of the profit of one step."""

    @property
    def cgf_limit(self) -> float:
        """Supremum of r with E[e^{-r X}] finite."""
        ...

    def cgf(self, r: float) -> float:
        """Log of E[exp(-r X)], the cumulant generating function of -X, at r."""

    def sample(self, rng: np.random.Generator, shape: tuple[int, ...]) -> FloatArray:
        """Independent draws of X with the given shape."""

    def tilted(self, r: float) -> "Step":
        """The law e^{-r x - h(r)} P(dx)."""
        ...


@dataclass(frozen=True, eq=False)
class Discrete:
    """A finite distribution, e.g. the empirical distribution of recorded hands."""

    values: FloatArray
    probabilities: FloatArray

    def __post_init__(self) -> None:
        v, p = self.values, self.probabilities
        if v.ndim != 1 or v.shape != p.shape or v.size == 0 or not np.all(np.isfinite(v)):
            raise ValueError("values and probabilities must be equal-length finite vectors")
        if np.any(p < 0) or abs(float(p.sum()) - 1) > 1e-9:
            raise ValueError("probabilities must be non-negative and sum to 1")

    @staticmethod
    def of(values: npt.ArrayLike, probabilities: npt.ArrayLike | None = None) -> "Discrete":
        """With equal weights this is the bootstrap distribution of a sample."""
        v = np.asarray(values, dtype=np.float64)
        if probabilities is None:
            unique, counts = np.unique(v, return_counts=True)
            return Discrete(unique, counts / counts.sum())
        p = np.asarray(probabilities, dtype=np.float64)
        return Discrete(v, p)

    @property
    def mean(self) -> float:
        """Expected profit of one step."""
        return float(self.values @ self.probabilities)

    @property
    def variance(self) -> float:
        """Variance of the profit of one step."""
        return float(((self.values - self.mean) ** 2) @ self.probabilities)

    @property
    def cgf_limit(self) -> float:
        """Largest r at which the generating function is finite (unbounded here)."""
        return math.inf

    def cgf(self, r: float) -> float:
        """Log of E[exp(-r X)], computed stably with logsumexp."""
        return float(logsumexp(-r * self.values, b=self.probabilities))

    def sample(self, rng: np.random.Generator, shape: tuple[int, ...]) -> FloatArray:
        """Independent draws of X with the given shape, by inverting the cumulative
        probabilities."""
        edges = np.cumsum(self.probabilities)
        index = np.searchsorted(edges, rng.random(shape) * edges[-1], side="right")
        result: FloatArray = self.values[np.minimum(index, self.values.size - 1)]
        return result

    def tilted(self, r: float) -> "Discrete":
        """The law with probabilities proportional to p(x) exp(-r x) (exponential tilting)."""
        with np.errstate(divide="ignore"):
            log_weight = np.log(self.probabilities) - r * self.values
        weight = np.exp(log_weight - logsumexp(log_weight))
        return Discrete(self.values, weight / weight.sum())


@dataclass(frozen=True)
class Gaussian:
    """Normal steps; h(r) = -mu r + sigma^2 r^2 / 2, so R = 2 mu / sigma^2 exactly."""

    mu: float
    sigma: float

    def __post_init__(self) -> None:
        if self.sigma <= 0:
            raise ValueError("sigma must be positive")

    @property
    def mean(self) -> float:
        """Expected profit of one step."""
        return self.mu

    @property
    def variance(self) -> float:
        """Variance of the profit of one step."""
        return self.sigma**2

    @property
    def cgf_limit(self) -> float:
        """Largest r at which the generating function is finite (unbounded here)."""
        return math.inf

    def cgf(self, r: float) -> float:
        """Log of E[exp(-r X)] = -mu r + sigma^2 r^2 / 2."""
        return -self.mu * r + 0.5 * (self.sigma * r) ** 2

    def sample(self, rng: np.random.Generator, shape: tuple[int, ...]) -> FloatArray:
        """Independent draws of X with the given shape."""
        result: FloatArray = self.mu + self.sigma * rng.standard_normal(shape)
        return result

    def tilted(self, r: float) -> "Gaussian":
        """The tilted law: Gaussian with mean mu - r sigma^2 and the same deviation."""
        return Gaussian(self.mu - r * self.sigma**2, self.sigma)


@dataclass(frozen=True)
class ExponentialDown:
    """X = ``up`` with probability ``p_up``, otherwise minus an Exp(``rate``) amount.

    The undershoot below the ruin level is again Exp(rate) (memorylessness), so optional
    stopping of e^{-R S_n} gives the exact ruin probability (1 - R / rate) e^{-R b}.
    """

    up: float
    p_up: float
    rate: float

    def __post_init__(self) -> None:
        if self.up <= 0 or self.rate <= 0 or not 0 < self.p_up < 1:
            raise ValueError("need up > 0, rate > 0 and 0 < p_up < 1")

    @property
    def mean(self) -> float:
        """Expected profit of one step."""
        return self.p_up * self.up - (1 - self.p_up) / self.rate

    @property
    def variance(self) -> float:
        """Variance of the profit of one step."""
        second = self.p_up * self.up**2 + (1 - self.p_up) * 2 / self.rate**2
        return second - self.mean**2

    @property
    def cgf_limit(self) -> float:
        """The exponential rate: the generating function is infinite from r = rate on."""
        return self.rate

    def cgf(self, r: float) -> float:
        """Log of E[exp(-r X)], infinite for r at or above the rate."""
        if r >= self.rate:
            return math.inf
        return math.log(
            self.p_up * math.exp(-r * self.up) + (1 - self.p_up) * self.rate / (self.rate - r)
        )

    def sample(self, rng: np.random.Generator, shape: tuple[int, ...]) -> FloatArray:
        """Independent draws of X with the given shape."""
        rises = rng.random(shape) < self.p_up
        falls = rng.standard_exponential(shape) / self.rate
        result: FloatArray = np.where(rises, self.up, -falls)
        return result

    def tilted(self, r: float) -> "ExponentialDown":
        """The tilted law, again a fixed rise or an exponential fall, with rate lowered by r."""
        if r >= self.rate:
            raise ValueError("the tilt must be below the exponential rate")
        up = self.p_up * math.exp(-r * self.up)
        total = up + (1 - self.p_up) * self.rate / (self.rate - r)
        return ExponentialDown(self.up, up / total, self.rate - r)

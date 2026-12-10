"""Outcome distributions and risk measures.

A lottery is a finite distribution of profit in chips relative to folding now.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True, eq=False)
class Lottery:
    """Distinct profit values in increasing order with their probabilities."""

    values: FloatArray
    probabilities: FloatArray

    @staticmethod
    def of(values: npt.ArrayLike, probabilities: npt.ArrayLike) -> "Lottery":
        """Build from unordered, possibly repeated values; zero-probability atoms are dropped."""
        x = np.asarray(values, dtype=np.float64)
        p = np.asarray(probabilities, dtype=np.float64)
        if x.shape != p.shape or x.ndim != 1 or not np.all(np.isfinite(x)):
            raise ValueError("values and probabilities must be equal-length finite vectors")
        if np.any(p < -1e-12) or abs(float(p.sum()) - 1.0) > 1e-9:
            raise ValueError("probabilities must be non-negative and sum to 1")
        keep = p > 0
        unique, inverse = np.unique(x[keep], return_inverse=True)
        return Lottery(unique, np.bincount(inverse, weights=p[keep], minlength=unique.size))

    @staticmethod
    def certain(value: float) -> "Lottery":
        """A lottery paying ``value`` with probability one."""
        return Lottery(np.array([float(value)]), np.array([1.0]))

    @staticmethod
    def mixture(parts: Sequence["Lottery"], weights: Sequence[float]) -> "Lottery":
        """The distribution of drawing a part with the given probability, then from it."""
        return Lottery.of(
            np.concatenate([part.values for part in parts]),
            np.concatenate(
                [w * part.probabilities for part, w in zip(parts, weights, strict=True)]
            ),
        )

    @property
    def mean(self) -> float:
        """Expected value."""
        return float(self.values @ self.probabilities)

    @property
    def sd(self) -> float:
        """Standard deviation."""
        centred = self.values - self.mean
        return float(np.sqrt(centred**2 @ self.probabilities))

    def probability_of_loss_above(self, chips: float) -> float:
        """P(loss > chips), strictly: the probability that profit is below ``-chips``."""
        return float(self.probabilities[self.values < -chips].sum())

    def expected_shortfall(self, level: float = 0.05) -> float:
        """Expected loss in the worst ``level`` fraction of outcomes, as a positive number.

        Acerbi and Tasche (2002): with q the ``level``-quantile of profit,
        ES = -(E[X; X < q] + q (level - P(X < q))) / level, so that an atom straddling
        the quantile counts only for the part inside the tail.
        """
        if not 0.0 < level <= 1.0:
            raise ValueError("level must be in (0, 1]")
        cumulative = np.cumsum(self.probabilities)
        index = min(int(np.searchsorted(cumulative, level - 1e-15)), self.values.size - 1)
        below = float(self.probabilities[:index].sum())
        tail = float(self.values[:index] @ self.probabilities[:index])
        return -(tail + float(self.values[index]) * (level - below)) / level

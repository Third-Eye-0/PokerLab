"""CRRA and log utility of total wealth, and certainty equivalents.

u_gamma(W) = (W^(1-gamma) - 1) / (1 - gamma), with u_1(W) = ln W. Risk-neutral decisions
use profit itself. Certainty equivalents are reported as profit in chips relative to the
current wealth: CE = u^{-1}(E[u(W0 + X)]) - W0.

Utilities are evaluated at W / W0. Since u(W) = W0^(1-gamma) u(W / W0) + u(W0) is a
positive affine transformation, choices and certainty equivalents are those of u(W), and
precision is not lost when gamma > 1 and W0 is large.
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from pokerlab.decision.risk import Lottery

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class Utility:
    """``gamma`` None is risk neutral; otherwise CRRA with total ``wealth`` in chips."""

    gamma: float | None = None
    wealth: float = 0.0

    def __post_init__(self) -> None:
        if self.gamma is not None:
            if self.gamma < 0:
                raise ValueError("gamma must be non-negative")
            if self.wealth <= 0:
                raise ValueError("CRRA utility needs positive wealth")

    def of(self, profit: npt.ArrayLike) -> FloatArray:
        """u((wealth + profit) / wealth), or profit if risk neutral.

        Raises ``ValueError`` if wealth can become non-positive.
        """
        x = np.asarray(profit, dtype=np.float64)
        if self.gamma is None:
            return x
        if np.any(self.wealth + x <= 0):
            raise ValueError("wealth can reach zero or below: CRRA utility is undefined")
        growth = np.log1p(x / self.wealth)
        if self.gamma == 1.0:
            return growth
        power = 1.0 - self.gamma
        result: FloatArray = np.expm1(power * growth) / power
        return result

    def certainty_equivalent(self, expected_utility: float) -> float:
        """Profit whose utility equals ``expected_utility``."""
        if self.gamma is None:
            return expected_utility
        if self.gamma == 1.0:
            return self.wealth * float(np.expm1(expected_utility))
        power = 1.0 - self.gamma
        return self.wealth * float(np.expm1(np.log1p(power * expected_utility) / power))

    def expected(self, lottery: Lottery) -> float:
        """Expected utility of the lottery's outcomes."""
        return float(self.of(lottery.values) @ lottery.probabilities)

    def value_of(self, lottery: Lottery) -> float:
        """Certainty equivalent of a lottery."""
        return self.certainty_equivalent(self.expected(lottery))


RISK_NEUTRAL = Utility()

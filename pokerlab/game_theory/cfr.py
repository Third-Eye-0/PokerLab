"""Counterfactual regret minimisation (Zinkevich et al., 2007).

    R^T(I, a) = sum_t pi_{-i}^t(I) (v^t(I, a) - v^t(I)),
    sigma^{T+1}(I, a) = max(R^T(I, a), 0) / sum_b max(R^T(I, b), 0).

The average strategy weighted by own reach converges to equilibrium in two-player zero-sum
games; the current strategy need not. :class:`Variant` also describes CFR+ and discounted
CFR (see the modules of those names).
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from pokerlab.core.jit import compiled
from pokerlab.game_theory.kernels import accumulate, regret_matching
from pokerlab.game_theory.tree import Arrays, Tree

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class Variant:
    """``alternating``: players update in turn; ``floor``: regrets are floored at 0;
    ``linear``: iteration t has weight t in the average; ``discount``: (alpha, beta, gamma)
    of discounted CFR."""

    name: str
    alternating: bool = False
    floor: bool = False
    linear: bool = False
    discount: tuple[float, float, float] | None = None


VANILLA = Variant("vanilla CFR")


@compiled
def _iterate(
    tree: Arrays,
    regret: FloatArray,
    average: FloatArray,
    done: int,
    iterations: int,
    alternating: bool,
    floor: bool,
    linear: bool,
    discounted: bool,
    alpha: float,
    beta: float,
    gamma: float,
) -> None:
    for step in range(iterations):
        t = done + step + 1
        weight = float(t) if linear else 1.0
        sigma = regret_matching(regret, tree)
        for player in range(2):
            if alternating and player == 1:
                sigma = regret_matching(regret, tree)
            accumulate(sigma, tree, player, regret, average, weight)
            if floor or discounted:
                for i in range(tree.owner.shape[0]):
                    if tree.owner[i] != player:
                        continue
                    for s in range(tree.offset[i], tree.offset[i] + tree.size[i]):
                        if floor:
                            regret[s] = max(regret[s], 0.0)
                        if discounted:
                            power = t ** (alpha if regret[s] > 0 else beta)
                            regret[s] *= power / (power + 1.0)
                            average[s] *= (t / (t + 1.0)) ** gamma


def normalised(weights: FloatArray, tree: Tree) -> FloatArray:
    """Behaviour strategy proportional to non-negative slot weights (uniform if all zero)."""
    out: FloatArray = regret_matching(np.maximum(weights, 0.0), tree.arrays)
    return out


class Solver:
    """Incremental self-play with one :class:`Variant`."""

    def __init__(self, tree: Tree, variant: Variant = VANILLA) -> None:
        self.tree = tree
        self.variant = variant
        self.iterations = 0
        self.regret: FloatArray = np.zeros(tree.slots)
        self.weights: FloatArray = np.zeros(tree.slots)

    def run(self, iterations: int) -> None:
        """Run ``iterations`` more iterations of the solver's CFR variant."""
        if iterations < 0:
            raise ValueError("iterations must be non-negative")
        v = self.variant
        alpha, beta, gamma = v.discount or (0.0, 0.0, 0.0)
        _iterate(
            self.tree.arrays,
            self.regret,
            self.weights,
            self.iterations,
            iterations,
            v.alternating,
            v.floor,
            v.linear,
            v.discount is not None,
            alpha,
            beta,
            gamma,
        )
        self.iterations += iterations

    def average(self) -> FloatArray:
        """The average strategy, which converges to an equilibrium."""
        return normalised(self.weights, self.tree)

    def current(self) -> FloatArray:
        """The current strategy by regret matching."""
        out: FloatArray = regret_matching(self.regret, self.tree.arrays)
        return out

    def average_regret(self) -> float:
        """sum over information sets of max_a max(R(I, a), 0), divided by T. For discounted
        variants the accumulated regrets are the discounted ones."""
        if self.iterations == 0:
            return 0.0
        largest = np.maximum.reduceat(np.maximum(self.regret, 0.0), self.tree.arrays.offset)
        return float(largest.sum() / self.iterations)

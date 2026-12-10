"""Best responses by full traversal."""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from pokerlab.game_theory.kernels import best_response as _kernel
from pokerlab.game_theory.kernels import values
from pokerlab.game_theory.tree import Tree

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True, eq=False)
class BestResponse:
    """``value`` is for the responding player; ``strategy`` is ``sigma`` with the
    responder's slots replaced by the (pure) best response."""

    value: float
    strategy: FloatArray


def check(tree: Tree, strategy: FloatArray) -> FloatArray:
    """Validate a behaviour strategy: one non-negative probability per slot, summing to one at each
    information set."""
    sigma = np.asarray(strategy, dtype=np.float64)
    if sigma.shape != (tree.slots,) or np.any(sigma < -1e-12):
        raise ValueError(f"a strategy has {tree.slots} non-negative probabilities")
    totals = np.add.reduceat(sigma, tree.arrays.offset)
    if np.any(np.abs(totals - 1) > 1e-9):
        raise ValueError("probabilities must sum to 1 at every information set")
    return sigma


def best_response(tree: Tree, strategy: FloatArray, player: int) -> BestResponse:
    """Value to ``player`` of a best response against ``strategy``, and that pure response."""
    if player not in (0, 1):
        raise ValueError("the player is 0 or 1")
    value, response = _kernel(check(tree, strategy), tree.arrays, player)
    return BestResponse(float(value), response)


def game_value(tree: Tree, strategy: FloatArray) -> float:
    """Expected payoff to player 0 when both follow ``strategy``."""
    return float(values(check(tree, strategy), tree.arrays)[0])


def combine(tree: Tree, first: FloatArray, second: FloatArray) -> FloatArray:
    """Player 0's part of ``first`` with player 1's part of ``second``."""
    mine = np.repeat(tree.arrays.owner == 0, tree.arrays.size)
    out: FloatArray = np.where(mine, first, second)
    return out

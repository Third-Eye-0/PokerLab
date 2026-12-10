"""Exact references for walks with integer steps.

Ruin probabilities solve the linear system psi(x) = sum_s p_s psi(x + s) with psi = 1 for
x <= 0 and psi = 0 at or above the upper level. The maximum drawdown over N steps follows
from a recursion on the current drawdown D' = max(D - X, 0): P(max drawdown < k) is the
probability that the chain never reaches k.
"""

import numpy as np
import numpy.typing as npt
from scipy import sparse
from scipy.sparse import linalg

from pokerlab.bankroll.lundberg import lundberg_exponent
from pokerlab.bankroll.steps import Discrete

FloatArray = npt.NDArray[np.float64]


def _integer_steps(step: Discrete) -> npt.NDArray[np.int64]:
    values = np.rint(step.values).astype(np.int64)
    if np.any(np.abs(step.values - values) > 1e-12):
        raise ValueError("the lattice solution needs integer steps")
    return values


def ruin_curve(step: Discrete, upper: int) -> FloatArray:
    """psi(x) for x = 0 .. upper - 1, ruin before reaching ``upper``."""
    values = _integer_steps(step)
    if upper < 2:
        raise ValueError("the upper level must be at least 2")
    states = np.arange(1, upper)
    rows, columns, entries = [], [], []
    constant = np.zeros(states.size)
    for value, probability in zip(values, step.probabilities, strict=True):
        landing = states + value
        inside = (landing > 0) & (landing < upper)
        rows.append(states[inside] - 1)
        columns.append(landing[inside] - 1)
        entries.append(np.full(int(inside.sum()), probability))
        constant[landing <= 0] += probability
    transition = sparse.csr_matrix(
        (np.concatenate(entries), (np.concatenate(rows), np.concatenate(columns))),
        shape=(states.size, states.size),
    )
    solution = linalg.spsolve(sparse.identity(states.size, format="csc") - transition, constant)
    result: FloatArray = np.concatenate(([1.0], solution))
    return result


def ever_ruin(step: Discrete, bankroll: int, tolerance: float = 1e-14) -> float:
    """Ruin probability without a target: the upper level is placed where the Lundberg
    bound on returning from it is below ``tolerance``."""
    exponent = lundberg_exponent(step)
    upper = bankroll + int(np.ceil(-np.log(tolerance) / exponent)) + 1
    return float(ruin_curve(step, upper)[bankroll])


def drawdown_exceedance(step: Discrete, level: int, horizon: int) -> float:
    """P(maximum drawdown >= ``level`` within ``horizon`` steps)."""
    values = _integer_steps(step)
    if level < 1 or horizon < 0:
        raise ValueError("need level >= 1 and a non-negative horizon")
    mass = np.zeros(level)
    mass[0] = 1.0
    for _ in range(horizon):
        moved = np.zeros(level)
        for value, probability in zip(values, step.probabilities, strict=True):
            landing = np.maximum(np.arange(level) - value, 0)
            keep = landing < level
            np.add.at(moved, landing[keep], probability * mass[keep])
        mass = moved
    return float(1.0 - mass.sum())

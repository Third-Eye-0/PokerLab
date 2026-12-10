"""Choosing a stake as a function of bankroll by dynamic programming.

State: bankroll x in currency. Each period of N hands the player picks a stake (or sits
out). At stake k with big blind c_k the period result is that of a Brownian motion with
drift m = c_k N mu_k and variance v = c_k^2 N sigma_k^2, killed at 0, whose transition
density is exact:

    f(y | x) = phi_v(y - x - m) (1 - e^{-2 x y / v}),  y > 0,

the missing mass being ruin, which is absorbing. The objective is
E[ln(w0 + B_T)] with outside wealth w0 > 0, solved backwards over T periods:
V_t(x) = max_k E[V_{t+1}(Y_k) | x]. V is interpolated linearly in ln(w0 + x).
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from pokerlab.bankroll.diffusion import WinRate

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
Choice = Callable[[FloatArray], IntArray]
"""Bankrolls -> option index: 0 sits out, k plays ``stakes[k - 1]``."""
_TIE = 1e-12


@dataclass(frozen=True)
class Stake:
    """One stake of the ladder: a name, its big blind in currency and the player's win rate
    there."""

    name: str
    big_blind: float
    rate: WinRate

    def __post_init__(self) -> None:
        if self.big_blind <= 0:
            raise ValueError("the big blind must be positive")


@dataclass(frozen=True)
class StakeProblem:
    """The stake-selection problem: the stakes, hands per period, horizon, outside wealth and the
    grid of bankrolls."""

    stakes: tuple[Stake, ...]
    hands_per_period: int = 500
    periods: int = 100
    outside_wealth: float = 1000.0
    max_bankroll: float = 100_000.0
    points: int = 400
    nodes: int = 401

    def __post_init__(self) -> None:
        if not self.stakes or self.hands_per_period < 1 or self.periods < 1:
            raise ValueError("need stakes, hands per period and periods")
        if self.outside_wealth <= 0 or self.max_bankroll <= 0:
            raise ValueError("outside wealth and the largest bankroll must be positive")
        if self.points < 10 or self.nodes < 21:
            raise ValueError("need at least 10 grid points and 21 integration nodes")

    @property
    def labels(self) -> tuple[str, ...]:
        """Names of the choices: sitting out, then each stake."""
        return ("sit out", *(s.name for s in self.stakes))

    def grid(self) -> FloatArray:
        """Bankrolls from 0, evenly spaced in ln(w0 + x)."""
        low = np.log(self.outside_wealth)
        high = np.log(self.outside_wealth + self.max_bankroll)
        grid: FloatArray = np.exp(np.linspace(low, high, self.points)) - self.outside_wealth
        grid[0] = 0.0
        return grid


def _integration(problem: StakeProblem, stake: Stake) -> tuple[FloatArray, FloatArray]:
    """End bankrolls y[i, node] of one period from each grid point and the probability of
    reaching each without having touched 0."""
    grid = problem.grid()
    n = problem.hands_per_period
    mean = stake.big_blind * n * stake.rate.mu
    variance = (stake.big_blind * stake.rate.sigma) ** 2 * n
    edges = np.linspace(-8.0, 8.0, problem.nodes + 1)
    shocks = 0.5 * (edges[:-1] + edges[1:])
    weights = np.exp(-0.5 * shocks**2)
    weights /= weights.sum()
    y = grid[:, None] + mean + np.sqrt(variance) * shocks[None, :]
    alive = np.where(y > 0, -np.expm1(-2 * grid[:, None] * np.maximum(y, 0) / variance), 0.0)
    return y, weights[None, :] * alive


def period_ruin(problem: StakeProblem, stake: Stake) -> FloatArray:
    """Probability of touching 0 within one period from each grid bankroll."""
    _, mass = _integration(problem, stake)
    result: FloatArray = 1.0 - mass.sum(axis=1)
    return result


def transition(problem: StakeProblem, stake: Stake) -> FloatArray:
    """Matrix T with E[V(Y) | x_i] = sum_j T[i, j] V(x_j) for one period at ``stake``.

    Integration is the midpoint rule over the normal shock on [-8, 8]; beyond the grid V is
    extrapolated linearly in ln(w0 + x).
    """
    grid = problem.grid()
    y, mass = _integration(problem, stake)
    coordinate = np.log(problem.outside_wealth + grid)
    at = np.log(problem.outside_wealth + np.maximum(y, 0))
    left = np.clip(np.searchsorted(coordinate, at, side="right") - 1, 0, grid.size - 2)
    share = (at - coordinate[left]) / (coordinate[left + 1] - coordinate[left])
    matrix = np.zeros((grid.size, grid.size))
    rows = np.broadcast_to(np.arange(grid.size)[:, None], y.shape)
    np.add.at(matrix, (rows, left), mass * (1 - share))
    np.add.at(matrix, (rows, left + 1), mass * share)
    matrix[:, 0] += 1.0 - mass.sum(axis=1)
    matrix[0] = 0.0
    matrix[0, 0] = 1.0
    return matrix


def _transitions(problem: StakeProblem) -> list[FloatArray]:
    return [np.eye(problem.points), *(transition(problem, s) for s in problem.stakes)]


@dataclass(frozen=True, eq=False)
class StakeSolution:
    """``value[i]`` is E[ln(w0 + B_T)] from ``grid[i]``; ``choice[t, i]`` the option taken
    with ``periods - t`` periods left."""

    grid: FloatArray
    value: FloatArray
    choice: IntArray


def solve(problem: StakeProblem) -> StakeSolution:
    """Backward induction."""
    grid = problem.grid()
    matrices = _transitions(problem)
    value = np.log(problem.outside_wealth + grid)
    choice = np.zeros((problem.periods, grid.size), dtype=np.int64)
    for t in range(problem.periods - 1, -1, -1):
        options = np.stack([m @ value for m in matrices])
        best = np.max(options, axis=0)
        choice[t] = np.argmax(options >= best - _TIE, axis=0)
        value = best
    choice[:, 0] = 0
    return StakeSolution(grid, value, choice)


@dataclass(frozen=True, eq=False)
class Evaluation:
    """Value and ruin probability of a policy on the bankroll grid."""

    value: FloatArray
    ruin: FloatArray


def evaluate(problem: StakeProblem, rule: Choice | IntArray) -> Evaluation:
    """Exact (on the grid) expected utility and ruin probability of a policy.

    ``rule`` is a function of bankroll used in every period, or a ``(periods, points)``
    table of options.
    """
    grid = problem.grid()
    matrices = np.stack(_transitions(problem))
    table = (
        rule
        if isinstance(rule, np.ndarray)
        else np.broadcast_to(rule(grid), (problem.periods, grid.size))
    )
    if table.shape != (problem.periods, grid.size) or np.min(table) < 0:
        raise ValueError("the policy table has the wrong shape")
    value = np.log(problem.outside_wealth + grid)
    ruined = np.zeros(grid.size)
    ruined[0] = 1.0
    rows = np.arange(grid.size)
    for t in range(problem.periods - 1, -1, -1):
        step = matrices[table[t], rows]
        value = step @ value
        ruined = step @ ruined
    return Evaluation(value, ruined)


def threshold_rule(thresholds: tuple[float, ...]) -> Choice:
    """Play stake k once the bankroll reaches ``thresholds[k - 2]``; below the first
    threshold play the lowest stake."""
    if list(thresholds) != sorted(thresholds):
        raise ValueError("thresholds must increase")

    def rule(bankroll: FloatArray) -> IntArray:
        level = np.searchsorted(np.array(thresholds), bankroll, side="right")
        result: IntArray = np.where(bankroll > 0, level + 1, 0).astype(np.int64)
        return result

    return rule


def buy_in_thresholds(problem: StakeProblem, buy_ins: float) -> tuple[float, ...]:
    """The convention "move up with ``buy_ins`` buy-ins (100 bb) of the next stake"."""
    return tuple(buy_ins * 100 * s.big_blind for s in problem.stakes[1:])


def kelly_thresholds(problem: StakeProblem) -> tuple[float, ...]:
    """Bankrolls at which the one-period log-utility approximation m - v / (2 (w0 + x))
    prefers the next stake: w0 + x = (v' - v) / (2 (m' - m)). Increasing stakes with
    increasing expected win are assumed."""
    out = []
    for lower, higher in zip(problem.stakes, problem.stakes[1:], strict=False):
        gain = higher.big_blind * higher.rate.mu - lower.big_blind * lower.rate.mu
        extra = (higher.big_blind * higher.rate.sigma) ** 2 - (
            lower.big_blind * lower.rate.sigma
        ) ** 2
        if gain <= 0:
            raise ValueError("a higher stake must have a larger expected win")
        out.append(max(extra / (2 * gain) - problem.outside_wealth, 0.0))
    return tuple(out)


def switches(grid: FloatArray, choice: IntArray) -> list[tuple[float, int, int]]:
    """(bankroll, option below, option above) wherever the choice changes, ignoring 0."""
    return [
        (float(0.5 * (grid[i - 1] + grid[i])), int(choice[i - 1]), int(choice[i]))
        for i in range(2, grid.size)
        if choice[i] != choice[i - 1]
    ]


DEFAULT_STAKES: tuple[Stake, ...] = (
    Stake("NL50", 0.5, WinRate.per_100(8.0, 90.0)),
    Stake("NL100", 1.0, WinRate.per_100(5.0, 95.0)),
    Stake("NL200", 2.0, WinRate.per_100(3.0, 100.0)),
)
"""An illustrative ladder: win rates fall and variability rises as stakes increase."""

"""Path simulation: first passage, bootstrap walks and drawdowns.

``first_passage`` advances all unfinished paths in blocks. For a diffusion observed on a
grid it can correct for crossings between grid points: given both ends x, y above a
barrier at 0, a Brownian bridge of variance v crosses it with probability exp(-2 x y / v).
With constant coefficients this makes one-barrier hitting exact for any step length.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from pokerlab.bankroll.diffusion import WinRate
from pokerlab.bankroll.steps import Step

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
LOWER, UPPER, CENSORED = 0, 1, 2
_CELLS = 4_000_000

Draw = Callable[[np.random.Generator, IntArray, int], FloatArray]
"""(rng, indices of the active paths, block length) -> increments, one row per path."""


@dataclass(frozen=True, eq=False)
class Passage:
    """Exit of each path: which barrier, where, and after how many steps.

    With the bridge correction a path that exits sits on the barrier and ``steps`` counts
    the step in which it crossed.
    """

    state: npt.NDArray[np.int8]
    position: FloatArray
    steps: IntArray


def independent(step: Step) -> Draw:
    """Independent increments from ``step``."""
    return lambda rng, paths, block: step.sample(rng, (paths.size, block))


def first_passage(
    draw: Draw,
    start: npt.ArrayLike,
    rng: np.random.Generator,
    *,
    lower: float = 0.0,
    upper: float = math.inf,
    bridge_variance: float | None = None,
    max_steps: int = 10_000_000,
) -> Passage:
    """Run each path until it is at or below ``lower`` or at or above ``upper``.

    ``bridge_variance`` is the variance sigma^2 dt of one step of a diffusion; it requires
    sigma^2 dt to be small against (upper - lower)^2 so that no step can touch both
    barriers with appreciable probability.
    """
    position = np.array(start, dtype=np.float64, ndmin=1)
    if np.any((position <= lower) | (position >= upper)):
        raise ValueError("paths must start strictly between the barriers")
    if bridge_variance is not None and 50 * bridge_variance > (upper - lower) ** 2:
        raise ValueError("the step is too long for the barriers")
    count = position.size
    state = np.full(count, CENSORED, dtype=np.int8)
    steps = np.zeros(count, dtype=np.int64)
    active = np.arange(count)
    done = 0
    block = 16
    while active.size and done < max_steps:
        block = min(2 * block, max(_CELLS // active.size, 1), max_steps - done, 4096)
        increments = draw(rng, active, block)
        path = position[active, None] + np.cumsum(increments, axis=1)
        low = path <= lower
        high = path >= upper
        if bridge_variance is not None:
            before = np.concatenate((position[active, None], path[:, :-1]), axis=1)
            near_low = np.exp(
                -2 * np.maximum(before - lower, 0) * np.maximum(path - lower, 0) / bridge_variance
            )
            low |= rng.random(path.shape) < near_low
            if math.isfinite(upper):
                near_high = np.exp(
                    -2
                    * np.maximum(upper - before, 0)
                    * np.maximum(upper - path, 0)
                    / bridge_variance
                )
                high |= rng.random(path.shape) < near_high
        out = low | high
        finished = out.any(axis=1)
        first = np.argmax(out, axis=1)
        rows = np.flatnonzero(finished)
        index = active[rows]
        at = first[rows]
        down = low[rows, at]
        state[index] = np.where(down, LOWER, UPPER)
        if bridge_variance is None:
            position[index] = path[rows, at]
        else:
            position[index] = np.where(down, lower, upper)
        steps[index] = done + at + 1
        alive = ~finished
        position[active[alive]] = path[alive, -1]
        steps[active[alive]] = done + block
        active = active[alive]
        done += block
    return Passage(state, position, steps)


def diffusion_passage(
    rate: WinRate,
    bankroll: float,
    paths: int,
    dt: float,
    rng: np.random.Generator,
    *,
    upper: float,
    drifts: FloatArray | None = None,
    max_steps: int = 10_000_000,
) -> Passage:
    """Euler-Maruyama with ``dt`` hands per step and the bridge correction.

    ``drifts`` optionally gives each path its own drift.
    """
    if dt <= 0 or paths < 1:
        raise ValueError("need dt > 0 and at least one path")
    mu = np.full(paths, rate.mu) if drifts is None else drifts
    scale = rate.sigma * math.sqrt(dt)

    def draw(generator: np.random.Generator, active: IntArray, block: int) -> FloatArray:
        noise = generator.standard_normal((active.size, block))
        result: FloatArray = mu[active, None] * dt + scale * noise
        return result

    return first_passage(
        draw,
        np.full(paths, bankroll),
        rng,
        upper=upper,
        bridge_variance=scale**2,
        max_steps=max_steps,
    )


def walk_paths(step: Step, paths: int, hands: int, rng: np.random.Generator) -> FloatArray:
    """Cumulative profit of ``paths`` walks of ``hands`` steps, starting at 0.

    With a :class:`~pokerlab.bankroll.steps.Discrete` empirical law this is the bootstrap.
    """
    if paths < 1 or hands < 1 or paths * hands > 100_000_000:
        raise ValueError("need 1 <= paths * hands <= 1e8")
    path = np.cumsum(step.sample(rng, (paths, hands)), axis=1)
    return np.concatenate((np.zeros((paths, 1)), path), axis=1)


@dataclass(frozen=True, eq=False)
class Drawdowns:
    """Per path: largest fall from a running maximum, longest spell below it (steps) and
    share of steps spent below it."""

    maximum: FloatArray
    longest_under_water: IntArray
    share_under_water: FloatArray


def drawdowns(paths: FloatArray) -> Drawdowns:
    """Drawdown statistics of paths given as rows, the first column being the start."""
    if paths.ndim != 2 or paths.shape[1] < 2:
        raise ValueError("paths must be a matrix with at least two columns")
    peak = np.maximum.accumulate(paths, axis=1)
    fall = peak - paths
    under = fall > 0
    index = np.arange(paths.shape[1])
    last_surface = np.maximum.accumulate(np.where(under, 0, index), axis=1)
    return Drawdowns(
        np.max(fall, axis=1),
        np.max(index - last_surface, axis=1).astype(np.int64),
        under[:, 1:].mean(axis=1),
    )


def log_growth(
    rate: WinRate,
    fraction: float,
    horizon: float,
    dt: float,
    paths: int,
    rng: np.random.Generator,
) -> FloatArray:
    """ln(W_T / W_0) / T per path, compounding W (1 + f (mu dt + sigma sqrt(dt) Z)) step by
    step, so that the Ito term -f^2 sigma^2 / 2 emerges from the simulation."""
    total = round(horizon / dt)
    log_wealth = np.zeros(paths)
    done = 0
    while done < total:
        block = min(500, total - done)
        shocks = rng.standard_normal((paths, block))
        returns = fraction * (rate.mu * dt + rate.sigma * math.sqrt(dt) * shocks)
        log_wealth += np.log1p(returns).sum(axis=1)
        done += block
    result: FloatArray = log_wealth / (total * dt)
    return result


def wealth_falls_to(
    level: float,
    multiple: float,
    paths: int,
    dt: float,
    rng: np.random.Generator,
    *,
    reach: float = 4.0,
) -> tuple[Passage, float]:
    """Compounded wealth at ``multiple`` times Kelly (mu = sigma = 1), run until it falls to
    ``level`` or rises ``reach`` log units above that. Returns the passage and the upper
    level in wealth units."""
    barrier = math.log(level)
    drift, scale = multiple * dt, multiple * math.sqrt(dt)

    def draw(generator: np.random.Generator, active: IntArray, block: int) -> FloatArray:
        result: FloatArray = np.log1p(
            drift + scale * generator.standard_normal((active.size, block))
        )
        return result

    passage = first_passage(
        draw,
        np.zeros(paths),
        rng,
        lower=barrier,
        upper=barrier + reach,
        bridge_variance=scale**2,
    )
    return passage, math.exp(barrier + reach)

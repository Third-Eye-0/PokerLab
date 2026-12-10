"""The closed-form checks of the bankroll module.

Twenty-five comparisons of a simulation interval with an exact value, at family-wise
confidence 99% (Bonferroni). Parameters and seed were fixed before the first run
; they are not to be changed to make a check pass.
"""

import math
from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt
import pandas as pd

from pokerlab.bankroll import kelly, lattice, posterior, ruin
from pokerlab.bankroll.diffusion import WinRate
from pokerlab.bankroll.lundberg import exponential_down_ruin, lundberg_exponent
from pokerlab.bankroll.rare_event import siegmund
from pokerlab.bankroll.simulate import (
    LOWER,
    UPPER,
    Passage,
    diffusion_passage,
    drawdowns,
    first_passage,
    independent,
    log_growth,
    walk_paths,
    wealth_falls_to,
)
from pokerlab.bankroll.steps import Discrete, ExponentialDown
from pokerlab.probability.intervals import student_t, wilson

FloatArray = npt.NDArray[np.float64]
SEED: Final = 20261205
CHECKS: Final = 25
LEVEL: Final = 1 - 0.01 / CHECKS

RATE: Final = WinRate(0.5, 10.0)
DRIFTLESS: Final = WinRate(0.0, 10.0)
LOSING: Final = WinRate(-0.5, 10.0)
DOWN: Final = ExponentialDown(up=1.0, p_up=0.6, rate=1.0)
LATTICE: Final = Discrete.of([-3, -1, 0, 1, 2], [0.08, 0.35, 0.10, 0.27, 0.20])
RARE: Final = (1e-2, 1e-4, 1e-6, 1e-8)


@dataclass(frozen=True)
class Check:
    """A closed-form check: exact value, estimate and its interval."""

    group: str
    name: str
    exact: float
    estimate: float
    low: float
    high: float

    @property
    def contained(self) -> bool:
        """Whether the interval contains the exact value."""
        return self.low <= self.exact <= self.high


def _mean(group: str, name: str, exact: float, values: FloatArray) -> Check:
    mean = float(values.mean())
    se = float(values.std(ddof=1)) / math.sqrt(values.size)
    interval = student_t(mean, se, values.size - 1, LEVEL)
    return Check(group, name, exact, mean, interval.low, interval.high)


def _share(group: str, name: str, exact: float, hits: npt.NDArray[np.bool_]) -> Check:
    share = float(hits.mean())
    interval = wilson(share, hits.size, LEVEL)
    return Check(group, name, exact, share, interval.low, interval.high)


def _require_finished(passage: Passage) -> None:
    if np.any((passage.state != LOWER) & (passage.state != UPPER)):
        raise RuntimeError("a path did not finish within the step limit")


def ever_ruin_values(
    rate: WinRate, bankroll: float, upper: float, paths: int, dt: float, rng: np.random.Generator
) -> FloatArray:
    """One unbiased value per path: 1 if ruined, e^{-2 mu L / sigma^2} if it reached L."""
    passage = diffusion_passage(rate, bankroll, paths, dt, rng, upper=upper)
    _require_finished(passage)
    result: FloatArray = np.where(passage.state == LOWER, 1.0, ruin.ruin_probability(rate, upper))
    return result


def _diffusion(rng: np.random.Generator) -> list[Check]:
    group = "diffusion"
    checks = [
        _mean(
            group,
            "ruin without target",
            ruin.ruin_probability(RATE, 200),
            ever_ruin_values(RATE, 200, 1000, 200_000, 100.0, rng),
        )
    ]
    for rate, bankroll, name in (
        (RATE, 200.0, "ruin before target"),
        (DRIFTLESS, 100.0, "ruin before target, no drift"),
        (LOSING, 200.0, "ruin before target, losing player"),
    ):
        passage = diffusion_passage(rate, bankroll, 100_000, 25.0, rng, upper=400.0)
        _require_finished(passage)
        exact = ruin.ruin_probability(rate, bankroll, 400.0)
        checks.append(_share(group, name, exact, passage.state == LOWER))
    for rate, bankroll, name in (
        (RATE, 200.0, "expected exit time"),
        (DRIFTLESS, 100.0, "expected exit time, no drift"),
    ):
        passage = diffusion_passage(rate, bankroll, 40_000, 1.0, rng, upper=400.0)
        _require_finished(passage)
        # The crossing time is taken as the middle of its step.
        times = passage.steps.astype(np.float64) - 0.5
        checks.append(_mean(group, name, ruin.expected_exit_time(rate, bankroll, 400.0), times))
    needed = ruin.required_bankroll(RATE, 0.05)
    values = ever_ruin_values(RATE, needed, 1100, 200_000, 100.0, rng)
    checks.append(_mean(group, "required bankroll for 5% risk", 0.05, values))
    return checks


def _kelly(rng: np.random.Generator) -> list[Check]:
    group = "kelly"
    rate = WinRate(0.05, 1.0)
    horizon, dt, paths = 1000.0, 0.1, 4000
    checks = []
    for multiple in (0.5, 1.0, 1.5):
        fraction = multiple * kelly.kelly_fraction(rate)
        growths = log_growth(rate, fraction, horizon, dt, paths, rng)
        checks.append(
            _mean(
                group,
                f"growth rate at {multiple:g} Kelly",
                kelly.growth(rate, fraction),
                growths,
            )
        )
    return checks


def _drawdown_law(rng: np.random.Generator) -> list[Check]:
    group = "drawdown law"
    level, dt, paths = 0.5, 0.001, 20_000
    checks = []
    for multiple in (0.5, 1.0, 1.5):
        passage, upper = wealth_falls_to(level, multiple, paths, dt, rng)
        _require_finished(passage)
        beyond = kelly.drawdown_probability(level / upper, multiple)
        values = np.where(passage.state == LOWER, 1.0, beyond)
        exact = kelly.drawdown_probability(level, multiple)
        checks.append(_mean(group, f"ever halved at {multiple:g} Kelly", exact, values))
    return checks


def _predictive(rng: np.random.Generator) -> Check:
    mean, sd, bankroll, upper, paths = 0.5, 0.4, 200.0, 600.0, 100_000
    drifts = rng.normal(mean, sd, paths)
    passage = diffusion_passage(
        WinRate(mean, 10.0), bankroll, paths, 50.0, rng, upper=upper, drifts=drifts
    )
    _require_finished(passage)
    beyond = np.where(drifts > 0, np.exp(-2 * np.maximum(drifts, 0) * upper / 100.0), 1.0)
    values = np.where(passage.state == LOWER, 1.0, beyond)
    exact = posterior.predictive_ruin(mean, sd, 10.0, bankroll)
    return _mean("posterior", "predictive ruin", exact, values)


def _walks(rng: np.random.Generator) -> list[Check]:
    group = "discrete walk"
    checks = []
    exponent = lundberg_exponent(DOWN)
    passage = first_passage(
        independent(DOWN), np.full(100_000, 5.0), rng, upper=5.0 + 21.0 / exponent
    )
    _require_finished(passage)
    checks.append(
        _share(
            group, "exponential down-jumps", exponential_down_ruin(DOWN, 5.0), passage.state == 0
        )
    )
    upper = 20 + math.ceil(21.0 / lundberg_exponent(LATTICE))
    passage = first_passage(independent(LATTICE), np.full(40_000, 20.0), rng, upper=upper)
    _require_finished(passage)
    exact = float(lattice.ruin_curve(LATTICE, upper)[20])
    checks.append(_share(group, "lattice walk", exact, passage.state == LOWER))
    worst = drawdowns(walk_paths(LATTICE, 50_000, 500, rng)).maximum
    exact = lattice.drawdown_exceedance(LATTICE, 15, 500)
    checks.append(_share(group, "maximum drawdown >= 15 in 500 steps", exact, worst >= 15))
    return checks


def _rare(rng: np.random.Generator) -> list[Check]:
    group = "rare events"
    checks = []
    exponent = lundberg_exponent(DOWN)
    for target in RARE:
        bankroll = math.log((1 - exponent / DOWN.rate) / target) / exponent
        result = siegmund(DOWN, bankroll, 100_000, rng)
        interval = student_t(result.estimate, result.se, result.paths - 1, LEVEL)
        checks.append(
            Check(
                group,
                f"exponential down-jumps, risk {target:.0e}",
                exponential_down_ruin(DOWN, bankroll),
                result.estimate,
                interval.low,
                interval.high,
            )
        )
    exponent = lundberg_exponent(LATTICE)
    for target in RARE:
        steps = round(math.log(1 / target) / exponent)
        result = siegmund(LATTICE, steps, 100_000, rng)
        interval = student_t(result.estimate, result.se, result.paths - 1, LEVEL)
        checks.append(
            Check(
                group,
                f"lattice walk, bankroll {steps}",
                lattice.ever_ruin(LATTICE, steps),
                result.estimate,
                interval.low,
                interval.high,
            )
        )
    return checks


def closed_form_checks(seed: int = SEED) -> list[Check]:
    """Run all checks, each group on its own random stream."""
    streams = [
        np.random.default_rng(s) for s in np.random.SeedSequence(seed, spawn_key=(40,)).spawn(6)
    ]
    checks = [
        *_diffusion(streams[0]),
        *_kelly(streams[1]),
        *_drawdown_law(streams[2]),
        _predictive(streams[3]),
        *_walks(streams[4]),
        *_rare(streams[5]),
    ]
    if len(checks) != CHECKS:
        raise RuntimeError("the number of checks differs from the Bonferroni divisor")
    return checks


def table(checks: list[Check]) -> pd.DataFrame:
    """The checks as a table."""
    return pd.DataFrame(
        [
            {
                "group": c.group,
                "check": c.name,
                "exact": c.exact,
                "estimate": c.estimate,
                "low": c.low,
                "high": c.high,
                "contained": c.contained,
                "relative_half_width": (c.high - c.low) / 2 / abs(c.exact),
            }
            for c in checks
        ]
    )

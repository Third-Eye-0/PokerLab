"""Bankroll service: ruin, Kelly, simulation and stake policy.

Money is in big blinds and time in hands, except for the stake policy, whose bankroll is
in currency. Per-hand results, when supplied, replace the normal step law by their
empirical distribution.
"""

import contextlib
import math
from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt
from scipy.special import ndtri

from pokerlab.bankroll import kelly, posterior, ruin
from pokerlab.bankroll.diffusion import WinRate, estimate
from pokerlab.bankroll.lundberg import lundberg_bound, lundberg_exponent
from pokerlab.bankroll.rare_event import StepLimitError, siegmund
from pokerlab.bankroll.simulate import (
    CENSORED,
    LOWER,
    drawdowns,
    first_passage,
    independent,
    walk_paths,
)
from pokerlab.bankroll.stake_policy import (
    DEFAULT_STAKES,
    Stake,
    StakeProblem,
    buy_in_thresholds,
    evaluate,
    kelly_thresholds,
    solve,
    switches,
    threshold_rule,
)
from pokerlab.bankroll.steps import Discrete, Gaussian, Step

FloatArray = npt.NDArray[np.float64]
DEFAULT_SEED: Final = 20261205
MAX_TILTED_STEPS: Final = 2e8
MAX_TARGET_STEPS: Final = 2e8
"""Largest expected number of per-hand steps simulated for ruin before a target."""
FAN_LEVELS: Final = (0.05, 0.25, 0.5, 0.75, 0.95)

__all__ = [
    "DEFAULT_SEED",
    "DEFAULT_STAKES",
    "FAN_LEVELS",
    "KellyReport",
    "RuinPoint",
    "RuinReport",
    "SimulationReport",
    "StakeBands",
    "StakeInput",
    "StakeReport",
    "WinRateInput",
    "kelly_report",
    "ruin_report",
    "simulate",
    "stake_bands",
    "stake_policy",
]


@dataclass(frozen=True)
class WinRateInput:
    """A win rate in bb/100 with its standard deviation per 100 hands, or per-hand results.

    ``hands`` is the sample behind the win rate and enables the uncertainty outputs.
    """

    win_rate: float = 5.0
    standard_deviation: float = 100.0
    hands: int | None = None
    results: tuple[float, ...] = ()


@dataclass(frozen=True)
class _Resolved:
    rate: WinRate
    step: Step
    hands: int | None
    empirical: bool


def _resolve(source: WinRateInput) -> _Resolved:
    if source.results:
        summary = estimate(source.results)
        step = Discrete.of(source.results)
        return _Resolved(summary.rate, step, summary.hands, True)
    rate = WinRate.per_100(source.win_rate, source.standard_deviation)
    if source.hands is not None and source.hands <= 0:
        raise ValueError("the number of hands must be positive")
    return _Resolved(rate, Gaussian(rate.mu, rate.sigma), source.hands, False)


@dataclass(frozen=True)
class RuinPoint:
    """Ruin probability at one bankroll: diffusion formula, Lundberg bound and simulation."""

    bankroll: float
    diffusion: float
    lundberg_bound: float | None
    simulated: float | None
    simulated_se: float | None


@dataclass(frozen=True)
class RuinReport:
    """Ever-ruin from ``bankroll`` by three routes, and related quantities.

    ``simulated`` is Siegmund importance sampling on the discrete per-hand walk; it is None
    without a positive win rate or when the paths would be too long (see ``note``).
    """

    win_rate: float
    standard_deviation: float
    empirical: bool
    point: RuinPoint
    curve: tuple[RuinPoint, ...]
    exponent: float | None
    diffusion_exponent: float
    with_target: float | None
    expected_hands: float | None
    required_bankroll: float | None
    risk: float
    predictive: float | None
    probability_winner: float | None
    note: str
    with_target_simulated: float | None = None
    """Share of discrete per-hand walks ruined before the target (overshoot included);
    None without a target or when the walks would be too long."""
    with_target_se: float | None = None


def _point(
    resolved: _Resolved, exponent: float | None, bankroll: float, paths: int, seed: int, key: int
) -> RuinPoint:
    rate = resolved.rate
    bound = None if exponent is None else lundberg_bound(exponent, bankroll)
    simulated = error = None
    if exponent is not None and bankroll > 0:
        drift = -resolved.step.tilted(exponent).mean
        if paths * bankroll / drift <= MAX_TILTED_STEPS:
            rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(60, key)))
            try:
                result = siegmund(resolved.step, bankroll, paths, rng)
            except StepLimitError:
                pass  # a path outran the step limit: report the formulas without simulation
            else:
                simulated, error = result.estimate, result.se
    return RuinPoint(bankroll, ruin.ruin_probability(rate, bankroll), bound, simulated, error)


def ruin_report(
    source: WinRateInput,
    bankroll: float,
    *,
    target: float | None = None,
    risk: float = 0.05,
    paths: int = 2000,
    seed: int = DEFAULT_SEED,
) -> RuinReport:
    """Ruin probabilities, required bankroll and expected duration."""
    if bankroll <= 0 or not 100 <= paths <= 100_000:
        raise ValueError("need a positive bankroll and 100-100,000 paths")
    resolved = _resolve(source)
    rate = resolved.rate
    exponent = None
    note = ""
    if rate.mu > 0:
        try:
            exponent = lundberg_exponent(resolved.step)
        except ValueError as error:
            note = f"No Lundberg exponent: {error}."
    else:
        note = "Without a positive win rate ruin is certain without a target."
    point = _point(resolved, exponent, bankroll, paths, seed, 0)
    if exponent is not None and point.simulated is None:
        note = "The paths needed for the simulation are too long at this win rate and bankroll."
    curve = tuple(
        _point(resolved, exponent, float(b), max(paths // 4, 100), seed, i + 1)
        for i, b in enumerate(np.linspace(bankroll / 4, bankroll * 2, 8))
    )
    with_target = expected = None
    walked = walked_se = None
    if target is not None:
        with_target = ruin.ruin_probability(rate, bankroll, target)
        expected = ruin.expected_exit_time(rate, bankroll, target)
        if paths * expected <= MAX_TARGET_STEPS:
            rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(62,)))
            exits = first_passage(
                independent(resolved.step), np.full(paths, bankroll), rng, upper=target
            )
            if not np.any(exits.state == CENSORED):  # every walk ended at a barrier
                walked = float(np.mean(exits.state == LOWER))
                walked_se = math.sqrt(walked * (1 - walked) / paths)
    needed = ruin.required_bankroll(rate, risk) if rate.mu > 0 else None
    predictive = winner = None
    if resolved.hands is not None:
        mean, sd = posterior.posterior(rate.mu, rate.sigma, resolved.hands)
        predictive = posterior.predictive_ruin(mean, sd, rate.sigma, bankroll)
        winner = posterior.probability_winner(mean, sd)
    return RuinReport(
        rate.bb_per_100,
        rate.sd_per_100,
        resolved.empirical,
        point,
        curve,
        exponent,
        2 * rate.mu / rate.sigma**2,
        with_target,
        expected,
        needed,
        risk,
        predictive,
        winner,
        note,
        walked,
        walked_se,
    )


@dataclass(frozen=True)
class KellyReport:
    """Sizing the big blind as a fraction of the bankroll.

    Playing blinds of size f W (W the bankroll) gives g(f) per hand; Kelly is
    f* = mu / sigma^2, i.e. a bankroll of ``kelly_bankroll`` = 1 / f* big blinds.
    ``band`` is the 90% posterior band of f* (None without a sample size).
    """

    kelly_fraction: float
    kelly_bankroll: float | None
    multiple: float
    growth_per_100: float
    curve: tuple[tuple[float, float], ...]
    band: tuple[float, float] | None
    band_curves: tuple[tuple[float, float, float], ...]
    drawdowns: tuple[tuple[float, float], ...]
    hands_to_confirm: float | None
    hands_for_1bb_precision: float


def kelly_report(source: WinRateInput, multiple: float = 0.5) -> KellyReport:
    """Kelly fraction, growth curve, drawdown law and sample-size requirements."""
    if not 0 <= multiple <= 3:
        raise ValueError("the Kelly multiple must be in [0, 3]")
    resolved = _resolve(source)
    rate = resolved.rate
    best = kelly.kelly_fraction(rate)
    multiples = np.linspace(0, 2.5, 51)
    curve = tuple((float(c), 100 * kelly.growth(rate, float(c) * best)) for c in multiples)
    band = None
    bands: tuple[tuple[float, float, float], ...] = ()
    if resolved.hands is not None:
        mean, sd = posterior.posterior(rate.mu, rate.sigma, resolved.hands)
        low, high = mean - 1.6448536269514722 * sd, mean + 1.6448536269514722 * sd
        band = (max(low, 0) / rate.sigma**2, max(high, 0) / rate.sigma**2)
        bands = tuple(
            (
                float(c),
                100 * kelly.growth(WinRate(low, rate.sigma), float(c) * best),
                100 * kelly.growth(WinRate(high, rate.sigma), float(c) * best),
            )
            for c in multiples
        )
    levels = (0.9, 0.75, 0.5, 0.25, 0.1)
    return KellyReport(
        best,
        None if best == 0 else 1 / best,
        multiple,
        100 * kelly.growth(rate, multiple * best),
        curve,
        band,
        bands,
        tuple((x, kelly.drawdown_probability(x, multiple)) for x in levels) if best > 0 else (),
        posterior.hands_to_confirm_winner(rate) if rate.mu > 0 else None,
        posterior.hands_for_precision(rate.sigma, 0.01),
    )


@dataclass(frozen=True)
class SimulationReport:
    """Bootstrap (or normal) walks over a finite number of hands, in big blinds."""

    hands: tuple[int, ...]
    fan: tuple[tuple[float, ...], ...]
    ruined: float
    ruined_se: float
    diffusion_ever_ruin: float
    max_drawdowns: tuple[float, ...]
    longest_under_water: tuple[int, ...]
    share_under_water: float
    final: tuple[float, ...]
    paths: int
    seed: int


def simulate(
    source: WinRateInput,
    bankroll: float,
    *,
    hands: int = 50_000,
    paths: int = 1000,
    seed: int = DEFAULT_SEED,
) -> SimulationReport:
    """Fan chart, ruin within the horizon and drawdown statistics."""
    if bankroll <= 0 or not 100 <= hands <= 200_000 or not 100 <= paths <= 5000:
        raise ValueError("need a positive bankroll, 100-200,000 hands and 100-5,000 paths")
    if paths * hands > 100_000_000:
        raise ValueError("paths times hands is limited to 100 million")
    resolved = _resolve(source)
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(61,)))
    walk = walk_paths(resolved.step, paths, hands, rng)
    ruined = np.min(walk, axis=1) <= -bankroll
    share = float(ruined.mean())
    stride = max(hands // 200, 1)
    at = np.unique(np.concatenate((np.arange(0, hands + 1, stride), [hands])))
    fan = np.quantile(walk[:, at], FAN_LEVELS, axis=0) + bankroll
    falls = drawdowns(walk)
    return SimulationReport(
        tuple(int(h) for h in at),
        tuple(tuple(float(v) for v in row) for row in fan),
        share,
        math.sqrt(share * (1 - share) / paths),
        ruin.ruin_probability(resolved.rate, bankroll),
        tuple(float(v) for v in falls.maximum),
        tuple(int(v) for v in falls.longest_under_water),
        float(falls.share_under_water.mean()),
        tuple(float(v) + bankroll for v in walk[:, -1]),
        paths,
        seed,
    )


@dataclass(frozen=True)
class StakeInput:
    """One stake for the stake policy: name, big blind, win rate and standard deviation per 100
    hands."""

    name: str
    big_blind: float
    win_rate: float
    standard_deviation: float


@dataclass(frozen=True)
class StakeReport:
    """Optimal stake against bankroll (currency) and rules of thumb.

    ``certainty_equivalent[name]`` is exp(E[ln(w0 + B_T)]) - w0 from the starting bankroll,
    and ``ruin`` the probability of losing the bankroll within the horizon.
    """

    labels: tuple[str, ...]
    bankrolls: tuple[float, ...]
    optimal: tuple[int, ...]
    switches: tuple[tuple[float, str, str], ...]
    rules: tuple[tuple[str, tuple[float, ...]], ...]
    certainty_equivalent: tuple[tuple[str, float], ...]
    ruin: tuple[tuple[str, float], ...]


def stake_policy(
    stakes: tuple[StakeInput, ...] | None = None,
    *,
    bankroll: float = 3000.0,
    hands_per_period: int = 500,
    periods: int = 100,
    outside_wealth: float = 1000.0,
) -> StakeReport:
    """Solve the stake-selection programme and evaluate rules of thumb on the same grid."""
    ladder = (
        DEFAULT_STAKES
        if stakes is None
        else tuple(
            Stake(s.name, s.big_blind, WinRate.per_100(s.win_rate, s.standard_deviation))
            for s in stakes
        )
    )
    if not 1 <= periods <= 500 or not 10 <= hands_per_period <= 100_000 or len(ladder) > 6:
        raise ValueError("use 1-500 periods, 10-100,000 hands per period and at most 6 stakes")
    problem = StakeProblem(
        ladder, hands_per_period=hands_per_period, periods=periods, outside_wealth=outside_wealth
    )
    if not 0 < bankroll <= problem.max_bankroll:
        raise ValueError(f"the bankroll must be in (0, {problem.max_bankroll:,.0f}]")
    solution = solve(problem)
    coordinate = np.log(outside_wealth + solution.grid)
    here = math.log(outside_wealth + bankroll)

    def equivalent(value: FloatArray) -> float:
        return math.exp(float(np.interp(here, coordinate, value))) - outside_wealth

    optimal = evaluate(problem, solution.choice)
    rules: list[tuple[str, tuple[float, ...]]] = [
        (f"{k} buy-ins", buy_in_thresholds(problem, k)) for k in (20, 30, 50)
    ]
    with contextlib.suppress(ValueError):  # needs expected wins that rise with the stake
        rules.append(("one-period Kelly", kelly_thresholds(problem)))
    values = [("optimal", equivalent(solution.value))]
    ruined = [("optimal", float(np.interp(bankroll, solution.grid, optimal.ruin)))]
    for name, thresholds in rules:
        if list(thresholds) != sorted(thresholds):
            continue
        result = evaluate(problem, threshold_rule(thresholds))
        values.append((name, equivalent(result.value)))
        ruined.append((name, float(np.interp(bankroll, solution.grid, result.ruin))))
    labels = problem.labels
    shown = solution.grid <= 4 * max(bankroll, max((t[-1] for _, t in rules if t), default=0.0))
    return StakeReport(
        labels,
        tuple(float(v) for v in solution.grid[shown]),
        tuple(int(v) for v in solution.choice[0][shown]),
        tuple((x, labels[a], labels[b]) for x, a, b in switches(solution.grid, solution.choice[0])),
        tuple(rules),
        tuple(values),
        tuple(ruined),
    )


@dataclass(frozen=True)
class StakeBands:
    """Posterior uncertainty about the optimal stake against bankroll.

    Each stake's win rate has the posterior N(quoted, sigma^2 / hands) (flat prior, known
    SD), independently. For ``draws`` vectors from it the programme is solved again, giving
    the posterior distribution of the stake that would be optimal if the win rates were
    known. ``central`` is the choice at the quoted rates, ``low`` and ``high`` the
    (1 - level)/2 and (1 + level)/2 quantiles of that distribution (stakes ordered as in
    ``labels``), and ``probability[k][i]`` the share of draws choosing ``labels[k]`` at
    ``bankrolls[i]``. It is not the policy of a player who keeps learning."""

    labels: tuple[str, ...]
    bankrolls: tuple[float, ...]
    central: tuple[int, ...]
    low: tuple[int, ...]
    high: tuple[int, ...]
    probability: tuple[tuple[float, ...], ...]
    win_rates: tuple[tuple[str, float, float, float], ...]
    """(stake, low, quoted, high) in bb/100: the win rates' own credible intervals."""
    hands: int
    level: float
    draws: int
    seed: int


def stake_bands(
    hands: int,
    stakes: tuple[StakeInput, ...] | None = None,
    *,
    level: float = 0.9,
    draws: int = 300,
    seed: int = DEFAULT_SEED,
    bankroll: float = 3000.0,
    hands_per_period: int = 500,
    periods: int = 100,
    outside_wealth: float = 1000.0,
) -> StakeBands:
    """Credible bands for the optimal stake when each win rate was measured on ``hands``
    hands."""
    if hands <= 0 or not 0 < level < 1 or not 20 <= draws <= 5000:
        raise ValueError("need a positive number of hands, a level in (0, 1) and 20-5,000 draws")
    ladder = (
        tuple(
            StakeInput(s.name, s.big_blind, s.rate.bb_per_100, s.rate.sd_per_100)
            for s in DEFAULT_STAKES
        )
        if stakes is None
        else stakes
    )
    central = stake_policy(
        ladder,
        bankroll=bankroll,
        hands_per_period=hands_per_period,
        periods=periods,
        outside_wealth=outside_wealth,
    )
    size = len(central.bankrolls)
    # SD of a win rate in bb/100: the per-100 SD over the root of the 100-hand blocks.
    spread = np.array([s.standard_deviation for s in ladder]) / math.sqrt(hands / 100)
    quoted = np.array([s.win_rate for s in ladder])
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(63,)))
    chosen = np.empty((draws, size), dtype=np.int64)
    for d, rates in enumerate(quoted + spread * rng.standard_normal((draws, len(ladder)))):
        problem = StakeProblem(
            tuple(
                Stake(s.name, s.big_blind, WinRate.per_100(float(r), s.standard_deviation))
                for s, r in zip(ladder, rates, strict=True)
            ),
            hands_per_period=hands_per_period,
            periods=periods,
            outside_wealth=outside_wealth,
        )
        chosen[d] = solve(problem).choice[0][:size]
    quantiles = np.quantile(chosen, [(1 - level) / 2, (1 + level) / 2], axis=0, method="nearest")
    z = float(ndtri(0.5 + level / 2))
    return StakeBands(
        central.labels,
        central.bankrolls,
        central.optimal,
        tuple(int(v) for v in quantiles[0]),
        tuple(int(v) for v in quantiles[1]),
        tuple(
            tuple(float(v) for v in np.mean(chosen == k, axis=0))
            for k in range(len(central.labels))
        ),
        tuple(
            (s.name, float(q - z * e), float(q), float(q + z * e))
            for s, q, e in zip(ladder, quoted, spread, strict=True)
        ),
        hands,
        level,
        draws,
        seed,
    )

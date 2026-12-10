"""The stake-selection dynamic programme."""

import itertools
import math

import numpy as np
import pytest
from scipy.stats import norm

from pokerlab.bankroll.diffusion import WinRate
from pokerlab.bankroll.stake_policy import (
    DEFAULT_STAKES,
    Stake,
    StakeProblem,
    buy_in_thresholds,
    evaluate,
    kelly_thresholds,
    period_ruin,
    solve,
    switches,
    threshold_rule,
    transition,
)

SMALL = StakeProblem(DEFAULT_STAKES, periods=20, points=120)


def test_one_period_ruin_matches_the_finite_horizon_formula() -> None:
    """Without upper barrier, P(BM with drift hits 0 by time n) has a closed form."""
    problem = StakeProblem(DEFAULT_STAKES, points=300, nodes=20001)
    stake = DEFAULT_STAKES[2]
    ruined = period_ruin(problem, stake)
    grid = problem.grid()
    n = problem.hands_per_period
    m = stake.big_blind * stake.rate.mu * n
    s = stake.big_blind * stake.rate.sigma * math.sqrt(n)
    for i in (5, 20, 60):
        x = grid[i]
        exact = norm.cdf((-x - m) / s) + math.exp(-2 * m * x / s**2) * norm.cdf((-x + m) / s)
        assert ruined[i] == pytest.approx(exact, abs=1e-6)
    np.testing.assert_allclose(transition(problem, stake).sum(axis=1), 1.0)


def test_solution_dominates_every_threshold_policy() -> None:
    solution = solve(SMALL)
    best = evaluate(SMALL, solution.choice)
    np.testing.assert_allclose(best.value, solution.value, atol=1e-10)
    candidates = (0.0, 500.0, 2000.0, 5000.0, 15000.0, 40000.0)
    for pair in itertools.combinations_with_replacement(candidates, 2):
        value = evaluate(SMALL, threshold_rule(pair)).value
        assert np.all(value <= solution.value + 1e-9)


def test_value_matches_simulation_of_the_policy() -> None:
    problem = StakeProblem(DEFAULT_STAKES, periods=10, points=400)
    rule = threshold_rule((2500.0, 14500.0))
    start = 3000.0
    exact = float(
        np.interp(
            math.log(problem.outside_wealth + start),
            np.log(problem.outside_wealth + problem.grid()),
            evaluate(problem, rule).value,
        )
    )
    rng = np.random.default_rng(3)
    paths = 40_000
    bankroll = np.full(paths, start)
    for _ in range(problem.periods):
        choice = rule(bankroll)
        for option, stake in enumerate(problem.stakes, 1):
            index = np.flatnonzero(choice == option)
            if not index.size:
                continue
            c, n = stake.big_blind, problem.hands_per_period
            drifts = np.full(index.size, c * stake.rate.mu)
            # One bridge-corrected step of N hands per path, each from its own bankroll.
            noise = rng.standard_normal(index.size)
            end = bankroll[index] + drifts * n + c * stake.rate.sigma * math.sqrt(n) * noise
            variance = (c * stake.rate.sigma) ** 2 * n
            crossed = (end <= 0) | (
                rng.random(index.size)
                < np.exp(-2 * bankroll[index] * np.maximum(end, 0) / variance)
            )
            bankroll[index] = np.where(crossed, 0.0, end)
    utility = np.log(problem.outside_wealth + bankroll)
    half = 3.29 * utility.std(ddof=1) / math.sqrt(paths)
    assert abs(utility.mean() - exact) <= half


def test_grid_refinement_converges() -> None:
    values = []
    for points in (100, 200, 400):
        problem = StakeProblem(DEFAULT_STAKES, periods=20, points=points)
        solution = solve(problem)
        at = np.log(problem.outside_wealth + solution.grid)
        values.append(np.interp(np.log(problem.outside_wealth + 3000.0), at, solution.value))
    assert abs(values[2] - values[1]) < abs(values[1] - values[0])
    assert abs(values[2] - values[1]) < 1e-3


def test_thresholds_and_rules() -> None:
    # NL50 to NL100: (90.25 - 20.25) / 0.02 - 1000; NL100 to NL200: 309.75 / 0.02 - 1000.
    assert kelly_thresholds(SMALL) == pytest.approx((2500.0, 14487.5))
    assert buy_in_thresholds(SMALL, 30) == (3000.0, 6000.0)
    rule = threshold_rule((1000.0, 2000.0))
    assert rule(np.array([0.0, 10.0, 1000.0, 5000.0])).tolist() == [0, 1, 2, 3]
    solution = solve(StakeProblem(DEFAULT_STAKES, periods=40, points=300))
    found = switches(solution.grid, solution.choice[0])
    assert [(below, above) for _, below, above in found][-2:] == [(1, 2), (2, 3)]


def test_a_losing_stake_is_not_played() -> None:
    problem = StakeProblem((Stake("bad", 1.0, WinRate.per_100(-5.0, 90.0)),), periods=5, points=60)
    assert np.all(solve(problem).choice == 0)
    single = StakeProblem(DEFAULT_STAKES[:1], periods=1, points=200, hands_per_period=10)
    ruin = evaluate(single, threshold_rule(())).ruin
    assert ruin[-1] == pytest.approx(0, abs=1e-12)

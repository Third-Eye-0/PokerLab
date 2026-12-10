"""Bankroll formulas against independent routes, and simulation against formulas."""

import math
from collections.abc import Callable

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from scipy import integrate

from pokerlab.bankroll import kelly, lattice, posterior, ruin
from pokerlab.bankroll.diffusion import WinRate, estimate
from pokerlab.bankroll.lundberg import exponential_down_ruin, lundberg_bound, lundberg_exponent
from pokerlab.bankroll.rare_event import siegmund
from pokerlab.bankroll.simulate import drawdowns, walk_paths
from pokerlab.bankroll.steps import Discrete, ExponentialDown, Gaussian
from pokerlab.experiments import e4_checks

FloatArray = npt.NDArray[np.float64]


def boundary_value(
    mu: float, sigma: float, target: float, source: float
) -> Callable[[float], FloatArray]:
    """Numerical solution of sigma^2 y'' / 2 + mu y' = source on [0, target]."""

    def system(x: FloatArray, y: FloatArray) -> FloatArray:
        return np.vstack((y[1], 2 * (source - mu * y[1]) / sigma**2))

    def conditions(left: FloatArray, right: FloatArray) -> FloatArray:
        start = 1.0 if source == 0 else 0.0
        return np.array([left[0] - start, right[0]])

    grid = np.linspace(0, target, 200)
    solved = integrate.solve_bvp(
        system, conditions, grid, np.zeros((2, grid.size)), tol=1e-10, max_nodes=100_000
    )
    assert solved.success
    solution: Callable[[float], FloatArray] = solved.sol
    return solution


@pytest.mark.parametrize("mu", [0.5, 0.05, 0.0, -0.4])
def test_formulas_solve_the_boundary_value_problems(mu: float) -> None:
    rate = WinRate(mu, 10.0)
    probability = boundary_value(mu, 10.0, 400.0, 0.0)
    duration = boundary_value(mu, 10.0, 400.0, -1.0)
    for b in (10.0, 100.0, 250.0, 390.0):
        assert ruin.ruin_probability(rate, b, 400) == pytest.approx(
            float(probability(b)[0]),
            abs=1e-7,
        )
        assert ruin.expected_exit_time(rate, b, 400) == pytest.approx(
            float(duration(b)[0]),
            rel=1e-6,
        )


def test_limits_and_inversion() -> None:
    rate = WinRate.per_100(5.0, 100.0)
    assert (rate.mu, rate.sigma, rate.bb_per_100) == (0.05, 10.0, 5.0)
    assert ruin.ruin_probability(rate, 0) == 1
    assert ruin.ruin_probability(rate, 2000) == pytest.approx(math.exp(-2.0))
    assert ruin.ruin_probability(rate, 2000, 1e7) == pytest.approx(math.exp(-2.0))
    assert ruin.ruin_probability(WinRate(0.0, 10), 100, 400) == 0.75
    assert ruin.ruin_probability(WinRate(1e-12, 10), 100, 400) == pytest.approx(0.75)
    assert ruin.ruin_probability(WinRate(-0.1, 10), 100) == 1
    assert ruin.ruin_probability(WinRate(-50, 1), 100, 400) == pytest.approx(1)
    needed = ruin.required_bankroll(rate, 0.01)
    assert ruin.ruin_probability(rate, needed) == pytest.approx(0.01)
    with pytest.raises(ValueError, match="positive win rate"):
        ruin.required_bankroll(WinRate(0, 1), 0.1)


def test_estimation_by_hand() -> None:
    result = estimate([1.0, -1.0, 1.0, -1.0, 5.0])
    assert result.rate.mu == 1.0
    assert result.rate.sigma == pytest.approx(math.sqrt(6.0))
    assert result.mu_se == pytest.approx(math.sqrt(6.0 / 5))
    rng = np.random.default_rng(1)
    large = estimate(rng.normal(0.1, 3.0, 100_000))
    assert large.sigma_se == pytest.approx(3.0 / math.sqrt(200_000), rel=0.03)


def test_lundberg_root() -> None:
    normal = Gaussian(0.3, 4.0)
    assert lundberg_exponent(normal) == pytest.approx(2 * 0.3 / 16, rel=1e-12)
    for step in (e4_checks.LATTICE, e4_checks.DOWN, Discrete.of([-50, 1], [0.01, 0.99])):
        r = lundberg_exponent(step)
        assert r > 0
        assert step.cgf(r) == pytest.approx(0, abs=1e-12)
        assert step.tilted(r).mean < 0
    small = Discrete.of([-100.0, 100.5], [0.5, 0.5])
    assert lundberg_exponent(small) == pytest.approx(2 * small.mean / small.variance, rel=1e-2)
    with pytest.raises(ValueError, match="positive mean"):
        lundberg_exponent(Gaussian(-1, 1))
    with pytest.raises(ValueError, match="cannot lose"):
        lundberg_exponent(Discrete.of([1.0, 2.0]))


def test_bound_dominates_the_exact_lattice_ruin() -> None:
    exponent = lundberg_exponent(e4_checks.LATTICE)
    for bankroll in (1, 5, 40, 120):
        assert lattice.ever_ruin(e4_checks.LATTICE, bankroll) <= lundberg_bound(exponent, bankroll)


def test_lattice_reference_on_gamblers_ruin() -> None:
    p = 0.55
    step = Discrete.of([-1, 1], [1 - p, p])
    ratio = (1 - p) / p
    assert lattice.ever_ruin(step, 7) == pytest.approx(ratio**7, rel=1e-10)
    curve = lattice.ruin_curve(step, 20)
    expected = (ratio**7 - ratio**20) / (1 - ratio**20)
    assert curve[7] == pytest.approx(expected, rel=1e-10)
    # Drawdown of at least 1 within n steps means some step is a loss.
    assert lattice.drawdown_exceedance(step, 1, 6) == pytest.approx(1 - p**6)


def test_drawdown_statistics_by_hand() -> None:
    result = drawdowns(np.array([[0.0, 2.0, 1.0, -1.0, 0.0, 3.0, 2.0]]))
    assert result.maximum[0] == 3.0
    assert result.longest_under_water[0] == 3
    assert result.share_under_water[0] == pytest.approx(4 / 6)
    walks = walk_paths(e4_checks.LATTICE, 3, 10, np.random.default_rng(0))
    assert walks.shape == (3, 11)


def test_kelly_identities() -> None:
    rate = WinRate(0.05, 1.0)
    best = kelly.kelly_fraction(rate)
    assert kelly.growth(rate, best) == pytest.approx(rate.mu**2 / 2)
    assert kelly.growth(rate, 0.5 * best) == pytest.approx(0.75 * kelly.growth(rate, best))
    assert kelly.growth(rate, 2 * best) == pytest.approx(0)
    assert kelly.fractional_growth(rate, 0.7) == pytest.approx(kelly.growth(rate, 0.7 * best))
    assert kelly.drawdown_probability(0.3, 1.0) == pytest.approx(0.3)
    assert kelly.drawdown_probability(0.5, 0.5) == pytest.approx(0.125)
    assert kelly.drawdown_probability(0.5, 2.0) == 1.0


@settings(max_examples=60, deadline=None, derandomize=True)
@given(st.floats(-2, 2), st.floats(0.01, 2), st.floats(1, 30), st.floats(0, 1000))
@example(mean=0.0, sd=2.0, sigma=1.0, bankroll=388.0)
@example(mean=-2.0, sd=0.01, sigma=1.0, bankroll=1000.0)
@example(mean=2.0, sd=2.0, sigma=1.0, bankroll=1000.0)
def test_predictive_ruin_quadrature_matches_closed_form(
    mean: float, sd: float, sigma: float, bankroll: float
) -> None:
    assert posterior.predictive_ruin(mean, sd, sigma, bankroll) == pytest.approx(
        posterior.predictive_ruin_closed(mean, sd, sigma, bankroll), abs=1e-9
    )


def test_posterior_and_sample_sizes() -> None:
    assert posterior.posterior(0.05, 10, 10_000) == (0.05, 0.1)
    mean, sd = posterior.posterior(0.05, 10, 10_000, prior=(0.0, 0.1))
    assert mean == pytest.approx(0.025)
    assert sd == pytest.approx(0.1 / math.sqrt(2))
    assert posterior.hands_for_precision(10, 0.01) == pytest.approx(1_000_000)
    hands = posterior.hands_to_confirm_winner(WinRate(0.05, 10))
    mean, sd = posterior.posterior(0.05, 10, hands)
    assert posterior.probability_winner(mean, sd) == pytest.approx(0.95)


def test_siegmund_weight_is_constant_for_continuous_paths() -> None:
    """With no undershoot every weight equals e^{-R b}: the diffusion identity."""
    step = Discrete.of([-1, 1], [0.45, 0.55])
    result = siegmund(step, 30, 500, np.random.default_rng(2))
    assert result.estimate == pytest.approx((45 / 55) ** 30, rel=1e-9)
    assert result.relative_se < 1e-9


def test_siegmund_interval_coverage() -> None:
    step = ExponentialDown(1.0, 0.6, 1.0)
    exact = exponential_down_ruin(step, 30.0)
    rng = np.random.default_rng(7)
    inside = 0
    for _ in range(200):
        result = siegmund(step, 30.0, 500, rng)
        inside += abs(result.estimate - exact) <= 1.96 * result.se
    assert 0.91 <= inside / 200 <= 0.99


def test_bridge_corrected_ruin_coverage() -> None:
    rng = np.random.default_rng(9)
    exact = ruin.ruin_probability(e4_checks.RATE, 100)
    inside = 0
    for _ in range(200):
        values = e4_checks.ever_ruin_values(e4_checks.RATE, 100, 800, 1000, 100.0, rng)
        se = values.std(ddof=1) / math.sqrt(values.size)
        inside += int(abs(values.mean() - exact) <= 1.96 * se)
    assert 0.91 <= inside / 200 <= 0.99


@pytest.fixture(scope="module")
def checks() -> list[e4_checks.Check]:
    return e4_checks.closed_form_checks()


def test_every_simulation_interval_contains_the_closed_form(
    checks: list[e4_checks.Check],
) -> None:
    """All 25 pre-registered closed-form checks pass."""
    failed = [c for c in checks if not c.contained]
    assert not failed
    assert len(checks) == e4_checks.CHECKS


def test_rare_events_reach_one_in_a_hundred_million(checks: list[e4_checks.Check]) -> None:
    rare = [c for c in checks if c.group == "rare events"]
    assert min(c.exact for c in rare) < 2e-8
    for check in rare:
        assert (check.high - check.low) / 2 < 0.03 * check.exact

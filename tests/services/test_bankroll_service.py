"""Unit tests for the bankroll service."""

import math

import numpy as np
import pytest

from pokerlab.services.bankroll_service import (
    StakeInput,
    WinRateInput,
    kelly_report,
    ruin_report,
    simulate,
    stake_policy,
)


def test_ruin_report() -> None:
    report = ruin_report(WinRateInput(5.0, 100.0, 50_000), 1000, target=4000, paths=500)
    assert report.point.diffusion == pytest.approx(math.exp(-1.0))
    assert report.exponent == pytest.approx(report.diffusion_exponent)
    assert report.point.simulated is not None
    assert report.point.simulated <= report.point.diffusion
    assert report.point.simulated == pytest.approx(report.point.diffusion, rel=0.03)
    assert report.required_bankroll == pytest.approx(1000 * math.log(20))
    assert report.with_target is not None
    assert report.with_target < report.point.diffusion
    assert report.predictive is not None
    assert report.predictive > report.point.diffusion
    assert len(report.curve) == 8


def test_ruin_report_for_a_losing_player_and_from_results() -> None:
    losing = ruin_report(WinRateInput(-2.0, 90.0), 500)
    assert losing.point.diffusion == 1
    assert losing.exponent is None
    assert losing.required_bankroll is None
    assert losing.predictive is None
    assert "ruin is certain" in losing.note
    rng = np.random.default_rng(1)
    results = tuple(float(v) for v in rng.choice([-5.0, 1.0, 8.0], 2000, p=[0.2, 0.6, 0.2]))
    sampled = ruin_report(WinRateInput(results=results), 40, paths=500)
    assert sampled.empirical
    assert sampled.exponent != pytest.approx(sampled.diffusion_exponent, rel=1e-3)
    assert sampled.point.simulated is not None
    assert sampled.point.lundberg_bound is not None
    assert sampled.point.simulated <= sampled.point.lundberg_bound


def test_kelly_report() -> None:
    report = kelly_report(WinRateInput(5.0, 100.0, 100_000), 0.5)
    assert report.kelly_bankroll == pytest.approx(2000)
    assert report.growth_per_100 == pytest.approx(100 * 0.75 * 0.05**2 / 200)
    assert dict(report.drawdowns)[0.5] == pytest.approx(0.125)
    assert report.band is not None
    assert report.band[0] < report.kelly_fraction < report.band[1]
    assert kelly_report(WinRateInput(-1.0, 100.0)).kelly_bankroll is None


def test_simulation() -> None:
    first = simulate(WinRateInput(5.0, 100.0), 500, hands=2000, paths=400, seed=3)
    assert first == simulate(WinRateInput(5.0, 100.0), 500, hands=2000, paths=400, seed=3)
    assert first.hands[-1] == 2000
    assert len(first.fan) == 5
    assert all(row[0] == 500 for row in first.fan)
    assert 0 < first.ruined < first.diffusion_ever_ruin + 4 * first.ruined_se
    assert len(first.max_drawdowns) == 400


def test_stake_policy() -> None:
    report = stake_policy(periods=20)
    values = dict(report.certainty_equivalent)
    assert all(values["optimal"] >= v - 1e-6 for v in values.values())
    assert report.labels == ("sit out", "NL50", "NL100", "NL200")
    assert [s[1:] for s in report.switches][-2:] == [("NL50", "NL100"), ("NL100", "NL200")]
    custom = stake_policy((StakeInput("one", 1.0, 5.0, 90.0),), periods=5)
    assert custom.labels == ("sit out", "one")


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: ruin_report(WinRateInput(), -1), "positive bankroll"),
        (lambda: kelly_report(WinRateInput(), 9), "multiple"),
        (lambda: simulate(WinRateInput(), 100, hands=200_000, paths=5000), "limited"),
        (lambda: stake_policy(periods=0), "periods"),
        (lambda: ruin_report(WinRateInput(hands=-5), 100), "positive"),
    ],
)
def test_invalid_input(call: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        call()  # type: ignore[operator]


@pytest.mark.parametrize(
    ("win_rate", "deviation", "bankroll", "target"),
    [(1.01, 152.4, 463.5, 1848.0), (0.188, 141.8, 385.2, None), (0.682, 171.1, 58.1, 213.0)],
)
def test_weak_drift_reports_the_formulas_instead_of_failing(
    win_rate: float, deviation: float, bankroll: float, target: float | None
) -> None:
    """With a small win rate some tilted paths outrun the step limit; the report then
    leaves out that simulated value rather than raising."""
    report = ruin_report(WinRateInput(win_rate, deviation), bankroll, target=target)
    assert 0 < report.point.diffusion < 1
    for point in report.curve:
        assert point.simulated is None or 0 <= point.simulated <= 1
    if target is not None:
        assert report.with_target is not None
        assert report.with_target <= report.point.diffusion

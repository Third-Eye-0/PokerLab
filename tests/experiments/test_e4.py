"""Quick runs of E4.1-E4.5 with checks that hold at any size."""

import numpy as np
import pytest

from pokerlab.experiments.e4_bankroll import (
    E4Config,
    diffusion_accuracy,
    growth_drawdown,
    parameter_uncertainty,
    rare_events,
    skewed_step,
    stake_switching,
)

QUICK = E4Config.quick()


def test_skewed_steps_share_two_moments() -> None:
    for loss, win in ((3, 32), (8, 8), (32, 3)):
        step = skewed_step(loss, win, 0.6, 36.0)
        assert step.mean == pytest.approx(0.6)
        assert step.variance == pytest.approx(36.0)


def test_diffusion_accuracy() -> None:
    table = diffusion_accuracy(QUICK).tables["E4.1_ruin"]
    assert (table["lundberg_bound"] >= table["exact"] * (1 - 1e-8)).all()
    left_skew = table[table["largest_loss"] == 32]
    right_skew = table[table["largest_win"] == 32]
    # At large bankrolls heavy losses ruin more often than the diffusion says, heavy wins
    # less often.
    assert left_skew["diffusion_over_exact"].iloc[-1] < 1
    assert right_skew["diffusion_over_exact"].iloc[-1] > 1


def test_rare_events() -> None:
    rows = rare_events(QUICK).tables["E4.2_summary"].to_dict("records")
    rare = {row["method"]: row for row in rows if row["level"] == 1e-6}
    assert rare["plain Monte Carlo"]["share_without_hits"] == 1.0
    assert rare["Siegmund importance sampling"]["relative_rmse"] < 0.1


def test_growth_drawdown() -> None:
    table = growth_drawdown(QUICK).tables["E4.3_summary"]
    last = table.iloc[-1]
    assert (last["multiple"], last["growth_over_kelly"], last["halving_probability"]) == (2, 0, 1)
    assert np.isfinite(table["simulated_halving"].iloc[:-1]).all()


def test_parameter_uncertainty() -> None:
    config = E4Config.quick()
    rows = parameter_uncertainty(config).tables["E4.4_summary"].to_dict("records")
    for hands in config.samples:
        growth = {r["sizing"]: r["share_of_oracle_growth"] for r in rows if r["hands"] == hands}
        assert growth["point estimate"] == growth["flat-prior posterior"]
        assert growth["population posterior"] >= growth["point estimate"] - 1e-9
        assert growth["population posterior"] <= 1
    # Unclipped sizes: E[g] from the posterior mean is E[m^2] / (2 sigma^2), checked by hand.
    mean, spread = config.population
    noise = config.sigma**2 / 1000
    rng = np.random.default_rng(0)
    truth = rng.normal(mean, spread, 2_000_000)
    observed = truth + np.sqrt(noise) * rng.standard_normal(truth.size)
    point = np.mean(observed * truth - 0.5 * observed**2)
    assert point == pytest.approx((mean**2 + spread**2 - noise) / 2, abs=2e-4)


def test_stake_switching() -> None:
    output = stake_switching(QUICK)
    table = output.tables["E4.5_policies"]
    assert (table["shortfall"] >= -1e-6).all()

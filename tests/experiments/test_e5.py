"""The game theory experiments run at reduced size and satisfy exact properties."""

import numpy as np
import pytest

from pokerlab.experiments import e5_games
from pokerlab.game_theory.games.kuhn import Kuhn
from pokerlab.game_theory.tree import build

CONFIG = e5_games.E5Config.quick()


def test_convergence() -> None:
    output = e5_games.convergence(CONFIG)
    slopes = output.tables["E5.1_slopes"]
    assert len(slopes) == 2 * 7
    assert (slopes["slope"] < 0).all()
    curves = output.tables["E5.1_curves"]
    regret = curves[curves["solver"] == "vanilla CFR"]
    # Zinkevich et al.: exploitability is at most the average regret (both players summed).
    assert (regret["exploitability_mbb"] <= 1000 * regret["average_regret"] + 1e-9).all()


def test_agreement() -> None:
    output = e5_games.agreement(CONFIG)
    table = output.tables["E5.2_comparison"]
    assert table["lp_and_cross_values_in_bracket"].all()
    assert (table["difference_over_exploitability"] <= 2 + 1e-6).all()


def test_sampling() -> None:
    output = e5_games.sampling(CONFIG)
    assert (output.tables["E5.3_variance"]["total_variance"] > 0).all()


def test_push_fold() -> None:
    table = e5_games.push_fold(CONFIG).tables["E5.4_stacks"]
    assert (table["exploitability_bb"] < 1e-9).all()
    assert table["push_share"].is_monotonic_decreasing


def test_restricted() -> None:
    mean = e5_games.restricted(CONFIG).tables["E5.5_mean"]
    nash = mean[mean["p"] == 0]
    assert nash["exploitability_mbb"].abs().max() < 1e-4
    exact = mean[mean["model"] == "true model"]
    assert (exact["gain_mbb"] >= -1e-4).all()


def test_observed_model_converges_to_the_truth() -> None:
    tree = build(Kuhn())
    prior = tree.uniform()
    truth = e5_games.passive_mix(tree, prior, 0.5)
    model = e5_games.observed_model(tree, truth, prior, 20_000, np.random.default_rng(3))
    mine = np.repeat(tree.arrays.owner == 1, tree.arrays.size)
    assert model[mine] == pytest.approx(truth[mine], abs=0.03)
    assert model[~mine] == pytest.approx(prior[~mine])

"""Quick runs of E2.1-E2.3 and E3.1 with checks that hold at any size."""

import numpy as np
import pytest

from pokerlab.core.game_state import GameState
from pokerlab.core.notation import parse_cards
from pokerlab.decision.betting import Showdowns
from pokerlab.decision.game_tree import value_under
from pokerlab.experiments.e2_opponent import E2Config, changepoint, reliability, shrinkage
from pokerlab.experiments.e3_voi import (
    POT,
    STACK,
    Spot,
    VoiConfig,
    solve_under,
    value_of_information,
)
from pokerlab.opponent.bots import ARCHETYPES


def test_value_under_the_true_model() -> None:
    first, second = parse_cards("AhKd")
    state = GameState((first, second), parse_cards("Qs7s2d4c9h"), POT, 0.0, STACK, STACK)
    spot = Spot(state, False)
    showdowns = Showdowns(state.hero)
    truth = ARCHETYPES["tight-passive"]
    oracle = solve_under(spot, truth, showdowns, {})
    itself, unplanned = value_under(oracle.node, oracle)
    assert itself == pytest.approx(oracle.value, abs=1e-12)
    assert unplanned == 0
    for model in ARCHETYPES.values():
        value, _ = value_under(oracle.node, solve_under(spot, model, showdowns, {}))
        assert value <= oracle.value + 1e-9


def test_shrinkage_quick() -> None:
    output = shrinkage(E2Config.quick())
    table = output.tables["E2.1_summary"]
    assert np.isfinite(table["log_loss"]).all()
    short = table[table["train_hands"] == 10]
    raw = short[short["method"] == "raw frequency"]
    assert (raw["excess_over_hierarchical"] > 0).all()


def test_reliability_quick() -> None:
    output = reliability(E2Config.quick())
    bins = output.tables["E2.2_bins"]
    totals = bins.groupby(["replicate", "source"])[["predicted", "observed"]].sum()
    np.testing.assert_allclose(totals["predicted"], totals["observed"], rtol=1e-9)
    scores = {row["source"]: row for row in output.summary["aggregate"]}
    assert scores["true model"]["log_loss"] < scores["true model"]["uniform_log_loss"]
    assert scores["fitted on shown hands only"]["log_loss"] > scores["true model"]["log_loss"]


def test_changepoint_quick() -> None:
    output = changepoint(E2Config.quick())
    table = output.tables["E2.3_summary"]
    assert table["detection_rate"].between(0, 1).all()
    assert table["false_alarm_players_stationary"].is_monotonic_decreasing


def test_value_of_information_quick() -> None:
    output = value_of_information(VoiConfig.quick())
    table = output.tables["E3.1_by_spot"]
    assert (table["regret_pct_pot"] >= -1e-9).all()
    assert len(table) == 3 * 2 * 2

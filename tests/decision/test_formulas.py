"""Single-street values against hand calculations."""

import math

import numpy as np
import pytest

from pokerlab.core.game_state import GameState, Rake
from pokerlab.core.notation import parse_cards
from pokerlab.decision import pot_odds
from pokerlab.decision.ev import ev_call, ev_raise
from pokerlab.decision.risk import Lottery
from pokerlab.decision.sensitivity import equity_delta, partial_derivative
from pokerlab.decision.utility import Utility
from pokerlab.decision.whatif import Scenario, evaluate, indifference_fold, sensitivities

EXACT = 1e-9


def test_running_example_call() -> None:
    # Pot 140 including a bet of 40: break even at 40/180.
    assert pot_odds.required_equity(140, 40) == pytest.approx(2 / 9, abs=EXACT)
    assert pot_odds.pot_odds(140, 40) == pytest.approx(3.5, abs=EXACT)
    assert ev_call(2 / 9, 140, 40) == pytest.approx(0.0, abs=EXACT)
    assert ev_call(0.35, 140, 40) == pytest.approx(23.0, abs=EXACT)
    # Identical to p W - (1 - p) C with W = P.
    assert ev_call(0.35, 140, 40) == pytest.approx(0.35 * 140 - 0.65 * 40, abs=EXACT)


def test_bluff_catcher_and_defence_frequency() -> None:
    # Bet 40 into 100 (pot before the bet).
    assert pot_odds.bluff_catcher_break_even(100, 40) == pytest.approx(2 / 9, abs=EXACT)
    assert pot_odds.minimum_defence_frequency(100, 40) == pytest.approx(5 / 7, abs=EXACT)
    assert equity_delta(140, 40) == 180
    numeric = partial_derivative(
        lambda x: ev_call(x["e"], 140, 40), {"e": 0.3}, "e", 1e-6, (0.0, 1.0)
    )
    assert numeric == pytest.approx(180, abs=1e-6)


def test_raise_value_by_hand() -> None:
    # Pot 140 (bet 40), raise to 120: if called the pot is 140 + 120 + 80 = 340.
    # 0.4 * 140 + 0.6 * (0.3 * 340 - 120) = 56 - 10.8 = 45.2.
    assert ev_raise(0.4, 140, 0.3, 340, 120, to_call=40) == pytest.approx(45.2, abs=EXACT)
    assert ev_raise(1.0, 140, 0.0, 340, 120, to_call=40) == pytest.approx(140, abs=EXACT)


def test_fold_equity_needed() -> None:
    # A pure bluff of 100 into 100 needs half folds.
    assert pot_odds.fold_equity_needed(100, 100) == pytest.approx(0.5, abs=EXACT)
    needed = pot_odds.fold_equity_needed(140, 120, 0.3, 340)
    assert ev_raise(needed, 140, 0.3, 340, 120, to_call=40) == pytest.approx(0, abs=EXACT)
    assert pot_odds.fold_equity_needed(100, 100, 0.8, 300) == 0.0


def test_rake_reduces_the_awarded_pot() -> None:
    rake = Rake(0.05, 3.0)
    assert ev_call(0.5, 140, 40, rake) == pytest.approx(0.5 * (180 - 3) - 40, abs=EXACT)
    # Uncontested pot: matched chips are 140 + 40 = 180, rake capped at 3.
    assert ev_raise(1.0, 140, 0.0, 340, 120, to_call=40, rake=rake) == pytest.approx(137)


def test_expected_shortfall_with_an_atom_at_the_quantile() -> None:
    # 2% lose 100, 10% lose 50, 88% win 10. The worst 5% is the 2% at -100 and 3% of the
    # -50 atom: ES = (0.02 * 100 + 0.03 * 50) / 0.05 = 70. Averaging the whole atom
    # would give 58.33.
    lottery = Lottery.of([10, -50, -100], [0.88, 0.10, 0.02])
    assert lottery.expected_shortfall(0.05) == pytest.approx(70.0, abs=EXACT)
    assert lottery.expected_shortfall(1.0) == pytest.approx(-lottery.mean, abs=EXACT)
    assert lottery.expected_shortfall(0.02) == pytest.approx(100.0, abs=EXACT)
    assert lottery.probability_of_loss_above(50) == pytest.approx(0.02)
    assert lottery.probability_of_loss_above(49) == pytest.approx(0.12)
    mean = 0.88 * 10 - 5 - 2
    assert lottery.mean == pytest.approx(mean)
    assert lottery.sd == pytest.approx(math.sqrt(88 + 250 + 200 - mean**2))


def test_lottery_merges_and_validates() -> None:
    mixed = Lottery.mixture([Lottery.certain(1), Lottery.of([1, 2], [0.5, 0.5])], [0.5, 0.5])
    assert mixed.values.tolist() == [1, 2]
    assert mixed.probabilities.tolist() == [0.75, 0.25]
    with pytest.raises(ValueError, match="sum to 1"):
        Lottery.of([1.0], [0.5])


def test_log_certainty_equivalent_by_hand() -> None:
    # Wealth ends at 50 or 150 with equal probability: CE wealth = sqrt(7500).
    log = Utility(1.0, 100.0)
    value = log.value_of(Lottery.of([-50, 50], [0.5, 0.5]))
    assert value == pytest.approx(math.sqrt(7500) - 100, abs=EXACT)


@pytest.mark.parametrize("gamma", [0.0, 0.5, 1.0, 2.0, 5.0])
def test_crra_certainty_equivalent(gamma: float) -> None:
    utility = Utility(gamma, 500.0)
    assert utility.value_of(Lottery.certain(25)) == pytest.approx(25, abs=1e-8)
    lottery = Lottery.of([-100, 120], [0.5, 0.5])
    wealth = np.array([400.0, 620.0])
    if gamma == 1.0:
        expected = math.exp(float(np.mean(np.log(wealth)))) - 500
    else:
        expected = float(np.mean(wealth ** (1 - gamma))) ** (1 / (1 - gamma)) - 500
    assert utility.value_of(lottery) == pytest.approx(expected, abs=1e-8)
    assert utility.value_of(lottery) <= lottery.mean + 1e-9


def test_utility_rejects_ruinous_outcomes() -> None:
    with pytest.raises(ValueError, match="undefined"):
        Utility(1.0, 100.0).value_of(Lottery.of([-100, 100], [0.5, 0.5]))
    with pytest.raises(ValueError, match="wealth"):
        Utility(1.0, 0.0)


def test_scenario_matches_the_formulas() -> None:
    scenario = Scenario(100, 40, bluff=0.3, fold=0.4, called_equity=0.3, raise_to=120)
    assert scenario.lottery("call").mean == pytest.approx(ev_call(0.3, 140, 40), abs=EXACT)
    assert scenario.lottery("raise").mean == pytest.approx(
        ev_raise(0.4, 140, 0.3, 340, 120, to_call=40), abs=EXACT
    )
    result = evaluate(scenario)
    assert result.best == "raise"
    assert [r.ev for r in result.actions] == sorted((r.ev for r in result.actions), reverse=True)
    at_break_even = Scenario(100, 40, bluff=2 / 9)
    assert at_break_even.lottery("call").mean == pytest.approx(0, abs=EXACT)


@pytest.mark.parametrize("bluff", [0.2, 0.3, 0.45])
def test_indifference_boundary_equates_call_and_raise(bluff: float) -> None:
    scenario = Scenario(100, 40, called_equity=0.25, raise_to=120)
    fold = indifference_fold(scenario, bluff)
    assert fold is not None
    at = Scenario(100, 40, bluff=bluff, fold=fold, called_equity=0.25, raise_to=120)
    assert at.lottery("call").mean == pytest.approx(at.lottery("raise").mean, abs=EXACT)


def test_sensitivities_match_analytic_derivatives() -> None:
    scenario = Scenario(100, 40, bluff=0.3)
    bars = {b.name: b for b in sensitivities(scenario, "call")}
    assert bars["bluff"].derivative == pytest.approx(180, abs=1e-5)  # (1 - e_v)(P + 2B)
    assert bars["bet"].derivative == pytest.approx(2 * 0.3 - 1, abs=1e-5)
    assert bars["pot_before_bet"].derivative == pytest.approx(0.3, abs=1e-5)
    assert bars["fold"].swing == 0
    swings = [b.swing for b in sensitivities(scenario, "raise")]
    assert swings == sorted(swings, reverse=True)


def test_game_state_validation() -> None:
    hero = (50, 51)
    with pytest.raises(ValueError, match="exceed"):
        GameState(hero, parse_cards("Qs7s2d"), 40, 40, 100, 100)
    with pytest.raises(ValueError, match="duplicate"):
        GameState(hero, (50, 5, 9), 100, 0, 100, 100)

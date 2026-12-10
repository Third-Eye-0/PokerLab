"""Unit tests for the decision service."""

from dataclasses import replace

import pytest

from pokerlab.decision.ev import ev_call
from pokerlab.services.decision_service import (
    DecisionRequest,
    Scenario,
    analyze,
    indifference_curve,
    what_if,
)
from pokerlab.services.equity_service import EquityRequest, equity

RIVER = DecisionRequest(
    hand="AhJh", villain_range="99+, AJs+, KQs, 76s", board="Jd8h4c2sKd", pot=140, to_call=40
)


def test_analyze_ranks_actions_and_reports_break_even_values() -> None:
    result = analyze(RIVER)
    assert [a.ev for a in result.actions] == sorted((a.ev for a in result.actions), reverse=True)
    assert result.best == result.actions[0].action
    assert result.required_equity == pytest.approx(2 / 9)
    assert result.pot_odds == pytest.approx(3.5)
    assert result.call_delta == 180
    spot = EquityRequest(hand=RIVER.hand, ranges=(RIVER.villain_range,), board=RIVER.board)
    assert result.equity == pytest.approx(equity(spot).players[0].equity, abs=1e-12)
    call = next(a for a in result.actions if a.action == "call")
    assert call.ev == pytest.approx(ev_call(result.equity, 140, 40), abs=1e-9)
    fold = next(a for a in result.actions if a.action == "fold")
    assert (fold.ev, fold.sd, fold.shortfall) == (0, 0, 0)
    assert {s.name for s in result.swings} == {
        "fold_to_bet",
        "raise_vs_bet",
        "bluff_share",
        "bet_when_checked_to",
        "range_kept",
    }
    assert result.tree
    assert result.nodes > 3


def test_utility_changes_certainty_equivalents_not_expected_values() -> None:
    plain = analyze(replace(RIVER, with_sensitivities=False))
    cautious = analyze(replace(RIVER, gamma=2.0, bankroll=400.0, with_sensitivities=False))
    for action in cautious.actions:
        assert action.certainty_equivalent <= action.ev + 1e-9
    assert plain.swings == ()


def test_checked_to_spot_has_no_break_even_equity() -> None:
    result = analyze(replace(RIVER, pot=100, to_call=0, with_sensitivities=False))
    assert result.required_equity is None
    assert "check" in {a.action for a in result.actions}


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"board": ""}, "flop"),
        ({"hand": "Ah"}, "two cards"),
        ({"villain_range": "AhJh"}, "compatible"),
        ({"range_kept": 0.0}, "range_kept"),
    ],
)
def test_invalid_decisions(changes: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        analyze(replace(RIVER, **changes))  # type: ignore[arg-type]


def test_what_if_map_and_boundary() -> None:
    result = what_if(Scenario(), grid=11)
    assert result.required_equity == pytest.approx(2 / 9)
    assert result.best_map[0][-1] == "call"  # never folds, always bluffing
    assert result.best_map[-1][0] == "raise"  # always folds to a raise, never bluffs
    assert len(result.boundary) == len(indifference_curve(Scenario()))
    assert all(0 <= f <= 1 for _, f in result.boundary)


def test_reversal_under_utility_is_flagged() -> None:
    scenario = Scenario(100, 40, bluff=0.3, fold=0.3, called_equity=0.35, raise_to=200)
    cautious = what_if(scenario, gamma=1.0, bankroll=250.0, grid=3)
    assert (cautious.risk_neutral_best, cautious.evaluation.best) == ("raise", "call")
    assert what_if(scenario, grid=3).risk_neutral_best == "raise"
    plain = analyze(replace(RIVER, with_sensitivities=False))
    assert not plain.reversed_by_utility
    timid = analyze(replace(RIVER, gamma=8.0, bankroll=210.0, with_sensitivities=False))
    assert timid.risk_neutral_best == plain.best
    assert timid.reversed_by_utility == (timid.best != plain.best)


def test_solve_tree_agrees_with_analyze() -> None:
    from pokerlab.services import decision_service

    request = decision_service.DecisionRequest(
        hand="AhKh", villain_range="TT+, AQs+", board="Qh7h2c9d3s", pot=100,
        with_sensitivities=False,
    )  # fmt: skip
    tree = decision_service.solve_tree(request, depth=2)
    result = decision_service.analyze(request)
    assert tree.nodes == result.nodes
    assert tree.value == pytest.approx(max(a.certainty_equivalent for a in result.actions))
    assert {r.path for r in tree.rows} >= {a.action for a in result.actions}
    with pytest.raises(ValueError, match="depth"):
        decision_service.solve_tree(request, 0)
    with pytest.raises(ValueError, match="1,326"):
        decision_service.analyze(
            decision_service.DecisionRequest(
                hand="AhKh", villain_range="22+", board="Qh7h2c", pot=10, villain_weights=(1.0,)
            )
        )

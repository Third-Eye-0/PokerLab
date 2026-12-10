"""Unit tests for the range and opponent services."""

import numpy as np
import pytest

from pokerlab.services.opponent_service import STATS, population, profile
from pokerlab.services.range_service import RangeAction, presets, update_range


def total(grid: tuple[tuple[float, ...], ...]) -> float:
    return float(np.sum(grid))


def test_preset_and_updates() -> None:
    view = presets("utg")
    assert total(view.probability) == pytest.approx(1)
    assert view.live_combos == pytest.approx(0.15 * 1326, abs=12)
    assert view.labels[0][0] == "AA"
    steps = [RangeAction("raise"), RangeAction("bet", "Qs7s2d"), RangeAction("bet", "Qs7s2d4c")]
    views = update_range("BTN", steps, player="tight-passive", dead="AhKd")
    assert views[0].label == "prior"
    assert len(views) == 4
    for v in views:
        assert total(v.probability) == pytest.approx(1)
    # A passive player's aggression concentrates the range on strong hands.
    assert views[-1].effective_combos < views[0].effective_combos
    assert views[-1].probability[0][0] > views[0].probability[0][0]


@pytest.mark.parametrize(
    ("step", "message"),
    [
        (RangeAction("shove"), "unknown action"),
        (RangeAction("check", "", True), "impossible"),
        (RangeAction("bet", "Qs7s"), "board"),
    ],
)
def test_invalid_updates(step: RangeAction, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        update_range("BTN", [step])


def test_unknown_type() -> None:
    with pytest.raises(ValueError, match="player type"):
        update_range("BTN", [], player="maniac")


def test_profile() -> None:
    info = population(3, 8, 150)
    assert (info.players, len(info.styles)) == (8, 8)
    result = profile(2, 3, 8, 150)
    assert result.true_style == info.styles[2]
    assert [s.name for s in result.stats] == list(STATS)
    for stat in result.stats:
        assert 0 <= stat.low <= stat.mean <= stat.high <= 1
    assert sum(p for _, p in result.memberships) == pytest.approx(1)
    assert len(result.forecasts) == 4
    for forecast in result.forecasts:
        assert sum(p for _, p in forecast.probabilities) == pytest.approx(1)
        for (_, fitted), (_, truth) in zip(
            forecast.probabilities, forecast.true_probabilities, strict=True
        ):
            assert abs(fitted - truth) < 0.2
    with pytest.raises(ValueError, match="no player"):
        profile(99, 3, 8, 150)
    with pytest.raises(ValueError, match="players"):
        population(3, 2, 150)

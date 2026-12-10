"""Unit tests for the equity service."""

from dataclasses import replace

import pytest

from pokerlab.probability.intervals import wilson
from pokerlab.services.equity_service import (
    EXACT,
    METHODS,
    MIN_SAMPLES,
    EquityRequest,
    breakdown,
    compare_estimators,
    equity,
)


def test_flop_spot() -> None:
    result = equity(EquityRequest(hand="AsKs", ranges=("QhQd",), board="JsTs2h"))
    assert result.method == EXACT
    assert result.cases == 990
    hero, villain = result.players
    assert hero.equity + villain.equity == pytest.approx(1.0)
    assert hero.win + hero.tie + hero.loss == pytest.approx(1.0)
    assert hero.made_hand == "High card, Ace (KJT2)"
    assert villain.made_hand == "One pair, Queens"
    assert result.board == "J♠T♠2♥"


def test_preflop_range_has_no_made_hand_and_reports_ties() -> None:
    result = equity(EquityRequest(hand="AsKs", ranges=("AK",), board=""))
    assert result.players[1].combos == 9  # 3 aces x 3 kings left once As and Ks are dealt
    assert result.players[1].made_hand is None
    assert result.deals == 9  # AK combos using neither As nor Ks
    hero = result.players[0]
    assert hero.tie == pytest.approx(hero.tie_by_ways[0])
    assert hero.tie > hero.win > hero.loss  # AKs against AK mostly chops, ahead otherwise
    assert hero.equity == pytest.approx(hero.win + hero.tie / 2)


def test_multiway() -> None:
    result = equity(EquityRequest(hand="AhKd", ranges=("AcKs", "AdKh:0.5"), board="2c7s9h"))
    assert len(result.players) == 3
    assert sum(p.equity for p in result.players) == pytest.approx(1.0)
    assert len(result.players[0].tie_by_ways) == 2


def test_above_budget_falls_back_to_seeded_monte_carlo() -> None:
    spot = EquityRequest(hand="AsKs", ranges=("QQ+, JTs",), board="Qs7s2d", samples=40_000)
    exact = equity(spot)
    sampled = equity(replace(spot, budget=10))
    assert exact.exact
    assert exact.samples is None
    assert sampled.method == "Monte Carlo (conditional)"
    assert (sampled.samples, sampled.seed, sampled.cases) == (40_000, spot.seed, None)
    for truth, estimate in zip(exact.players, sampled.players, strict=True):
        assert estimate.se > 0
        assert abs(estimate.equity - truth.equity) <= 4 * estimate.se
        assert estimate.interval is not None
        assert estimate.interval == wilson(estimate.equity, 40_000)
    assert equity(replace(spot, budget=10)).players == sampled.players


def test_complete_board_falls_back_to_plain_monte_carlo() -> None:
    result = equity(
        EquityRequest(hand="AsKs", ranges=("random",), board="Qs7s2d3c4h", budget=1, samples=1000)
    )
    assert result.method == "Monte Carlo (plain)"


def test_large_multiway_spot_is_sampled_by_rejection() -> None:
    result = equity(EquityRequest(hand="AsAh", ranges=("random",) * 3, samples=20_000))
    assert not result.exact
    assert sum(p.equity for p in result.players) == pytest.approx(1.0)
    assert 0.55 < result.players[0].equity < 0.72  # aces three-handed against random hands


def test_sample_limit() -> None:
    with pytest.raises(ValueError, match="samples"):
        equity(EquityRequest(hand="AsKs", ranges=("random",), budget=1, samples=10**9))


def test_minimum_monte_carlo_sample() -> None:
    spot = EquityRequest(hand="AsKs", ranges=("random",), budget=1, samples=MIN_SAMPLES - 1)
    assert MIN_SAMPLES == 1000
    with pytest.raises(ValueError, match="between 1,000"):
        equity(spot)
    with pytest.raises(ValueError, match="between 1,000"):
        compare_estimators(spot, ("plain",), 999, 1)
    assert equity(replace(spot, samples=MIN_SAMPLES)).samples == 1000
    rows = {r.method: r for r in compare_estimators(spot, ("plain", "qmc"), 1000, 1).rows}
    assert rows["plain"].samples == 1000
    assert rows["qmc"].reason is not None  # 32 scrambles of 16 points would be only 512
    assert "512" in rows["qmc"].reason


def test_comparison_shows_wilson_intervals() -> None:
    spot = EquityRequest(hand="AsKs", ranges=("QQ+, JTs",), board="Qs7s2d")
    for row in compare_estimators(spot, ("plain", "control_variate", "qmc"), 4096, 2).rows:
        assert row.estimate is not None
        assert row.interval == wilson(row.estimate, 4096)


def test_compare_estimators() -> None:
    spot = EquityRequest(hand="AsKs", ranges=("QhQd",), board="Js7s2h")
    comparison = compare_estimators(spot, METHODS, 20_000, 3)
    assert comparison.exact == equity(spot).players[0].equity
    rows = {row.method: row for row in comparison.rows}
    assert set(rows) == set(METHODS)
    assert rows["importance"].reason is not None  # one deal: nothing to reweight
    for name in ("plain", "conditional", "stratified_neyman", "control_variate", "qmc"):
        row = rows[name]
        assert row.reason is None
        assert row.estimate is not None
        assert row.se is not None
        assert row.error is not None
        assert row.error == pytest.approx(row.estimate - comparison.exact)
        assert abs(row.error) <= 4 * row.se
        assert row.efficiency is None or row.efficiency > 0


@pytest.mark.parametrize("methods", [(), ("nope",)])
def test_compare_estimators_rejects_methods(methods: tuple[str, ...]) -> None:
    with pytest.raises(ValueError, match="choose methods"):
        compare_estimators(EquityRequest(hand="AsKs", ranges=("QQ",)), methods, 1000, 1)


def test_breakdown_on_flop() -> None:
    spot = EquityRequest(hand="AsKs", ranges=("QhQd",), board="JsTs2h")
    parts = breakdown(spot)
    hero = equity(spot).players[0].equity
    assert parts.combos is not None
    assert parts.combos.equity == pytest.approx((hero,))
    assert parts.streets is not None
    assert [name for name, _ in parts.streets] == ["Preflop", "Flop"]
    assert parts.streets[1][1] == pytest.approx(hero)
    assert parts.next_cards is not None
    assert len(parts.next_cards) == 45
    assert sum(p * e for _, p, e in parts.next_cards) == pytest.approx(hero)
    assert parts.outs is not None
    assert len(parts.outs.cards) == 16
    assert not parts.notes


def test_breakdown_explains_what_it_skips() -> None:
    parts = breakdown(EquityRequest(hand="AsKs", ranges=("QQ", "JJ"), budget=1))
    assert (parts.combos, parts.streets, parts.next_cards, parts.outs) == (None,) * 4
    assert len(parts.notes) == 3


@pytest.mark.parametrize(
    ("request_", "message"),
    [
        (EquityRequest(hand="As", ranges=("QQ",)), "exactly two"),
        (EquityRequest(hand="AsKs", ranges=()), "at least one"),
        (EquityRequest(hand="AsKs", ranges=("QQ",), board="As2c3d"), "hero's cards"),
        (EquityRequest(hand="AsKs", ranges=("nonsense",)), "invalid"),
    ],
)
def test_invalid_requests(request_: EquityRequest, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        equity(request_)


def test_combo_counts_exclude_cards_already_in_use() -> None:
    """Found in the end-to-end check: QQ+, AK, 76s, T9s on 7h 6c 2h with 9h8h has 39 possible
    combos (18 pairs, 16 AK, 7s6s and 7d6d, three T9s), not the 42 of the range alone."""
    result = equity(EquityRequest(hand="9h8h", ranges=("QQ+, AK, 76s, T9s",), board="7h 6c 2h"))
    assert [p.combos for p in result.players] == [1, 39]
    result = equity(EquityRequest(hand="AhAd", ranges=("KK, 77, AKs",), board="Kc 7d 2s"))
    assert [p.combos for p in result.players] == [1, 7]

"""Exact enumeration against brute force and published tables."""

import itertools
import math

import numpy as np
import pytest

from pokerlab.core.card import COMBOS
from pokerlab.core.notation import parse_cards, parse_range
from pokerlab.probability import enumeration
from pokerlab.probability.enumeration import (
    EnumerationResult,
    EnumerationTooLargeError,
    FloatArray,
    enumerate_equity,
    hand_weights,
)
from tests.support.reference_evaluator import score


def hand(text: str) -> FloatArray:
    return hand_weights(parse_cards(text))


def brute_force(
    ranges: list[FloatArray], board: tuple[int, ...], dead: tuple[int, ...] = ()
) -> FloatArray:
    """Per-player ``(win, tie, equity)`` using only itertools and the reference evaluator."""
    players = len(ranges)
    options = [[(tuple(map(int, COMBOS[i])), w[i]) for i in np.flatnonzero(w)] for w in ranges]
    totals = np.zeros((3, players))
    weight_sum = 0.0
    for assignment in itertools.product(*options):
        used = [*board, *dead, *(c for combo, _ in assignment for c in combo)]
        if len(set(used)) != len(used):
            continue
        weight = math.prod(w for _, w in assignment)
        deck = [c for c in range(52) if c not in used]
        outcome = np.zeros((3, players))
        runouts = 0
        for extra in itertools.combinations(deck, 5 - len(board)):
            keys = [score((*combo, *board, *extra)) for combo, _ in assignment]
            winners = [p for p, key in enumerate(keys) if key == max(keys)]
            for p in winners:
                outcome[0 if len(winners) == 1 else 1, p] += 1
                outcome[2, p] += 1 / len(winners)
            runouts += 1
        totals += weight * outcome / runouts
        weight_sum += weight
    result: FloatArray = totals / weight_sum
    return result


def assert_matches(result: EnumerationResult, truth: FloatArray) -> None:
    np.testing.assert_allclose(result.win, truth[0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(result.tie, truth[1], rtol=0, atol=1e-12)
    np.testing.assert_allclose(result.equity, truth[2], rtol=0, atol=1e-12)
    np.testing.assert_allclose(result.win + result.tie + result.loss, 1.0, atol=1e-12)
    assert result.equity.sum() == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize(
    ("players", "board", "dead"),
    [
        (["AsKs", "QhQd"], "Js Ts 2h", ""),
        (["AsKs", "QhQd", "7c6c"], "Qc5c4d", ""),
        (["AhKd", "AcKs", "AdKh"], "2c7s9h", ""),
        (["AhKd", "2c2d"], "AsKhQd", "AcKs"),
    ],
)
def test_flop_hands_match_brute_force(players: list[str], board: str, dead: str) -> None:
    ranges = [hand(p) for p in players]
    cards, removed = parse_cards(board), parse_cards(dead)
    assert_matches(enumerate_equity(ranges, cards, removed), brute_force(ranges, cards, removed))


@pytest.mark.parametrize("reduce_suits", [True, False])
def test_weighted_ranges_with_blockers_match_brute_force(reduce_suits: bool) -> None:
    ranges = [parse_range("AA:0.25, KQs, 76s:0.5"), parse_range("AK, QQ:0.75")]
    board = parse_cards("AsKs7d2c")
    result = enumerate_equity(ranges, board, reduce_suits=reduce_suits)
    assert result.tallies is None
    assert_matches(result, brute_force(ranges, board))


def test_hand_against_range_renormalises_after_card_removal() -> None:
    ranges = [hand("AsAh"), parse_range("AA, KK")]
    board = parse_cards("AdKc2h3s")
    result = enumerate_equity(ranges, board)
    # Every AA combo is blocked (As, Ah, Ad are used); KsKh, KsKd and KhKd remain.
    assert result.deals == 3
    assert_matches(result, brute_force(ranges, board))


def test_three_player_ranges_match_brute_force() -> None:
    ranges = [parse_range("AKs"), parse_range("QQ"), parse_range("JTs, 99")]
    board = parse_cards("Qd9h3c2s")
    assert_matches(enumerate_equity(ranges, board), brute_force(ranges, board))


@pytest.mark.parametrize(
    ("villain", "board", "cases"),
    [
        # With both hands known only 45 cards are unseen: C(45,2) = 990, not C(47,2) = 1,081.
        ("QhQd", "Js Ts 2h", 990),
        ("QhQd", "", 1_712_304),
        ("random", "Js Ts 2h", 1_070_190),
    ],
)
def test_case_counts(villain: str, board: str, cases: int) -> None:
    result = enumerate_equity([hand("AsKs"), parse_range(villain)], parse_cards(board))
    assert result.cases == cases
    assert result.tallies is not None
    wins, shared = int(result.tallies[0, 1]), int(result.tallies[0, 2])
    assert wins + shared + int(result.tallies[1, 1]) == cases


def test_flop_against_random_hand_structure() -> None:
    result = enumerate_equity([hand("AsKs"), parse_range("random")], parse_cards("JsTs2h"))
    assert result.deals == math.comb(47, 2) == 1_081
    assert result.runouts_per_deal == math.comb(45, 2) == 990


# Specific-suit heads-up preflop percentages (first hand wins, second wins, tie), rounded to
# two decimals, from exhaustive enumeration of all 1,712,304 boards as published at
# https://www.deucescracked.com/blog/preflop-poker-equity-matchups-exact-data
# (read 2026-12-05).
PUBLISHED = [
    ("AhAs", "KdKc", 81.06, 18.55, 0.38),
    ("AhAs", "KhKs", 82.36, 17.09, 0.54),
    ("QhQs", "JdJc", 81.10, 18.54, 0.36),
    ("AhAs", "AdKd", 87.23, 11.51, 1.26),
    ("AhAs", "AdKc", 91.95, 6.80, 1.25),
    ("KhKs", "AdKc", 69.61, 29.60, 0.79),
    ("AhKc", "AdQc", 72.35, 22.97, 4.68),
    ("AhKh", "AdQd", 69.16, 26.61, 4.23),
    ("AhKc", "KdQc", 74.30, 24.53, 1.17),
    ("QhQs", "AdKd", 53.59, 46.02, 0.39),
    ("QhQs", "AdKc", 56.99, 42.66, 0.34),
    ("8h8s", "AdKc", 55.42, 44.28, 0.30),
    ("ThTs", "AdQc", 57.20, 42.50, 0.30),
    ("2h2s", "AdKc", 52.75, 46.67, 0.58),
    ("2h2s", "AdKd", 49.60, 49.77, 0.63),
    ("KhQc", "2d2c", 48.38, 50.73, 0.90),
    ("AhAs", "7d2c", 87.24, 12.40, 0.36),
    ("AhAs", "7d6d", 76.81, 22.87, 0.32),
    ("9h8h", "AdAc", 22.47, 77.22, 0.30),
]


@pytest.mark.parametrize(("first", "second", "win", "lose", "tie"), PUBLISHED)
def test_published_preflop_matchups(
    first: str, second: str, win: float, lose: float, tie: float
) -> None:
    result = enumerate_equity([hand(first), hand(second)])
    got = 100 * np.array([result.win[0], result.win[1], result.tie[0]])
    # Within half a unit of the last published digit, tighter than the 0.01-point target.
    np.testing.assert_allclose(got, [win, lose, tie], rtol=0, atol=0.005 + 1e-9)


def test_swapping_players_swaps_results() -> None:
    a = enumerate_equity([hand("AsKd"), hand("7h7c")])
    b = enumerate_equity([hand("7h7c"), hand("AsKd")])
    np.testing.assert_array_equal(a.equity, b.equity[::-1])


def test_board_plays_three_ways() -> None:
    result = enumerate_equity([hand("2c3d"), hand("4h5d"), hand("7c8d")], parse_cards("AsKsQsJsTs"))
    np.testing.assert_allclose(result.equity, 1 / 3)
    np.testing.assert_allclose(result.tie_by_ways[:, 3], 1.0)
    np.testing.assert_allclose(result.tie_by_ways[:, 2], 0.0)
    assert result.cases == 1


def test_equity_formula_from_tie_breakdown() -> None:
    result = enumerate_equity([hand("AhKd"), hand("AcKs"), hand("AdKh")], parse_cards("2c7s9h"))
    rebuilt = result.win + result.tie_by_ways[:, 2:] @ (1 / np.arange(2, 4))
    np.testing.assert_allclose(rebuilt, result.equity)


@pytest.mark.parametrize(
    ("first", "second", "board"),
    [("QQ+, AKs", "JJ-88, AQ", "Ts9s2d"), ("AKs", "QQ", ""), ("random", "AsAh", "KdKc2h")],
)
def test_suit_reduction_is_exact(first: str, second: str, board: str) -> None:
    ranges = [parse_range(first), parse_range(second)]
    cards = parse_cards(board)
    reduced = enumerate_equity(ranges, cards)
    full = enumerate_equity(ranges, cards, reduce_suits=False)
    assert reduced.cases == full.cases
    assert reduced.evaluated_cases <= full.evaluated_cases == full.cases
    assert reduced.tallies is not None
    assert full.tallies is not None
    np.testing.assert_array_equal(reduced.tallies, full.tallies)
    np.testing.assert_allclose(reduced.equity, full.equity, rtol=0, atol=1e-12)


def test_weighted_preflop_suit_reduction_is_exact() -> None:
    ranges = [parse_range("AKs:0.3, 22"), parse_range("QQ:0.8, AKo:0.4")]
    reduced = enumerate_equity(ranges)
    full = enumerate_equity(ranges, reduce_suits=False)
    assert reduced.evaluated_cases < full.evaluated_cases
    np.testing.assert_allclose(reduced.equity, full.equity, rtol=0, atol=1e-12)


def test_batched_deals_give_identical_results(monkeypatch: pytest.MonkeyPatch) -> None:
    ranges = [parse_range("QQ+, AKs"), parse_range("JJ-88, AQ")]
    board = parse_cards("Ts9s2d")
    whole = enumerate_equity(ranges, board)
    monkeypatch.setattr(enumeration, "_DEAL_BATCH", 7)
    batched = enumerate_equity(ranges, board)
    assert whole.tallies is not None
    assert batched.tallies is not None
    np.testing.assert_array_equal(batched.tallies, whole.tallies)
    np.testing.assert_allclose(batched.equity, whole.equity, rtol=0, atol=1e-12)


def test_budget_is_enforced() -> None:
    with pytest.raises(EnumerationTooLargeError, match="budget"):
        enumerate_equity([hand("AsKs"), hand("QhQd")], max_cases=1000)


@pytest.mark.parametrize(
    ("ranges", "board", "dead", "message"),
    [
        (["AsKs"], "", "", "two players"),
        (["AsKs", "AsKd"], "", "", "conflict-free"),
        (["AsKs", "QQ"], "As2d3c", "", "no combo"),
        (["AsKs", "QQ"], "2d3c4h", "2d", "overlap"),
        (["AsKs", "QQ"], "2d3c4h5h6h7h", "", "at most five"),
    ],
)
def test_invalid_input(ranges: list[str], board: str, dead: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        enumerate_equity([parse_range(r) for r in ranges], parse_cards(board), parse_cards(dead))

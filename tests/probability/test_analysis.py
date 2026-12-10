"""Breakdowns of a spot against enumeration identities and hand counts."""

import itertools
import math

import numpy as np
import pytest

from pokerlab.core.evaluator import Category, category_counts
from pokerlab.core.notation import format_cards, parse_cards
from pokerlab.probability.analysis import (
    equity_by_opponent_combo,
    final_categories,
    find_outs,
    next_card_runout,
    street_equities,
)
from pokerlab.probability.enumeration import EnumerationTooLargeError
from tests.support.exact_moments import exact
from tests.support.reference_evaluator import score as reference_score
from tests.support.spots import spot


def test_combo_equities_average_to_the_range_equity() -> None:
    case = spot(("AsKs", "QQ+, JTs:0.5, 87s"), "Qs7s2d")
    per = equity_by_opponent_combo(parse_cards("AsKs"), case.ranges[1], case.board)
    assert per.probabilities.sum() == pytest.approx(1)
    assert float(per.probabilities @ per.equity) == pytest.approx(float(exact(case).equity[0]))
    one = per.combos[0]
    single = exact(spot(("AsKs", format_cards(one.tolist())), "Qs7s2d"))
    assert per.equity[0] == pytest.approx(float(single.equity[0]))
    with pytest.raises(EnumerationTooLargeError):
        equity_by_opponent_combo(parse_cards("AsKs"), case.ranges[1], case.board, max_cases=5)


@pytest.mark.parametrize("board", ["Qs7s2d", "Qs7s2d3h"])
def test_next_card_equities_satisfy_the_tower_property(board: str) -> None:
    case = spot(("AsKs", "QQ+, JTs:0.5, 87s"), board)
    runout = next_card_runout(case)
    assert sum(n.probability for n in runout) == pytest.approx(1)
    average = sum(n.probability * n.equity for n in runout)
    np.testing.assert_allclose(average, exact(case).equity, rtol=0, atol=1e-12)


def test_street_equities() -> None:
    case = spot(("AhKd", "QcQs"), "2c7d9hKs")
    streets = street_equities(case)
    assert [name for name, _ in streets] == ["Preflop", "Flop", "Turn"]
    assert streets[0][1][0] == pytest.approx(float(exact(spot(("AhKd", "QcQs"))).equity[0]))
    assert streets[-1][1][0] == pytest.approx(float(exact(case).equity[0]))


def test_outs_of_a_combination_draw() -> None:
    # AsKs against queens on JsTs2h. Counted by hand: 9 spades (Qs included), the other
    # unseen queen Qc (straight), three aces and three kings: 16 outs of 45 cards.
    found = find_outs([parse_cards("AsKs"), parse_cards("QhQd")], parse_cards("JsTs2h"))
    assert not found.ahead
    assert found.unseen == 45
    expected = parse_cards("2s3s4s5s6s7s8s9sQs Qc AhAdAc KhKdKc")
    assert sorted(o.card for o in found.outs) == sorted(expected)
    assert not any(o.ties for o in found.outs)


def test_no_outs_when_already_ahead_and_tie_outs() -> None:
    assert find_outs([parse_cards("QhQd"), parse_cards("AsKs")], parse_cards("Js7s2h")).ahead
    # A3 is out-kicked by A4 on AKK2. A four to queen on board gives both the same kicker
    # (3 unseen fours + 32 cards from five to queen), and so do the last two kings and the
    # last ace: 38 chopping cards of 44, none of them winning.
    found = find_outs([parse_cards("Ah3d"), parse_cards("Ac4s")], parse_cards("AsKdKh2c"))
    assert not found.tied
    assert found.unseen == 44
    assert len(found.outs) == 38
    assert {o.card // 4 for o in found.outs} == set(range(2, 13))
    assert all(o.ties for o in found.outs)


@pytest.mark.parametrize("board", ["Js7s", "Js7s2h3d4c"])
def test_outs_need_a_flop_or_turn(board: str) -> None:
    with pytest.raises(ValueError, match="flop or turn"):
        find_outs([parse_cards("AsKs"), parse_cards("QhQd")], parse_cards(board))


@pytest.mark.parametrize(
    ("hero", "board", "dead"),
    [("AsKs", "JsTs2h", ""), ("7h7d", "2c8dJh", "As"), ("9c8c", "7c6d2h5s", "")],
)
def test_final_categories_match_brute_force(hero: str, board: str, dead: str) -> None:
    """Every runout scored by the independent reference evaluator."""
    h, b, d = parse_cards(hero), parse_cards(board), parse_cards(dead)
    unseen = [c for c in range(52) if c not in {*h, *b, *d}]
    counts = np.zeros(9)
    for extra in itertools.combinations(unseen, 5 - len(b)):
        counts[reference_score((*h, *b, *extra))[0]] += 1
    np.testing.assert_allclose(final_categories(h, b, d), counts / counts.sum(), atol=1e-15)


def test_final_categories_sum_to_the_seven_card_counts() -> None:
    """Before the flop. Each 7-card hand holds C(7, 2) = 21 two-card holdings, so summing the
    counts of all 1,326 holdings gives 21 times the 7-card category counts. Holdings of one
    starting class have equal distributions by suit symmetry, so one per class, weighted by
    the class size, suffices."""
    sizes: dict[tuple[int, int, bool], int] = {}
    first: dict[tuple[int, int, bool], tuple[int, int]] = {}
    for a, b in itertools.combinations(range(52), 2):
        key = (min(a // 4, b // 4), max(a // 4, b // 4), a % 4 == b % 4)
        sizes[key] = sizes.get(key, 0) + 1
        first.setdefault(key, (a, b))
    assert len(sizes) == 169
    total = np.zeros(9)
    for key, size in sizes.items():
        total += size * math.comb(50, 5) * final_categories(first[key])
    np.testing.assert_allclose(total, 21 * category_counts(7), rtol=1e-12)


def test_final_categories_on_the_river_is_the_made_hand() -> None:
    result = final_categories(parse_cards("AhAd"), parse_cards("AsKd7c7h2s"))
    assert result[Category.FULL_HOUSE] == 1.0


@pytest.mark.parametrize(
    ("hero", "board", "message"),
    [
        ((48, 48), (), "distinct"),
        ((48, 44), (48, 1, 2), "distinct"),
        ((48, 44), (1, 2), "0, 3, 4 or 5"),
        ((48,), (), "exactly two"),
        ((48, 52), (), "0..51"),
    ],
)
def test_final_categories_refuse_bad_cards(
    hero: tuple[int, ...], board: tuple[int, ...], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        final_categories(hero, board)

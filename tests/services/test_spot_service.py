"""The "Your hand" service against independent references and exact identities."""

import math

import pytest

from pokerlab.services import solver_service
from pokerlab.services import spot_service as spots
from pokerlab.services.spot_service import CUSTOM, HandSetup


def single(hand: str, villain: str, board: str = "", **more: object) -> HandSetup:
    """Hero against one opponent holding the range ``villain``."""
    return HandSetup(hand, board, holding=CUSTOM, custom_range=villain, **more)  # type: ignore[arg-type]


def test_chances_match_a_hand_count() -> None:
    """AsKs v QhQd on JsTs2h: 555 of the 990 runouts win (counted independently in the
    end-to-end check of the Hand Analyzer)."""
    found = spots.chances(single("AsKs", "QhQd", "JsTs2h"))
    assert found.exact
    assert found.se is None
    assert found.equity == pytest.approx(555 / 990, abs=1e-12)
    assert found.win + found.tie + found.lose == pytest.approx(1)
    assert found.made_hand == "High card, Ace (KJT2)"
    assert found.starting_hand == "AKs"


def test_sampled_chances_report_a_standard_error() -> None:
    found = spots.chances(HandSetup("7h7d", opponents=4))
    assert not found.exact
    assert found.se is not None
    assert 0 < found.se < 0.01
    assert found.made_hand is None


@pytest.mark.parametrize(
    ("hand", "name"), [("AsKs", "AKs"), ("7cAh", "A7o"), ("KdKs", "KK"), ("4h5h", "54s")]
)
def test_starting_hand_names(hand: str, name: str) -> None:
    assert spots.starting_hand(hand) == name


def test_top_share_counts_stronger_hands() -> None:
    """Against one random hand only the six AA combos are at least as strong as AA, and AKs
    is beaten only by the pairs from 88 up: (7 x 6 + 4) / 1,326."""
    assert spots.top_share("AsAh") == pytest.approx(6 / 1326)
    assert spots.top_share("AsKs") == pytest.approx(46 / 1326)


def test_final_hand_is_a_distribution_with_the_flush_count() -> None:
    """AsKs on JsTs2h holds four spades: a flush or better needs one of the 9 spades left
    in two cards from 47, probability 1 - C(38, 2) / C(47, 2)."""
    found = spots.final_hand(single("AsKs", "QhQd", "JsTs2h"))
    assert sum(f.probability for f in found) == pytest.approx(1)
    assert found[0].at_least == pytest.approx(1)
    flush = next(f for f in found if f.name == "Flush")
    assert flush.at_least == pytest.approx(1 - math.comb(38, 2) / math.comb(47, 2))


def test_next_cards_average_to_the_equity_now() -> None:
    """Equity is a martingale over the deal: the average over next cards is today's value."""
    found = spots.next_cards(single("AsKs", "QQ+, JTs, 87s", "Qs7s2d"))
    assert found is not None
    assert found.street == "turn"
    assert len(found.cards) == 52 - 2 - 3
    assert sum(c.probability for c in found.cards) == pytest.approx(1)
    mean = sum(c.probability * c.equity for c in found.cards)
    assert mean == pytest.approx(found.equity_now, abs=1e-9)
    assert 0 <= found.better + found.worse <= 1


def test_next_cards_only_on_the_flop_and_turn() -> None:
    assert spots.next_cards(HandSetup("AsKs")) is None
    assert spots.next_cards(single("AsKs", "QhQd", "JsTs2h4c5d")) is None


def test_facing_bet_prices_the_call() -> None:
    """A single known hand cannot be narrowed, so the betting range changes nothing; the
    price and the EV follow the formulas in the docstring."""
    answer = spots.facing_bet(single("AsKs", "QhQd", "JsTs2h"), pot=100, bet=50)
    assert answer.required == pytest.approx(50 / 200)
    assert answer.equity == pytest.approx(555 / 990)
    assert answer.ev_call == pytest.approx(555 / 990 * 200 - 50)
    assert answer.equity_betting == pytest.approx(answer.equity)
    assert answer.hands == pytest.approx(1)


def test_a_bet_narrows_a_wide_range_towards_strong_hands() -> None:
    answer = spots.facing_bet(HandSetup("AsKs", "JsTs2h"), pot=100, bet=75)
    assert answer.equity_betting is not None
    assert answer.hands_betting is not None
    assert answer.equity_betting < answer.equity
    assert answer.hands_betting < answer.hands


def test_facing_bet_with_several_opponents_has_no_betting_range() -> None:
    answer = spots.facing_bet(HandSetup("AsKs", "JsTs2h", opponents=2), pot=100, bet=50)
    assert answer.equity_betting is None
    assert answer.ev_call_betting is None


def test_more_opponents_lower_the_equity() -> None:
    found = spots.by_opponents(HandSetup("AsKs", "JsTs2h"), (1, 2, 4))
    assert [f.opponents for f in found] == [1, 2, 4]
    assert found[0].equity > found[1].equity > found[2].equity
    assert found[0].se is None  # heads-up on the flop is enumerated


def test_short_stack_reads_the_equilibrium_chart() -> None:
    chart = solver_service.push_fold(8)
    found = spots.short_stack("Ah7c", 8)
    row = next(i for i, r in enumerate(chart.labels) if "A7o" in r)
    column = chart.labels[row].index("A7o")
    assert found.starting_hand == "A7o"
    assert found.push == chart.push[row][column]
    assert found.call == chart.call[row][column]


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: HandSetup("As"), "exactly two cards"),
        (lambda: HandSetup("AsKs", "Js"), "0, 3, 4 or 5"),
        (lambda: HandSetup("AsKs", opponents=0), "between 1 and 8"),
        (lambda: HandSetup("AsKs", holding="nonsense"), "unknown holding"),
        (lambda: HandSetup("AsKs", holding=CUSTOM), "enter the opponents' range"),
        (lambda: HandSetup("AsKs", style="nonsense"), "unknown style"),
        (lambda: spots.facing_bet(HandSetup("AsKs"), 0, 5), "must be positive"),
        (lambda: spots.short_stack("AsKs", 40), "1 to 30"),
    ],
)
def test_bad_input_is_refused(make: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        make()  # type: ignore[operator]


def test_opponent_counts_stop_where_the_range_runs_out() -> None:
    """With AsKs on JsTs2h, QQ+ and AK leave 3 aces, 3 kings and 4 queens: ten cards, so at
    most five such hands can be dealt at once."""
    found = spots.by_opponents(single("AsKs", "QQ+, AK", "JsTs2h"))
    assert [f.opponents for f in found] == [1, 2, 3, 4, 5]

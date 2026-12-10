"""Strength against a uniform hand, checked against exact enumeration."""

import numpy as np
import pytest

from pokerlab.core.card import COMBOS, combo_index
from pokerlab.core.notation import parse_cards
from pokerlab.probability.enumeration import enumerate_equity, hand_weights
from pokerlab.probability.strength import preflop_equity, uniform_equity


@pytest.mark.parametrize("board", ["Qs7s2d", "Ah7d7c2s", "Ks9h4d4c2s", "AsKsQsJsTs"])
def test_matches_enumeration_against_a_random_hand(board: str) -> None:
    cards = parse_cards(board)
    strength = uniform_equity(cards)
    live = np.flatnonzero(~np.isnan(strength))
    left = 52 - len(cards)
    assert live.size == left * (left - 1) // 2
    for index in np.random.default_rng(3).choice(live, 6, replace=False):
        hand = (int(COMBOS[index, 0]), int(COMBOS[index, 1]))
        exact = enumerate_equity([hand_weights(hand), np.ones(1326)], cards)
        assert strength[index] == pytest.approx(exact.equity[0], abs=1e-12)


def test_dead_cards_and_nuts() -> None:
    board = parse_cards("AsKsQs2d3c")
    strength = uniform_equity(board, parse_cards("2h"))
    assert strength[combo_index(*parse_cards("JsTs"))] == 1.0
    assert np.isnan(strength[combo_index(*parse_cards("2h4h"))])


def test_rejects_two_card_board() -> None:
    with pytest.raises(ValueError, match="board"):
        uniform_equity(parse_cards("AsKs"))


def test_preflop_values_match_enumeration() -> None:
    strength = preflop_equity()
    assert not np.isnan(strength).any()
    for text in ("AsAh", "7d2c"):
        hand = parse_cards(text)
        exact = enumerate_equity([hand_weights(hand), np.ones(1326)])
        assert strength[combo_index(*hand)] == pytest.approx(exact.equity[0], abs=1e-12)
    # By symmetry the average over all combos is one half.
    assert strength.mean() == pytest.approx(0.5, abs=1e-12)

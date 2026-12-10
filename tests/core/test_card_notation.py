"""Card, mask, combo and notation tests."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from pokerlab.core.card import (
    COMBOS,
    cards_to_mask,
    combo_index,
    make_card,
    mask_to_cards,
    rank_of,
    suit_of,
)
from pokerlab.core.notation import format_card, format_cards, parse_card, parse_cards, parse_range

card_sets = st.sets(st.integers(0, 51), max_size=52)


@given(st.integers(0, 51), st.booleans())
def test_card_round_trips(card: int, symbols: bool) -> None:
    assert parse_card(format_card(card, symbols=symbols)) == card
    assert make_card(rank_of(card), suit_of(card)) == card


@given(card_sets)
def test_mask_round_trip(cards: set[int]) -> None:
    mask = cards_to_mask(cards)
    assert mask.bit_count() == len(cards)
    assert mask_to_cards(mask) == tuple(sorted(cards))


def test_rank_and_suit_convention() -> None:
    assert parse_card("2c") == 0
    assert parse_card("As") == 51
    assert rank_of(parse_card("As")) == 12
    assert format_cards(parse_cards("as kh, TD")) == "AsKhTd"


def test_combo_index_is_a_bijection() -> None:
    assert COMBOS.shape == (1326, 2)
    assert [combo_index(int(a), int(b)) for a, b in COMBOS] == list(range(1326))
    assert combo_index(51, 0) == combo_index(0, 51)


@pytest.mark.parametrize("bad", ["", "A", "1s", "Ax", "10s"])
def test_bad_card_rejected(bad: str) -> None:
    with pytest.raises(ValueError, match="invalid card"):
        parse_card(bad)


@pytest.mark.parametrize("bad", ["AsA", "AsAs"])
def test_bad_card_run_rejected(bad: str) -> None:
    with pytest.raises(ValueError, match=r"card"):
        parse_cards(bad)


@pytest.mark.parametrize(
    ("text", "count"),
    [
        ("AsKs", 1),
        ("QQ", 6),
        ("AKs", 4),
        ("AKo", 12),
        ("AK", 16),
        ("KAs", 4),
        ("TT+", 30),
        ("A2s+", 48),
        ("KTo+", 36),
        ("22-55", 24),
        ("55-22", 24),
        ("A2s-A5s", 16),
        ("QQ+, AKs", 22),
        ("AA, AsAh", 6),
        ("random", 1326),
    ],
)
def test_range_combo_counts(text: str, count: int) -> None:
    assert np.count_nonzero(parse_range(text)) == count


def test_range_weights() -> None:
    weights = parse_range("AA:0.5, KK")
    assert weights.sum() == pytest.approx(9.0)
    assert weights[combo_index(*parse_cards("AsAh"))] == 0.5


def test_suited_and_offsuit_partition_a_class() -> None:
    np.testing.assert_array_equal(parse_range("AKs") + parse_range("AKo"), parse_range("AK"))


@pytest.mark.parametrize(
    "bad", ["", "AAs", "AK:0", "AK:2", "AK:x", "A2s-K5s", "22-A5s", "AKs-AQo", "AsKsQs",
            "AA:0.5, AsAh", "ZZ"],
)  # fmt: skip
def test_bad_ranges_rejected(bad: str) -> None:
    with pytest.raises(ValueError, match=r"."):
        parse_range(bad)


def test_duplicate_card_is_named_in_the_error() -> None:
    """The message names the card ("As"), not its internal index."""
    with pytest.raises(ValueError, match="duplicate card As"):
        cards_to_mask([51, 51])

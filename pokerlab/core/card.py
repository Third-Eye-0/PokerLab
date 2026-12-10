"""Card, mask and two-card combo representation.

A card is an integer ``c`` in 0..51 with ``rank = c // 4`` (0 = deuce, 12 = ace) and
``suit = c % 4``. A set of cards is also a 52-bit mask with bit ``c`` set.

Two-card combos have a canonical index in 0..1325: for cards ``lo < hi``,
``index = hi * (hi - 1) / 2 + lo`` (colexicographic order). Range weight vectors are
indexed this way.
"""

from collections.abc import Iterable
from typing import Final

import numpy as np
import numpy.typing as npt

NUM_CARDS: Final = 52
NUM_RANKS: Final = 13
NUM_SUITS: Final = 4
NUM_COMBOS: Final = 1326
FULL_DECK_MASK: Final = (1 << NUM_CARDS) - 1


def check_card(card: int) -> int:
    """Return ``card`` unchanged, raising ``ValueError`` if it is not in 0..51."""
    if not 0 <= card < NUM_CARDS:
        raise ValueError(f"card must be in 0..51, got {card}")
    return card


def make_card(rank: int, suit: int) -> int:
    """Return the card with the given rank (0..12) and suit (0..3)."""
    if not (0 <= rank < NUM_RANKS and 0 <= suit < NUM_SUITS):
        raise ValueError(f"invalid rank/suit: {rank}, {suit}")
    return rank * NUM_SUITS + suit


def rank_of(card: int) -> int:
    """Rank 0 (deuce) .. 12 (ace)."""
    return check_card(card) // NUM_SUITS


def suit_of(card: int) -> int:
    """Suit 0..3."""
    return check_card(card) % NUM_SUITS


def cards_to_mask(cards: Iterable[int]) -> int:
    """Return the 52-bit mask of distinct cards; duplicates raise ``ValueError``."""
    mask = 0
    for card in cards:
        bit = 1 << check_card(card)
        if mask & bit:
            name = "23456789TJQKA"[card // NUM_SUITS] + "cdhs"[card % NUM_SUITS]
            raise ValueError(f"duplicate card {name}")
        mask |= bit
    return mask


def mask_to_cards(mask: int) -> tuple[int, ...]:
    """Return the cards of a 52-bit mask in increasing order."""
    if not 0 <= mask <= FULL_DECK_MASK:
        raise ValueError("mask must be a 52-bit non-negative integer")
    return tuple(c for c in range(NUM_CARDS) if mask >> c & 1)


def remaining_cards(dead_mask: int) -> npt.NDArray[np.int64]:
    """Return, in increasing order, the cards not present in ``dead_mask``."""
    return np.array(mask_to_cards(FULL_DECK_MASK & ~dead_mask), dtype=np.int64)


def combo_index(first: int, second: int) -> int:
    """Canonical index of the unordered pair of distinct cards (see module docstring)."""
    lo, hi = sorted((check_card(first), check_card(second)))
    if lo == hi:
        raise ValueError("a combo needs two distinct cards")
    return hi * (hi - 1) // 2 + lo


def _build_combos() -> npt.NDArray[np.int64]:
    combos = np.array([(lo, hi) for hi in range(NUM_CARDS) for lo in range(hi)], dtype=np.int64)
    combos.setflags(write=False)
    return combos


COMBOS: Final[npt.NDArray[np.int64]] = _build_combos()
"""Read-only array of shape (1326, 2); row ``i`` holds the cards ``(lo, hi)`` of combo ``i``."""

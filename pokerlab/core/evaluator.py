"""Five- to seven-card hand evaluator.

Strength encoding
-----------------
A hand's strength is one integer: higher wins, equal means a split. Bits 20-23 hold the
:class:`Category`; below them the ranks that decide ties are packed as 4-bit nibbles from
bit 16 downwards in order of significance, unused nibbles being zero:

==================  =============================
category            nibbles
==================  =============================
straight (flush)    top card (the five in a wheel)
four of a kind      quad rank, kicker
full house          trips rank, pair rank
flush, high card    five ranks
three of a kind     trips rank, two kickers
two pair            high pair, low pair, kicker
one pair            pair rank, three kickers
==================  =============================

Method
------
Cards are accumulated into four suit masks (13 bits each) and a rank histogram held in
thermometer form: ``m_k`` is the mask of ranks held at least ``k`` times. Straights and
kickers come from the lookup tables in :mod:`pokerlab.core.tables`.

With at most seven cards a flush cannot coexist with quads or a full house, which fixes
the order of the tests in :func:`_strength`.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import Final

import numpy as np
import numpy.typing as npt

from pokerlab.core.card import cards_to_mask
from pokerlab.core.jit import compiled, compiled_parallel, prange
from pokerlab.core.notation import RANK_CHARS
from pokerlab.core.tables import POPCOUNT, STRAIGHT_HIGH, TOP_RANKS, WHEEL_HIGH


class Category(IntEnum):
    """Hand categories, weakest first. A royal flush is the highest straight flush."""

    HIGH_CARD = 0
    ONE_PAIR = 1
    TWO_PAIR = 2
    THREE_OF_A_KIND = 3
    STRAIGHT = 4
    FLUSH = 5
    FULL_HOUSE = 6
    FOUR_OF_A_KIND = 7
    STRAIGHT_FLUSH = 8


NUM_CATEGORIES: Final = len(Category)
CATEGORY_SHIFT: Final = 20

State = tuple[int, int, int, int, int, int, int, int]
"""``(suit0, suit1, suit2, suit3, m1, m2, m3, m4)`` accumulated rank masks."""

EMPTY_STATE: Final[State] = (0, 0, 0, 0, 0, 0, 0, 0)


@compiled
def add_card(state: State, card: int) -> State:
    """Return the state with ``card`` (0..51, not already present) added."""
    s0, s1, s2, s3, m1, m2, m3, m4 = state
    bit = 1 << (card >> 2)
    suit = card & 3
    if suit == 0:
        s0 |= bit
    elif suit == 1:
        s1 |= bit
    elif suit == 2:
        s2 |= bit
    else:
        s3 |= bit
    m4 |= m3 & bit
    m3 |= m2 & bit
    m2 |= m1 & bit
    m1 |= bit
    return s0, s1, s2, s3, m1, m2, m3, m4


@compiled
def _highest(mask: int) -> int:
    """Highest rank in a non-empty rank mask."""
    return int(TOP_RANKS[mask]) >> 16


@compiled
def strength_of_state(state: State) -> int:
    """Strength of the best five-card hand among 5..7 accumulated cards."""
    s0, s1, s2, s3, m1, m2, m3, m4 = state
    flush = 0
    if POPCOUNT[s0] >= 5:
        flush = s0
    elif POPCOUNT[s1] >= 5:
        flush = s1
    elif POPCOUNT[s2] >= 5:
        flush = s2
    elif POPCOUNT[s3] >= 5:
        flush = s3
    if flush and STRAIGHT_HIGH[flush] >= 0:
        return (8 << 20) | (int(STRAIGHT_HIGH[flush]) << 16)
    if m4:
        quad = _highest(m4)
        return (7 << 20) | (quad << 16) | (_highest(m1 & ~(1 << quad)) << 12)
    if m3:
        trips = _highest(m3)
        pairs = m2 & ~(1 << trips)
        if pairs:
            return (6 << 20) | (trips << 16) | (_highest(pairs) << 12)
    if flush:
        return (5 << 20) | int(TOP_RANKS[flush])
    if STRAIGHT_HIGH[m1] >= 0:
        return (4 << 20) | (int(STRAIGHT_HIGH[m1]) << 16)
    if m3:
        trips = _highest(m3)
        kickers = int(TOP_RANKS[m1 & ~(1 << trips)]) >> 12
        return (3 << 20) | (trips << 16) | (kickers << 8)
    if m2:
        high = _highest(m2)
        others = m2 & ~(1 << high)
        if others:
            low = _highest(others)
            kicker = _highest(m1 & ~(1 << high) & ~(1 << low))
            return (2 << 20) | (high << 16) | (low << 12) | (kicker << 8)
        kickers = int(TOP_RANKS[m1 & ~(1 << high)]) >> 8
        return (1 << 20) | (high << 16) | (kickers << 4)
    return int(TOP_RANKS[m1])


@compiled_parallel
def _evaluate_rows(hands: npt.NDArray[np.int64], out: npt.NDArray[np.int64]) -> None:
    """Evaluate each row, writing -1 for a row with an invalid or repeated card."""
    for i in prange(hands.shape[0]):
        state = (0, 0, 0, 0, 0, 0, 0, 0)
        seen = 0
        valid = True
        for j in range(hands.shape[1]):
            card = hands[i, j]
            # Checked before any table lookup: compiled code does not bounds-check.
            if card < 0 or card >= 52 or (seen >> card) & 1:
                valid = False
                break
            seen |= 1 << card
            state = add_card(state, card)
        out[i] = strength_of_state(state) if valid else -1


def evaluate(cards: Sequence[int]) -> int:
    """Strength of the best five-card hand among 5, 6 or 7 distinct cards."""
    if not 5 <= len(cards) <= 7:
        raise ValueError(f"need 5 to 7 cards, got {len(cards)}")
    cards_to_mask(cards)
    state = EMPTY_STATE
    for card in cards:
        state = add_card(state, card)
    return int(strength_of_state(state))


def evaluate_batch(hands: npt.ArrayLike) -> npt.NDArray[np.int64]:
    """Strengths of many hands given as an integer array of shape ``(n, 5..7)``."""
    array = np.ascontiguousarray(hands, dtype=np.int64)
    if array.ndim != 2 or not 5 <= array.shape[1] <= 7:
        raise ValueError(f"expected shape (n, 5..7), got {array.shape}")
    out = np.empty(array.shape[0], dtype=np.int64)
    _evaluate_rows(array, out)
    if np.any(out < 0):
        raise ValueError("a hand holds a card outside 0..51 or the same card twice")
    return out


def category_of(strength: int) -> Category:
    """Category encoded in a strength value."""
    return Category(strength >> CATEGORY_SHIFT)


# --- Exhaustive category counts -------------------------------------------------------


@compiled
def _count_from(state: State, first: int, left: int, counts: npt.NDArray[np.int64]) -> None:
    """Tally categories over all ways to add ``left`` (1..3) cards numbered >= ``first``."""
    for a in range(first, 52 - left + 1):
        state_a = add_card(state, a)
        if left == 1:
            counts[strength_of_state(state_a) >> 20] += 1
            continue
        for b in range(a + 1, 52 - left + 2):
            state_b = add_card(state_a, b)
            if left == 2:
                counts[strength_of_state(state_b) >> 20] += 1
                continue
            for c in range(b + 1, 52):
                counts[strength_of_state(add_card(state_b, c)) >> 20] += 1


@compiled
def _count_prefix(prefix: npt.NDArray[np.int64], size: int, counts: npt.NDArray[np.int64]) -> None:
    """Tally all ``size``-card hands whose two lowest cards are ``prefix``."""
    low, second = prefix[0], prefix[1]
    state = add_card(add_card((0, 0, 0, 0, 0, 0, 0, 0), low), second)
    if size == 5:
        _count_from(state, second + 1, 3, counts)
        return
    for c in range(second + 1, 52):
        state_c = add_card(state, c)
        if size == 6:
            _count_from(state_c, c + 1, 3, counts)
            continue
        for d in range(c + 1, 52):
            _count_from(add_card(state_c, d), d + 1, 3, counts)


@compiled_parallel
def _count_all(prefixes: npt.NDArray[np.int64], size: int, counts: npt.NDArray[np.int64]) -> None:
    for i in prange(prefixes.shape[0]):
        _count_prefix(prefixes[i], size, counts[i])


def category_counts(size: int) -> npt.NDArray[np.int64]:
    """Count the categories of every ``size``-card hand (``size`` is 5, 6 or 7).

    Hands are generated by nested loops and never materialised. Work is split by the two
    lowest cards; each unit writes its own row, so threads share no counters.
    Returns an array of length 9 indexed by :class:`Category`.
    """
    if size not in (5, 6, 7):
        raise ValueError("size must be 5, 6 or 7")
    prefixes = np.array([(a, b) for a in range(52) for b in range(a + 1, 52)], dtype=np.int64)
    counts = np.zeros((prefixes.shape[0], NUM_CATEGORIES), dtype=np.int64)
    _count_all(prefixes, size, counts)
    total: npt.NDArray[np.int64] = counts.sum(axis=0)
    return total


# --- Reporting for the user interface -------------------------------------------------


@dataclass(frozen=True)
class HandReport:
    """The evaluated hand: strength, category, best five cards and a description."""

    strength: int
    category: Category
    best_five: tuple[int, int, int, int, int]
    description: str


def describe_hand(cards: Sequence[int]) -> HandReport:
    """Evaluate 5..7 cards and recover the five cards that realise the strength.

    The best five are ordered by significance (e.g. trips before kickers; a wheel reads
    5-4-3-2-A). Where several suits would do, the choice is deterministic.
    """
    strength = evaluate(cards)
    category = category_of(strength)
    nibbles = [(strength >> shift) & 0xF for shift in (16, 12, 8, 4, 0)]
    pool = sorted(cards, reverse=True)
    if category in (Category.FLUSH, Category.STRAIGHT_FLUSH):
        suit = max(range(4), key=lambda s: sum(c % 4 == s for c in pool))
        pool = [c for c in pool if c % 4 == suit]
    five: list[int] = []
    for rank in _five_ranks(category, nibbles):
        card = next(c for c in pool if c // 4 == rank)
        pool.remove(card)
        five.append(card)
    return HandReport(
        strength,
        category,
        (five[0], five[1], five[2], five[3], five[4]),
        _description(category, nibbles),
    )


def _five_ranks(category: Category, nibbles: list[int]) -> list[int]:
    first, second, third, fourth, _ = nibbles
    match category:
        case Category.STRAIGHT | Category.STRAIGHT_FLUSH:
            if first == WHEEL_HIGH:
                return [3, 2, 1, 0, 12]
            return [first - i for i in range(5)]
        case Category.FOUR_OF_A_KIND:
            return [first] * 4 + [second]
        case Category.FULL_HOUSE:
            return [first] * 3 + [second] * 2
        case Category.THREE_OF_A_KIND:
            return [first] * 3 + [second, third]
        case Category.TWO_PAIR:
            return [first] * 2 + [second] * 2 + [third]
        case Category.ONE_PAIR:
            return [first] * 2 + [second, third, fourth]
        case _:
            return nibbles


_NAMES: Final = (
    "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten",
    "Jack", "Queen", "King", "Ace",
)  # fmt: skip


def _plural(rank: int) -> str:
    return "Sixes" if _NAMES[rank] == "Six" else _NAMES[rank] + "s"


def _description(category: Category, nibbles: list[int]) -> str:
    first, second = nibbles[0], nibbles[1]
    match category:
        case Category.STRAIGHT_FLUSH:
            return "Royal flush" if first == 12 else f"Straight flush, {_NAMES[first]} high"
        case Category.FOUR_OF_A_KIND:
            return f"Four of a kind, {_plural(first)}"
        case Category.FULL_HOUSE:
            return f"Full house, {_plural(first)} over {_plural(second)}"
        case Category.FLUSH:
            return f"Flush, {_NAMES[first]} high"
        case Category.STRAIGHT:
            return f"Straight, {_NAMES[first]} high"
        case Category.THREE_OF_A_KIND:
            return f"Three of a kind, {_plural(first)}"
        case Category.TWO_PAIR:
            return f"Two pair, {_plural(first)} and {_plural(second)}"
        case Category.ONE_PAIR:
            return f"One pair, {_plural(first)}"
        case _:
            kickers = "".join(RANK_CHARS[r] for r in nibbles[1:])
            return f"High card, {_NAMES[first]} ({kickers})"

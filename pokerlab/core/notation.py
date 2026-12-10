"""Standard card, hand and range notation.

Cards are a rank character from ``23456789TJQKA`` and a suit character from ``cdhs`` (or
the suit symbol). Range expressions are comma-separated tokens:

``AsKs``       one specific combo
``QQ``         all combos of a pair; ``AKs`` suited, ``AKo`` offsuit, ``AK`` both
``TT+``        TT and every higher pair
``A2s+``       A2s up to AKs (second rank raised until just below the first)
``22-55``      pairs from 22 to 55; ``A2s-A5s`` likewise for a fixed first rank
``random``     every combo
``AKs:0.5``    any token may carry a weight in (0, 1]
"""

import re
from collections.abc import Sequence
from typing import Final

import numpy as np
import numpy.typing as npt

from pokerlab.core.card import (
    COMBOS,
    NUM_COMBOS,
    cards_to_mask,
    combo_index,
    make_card,
    rank_of,
    suit_of,
)

RANK_CHARS: Final = "23456789TJQKA"
SUIT_CHARS: Final = "cdhs"
SUIT_SYMBOLS: Final = "♣♦♥♠"  # clubs, diamonds, hearts, spades

_CLASS = re.compile(r"^([2-9TJQKA])([2-9TJQKA])([so]?)$", re.IGNORECASE)


def format_card(card: int, *, symbols: bool = False) -> str:
    """Return e.g. ``"As"``, or ``"A♠"`` when ``symbols`` is true."""
    suits = SUIT_SYMBOLS if symbols else SUIT_CHARS
    return RANK_CHARS[rank_of(card)] + suits[suit_of(card)]


def format_cards(cards: Sequence[int], *, symbols: bool = False) -> str:
    """Concatenate the notation of several cards, e.g. ``"AsKs"``."""
    return "".join(format_card(c, symbols=symbols) for c in cards)


def parse_card(text: str) -> int:
    """Parse one card such as ``"As"``, ``"td"`` or ``"K♥"``."""
    if len(text) == 2:
        rank = RANK_CHARS.find(text[0].upper())
        suit = SUIT_CHARS.find(text[1].lower())
        if suit < 0:
            suit = SUIT_SYMBOLS.find(text[1])
        if rank >= 0 and suit >= 0:
            return make_card(rank, suit)
    raise ValueError(f"invalid card: {text!r}")


def parse_cards(text: str) -> tuple[int, ...]:
    """Parse a run of cards such as ``"AsKs"`` or ``"Ah Kd, 2c"``; duplicates are rejected."""
    compact = re.sub(r"[\s,]+", "", text)
    if len(compact) % 2:
        raise ValueError(f"incomplete card in {text!r}")
    cards = tuple(parse_card(compact[i : i + 2]) for i in range(0, len(compact), 2))
    cards_to_mask(cards)
    return cards


def parse_range(text: str) -> npt.NDArray[np.float64]:
    """Parse a range expression into a weight vector over the 1,326 canonical combos.

    Weights are relative frequencies (dimensionless); they are not normalised. A combo
    named by two tokens must receive the same weight from both.
    """
    weights = np.zeros(NUM_COMBOS)
    tokens = [t.strip() for t in text.split(",") if t.strip()]
    if not tokens:
        raise ValueError("empty range")
    for token in tokens:
        body, separator, suffix = token.partition(":")
        weight = _parse_weight(suffix) if separator else 1.0
        for index in _token_combos(body.strip()):
            if weights[index] not in (0.0, weight):
                raise ValueError(f"conflicting weights for a combo in {text!r}")
            weights[index] = weight
    return weights


def _parse_weight(text: str) -> float:
    try:
        weight = float(text)
    except ValueError:
        raise ValueError(f"invalid weight: {text!r}") from None
    if not 0.0 < weight <= 1.0:
        raise ValueError(f"weight must be in (0, 1], got {text}")
    return weight


def _token_combos(token: str) -> list[int]:
    if token.lower() == "random":
        return list(range(NUM_COMBOS))
    if "-" in token:
        return _dash_combos(token)
    if token.endswith("+"):
        high, low, kind = _parse_class(token[:-1])
        if high == low:
            return [i for r in range(low, len(RANK_CHARS)) for i in _class_combos(r, r, kind)]
        return [i for r in range(low, high) for i in _class_combos(high, r, kind)]
    if _CLASS.match(token):
        return _class_combos(*_parse_class(token))
    cards = parse_cards(token)
    if len(cards) != 2:
        raise ValueError(f"not a hand or hand class: {token!r}")
    return [combo_index(*cards)]


def _dash_combos(token: str) -> list[int]:
    ends = token.split("-")
    if len(ends) != 2:
        raise ValueError(f"invalid span: {token!r}")
    (high_a, low_a, kind_a), (high_b, low_b, kind_b) = (_parse_class(e.strip()) for e in ends)
    pairs = high_a == low_a and high_b == low_b
    same_high = high_a == high_b and high_a != low_a and high_b != low_b
    if kind_a != kind_b or not (pairs or same_high):
        raise ValueError(f"span ends must be two pairs or share the first rank: {token!r}")
    first, last = sorted((low_a, low_b))
    return [
        i
        for low in range(first, last + 1)
        for i in _class_combos(low if pairs else high_a, low, kind_a)
    ]


def _parse_class(token: str) -> tuple[int, int, str]:
    """Return ``(high rank, low rank, "s" | "o" | "")`` for a class such as ``"AKs"``."""
    match = _CLASS.match(token)
    if match is None:
        raise ValueError(f"invalid hand class: {token!r}")
    first, second = (RANK_CHARS.index(match[i].upper()) for i in (1, 2))
    kind = match[3].lower()
    if first == second and kind:
        raise ValueError(f"a pair cannot be suited or offsuit: {token!r}")
    return max(first, second), min(first, second), kind


def _class_combos(high: int, low: int, kind: str) -> list[int]:
    lo_cards, hi_cards = COMBOS[:, 0], COMBOS[:, 1]
    ranks_a, ranks_b = lo_cards // 4, hi_cards // 4
    selected = (np.maximum(ranks_a, ranks_b) == high) & (np.minimum(ranks_a, ranks_b) == low)
    if kind:
        selected &= (lo_cards % 4 == hi_cards % 4) == (kind == "s")
    return [int(i) for i in np.flatnonzero(selected)]

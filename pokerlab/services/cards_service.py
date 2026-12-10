"""Card notation for the front end: the deck, parsing and formatting.

Cards are two-character strings such as ``"As"``.
"""

from typing import Final

from pokerlab.core.notation import RANK_CHARS, SUIT_CHARS, SUIT_SYMBOLS, format_card, parse_cards

RANKS: Final = RANK_CHARS[::-1]
"""Ranks from ace down to two."""
SUITS: Final = SUIT_CHARS[::-1]
"""Spades, hearts, diamonds, clubs."""
SYMBOLS: Final[dict[str, str]] = dict(zip(SUIT_CHARS, SUIT_SYMBOLS, strict=True))

__all__ = ["RANKS", "SUITS", "SYMBOLS", "deck", "split"]


def deck() -> tuple[str, ...]:
    """The 52 cards, spades first, ace first within a suit."""
    return tuple(rank + suit for suit in SUITS for rank in RANKS)


def split(text: str) -> tuple[str, ...]:
    """The cards named in ``text`` in canonical notation. Raises ``ValueError`` for a card
    that does not exist or appears twice."""
    return tuple(format_card(c) for c in parse_cards(text))

"""Heads-up post-flop betting state.

All amounts are in chips. ``pot`` is everything already in the middle, including any bet
that hero faces; stacks are the chips each player still has behind.
"""

from dataclasses import dataclass
from typing import Final

from pokerlab.core.card import cards_to_mask


@dataclass(frozen=True)
class Rake:
    """Rake taken from a pot that is awarded: ``min(rate * pot, cap)`` chips."""

    rate: float = 0.0
    cap: float = float("inf")

    def __post_init__(self) -> None:
        if not 0.0 <= self.rate < 1.0 or self.cap < 0:
            raise ValueError("rake needs 0 <= rate < 1 and a non-negative cap")

    def amount(self, pot: float) -> float:
        """Rake taken from a pot: the rate times the pot, at most the cap."""
        return min(self.rate * pot, self.cap)


NO_RAKE: Final = Rake()


@dataclass(frozen=True)
class GameState:
    """A decision of hero against one opponent.

    ``to_call`` is the bet hero faces (0 if none). ``hero_in_position`` says that hero
    acts last on every street; when it is true and ``to_call`` is 0 the opponent has
    already checked.
    """

    hero: tuple[int, int]
    board: tuple[int, ...]
    pot: float
    to_call: float
    hero_stack: float
    villain_stack: float
    hero_in_position: bool = True
    dead: tuple[int, ...] = ()
    rake: Rake = NO_RAKE

    def __post_init__(self) -> None:
        if len(self.hero) != 2 or len(self.board) > 5:
            raise ValueError("hero holds two cards and the board at most five")
        cards_to_mask((*self.hero, *self.board, *self.dead))
        if self.pot <= 0:
            raise ValueError("the pot must be positive")
        if self.to_call < 0 or self.hero_stack < 0 or self.villain_stack < 0:
            raise ValueError("bet and stacks must be non-negative")
        if self.to_call >= self.pot:
            raise ValueError("the pot includes the bet faced, so it must exceed it")
        if self.to_call > self.hero_stack:
            raise ValueError("hero cannot face a bet larger than hero's stack; reduce the bet")

    @property
    def blocked(self) -> tuple[int, ...]:
        """Cards no one else can hold: hero's cards, the board and the dead cards."""
        return (*self.hero, *self.board, *self.dead)

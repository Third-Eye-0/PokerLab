"""Kuhn poker (Kuhn, 1950): three cards J, Q, K, ante 1, one bet of 1.

Player 0 checks or bets; after a check player 1 checks or bets; a bet is folded to or
called. The game value for player 0 is -1/18. Information sets are written
``<card><history>`` with history p (pass: check or fold) and b (bet or call).
"""

import itertools
from dataclasses import dataclass
from typing import Final

from pokerlab.game_theory.games.base import CHANCE, TERMINAL, State

CARDS: Final = "JQK"
VALUE: Final = -1.0 / 18.0


@dataclass(frozen=True)
class _State:
    cards: tuple[int, ...] = ()
    history: str = ""

    def player(self) -> int:
        """The player to act, or the chance or terminal marker."""
        if not self.cards:
            return CHANCE
        if self.history in ("pp", "bp", "bb", "pbp", "pbb"):
            return TERMINAL
        return len(self.history) % 2

    def chance(self) -> list[tuple[float, State]]:
        """The six deals of two of the three cards, each with probability 1/6."""
        return [(1 / 6, _State(deal)) for deal in itertools.permutations(range(3), 2)]

    def actions(self) -> tuple[str, str]:
        """Fold or call facing a bet; otherwise check or bet."""
        facing = self.history.endswith("b")
        return ("fold", "call") if facing else ("check", "bet")

    def child(self, action: int) -> State:
        """The state after action number ``action``."""
        return _State(self.cards, self.history + "pb"[action])

    def information_set(self) -> str:
        """The acting player's card and the betting so far."""
        return CARDS[self.cards[self.player()]] + self.history

    def payoff(self) -> float:
        """Payoff to the first player at a terminal history."""
        higher = 1.0 if self.cards[0] > self.cards[1] else -1.0
        if self.history == "pp":
            return higher
        if self.history in ("bb", "pbb"):
            return 2 * higher
        return 1.0 if self.history == "bp" else -1.0


@dataclass(frozen=True)
class Kuhn:
    """Kuhn poker."""

    name: str = "kuhn"
    ante: float = 1.0

    def root(self) -> State:
        """The deal."""
        return _State()


def equilibrium(alpha: float) -> dict[str, float]:
    """P(bet or call) at every information set in the known family, 0 <= alpha <= 1/3."""
    if not 0 <= alpha <= 1 / 3 + 1e-15:
        raise ValueError("alpha must be in [0, 1/3]")
    return {
        "J": alpha,
        "Q": 0.0,
        "K": 3 * alpha,
        "Jpb": 0.0,
        "Qpb": alpha + 1 / 3,
        "Kpb": 1.0,
        "Jp": 1 / 3,
        "Qp": 0.0,
        "Kp": 1.0,
        "Jb": 0.0,
        "Qb": 1 / 3,
        "Kb": 1.0,
    }

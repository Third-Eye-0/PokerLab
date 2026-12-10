"""Leduc hold'em in the variant of Southey et al. (2005), Bayes' Bluff.

Six cards: J, Q, K in two suits (suits only matter through card counts). Each player antes
1 and receives one private card. Two betting rounds with a public card between them; bets
and raises are 2 in the first round and 4 in the second, at most two per round (a bet and
one raise). Player 0 acts first in both rounds. At showdown a private card pairing the
public card wins; otherwise the higher rank wins, equal ranks split.

Information sets are ``<private><public or ->:<round 1>/<round 2>`` with actions f (fold),
c (check or call) and r (bet or raise).
"""

from collections import Counter
from dataclasses import dataclass, replace
from typing import Final

from pokerlab.game_theory.games.base import CHANCE, TERMINAL, State

RANKS: Final = "JQK"
BET_SIZE: Final = (2, 4)
MAX_RAISES: Final = 2


def _facing(history: str) -> bool:
    return history.endswith("r")


def _closed(history: str) -> bool:
    """Whether a betting round has ended without a fold."""
    return history.endswith("c") and len(history) >= 2


@dataclass(frozen=True)
class _State:
    private: tuple[int, ...] = ()
    public: int | None = None
    rounds: tuple[str, str] = ("", "")
    stakes: tuple[int, int] = (1, 1)

    @property
    def _round(self) -> int:
        return 0 if self.public is None else 1

    def player(self) -> int:
        """The player to act, or the chance or terminal marker."""
        if not self.private:
            return CHANCE
        history = self.rounds[self._round]
        if history.endswith("f"):
            return TERMINAL
        if _closed(history):
            return CHANCE if self.public is None else TERMINAL
        return len(history) % 2

    def chance(self) -> list[tuple[float, State]]:
        """The private deal (30 ordered deals of the six cards) or the public card."""
        if not self.private:
            deals = Counter((a // 2, b // 2) for a in range(6) for b in range(6) if a != b)
            return [(n / 30, _State(deal)) for deal, n in sorted(deals.items())]
        left = [2 - self.private.count(rank) for rank in range(3)]
        return [(n / 4, replace(self, public=rank)) for rank, n in enumerate(left) if n]

    def actions(self) -> tuple[str, ...]:
        """Fold, check or call, and bet or raise while the round's raise cap allows."""
        history = self.rounds[self._round]
        out = ["fold"] if _facing(history) else []
        out.append("call" if _facing(history) else "check")
        if history.count("r") < MAX_RAISES:
            out.append("raise" if _facing(history) else "bet")
        return tuple(out)

    def child(self, action: int) -> State:
        """The state after action number ``action``, with updated stakes."""
        name = self.actions()[action]
        letter = {"fold": "f", "check": "c", "call": "c", "bet": "r", "raise": "r"}[name]
        mover = self.player()
        stakes = list(self.stakes)
        if letter == "c":
            stakes[mover] = stakes[1 - mover]
        elif letter == "r":
            stakes[mover] = stakes[1 - mover] + BET_SIZE[self._round]
        rounds = list(self.rounds)
        rounds[self._round] += letter
        return replace(self, rounds=(rounds[0], rounds[1]), stakes=(stakes[0], stakes[1]))

    def information_set(self) -> str:
        """The acting player's card, the public card and the betting of both rounds."""
        public = "-" if self.public is None else RANKS[self.public]
        return f"{RANKS[self.private[self.player()]]}{public}:{self.rounds[0]}/{self.rounds[1]}"

    def payoff(self) -> float:
        """Payoff to the first player: a fold, a pair with the public card, or the higher card."""
        history = self.rounds[self._round]
        if history.endswith("f"):
            folder = (len(history) - 1) % 2
            return float(-self.stakes[0] if folder == 0 else self.stakes[1])
        assert self.public is not None
        scores = [(rank == self.public, rank) for rank in self.private]
        if scores[0] == scores[1]:
            return 0.0
        return float(self.stakes[1] if scores[0] > scores[1] else -self.stakes[0])


@dataclass(frozen=True)
class Leduc:
    """Leduc hold'em."""

    name: str = "leduc"
    ante: float = 1.0

    def root(self) -> State:
        """The private deal."""
        return _State()

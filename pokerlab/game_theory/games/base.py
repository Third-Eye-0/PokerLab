"""The generic two-player zero-sum extensive-form game.

Players are 0 and 1; payoffs are chips won by player 0. A game must have perfect recall,
and all histories of an information set must lie at the same depth (true when every action
is observed by both players, as in poker).
"""

from collections.abc import Sequence
from typing import Final, Protocol

CHANCE: Final = -1
TERMINAL: Final = -2


class State(Protocol):
    """A history."""

    def player(self) -> int:
        """0, 1, :data:`CHANCE` or :data:`TERMINAL`."""
        ...

    def chance(self) -> Sequence[tuple[float, "State"]]:
        """(probability, successor) pairs of a chance history."""
        ...

    def actions(self) -> Sequence[str]:
        """Names of the actions available to the player to act."""

    def child(self, action: int) -> "State":
        """The state after action number ``action``."""

    def information_set(self) -> str:
        """What the player to move knows; unique across both players."""
        ...

    def payoff(self) -> float:
        """Chips won by player 0 at a terminal history."""
        ...


class Game(Protocol):
    """A two-player zero-sum game: a name, the unit of exploitability and a root state."""

    @property
    def name(self) -> str:
        """Short name of the game."""

    @property
    def ante(self) -> float:
        """The unit in which exploitability is reported as milli-big-blinds."""
        ...

    def root(self) -> State:
        """The initial (chance) state."""

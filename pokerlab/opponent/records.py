"""Hand records, shaped after the database schema.

Streets are 0 preflop, 1 flop, 2 turn, 3 river. Amounts are in big blinds. Players in a
record are indexed by seat: seat 0 is the button, which posts the small blind.
"""

from dataclasses import dataclass

STREETS = ("preflop", "flop", "turn", "river")


@dataclass(frozen=True)
class ActionRecord:
    """``amount`` is what the player put in with this action; ``to_call`` what they faced."""

    seq: int
    street: int
    seat: int
    action: str  # fold, check, call, bet, raise
    amount: float
    pot_before: float
    to_call: float
    raise_allowed: bool


@dataclass(frozen=True)
class HandRecord:
    """One heads-up hand. ``hole`` holds every player's cards; ``shown`` says whether an
    observer would have seen them."""

    hand_id: int
    players: tuple[int, int]
    hole: tuple[tuple[int, int], tuple[int, int]]
    board: tuple[int, ...]
    actions: tuple[ActionRecord, ...]
    shown: tuple[bool, bool]
    net: tuple[float, float]
    stack: float

    def seat_of(self, player: int) -> int:
        """Seat index of a player in this hand."""
        return self.players.index(player)

    def board_at(self, street: int) -> tuple[int, ...]:
        """Board cards visible on a street (0 = preflop, 1 = flop, 2 = turn, 3 = river)."""
        return self.board[: (0, 3, 4, 5)[street]]

"""One shape of hand for the feature pipeline, from the simulator or from parsed files.

Amounts are in big blinds. Players are listed clockwise from the button.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from pokerlab.ml.parser import ParsedHand
from pokerlab.opponent.records import ActionRecord, HandRecord


@dataclass(frozen=True)
class TableHand:
    """``posted`` are blinds and antes; ``hole`` is None where cards are unknown;
    ``shown`` says whether the table saw them."""

    hand_id: int
    players: tuple[int, ...]
    stacks: tuple[float, ...]
    posted: tuple[float, ...]
    actions: tuple[ActionRecord, ...]
    board: tuple[int, ...]
    hole: tuple[tuple[int, int] | None, ...]
    shown: tuple[bool, ...]


def from_record(record: HandRecord) -> TableHand:
    """A simulated heads-up hand in the common shape (stacks and blinds in big blinds)."""
    return TableHand(
        record.hand_id,
        record.players,
        (record.stack, record.stack),
        (0.5, 1.0),
        record.actions,
        record.board,
        record.hole,
        record.shown,
    )


def from_parsed(hand: ParsedHand, hand_id: int, ids: Mapping[str, int]) -> TableHand:
    """A parsed hand in the common shape, with amounts in big blinds and players as ids."""
    unit = hand.big_blind
    actions = tuple(
        ActionRecord(
            a.seq,
            a.street,
            a.player,
            a.action,
            a.amount / unit,
            a.pot_before / unit,
            a.to_call / unit,
            a.raise_allowed,
        )
        for a in hand.actions
    )
    return TableHand(
        hand_id,
        tuple(ids[p.name] for p in hand.players),
        tuple(p.start_stack / unit for p in hand.players),
        tuple(p.posted / unit for p in hand.players),
        actions,
        hand.board,
        tuple(p.hole_cards for p in hand.players),
        tuple(p.shown for p in hand.players),
    )


def chronological(hands: Iterable[ParsedHand]) -> tuple[list[TableHand], dict[str, int]]:
    """Parsed hands in time order, with an id for every player name."""
    ordered = sorted(hands, key=lambda h: (h.played_at, h.site_hand_id))
    ids: dict[str, int] = {}
    for hand in ordered:
        for player in hand.players:
            ids.setdefault(player.name, len(ids))
    return [from_parsed(h, i, ids) for i, h in enumerate(ordered)], ids

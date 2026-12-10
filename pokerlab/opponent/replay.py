"""Replaying recorded hands: observations for fitting, and range updates.

Estimation uses each player's own hole cards. ``shown_only`` restricts it to hands that
were shown down, which is what an observer would have: such hands are a selected sample,
so estimates from them are biased.
"""

from collections.abc import Iterable, Sequence

import numpy as np
import numpy.typing as npt

from pokerlab.core.card import NUM_COMBOS, combo_index
from pokerlab.opponent.bayes_update import remove_cards, update
from pokerlab.opponent.bots import BoardPool
from pokerlab.opponent.likelihood import (
    AGGRESS,
    CALL,
    CHECK,
    FOLD,
    Observations,
    PlayerModel,
    action_matrix,
)
from pokerlab.opponent.records import HandRecord
from pokerlab.probability.strength import preflop_equity, uniform_equity

FloatArray = npt.NDArray[np.float64]
_CODE = {"fold": FOLD, "check": CHECK, "call": CALL, "bet": AGGRESS, "raise": AGGRESS}


class Strengths:
    """e(h) vectors per board, cached; boards of a pool are reused across hands."""

    def __init__(self) -> None:
        self._cache: dict[tuple[int, ...], FloatArray] = {}

    def __call__(self, board: tuple[int, ...]) -> FloatArray:
        """Strength e(h) of every combo on this board (preflop table when empty)."""
        key = tuple(sorted(board))
        if key not in self._cache:
            vector = preflop_equity() if not key else uniform_equity(key)
            self._cache[key] = np.nan_to_num(vector, nan=0.0)
        return self._cache[key]


def street_observations(
    pool: BoardPool | Strengths,
    records: Iterable[HandRecord],
    player: int | None = None,
    *,
    shown_only: bool = False,
) -> tuple[Observations, Observations]:
    """(preflop, post-flop) observations of ``player``, or of everyone if None."""
    strengths = pool if isinstance(pool, Strengths) else Strengths()
    rows: tuple[list[tuple[float, bool, bool, int]], ...] = ([], [])
    for record in records:
        for action in record.actions:
            who = record.players[action.seat]
            if player is not None and who != player:
                continue
            if shown_only and not record.shown[action.seat]:
                continue
            combo = combo_index(*record.hole[action.seat])
            equity = float(strengths(record.board_at(action.street))[combo])
            rows[min(action.street, 1)].append(
                (equity, action.to_call > 0, action.raise_allowed, _CODE[action.action])
            )
    result = []
    for group in rows:
        columns = list(zip(*group, strict=True)) if group else [(), (), (), ()]
        result.append(
            Observations(
                np.array(columns[0], dtype=np.float64),
                np.array(columns[1], dtype=bool),
                np.array(columns[2], dtype=bool),
                np.array(columns[3], dtype=np.int64),
            )
        )
    return result[0], result[1]


def range_after(
    record: HandRecord,
    seat: int,
    model: PlayerModel,
    strengths: Strengths,
    known: Sequence[int] = (),
) -> FloatArray:
    """The range of the player in ``seat`` after all recorded actions.

    Starts uniform; applies card removal for ``known`` cards (the observer's own) and for
    board cards as they appear, and one Bayes update per action of that player.
    """
    current = np.full(NUM_COMBOS, 1.0 / NUM_COMBOS)
    current = remove_cards(current, known)
    street = 0
    for action in record.actions:
        while street < action.street:
            street += 1
            current = remove_cards(current, record.board_at(street))
        if action.seat != seat:
            continue
        table = action_matrix(
            model.street(action.street),
            strengths(record.board_at(action.street)),
            action.to_call > 0,
            action.raise_allowed,
        )
        current = update(current, table[:, _CODE[action.action]])
    return remove_cards(current, record.board)

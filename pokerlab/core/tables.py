"""Lookup tables over 13-bit rank masks.

Bit ``r`` of a rank mask means rank ``r`` (0 = deuce, 12 = ace) is present.
All tables have 2**13 entries and are read-only.
"""

from typing import Final

import numpy as np
import numpy.typing as npt

TABLE_SIZE: Final = 1 << 13
WHEEL_MASK: Final = 0b1_0000_0000_1111  # A, 2, 3, 4, 5
WHEEL_HIGH: Final = 3  # the five


def _popcount_table() -> npt.NDArray[np.int64]:
    return np.array([bin(m).count("1") for m in range(TABLE_SIZE)], dtype=np.int64)


def _straight_table() -> npt.NDArray[np.int64]:
    """Rank of the top card of the best straight in the mask, or -1 if there is none."""
    table = np.full(TABLE_SIZE, -1, dtype=np.int64)
    for mask in range(TABLE_SIZE):
        if mask & WHEEL_MASK == WHEEL_MASK:
            table[mask] = WHEEL_HIGH
        for high in range(4, 13):
            run = 0b11111 << (high - 4)
            if mask & run == run:
                table[mask] = high
    return table


def _top_ranks_table() -> npt.NDArray[np.int64]:
    """The five highest ranks of the mask packed as nibbles, highest in bits 16-19.

    Nibbles beyond the number of ranks present are zero.
    """
    table = np.zeros(TABLE_SIZE, dtype=np.int64)
    for mask in range(TABLE_SIZE):
        ranks = [r for r in range(12, -1, -1) if mask >> r & 1][:5]
        table[mask] = sum(rank << (16 - 4 * i) for i, rank in enumerate(ranks))
    return table


def _frozen(table: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
    table.setflags(write=False)
    return table


POPCOUNT: Final = _frozen(_popcount_table())
STRAIGHT_HIGH: Final = _frozen(_straight_table())
TOP_RANKS: Final = _frozen(_top_ranks_table())

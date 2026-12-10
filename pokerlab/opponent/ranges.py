"""Ranges as 13 x 13 grids and position presets.

Grid row and column 0 is the ace. The diagonal holds pairs, cells above it suited hands,
cells below it offsuit hands. Presets are a modelling choice, not a published chart: the
top x% of all combos by exact equity against a random hand, with x depending on position.
"""

from typing import Final

import numpy as np
import numpy.typing as npt

from pokerlab.core.card import COMBOS, NUM_COMBOS
from pokerlab.decision.policy import mass_slice
from pokerlab.probability.strength import preflop_equity

FloatArray = npt.NDArray[np.float64]
GRID_RANKS: Final = "AKQJT98765432"
OPENING_SHARE: Final[dict[str, float]] = {
    "UTG": 0.15,
    "HJ": 0.20,
    "CO": 0.28,
    "BTN": 0.45,
    "SB": 0.40,
    "BB": 0.55,
}


def _cells() -> npt.NDArray[np.int64]:
    ranks = COMBOS // 4
    high = 12 - ranks.max(axis=1)
    low = 12 - ranks.min(axis=1)
    suited = COMBOS[:, 0] % 4 == COMBOS[:, 1] % 4
    row = np.where(suited, high, low)
    column = np.where(suited, low, high)
    cells: npt.NDArray[np.int64] = row * 13 + column
    cells.setflags(write=False)
    return cells


CELL: Final = _cells()
"""Grid cell ``row * 13 + column`` of each combo."""
CELL_SIZE: Final = np.bincount(CELL, minlength=169)


def cell_label(row: int, column: int) -> str:
    """Name of a grid cell, e.g. ``AA``, ``AKs`` (above the diagonal), ``AKo``."""
    first, second = GRID_RANKS[min(row, column)], GRID_RANKS[max(row, column)]
    if row == column:
        return first + second
    return first + second + ("s" if row < column else "o")


def class_totals(values: npt.ArrayLike) -> FloatArray:
    """13 x 13 sums over the combos of each cell (e.g. probability per hand class)."""
    totals = np.bincount(CELL, weights=np.asarray(values, dtype=np.float64), minlength=169)
    result: FloatArray = totals.reshape(13, 13)
    return result


def class_means(values: npt.ArrayLike) -> FloatArray:
    """13 x 13 averages over the combos of each cell (e.g. weight per combo)."""
    result: FloatArray = class_totals(values) / CELL_SIZE.reshape(13, 13)
    return result


def from_grid(weights: npt.ArrayLike) -> FloatArray:
    """A combo weight vector from one weight per grid cell."""
    grid = np.asarray(weights, dtype=np.float64)
    if grid.shape != (13, 13) or np.any(grid < 0) or not np.all(np.isfinite(grid)):
        raise ValueError("the grid is 13 x 13 finite non-negative weights")
    result: FloatArray = grid.reshape(169)[CELL]
    return result


def top_share(share: float) -> FloatArray:
    """Combo weights selecting the strongest ``share`` of all combos before the flop."""
    if not 0.0 < share <= 1.0:
        raise ValueError("share must be in (0, 1]")
    uniform = np.full(NUM_COMBOS, 1.0 / NUM_COMBOS)
    return mass_slice(uniform, preflop_equity(), 1.0 - share, 1.0)


def preset(position: str) -> FloatArray:
    """Opening range of a position (see module docstring)."""
    try:
        share = OPENING_SHARE[position.upper()]
    except KeyError:
        raise ValueError(f"unknown position {position!r}; use {', '.join(OPENING_SHARE)}") from None
    return top_share(share)

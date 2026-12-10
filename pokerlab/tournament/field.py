"""Stacks and prizes of a tournament field."""

from typing import Final

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
MAX_PLAYERS: Final = 1000


def validate(stacks: npt.ArrayLike, prizes: npt.ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Positive stacks and non-increasing prizes, padded with zeros to one per player."""
    s = np.asarray(stacks, dtype=np.float64)
    p = np.asarray(prizes, dtype=np.float64)
    if s.ndim != 1 or not 1 <= s.size <= MAX_PLAYERS or np.any(~np.isfinite(s)) or np.any(s <= 0):
        raise ValueError("stacks must be positive numbers, one per player")
    if p.ndim != 1 or p.size > s.size or np.any(~np.isfinite(p)) or np.any(p < 0):
        raise ValueError("give at most one non-negative prize per player")
    if np.any(np.diff(p) > 0):
        raise ValueError("prizes must not increase with the finishing place")
    return s, np.concatenate((p, np.zeros(s.size - p.size)))

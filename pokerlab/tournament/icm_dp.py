"""Malmuth-Harville ICM by dynamic programming over subsets.

The state is the set A of players already placed in places 1..|A|; its probability is
carried to A + {i} with weight s_i / (S - s(A)). O(2^n n).
"""

from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt

from pokerlab.core.jit import compiled
from pokerlab.tournament.field import validate

FloatArray = npt.NDArray[np.float64]
MAX_PLAYERS: Final = 22


@compiled
def _programme(stacks: FloatArray) -> FloatArray:
    n = stacks.shape[0]
    total = stacks.sum()
    reach = np.zeros(1 << n)
    reach[0] = 1.0
    out = np.zeros((n, n))
    for placed in range((1 << n) - 1):
        left = total
        place = 0
        for i in range(n):
            if placed & (1 << i):
                left -= stacks[i]
                place += 1
        for i in range(n):
            if not placed & (1 << i):
                # The last player takes the last place with certainty; computing the
                # quotient would divide two rounding residues.
                step = reach[placed] * (stacks[i] / left if place < n - 1 else 1.0)
                reach[placed | (1 << i)] += step
                out[i, place] += step
    return out


def finishing_probabilities(stacks: npt.ArrayLike) -> FloatArray:
    """P[i, k]: probability that player i finishes in place k (0 is first)."""
    s, _ = validate(stacks, [])
    if s.size > MAX_PLAYERS:
        raise ValueError(f"the subset programme is limited to {MAX_PLAYERS} players")
    result: FloatArray = _programme(s)
    return result


@dataclass(frozen=True, eq=False)
class ICMResult:
    """Finishing-place probabilities P[i, k] and prize equities of each player."""

    places: FloatArray
    """P[i, k]."""
    equity: FloatArray


def icm(
    stacks: npt.ArrayLike, prizes: npt.ArrayLike, starting: npt.ArrayLike | None = None
) -> ICMResult:
    """ICM equity of every player. Players with no chips have just busted: they take the
    lowest places, ordered by ``starting``, their stacks before the hand; equal starting
    stacks share those places."""
    s = np.asarray(stacks, dtype=np.float64)
    if s.ndim != 1 or np.any(s < 0):
        raise ValueError("stacks must be non-negative")
    alive = np.flatnonzero(s > 0)
    busted = np.flatnonzero(s <= 0)
    if alive.size == 0:
        raise ValueError("at least one player must have chips")
    _, p = validate(np.ones(s.size), prizes)
    places = np.zeros((s.size, s.size))
    places[np.ix_(alive, np.arange(alive.size))] = finishing_probabilities(s[alive])
    if busted.size:
        if starting is None:
            before = np.zeros(s.size)
        else:
            before = np.asarray(starting, dtype=np.float64)
            if before.shape != s.shape:
                raise ValueError("starting stacks must match the stacks")
        place = alive.size
        for value in np.unique(before[busted])[::-1]:
            group = busted[before[busted] == value]
            places[np.ix_(group, np.arange(place, place + group.size))] = 1.0 / group.size
            place += group.size
    return ICMResult(places, places @ p)

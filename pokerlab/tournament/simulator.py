"""Tournaments as sequences of random all-ins between equally skilled players.

Each hand two surviving players, chosen uniformly, put in the smaller of their stacks and
a fair coin decides. Every stack is a bounded martingale, so by optional stopping
P(i wins) = s_i / S exactly; the other places need not follow Malmuth-Harville.
"""

import numpy as np
import numpy.typing as npt

from pokerlab.core.jit import compiled
from pokerlab.tournament.field import validate

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


@compiled
def _play(stacks: IntArray, games: int, counts: IntArray, rng: np.random.Generator) -> None:
    n = stacks.shape[0]
    chips = np.empty(n, dtype=np.int64)
    alive = np.empty(n, dtype=np.int64)
    for _ in range(games):
        chips[:] = stacks
        for i in range(n):
            alive[i] = i
        left = n
        while left > 1:
            a = int(rng.random() * left)
            b = int(rng.random() * (left - 1))
            if b >= a:
                b += 1
            if rng.random() < 0.5:
                a, b = b, a
            winner = alive[a]
            loser = alive[b]
            amount = min(chips[winner], chips[loser])
            chips[winner] += amount
            chips[loser] -= amount
            if chips[loser] == 0:
                left -= 1
                counts[loser, left] += 1
                alive[b] = alive[left]
        counts[alive[0], 0] += 1


def simulate_places(stacks: npt.ArrayLike, games: int, rng: np.random.Generator) -> IntArray:
    """counts[i, k]: how often player i finished in place k. Stacks are whole chips."""
    s, _ = validate(stacks, [])
    if np.any(s != np.rint(s)):
        raise ValueError("the simulator needs whole numbers of chips")
    if games < 1:
        raise ValueError("need at least one tournament")
    counts: IntArray = np.zeros((s.size, s.size), dtype=np.int64)
    _play(s.astype(np.int64), games, counts, rng)
    return counts

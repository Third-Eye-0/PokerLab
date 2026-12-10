"""Malmuth-Harville ICM by enumerating every finishing order:

    P(i_1, ..., i_n) = prod_j s_{i_j} / (S - s_{i_1} - ... - s_{i_{j-1}}).

O(n n!); the ground truth for the faster methods.
"""

import itertools
from typing import Final

import numpy as np
import numpy.typing as npt

from pokerlab.tournament.field import validate

FloatArray = npt.NDArray[np.float64]
MAX_PLAYERS: Final = 10


def finishing_probabilities(stacks: npt.ArrayLike) -> FloatArray:
    """P[i, k]: probability that player i finishes in place k (0 is first)."""
    s, _ = validate(stacks, [])
    n = s.size
    if n > MAX_PLAYERS:
        raise ValueError(f"enumeration is limited to {MAX_PLAYERS} players")
    out = np.zeros((n, n))
    chips = [float(v) for v in s]
    total = sum(chips)
    for order in itertools.permutations(range(n)):
        probability = 1.0
        left = total
        for player in order[:-1]:
            probability *= chips[player] / left
            left -= chips[player]
        for place, player in enumerate(order):
            out[player, place] += probability
    return out


def equities(stacks: npt.ArrayLike, prizes: npt.ArrayLike) -> FloatArray:
    """Prize equity of each player: finishing probabilities times the prizes."""
    s, p = validate(stacks, prizes)
    result: FloatArray = finishing_probabilities(s) @ p
    return result

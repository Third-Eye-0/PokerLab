"""Drawing cards from a deck by sequential index selection.

Given ``m`` remaining cards in increasing order and a point ``u`` in [0, 1), the card at
position ``floor(u * m)`` is drawn and removed, preserving the order of the rest. Applied
to independent uniforms this is uniform sampling without replacement; applied to a
low-discrepancy point set it is the quasi-Monte Carlo card map.
"""

import numpy as np
import numpy.typing as npt

from pokerlab.core.jit import compiled


@compiled
def draw_card(deck: npt.NDArray[np.int64], size: int, u: float) -> int:
    """Draw from ``deck[:size]`` using ``u`` in [0, 1); the first ``size - 1`` entries remain."""
    index = int(u * size)
    if index >= size:  # guards against u rounding up to 1
        index = size - 1
    card = int(deck[index])
    for i in range(index, size - 1):
        deck[i] = deck[i + 1]
    return card

"""The Malmuth-Weitzman alternative to Malmuth-Harville.

Places are filled from the bottom: among the players remaining, i is eliminated next with
probability proportional to 1 / s_i. This is the subset programme applied to the weights
1 / s_i with the places reversed. This is the simple 1 / s variant. Unlike
Malmuth-Harville it does not give P(win) = s/S.
"""

import numpy as np
import numpy.typing as npt

from pokerlab.tournament.field import validate
from pokerlab.tournament.icm_dp import finishing_probabilities as _harville

FloatArray = npt.NDArray[np.float64]


def finishing_probabilities(stacks: npt.ArrayLike) -> FloatArray:
    """P[i, k] under Malmuth-Weitzman: elimination order drawn with weights 1/stack, read from last
    place up."""
    s, _ = validate(stacks, [])
    result: FloatArray = _harville(1.0 / s)[:, ::-1]
    return result


def equities(stacks: npt.ArrayLike, prizes: npt.ArrayLike) -> FloatArray:
    """Prize equity of each player under Malmuth-Weitzman."""
    s, p = validate(stacks, prizes)
    result: FloatArray = finishing_probabilities(s) @ p
    return result

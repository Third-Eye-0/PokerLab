"""Sequential Bayesian updating of a range.

    pi_{t+1}(h) = P(a_t | h, s_t) pi_t(h) / sum_h' P(a_t | h', s_t) pi_t(h')

A range here is a probability vector over the 1,326 combos. This is the only
implementation of the update; the game-tree builder uses it too.
"""

from collections.abc import Iterable

import numpy as np
import numpy.typing as npt

from pokerlab.core.card import COMBOS, NUM_COMBOS, check_card

FloatArray = npt.NDArray[np.float64]


class ImpossibleEvidenceError(ValueError):
    """The evidence has probability zero under the range."""


def _vector(values: npt.ArrayLike) -> FloatArray:
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (NUM_COMBOS,) or not np.all(np.isfinite(array)) or np.any(array < 0):
        raise ValueError(f"need {NUM_COMBOS} finite non-negative values")
    return array


def normalise(weights: npt.ArrayLike) -> FloatArray:
    """The probability vector proportional to ``weights``."""
    array = _vector(weights)
    largest = float(np.max(array))
    if largest <= 0:
        raise ImpossibleEvidenceError("no combo has positive probability")
    scaled = array / largest  # avoids underflow of the sum for tiny weights
    result: FloatArray = scaled / scaled.sum()
    return result


def update(prior: npt.ArrayLike, likelihood: npt.ArrayLike) -> FloatArray:
    """Posterior proportional to ``likelihood * prior``."""
    p = _vector(prior)
    factor = _vector(likelihood)
    largest = float(np.max(factor))
    if largest <= 0:
        raise ImpossibleEvidenceError("the action is impossible for every combo")
    return normalise(p * (factor / largest))


def mask_cards(weights: npt.ArrayLike, cards: Iterable[int]) -> FloatArray:
    """A copy with every combo holding one of ``cards`` set to zero (not renormalised)."""
    array = _vector(weights).copy()
    for card in cards:
        array[np.any(np.equal(COMBOS, check_card(card)), axis=1)] = 0.0
    return array


def remove_cards(prior: npt.ArrayLike, cards: Iterable[int]) -> FloatArray:
    """Card removal: zero the blocked combos and renormalise."""
    return normalise(mask_cards(prior, cards))

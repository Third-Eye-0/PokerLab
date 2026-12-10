"""Monte Carlo ICM: sampling Malmuth-Harville finishing orders.

If T_i are independent exponentials with rates s_i, the order of increasing T_i has exactly
the Malmuth-Harville distribution, so a sample costs one sort.
"""

from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt

from pokerlab.tournament.field import validate

FloatArray = npt.NDArray[np.float64]
_CHUNK: Final = 20_000


@dataclass(frozen=True, eq=False)
class SampledICM:
    """``standard_error`` is of each player's equity; ``places`` holds the estimated
    finishing probabilities for the paid places only."""

    samples: int
    equity: FloatArray
    standard_error: FloatArray
    places: FloatArray


def sample_icm(
    stacks: npt.ArrayLike, prizes: npt.ArrayLike, samples: int, rng: np.random.Generator
) -> SampledICM:
    """Malmuth-Harville equities from ``samples`` sampled finishing orders, with standard errors."""
    s, p = validate(stacks, prizes)
    if samples < 2:
        raise ValueError("need at least two samples")
    n = s.size
    paid = int(np.count_nonzero(p))
    counts = np.zeros((n, paid))
    total = np.zeros(n)
    squares = np.zeros(n)
    done = 0
    while done < samples:
        size = min(_CHUNK, samples - done)
        order = np.argsort(rng.standard_exponential((size, n)) / s, axis=1)
        for place in range(paid):
            counts[:, place] += np.bincount(order[:, place], minlength=n)
            taken = np.bincount(order[:, place], minlength=n)
            total += taken * p[place]
            squares += taken * p[place] ** 2
        done += size
    mean = total / samples
    variance = np.maximum(squares - samples * mean * mean, 0.0) / (samples - 1)
    return SampledICM(samples, mean, np.sqrt(variance / samples), counts / samples)

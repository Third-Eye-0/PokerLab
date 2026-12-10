"""Bayesian online changepoint detection for a 0/1 sequence (Adams and MacKay, 2007).

Observations are Bernoulli with a Beta(alpha, beta) prior that restarts at every
changepoint; changepoints occur after each observation with constant probability
``hazard``. The run length r_t counts the observations of the current segment after t
observations (0 right after a changepoint). The recursion is

    P(r_t = r + 1, x_1..t) = P(r_{t-1} = r, x_1..t-1) pi_r(x_t) (1 - H),
    P(r_t = 0, x_1..t)     = sum_r P(r_{t-1} = r, x_1..t-1) pi_r(x_t) H,

with pi_r the posterior predictive of the segment of length r. Run lengths of posterior
probability below ``prune`` are dropped.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
PRUNE: Final = 1e-12


@dataclass(frozen=True, eq=False)
class RunLengths:
    """``posterior[t]`` maps run length (index) to probability after ``t + 1`` observations."""

    posterior: tuple[FloatArray, ...]

    def recent(self, window: int) -> FloatArray:
        """P(r_t <= window) after each observation."""
        return np.array([p[: window + 1].sum() for p in self.posterior])

    def most_likely(self) -> npt.NDArray[np.int64]:
        """The most probable run length after each observation."""
        return np.array([int(np.argmax(p)) for p in self.posterior], dtype=np.int64)


def run_lengths(
    observations: Sequence[int] | npt.ArrayLike,
    *,
    hazard: float,
    alpha: float = 1.0,
    beta: float = 1.0,
    prune: float = PRUNE,
) -> RunLengths:
    """Filter the whole sequence."""
    x = np.asarray(observations, dtype=np.int64)
    if x.ndim != 1 or np.any((x != 0) & (x != 1)):
        raise ValueError("observations must be a 0/1 sequence")
    if not 0 < hazard < 1 or alpha <= 0 or beta <= 0 or prune < 0:
        raise ValueError("need 0 < hazard < 1, positive alpha and beta, prune >= 0")
    mass = np.array([1.0])
    ones = np.array([alpha])
    zeros = np.array([beta])
    out = []
    for value in x:
        predictive = (ones if value else zeros) / (ones + zeros)
        joint = mass * predictive
        grown = joint * (1 - hazard)
        mass = np.concatenate(([joint.sum() * hazard], grown))
        mass /= mass.sum()
        ones = np.concatenate(([alpha], ones + value))
        zeros = np.concatenate(([beta], zeros + 1 - value))
        if prune > 0:
            keep = np.flatnonzero(mass > prune)[-1] + 1
            mass, ones, zeros = mass[:keep], ones[:keep], zeros[:keep]
            mass = np.where(mass > prune, mass, 0.0)
            mass /= mass.sum()
        out.append(mass.copy())
    return RunLengths(tuple(out))


def alarms(
    observations: npt.ArrayLike,
    *,
    hazard: float,
    window: int,
    threshold: float,
    burn_in: int,
    alpha: float = 1.0,
    beta: float = 1.0,
) -> list[int]:
    """Observation counts t at which P(r_t <= window) first rises above ``threshold``.

    The first ``burn_in`` observations raise no alarm (every run is short at the start).
    A new alarm needs the probability to have fallen below the threshold in between.
    """
    if burn_in <= window:
        raise ValueError("burn_in must exceed window")
    recent = run_lengths(observations, hazard=hazard, alpha=alpha, beta=beta).recent(window)
    found: list[int] = []
    above = False
    for t, value in enumerate(recent, 1):
        if t <= burn_in:
            continue
        if value > threshold and not above:
            found.append(t)
        above = bool(value > threshold)
    return found

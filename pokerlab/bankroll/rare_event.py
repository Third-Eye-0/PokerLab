"""Siegmund's importance sampling for ruin probabilities.

Simulate under the tilted law e^{-R x} P(dx), under which the walk drifts down and ruin is
certain, and weight each path by the likelihood ratio dP / dP* = e^{R S_tau}. Since
S_tau <= -b the weight never exceeds the Lundberg bound e^{-R b}, so the relative error
stays bounded as the ruin probability tends to 0. For a diffusion S_tau = -b exactly and
the estimator is constant. Reference: Siegmund (1976), Annals of Statistics 4.
"""

import math
from dataclasses import dataclass

import numpy as np

from pokerlab.bankroll.lundberg import lundberg_exponent
from pokerlab.bankroll.simulate import LOWER, first_passage, independent
from pokerlab.bankroll.steps import Step


class StepLimitError(RuntimeError):
    """A tilted path had not reached ruin when the step limit ran out. Ruin is certain under
    the tilted law, but with a weak drift a few paths take many times the mean number of
    steps, so the estimate is withheld rather than biased."""


@dataclass(frozen=True)
class RareEventEstimate:
    """An importance-sampling estimate of a ruin probability, its standard error, the number of
    paths, the tilt exponent and the mean path length."""

    estimate: float
    se: float
    paths: int
    exponent: float
    mean_steps: float

    @property
    def relative_se(self) -> float:
        """Standard error divided by the estimate (infinite when the estimate is zero)."""
        return self.se / self.estimate if self.estimate > 0 else math.inf


def siegmund(
    step: Step, bankroll: float, paths: int, rng: np.random.Generator
) -> RareEventEstimate:
    """Estimate P(the walk ever loses ``bankroll``)."""
    if bankroll <= 0 or paths < 2:
        raise ValueError("need a positive bankroll and at least two paths")
    exponent = lundberg_exponent(step)
    passage = first_passage(
        independent(step.tilted(exponent)), np.full(paths, float(bankroll)), rng
    )
    if np.any(passage.state != LOWER):
        raise StepLimitError("a tilted path did not reach ruin within the step limit")
    weight = np.exp(exponent * (passage.position - bankroll))
    return RareEventEstimate(
        float(weight.mean()),
        float(weight.std(ddof=1) / math.sqrt(paths)),
        paths,
        exponent,
        float(passage.steps.mean()),
    )

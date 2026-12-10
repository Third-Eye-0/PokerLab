"""Randomised quasi-Monte Carlo with scrambled Sobol points.

The first coordinate selects the deal through its distribution function (when more than
one deal is possible); the remaining coordinates draw the board by sequential index
selection (:mod:`pokerlab.core.deck`). The integrand is discontinuous, so no particular
convergence rate is guaranteed.

A single scrambled sequence has no sigma/sqrt(N) standard error. ``R`` independent
scramblings give independent unbiased estimates; their mean is the estimator and
SE = sd(estimates) / sqrt(R), with a t interval on R - 1 degrees of freedom.

References: Owen (1995), "Randomly permuted (t,m,s)-nets and (t,s)-sequences";
Glasserman (2004), chapter 5.
"""

import math
import time
from typing import Final

import numpy as np
from scipy.stats import qmc

from pokerlab.probability.intervals import Interval, student_t
from pokerlab.probability.monte_carlo import (
    DealSampler,
    Estimate,
    NotApplicableError,
    Seed,
    play,
    shares,
)

DEFAULT_SCRAMBLES: Final = 32


def quasi_monte_carlo(
    sampler: DealSampler,
    n: int,
    seed: Seed,
    *,
    scrambles: int = DEFAULT_SCRAMBLES,
    level: float = 0.95,
) -> Estimate:
    """Scrambled-Sobol estimate using ``scrambles * 2**m <= n`` points.

    ``2**m`` is the largest power of two with that property, preserving the balance of the
    sequence. With ``scrambles = 1`` the standard error is undefined (NaN).
    """
    if scrambles < 1 or n < scrambles:
        raise ValueError("need scrambles >= 1 and at least one point per scramble")
    if sampler.spot.unknown == 0:
        raise NotApplicableError("the board is complete: there is no card to draw")
    start = time.process_time()
    joint = sampler.require_joint()
    deal_dimension = 1 if joint.count > 1 else 0
    dimensions = deal_dimension + sampler.spot.unknown
    m = int(math.log2(n // scrambles))
    points = 1 << m
    parent = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
    # Construct children explicitly so that a SeedSequence argument is not mutated.
    children = [
        np.random.SeedSequence(parent.entropy, spawn_key=(*parent.spawn_key, i))
        for i in range(scrambles)
    ]
    means = np.empty(scrambles)
    for r, child in enumerate(children):
        engine = qmc.Sobol(
            dimensions, scramble=True, rng=np.random.Generator(np.random.PCG64(child))
        )
        u = engine.random_base2(m)
        deal = u[:, 0] if deal_dimension else np.zeros(points)
        ways, _ = play(sampler, sampler.holes_from_uniforms(deal), u[:, deal_dimension:])
        means[r] = shares(ways[:, 0]).mean()
    estimate = float(means.mean())
    if scrambles > 1:
        se = float(means.std(ddof=1) / math.sqrt(scrambles))
        interval = student_t(estimate, se, scrambles - 1, level)
    else:
        se = math.nan
        interval = Interval(math.nan, math.nan)
    used = scrambles * points
    return Estimate(
        method="qmc",
        estimate=estimate,
        se=se,
        samples=used,
        evaluations=used * sampler.spot.players,
        cpu_seconds=time.process_time() - start,
        interval=interval,
        diagnostics={"scrambles": float(scrambles), "points_per_scramble": float(points)},
    )

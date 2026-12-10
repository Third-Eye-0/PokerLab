"""Variance-reduction estimators of equity and the estimator registry.

References: Glasserman, *Monte Carlo Methods in Financial Engineering* (2004), chapter 4.
"""

import math
import time
from collections.abc import Callable
from typing import Final

import numpy as np
from scipy import stats

from pokerlab.core.card import COMBOS
from pokerlab.probability.intervals import wald
from pokerlab.probability.monte_carlo import (
    DealSampler,
    Estimate,
    FloatArray,
    IntArray,
    NotApplicableError,
    Seed,
    check_samples,
    generator,
    mean_and_se,
    plain,
    play,
    play_conditional,
    shares,
)
from pokerlab.probability.qmc import quasi_monte_carlo

PILOT_FRACTION: Final = 0.2
DEFENSIVE_WEIGHT: Final = 0.5
"""Weight kept on the non-adaptive design in both pilot-based estimators.

A pilot that observes no variance somewhere (rare outcomes) must not starve it: the main
stage would never see the variance and the reported SE would be far too small. Mixing
with the non-adaptive design at weight a bounds the second moment, hence the variance, by
about 1/a times the non-adaptive one; a = 1/2 caps that factor at two.
"""


def _require_cards(sampler: DealSampler) -> None:
    if sampler.spot.unknown == 0:
        raise NotApplicableError("the board is complete: there is no card to draw")


# --- 1. Conditional Monte Carlo -------------------------------------------------------


def conditional(sampler: DealSampler, n: int, seed: Seed, *, level: float = 0.95) -> Estimate:
    """Rao-Blackwellised estimator: average of E[X | deal, all board cards but the last].

    By the law of total variance Var(E[X | Z]) <= Var(X). From the flop this samples the
    turn and enumerates every river.
    """
    check_samples(n)
    _require_cards(sampler)
    start = time.process_time()
    rng = generator(seed)
    holes = sampler.sample(rng, n)
    out = play_conditional(sampler, holes, rng.random((n, sampler.spot.unknown - 1)))
    hero, se = mean_and_se(out[:, 0, 2])
    equity_all = out[:, :, 2].mean(axis=0)
    all_se = out[:, :, 2].std(axis=0, ddof=1) / math.sqrt(n)
    win, tie = out[:, :, 0].mean(axis=0), out[:, :, 1].mean(axis=0)
    elapsed = time.process_time() - start
    last_cards = sampler.available.size - 2 * sampler.spot.players - (sampler.spot.unknown - 1)
    return Estimate(
        method="conditional",
        estimate=hero,
        se=se,
        samples=n,
        evaluations=n * sampler.spot.players * last_cards,
        cpu_seconds=elapsed,
        interval=wald(hero, se, level),
        win=win,
        tie=tie,
        equity_all=equity_all,
        equity_all_se=all_se,
        diagnostics={"final_cards_enumerated": float(last_cards)},
    )


# --- 2. Stratified sampling -----------------------------------------------------------


def allocate(weights: FloatArray, total: int, minimum: int = 2) -> IntArray:
    """Split ``total`` samples in proportion to ``weights``, each stratum getting ``minimum``.

    Largest-remainder rounding, followed by moving samples from the most over-allocated
    strata to those below the minimum.
    """
    size = weights.shape[0]
    if total < minimum * size:
        raise ValueError(f"need at least {minimum * size} samples for {size} strata")
    target = total * weights / weights.sum()
    counts: IntArray = np.floor(target).astype(np.int64)
    order = np.argsort(counts - target, kind="stable")
    counts[order[: total - int(counts.sum())]] += 1
    short = np.maximum(minimum - counts, 0)
    counts += short
    for _ in range(int(short.sum())):
        excess = np.where(counts > minimum, counts - target, -np.inf)
        counts[int(np.argmax(excess))] -= 1
    return counts


def turn_strata(sampler: DealSampler) -> tuple[IntArray, FloatArray, list[FloatArray]]:
    """Strata on the next board card.

    Returns the cards ``c`` with positive probability, their probabilities P(c), and for
    each the distribution function of the deal conditional on ``c``. Because every deal
    leaves the same number of unseen cards, P(c) is proportional to the total probability
    of the deals not holding ``c``.
    """
    _require_cards(sampler)
    joint = sampler.require_joint()
    holes = COMBOS[joint.deals].reshape(joint.count, -1)
    held = np.zeros(52)
    for column in range(holes.shape[1]):
        held += np.bincount(holes[:, column], weights=joint.probabilities, minlength=52)
    mass = np.clip(1.0 - held[sampler.available], 0.0, None)
    keep = mass > 1e-12
    cards = sampler.available[keep]
    probabilities = mass[keep] / mass[keep].sum()
    conditionals = []
    for card in cards:
        weights = joint.probabilities * ~(holes == card).any(axis=1)
        cumulative = np.cumsum(weights)
        cumulative /= cumulative[-1]
        conditionals.append(cumulative)
    return cards, probabilities, conditionals


def _sample_strata(
    sampler: DealSampler,
    rng: np.random.Generator,
    cards: IntArray,
    conditionals: list[FloatArray],
    counts: IntArray,
) -> list[FloatArray]:
    """Hero pot shares, one array per stratum."""
    joint = sampler.require_joint()
    index = np.concatenate(
        [
            np.searchsorted(cdf, rng.random(int(k)), side="right")
            for cdf, k in zip(conditionals, counts, strict=True)
        ]
    )
    total = index.shape[0]
    first = np.repeat(cards, counts)
    ways, _ = play(
        sampler, COMBOS[joint.deals[index]], rng.random((total, sampler.spot.unknown - 1)), first
    )
    return np.split(shares(ways[:, 0]), np.cumsum(counts)[:-1])


def _stratified_estimate(
    method: str,
    probabilities: FloatArray,
    strata: list[FloatArray],
    samples: int,
    players: int,
    start: float,
    level: float,
    pilot: int = 0,
) -> Estimate:
    means = np.array([s.mean() for s in strata])
    variances = np.array([s.var(ddof=1) / s.shape[0] for s in strata])
    estimate = float(probabilities @ means)
    se = float(math.sqrt(probabilities**2 @ variances))
    return Estimate(
        method=method,
        estimate=estimate,
        se=se,
        samples=samples,
        evaluations=samples * players,
        cpu_seconds=time.process_time() - start,
        interval=wald(estimate, se, level),
        diagnostics={"strata": float(len(strata)), "pilot_samples": float(pilot)},
    )


def stratified_proportional(
    sampler: DealSampler, n: int, seed: Seed, *, level: float = 0.95
) -> Estimate:
    """Stratify on the next board card with n_c proportional to P(c).

    p_hat = sum_c P(c) mean_c,  Var = sum_c P(c)^2 s_c^2 / n_c.
    """
    start = time.process_time()
    rng = generator(seed)
    cards, probabilities, conditionals = turn_strata(sampler)
    counts = allocate(probabilities, n)
    strata = _sample_strata(sampler, rng, cards, conditionals, counts)
    return _stratified_estimate(
        "stratified_proportional", probabilities, strata, n, sampler.spot.players, start, level
    )


def stratified_neyman(
    sampler: DealSampler,
    n: int,
    seed: Seed,
    *,
    level: float = 0.95,
    pilot_fraction: float = PILOT_FRACTION,
) -> Estimate:
    """Neyman allocation with s_c estimated from a pilot, floored by proportional.

    n_c is proportional to  a P(c) + (1 - a) P(c) s_c / sum_c P(c) s_c,  with
    a = ``DEFENSIVE_WEIGHT``. The pure rule n_c ~ P(c) s_c is the case a = 0.

    The pilot consumes about ``pilot_fraction`` of the ``n`` samples (at least two per
    stratum). Pilot draws are used only to choose the allocation, so the main-stage
    estimator stays unbiased; the pilot counts towards samples and CPU time.
    """
    if not 0.0 < pilot_fraction < 1.0:
        raise ValueError("pilot_fraction must be in (0, 1)")
    start = time.process_time()
    rng = generator(seed)
    cards, probabilities, conditionals = turn_strata(sampler)
    pilot_total = max(2 * cards.size, round(pilot_fraction * n))
    if n - pilot_total < 2 * cards.size:
        raise ValueError(f"need at least {4 * cards.size} samples for Neyman allocation")
    pilot_counts = allocate(probabilities, pilot_total)
    pilot = _sample_strata(sampler, rng, cards, conditionals, pilot_counts)
    spread = probabilities * np.array([s.std(ddof=1) for s in pilot])
    weights = probabilities
    if spread.sum() > 0:
        weights = DEFENSIVE_WEIGHT * probabilities + (1 - DEFENSIVE_WEIGHT) * spread / spread.sum()
    counts = allocate(weights, n - pilot_total)
    strata = _sample_strata(sampler, rng, cards, conditionals, counts)
    return _stratified_estimate(
        "stratified_neyman",
        probabilities,
        strata,
        n,
        sampler.spot.players,
        start,
        level,
        pilot_total,
    )


# --- 3. Control variate ---------------------------------------------------------------


def flush_probability(sampler: DealSampler) -> float:
    """E[Y] for Y = 1 if the first player's seven cards hold at least five of one suit.

    For each deal the number of cards of a suit among the remaining board cards is
    hypergeometric; at most one suit can reach five, so the suit probabilities add.
    """
    joint = sampler.require_joint()
    holes = COMBOS[joint.deals]
    draws = sampler.spot.unknown
    unseen = sampler.available.size - 2 * sampler.spot.players
    total = np.zeros(joint.count)
    for suit in range(4):
        have = (holes[:, 0, :] % 4 == suit).sum(axis=1) + int((sampler.board % 4 == suit).sum())
        left = int((sampler.available % 4 == suit).sum()) - (holes % 4 == suit).sum(axis=(1, 2))
        total += stats.hypergeom.sf(4 - have, unseen, left, draws)
    return float(joint.probabilities @ total)


def control_variate(sampler: DealSampler, n: int, seed: Seed, *, level: float = 0.95) -> Estimate:
    """p_cv = X_bar - c (Y_bar - E[Y]) with c = Cov(X, Y) / Var(Y) estimated from the sample.

    Y is the flush indicator of :func:`flush_probability`. Estimating c from the same
    sample introduces a bias of order 1/n. The standard error uses the residual
    X - c Y with two degrees of freedom removed.
    """
    check_samples(n, 3)
    _require_cards(sampler)
    start = time.process_time()
    expected = flush_probability(sampler)
    if expected < 1e-12 or expected > 1 - 1e-12:
        raise NotApplicableError("the flush indicator is constant in this spot")
    rng = generator(seed)
    holes = sampler.sample(rng, n)
    ways, flush = play(sampler, holes, rng.random((n, sampler.spot.unknown)))
    x = shares(ways[:, 0])
    y = flush.astype(np.float64)
    dy = y - y.mean()
    spread = float(dy @ dy)
    c = float((x - x.mean()) @ dy) / spread if spread > 0 else 0.0
    estimate = float(x.mean() - c * (y.mean() - expected))
    residual = x - x.mean() - c * dy
    se = math.sqrt(float(residual @ residual) / (n - 2) / n)
    x_spread = float((x - x.mean()) @ (x - x.mean()))
    correlation = c * math.sqrt(spread / x_spread) if x_spread > 0 else 0.0
    return Estimate(
        method="control_variate",
        estimate=estimate,
        se=se,
        samples=n,
        evaluations=n * sampler.spot.players,
        cpu_seconds=time.process_time() - start,
        interval=wald(estimate, se, level),
        diagnostics={"c": c, "expected_y": expected, "correlation": correlation},
    )


# --- 4. Importance sampling -----------------------------------------------------------


def uniform_proposal(sampler: DealSampler) -> FloatArray:
    """q uniform over the deals in the support of the target."""
    joint = sampler.require_joint()
    return np.full(joint.count, 1.0 / joint.count)


def pilot_proposal(
    sampler: DealSampler,
    pilot: int,
    rng: np.random.Generator,
    *,
    defensive: float = DEFENSIVE_WEIGHT,
) -> FloatArray:
    """Defensive mixture q = a pi + (1 - a) q*, with q*(d) ~ pi(d) sqrt(E[X^2 | d]).

    q* minimises the variance of the plain importance estimator over deals. E[X^2 | d] is
    estimated from ``pilot`` draws taken from pi, shrunk towards the pooled mean with one
    pseudo-observation. The mixture bounds the weights pi/q by 1/a.
    """
    joint = sampler.require_joint()
    index = np.searchsorted(np.cumsum(joint.probabilities)[:-1], rng.random(pilot), side="right")
    ways, _ = play(sampler, COMBOS[joint.deals[index]], rng.random((pilot, sampler.spot.unknown)))
    squares = shares(ways[:, 0]) ** 2
    pooled = float(squares.mean())
    sums = np.bincount(index, weights=squares, minlength=joint.count)
    visits = np.bincount(index, minlength=joint.count)
    optimal = joint.probabilities * np.sqrt((sums + pooled) / (visits + 1))
    if optimal.sum() <= 0:
        return joint.probabilities.copy()
    result: FloatArray = defensive * joint.probabilities + (1 - defensive) * (
        optimal / optimal.sum()
    )
    return result


def importance_sampling(
    sampler: DealSampler,
    n: int,
    seed: Seed,
    *,
    self_normalised: bool = False,
    proposal: FloatArray | None = None,
    level: float = 0.95,
) -> Estimate:
    """Sample deals from q and reweight by w = pi/q.

    Plain: (1/N) sum w_i X_i. Self-normalised: sum w_i X_i / sum w_i, whose standard
    error follows from the delta method: sqrt(sum w_i^2 (X_i - p)^2) / sum w_i.
    Effective sample size: (sum w)^2 / sum w^2.

    Without an explicit ``proposal`` (probabilities over the joint deals) a pilot of
    about 20% of ``n`` builds :func:`pilot_proposal`; it counts towards samples and time.
    """
    check_samples(n, 4)
    _require_cards(sampler)
    start = time.process_time()
    joint = sampler.require_joint()
    if joint.count < 2:
        raise NotApplicableError("a single deal leaves nothing to reweight")
    rng = generator(seed)
    pilot = 0
    if proposal is None:
        pilot = max(2, round(PILOT_FRACTION * n))
        q = pilot_proposal(sampler, pilot, rng)
    else:
        q = np.asarray(proposal, dtype=np.float64)
        if q.shape != (joint.count,) or np.any(q < 0) or not math.isclose(float(q.sum()), 1.0):
            raise ValueError("proposal must be a probability vector over the joint deals")
        if np.any((joint.probabilities > 0) & (q <= 0)):
            raise ValueError("the proposal must cover the support of the target")
    main = n - pilot
    cumulative = np.cumsum(q)
    cumulative /= cumulative[-1]
    index = np.searchsorted(cumulative[:-1], rng.random(main), side="right")
    ways, _ = play(sampler, COMBOS[joint.deals[index]], rng.random((main, sampler.spot.unknown)))
    x = shares(ways[:, 0])
    w = joint.probabilities[index] / q[index]
    if self_normalised:
        estimate = float(w @ x / w.sum())
        se = float(math.sqrt(float((w * (x - estimate)) @ (w * (x - estimate)))) / w.sum())
    else:
        estimate, se = mean_and_se(w * x)
    ess = float(w.sum() ** 2 / (w @ w))
    return Estimate(
        method="importance_self_normalised" if self_normalised else "importance",
        estimate=estimate,
        se=se,
        samples=n,
        evaluations=n * sampler.spot.players,
        cpu_seconds=time.process_time() - start,
        interval=wald(estimate, se, level),
        diagnostics={
            "ess": ess,
            "ess_fraction": ess / main,
            "max_weight": float(np.max(w)),
            "pilot_samples": float(pilot),
        },
    )


def _self_normalised(sampler: DealSampler, n: int, seed: Seed) -> Estimate:
    return importance_sampling(sampler, n, seed, self_normalised=True)


# --- Registry -------------------------------------------------------------------------

Estimator = Callable[[DealSampler, int, Seed], Estimate]

ESTIMATORS: Final[dict[str, Estimator]] = {
    "plain": plain,
    "conditional": conditional,
    "stratified_proportional": stratified_proportional,
    "stratified_neyman": stratified_neyman,
    "control_variate": control_variate,
    "importance": importance_sampling,
    "importance_self_normalised": _self_normalised,
    "qmc": quasi_monte_carlo,
}


def run_estimator(method: str, sampler: DealSampler, n: int, seed: Seed) -> Estimate:
    """Run a registered estimator by name."""
    if method not in ESTIMATORS:
        raise ValueError(f"unknown method {method!r}; choose from {', '.join(ESTIMATORS)}")
    return ESTIMATORS[method](sampler, n, seed)

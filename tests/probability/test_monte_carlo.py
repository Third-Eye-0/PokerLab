"""Monte Carlo validation against exact enumeration and closed forms."""

import itertools
import math
from collections import Counter

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from scipy import stats

from pokerlab.core.card import COMBOS
from pokerlab.core.deck import draw_card
from pokerlab.probability import monte_carlo
from pokerlab.probability.enumeration import joint_deals
from pokerlab.probability.intervals import wilson
from pokerlab.probability.monte_carlo import DealSampler, NotApplicableError, plain, play
from pokerlab.probability.qmc import quasi_monte_carlo
from pokerlab.probability.variance_reduction import (
    ESTIMATORS,
    allocate,
    conditional,
    control_variate,
    flush_probability,
    importance_sampling,
    run_estimator,
    turn_strata,
    uniform_proposal,
)
from tests.support.exact_moments import exact, second_moment
from tests.support.reference_evaluator import score
from tests.support.spots import SEED_ROOT, VALIDATION_SPOTS, spot

# --- Card drawing and kernels ---------------------------------------------------------


@given(st.integers(1, 52), st.floats(0, 1, exclude_max=True))
def test_draw_card_is_sequential_index_selection(size: int, u: float) -> None:
    deck = np.arange(100, 100 + size, dtype=np.int64)
    expected = list(range(100, 100 + size))
    card = draw_card(deck, size, u)
    assert card == expected.pop(min(int(u * size), size - 1))
    assert deck[: size - 1].tolist() == expected


def test_play_matches_a_pure_python_replay() -> None:
    sampler = DealSampler(spot(("AsKs", "QQ, 76s", "JdTd"), "Qs7h"))
    rng = np.random.default_rng(1)
    holes = sampler.sample(rng, 200)
    uniforms = rng.random((200, 3))
    ways, flush = play(sampler, holes, uniforms)
    for i in range(200):
        held = set(holes[i].ravel().tolist())
        deck = [c for c in sampler.available.tolist() if c not in held]
        board = list(sampler.board.tolist())
        board += [deck.pop(int(u * len(deck))) for u in uniforms[i]]
        keys = [score((*h, *board)) for h in holes[i].tolist()]
        winners = keys.count(max(keys))
        assert ways[i].tolist() == [winners if k == max(keys) else 0 for k in keys]
        suits = Counter(c % 4 for c in (*holes[i, 0].tolist(), *board))
        assert flush[i] == (max(suits.values()) >= 5)


@pytest.mark.parametrize("rejection", [False, True])
def test_deals_follow_the_product_weight_distribution(
    rejection: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    if rejection:
        monkeypatch.setattr(monte_carlo, "MAX_JOINT_PRODUCT", 0)
    case = spot(("AA:0.2, KQs", "AKs, QQ:0.5"), "AsKd2c")
    sampler = DealSampler(case)
    assert (sampler.joint is None) is rejection
    deals, weights = joint_deals(case.ranges, case.blocked_mask)
    index = {tuple(map(tuple, COMBOS[d].tolist())): i for i, d in enumerate(deals)}
    n = 200_000
    drawn = sampler.sample(np.random.default_rng(5), n)
    counts = np.zeros(len(index))
    for key, k in Counter(tuple(map(tuple, h)) for h in drawn.tolist()).items():
        counts[index[key]] = k  # a KeyError would mean an impossible deal was drawn
    assert stats.chisquare(counts, n * weights / weights.sum()).pvalue > 1e-3


# --- Wilson coverage over 1,000 replicates at N >= 1,000 -------------------


@pytest.mark.parametrize(
    ("name", "event"),
    [
        ("flop_draw", "win"),
        ("preflop_coinflip", "win"),
        ("flop_range", "win"),
        ("preflop_multiway", "win"),
        ("flop_draw", "equity"),
        ("preflop_coinflip", "equity"),
    ],
)
def test_wilson_coverage(name: str, event: str) -> None:
    case = spot(*VALIDATION_SPOTS[name])
    result = exact(case)
    truth = float(result.win[0] if event == "win" else result.equity[0])
    if event == "equity":  # only meaningful where ties barely reduce the variance
        assert second_moment(result) - truth**2 > 0.97 * truth * (1 - truth)
    sampler = DealSampler(case)
    n, replicates = 1000, 1000
    covered = 0
    for seed in np.random.SeedSequence((SEED_ROOT, 2)).spawn(replicates):
        run = plain(sampler, n, seed)
        assert run.win is not None
        p_hat = float(run.win[0]) if event == "win" else run.estimate
        covered += wilson(p_hat, n).contains(truth)
    assert 0.935 <= covered / replicates <= 0.965


# --- Standard errors against exact estimator variances --------------------------------


def plain_variance(case_name: str, n: int) -> float:
    result = exact(spot(*VALIDATION_SPOTS[case_name]))
    return (second_moment(result) - float(result.equity[0]) ** 2) / n


def conditional_variance(n: int) -> float:
    """Var(E[X | turn]) / n on the hand-vs-hand flop spot."""
    case = spot(*VALIDATION_SPOTS["flop_draw"])
    sampler = DealSampler(case)
    cards, probabilities, _ = turn_strata(sampler)
    means = np.array([exact(spot(("AsKs", "QhQd"), "JsTs2h" + _name(c))).equity[0] for c in cards])
    return float(probabilities @ means**2 - (probabilities @ means) ** 2) / n


def stratified_variance(n: int) -> float:
    """sum_c P(c)^2 sigma_c^2 / n_c on the flop spot with a range."""
    players, board = VALIDATION_SPOTS["flop_range"]
    cards, probabilities, _ = turn_strata(DealSampler(spot(players, board)))
    counts = allocate(probabilities, n)
    total = 0.0
    for card, p, k in zip(cards, probabilities, counts, strict=True):
        result = exact(spot(players, board + _name(card)))
        total += p**2 * (second_moment(result) - float(result.equity[0]) ** 2) / k
    return float(total)


def _name(card: int) -> str:
    return "23456789TJQKA"[card // 4] + "cdhs"[card % 4]


@pytest.mark.parametrize(
    ("method", "name"),
    [
        ("plain", "flop_range"),
        ("conditional", "flop_draw"),
        ("stratified_proportional", "flop_range"),
    ],
)
def test_replicate_variance_matches_exact_variance(method: str, name: str) -> None:
    n, replicates = 600, 600
    truth_variance = {
        "plain": lambda: plain_variance(name, n),
        "conditional": lambda: conditional_variance(n),
        "stratified_proportional": lambda: stratified_variance(n),
    }[method]()
    case = spot(*VALIDATION_SPOTS[name])
    sampler = DealSampler(case)
    runs = [
        run_estimator(method, sampler, n, s)
        for s in np.random.SeedSequence((SEED_ROOT, 3)).spawn(replicates)
    ]
    estimates = np.array([r.estimate for r in runs])
    statistic = (replicates - 1) * estimates.var(ddof=1) / truth_variance
    low, high = stats.chi2.ppf([0.0005, 0.9995], replicates - 1)
    assert low < statistic < high
    truth = float(exact(case).equity[0])
    assert abs(estimates.mean() - truth) < 4 * math.sqrt(truth_variance / replicates)
    assert np.mean([r.se**2 for r in runs]) == pytest.approx(truth_variance, rel=0.05)


@pytest.mark.parametrize("method", list(ESTIMATORS))
def test_reported_standard_error_matches_replicate_spread(method: str) -> None:
    case = spot(*VALIDATION_SPOTS["flop_range"])
    sampler = DealSampler(case)
    replicates, n = 400, 2048
    runs = [
        run_estimator(method, sampler, n, s)
        for s in np.random.SeedSequence((SEED_ROOT, 4)).spawn(replicates)
    ]
    estimates = np.array([r.estimate for r in runs])
    ratio = np.mean([r.se**2 for r in runs]) / estimates.var(ddof=1)
    assert 0.75 < ratio < 1.35
    truth = float(exact(case).equity[0])
    assert abs(estimates.mean() - truth) < 4 * estimates.std(ddof=1) / math.sqrt(replicates)


def test_conditioning_never_increases_variance() -> None:
    for name in ("flop_draw", "flop_range"):
        sampler = DealSampler(spot(*VALIDATION_SPOTS[name]))
        assert conditional(sampler, 20_000, 1).se < plain(sampler, 20_000, 1).se


def test_conditional_is_exact_on_the_turn_with_known_hands() -> None:
    case = spot(("AsKs", "QhQd"), "JsTs2h3c")
    run = conditional(DealSampler(case), 10, 1)
    assert run.se == 0.0
    assert run.estimate == pytest.approx(float(exact(case).equity[0]))


# --- Control variate ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("players", "board"),
    [
        (("AsKs", "QQ+, JTs:0.5, 87s"), "Qs7s2d"),
        (("AhKd", "QhJh, 22:0.4"), "Th7h2c"),
        (("AsKs", "QhQd", "7s6s"), "Js2s3h4d"),
    ],
)
def test_flush_probability_by_brute_force(players: tuple[str, ...], board: str) -> None:
    case = spot(players, board)
    deals, weights = joint_deals(case.ranges, case.blocked_mask)
    total = 0.0
    for deal, weight in zip(deals, weights, strict=True):
        holes = COMBOS[deal].tolist()
        used = {*case.board, *(c for h in holes for c in h)}
        deck = [c for c in range(52) if c not in used]
        runouts = list(itertools.combinations(deck, case.unknown))
        hits = sum(
            max(Counter(c % 4 for c in (*holes[0], *case.board, *r)).values()) >= 5 for r in runouts
        )
        total += weight * hits / len(runouts)
    assert flush_probability(DealSampler(case)) == pytest.approx(total / weights.sum(), abs=1e-12)


def test_control_variate_reduces_variance_on_a_flush_draw() -> None:
    sampler = DealSampler(spot(*VALIDATION_SPOTS["flop_draw"]))
    run = control_variate(sampler, 50_000, 2)
    assert run.se < 0.85 * plain(sampler, 50_000, 2).se
    assert run.diagnostics["correlation"] > 0.5


def test_control_variate_not_applicable_when_indicator_is_constant() -> None:
    with pytest.raises(NotApplicableError, match="constant"):
        control_variate(DealSampler(spot(("AsKh", "QQ"), "Ac7d2s9h")), 100, 1)


# --- Importance sampling --------------------------------------------------------------


def test_proposal_equal_to_target_gives_unit_weights() -> None:
    sampler = DealSampler(spot(*VALIDATION_SPOTS["preflop_weighted"]))
    joint = sampler.require_joint()
    for self_normalised in (False, True):
        run = importance_sampling(
            sampler, 1000, 3, proposal=joint.probabilities, self_normalised=self_normalised
        )
        assert run.diagnostics["ess"] == pytest.approx(1000)
        assert run.diagnostics["max_weight"] == pytest.approx(1)


@pytest.mark.parametrize("self_normalised", [False, True])
def test_uniform_proposal_is_consistent_and_loses_effective_samples(self_normalised: bool) -> None:
    case = spot(*VALIDATION_SPOTS["preflop_weighted"])
    sampler = DealSampler(case)
    run = importance_sampling(
        sampler, 100_000, 4, proposal=uniform_proposal(sampler), self_normalised=self_normalised
    )
    assert abs(run.estimate - float(exact(case).equity[0])) < 4 * run.se
    assert 0.3 < run.diagnostics["ess_fraction"] < 0.99


def test_proposal_must_cover_the_target() -> None:
    sampler = DealSampler(spot(("AsKs", "QQ"), "2c7d9h"))
    proposal = uniform_proposal(sampler)
    proposal[1] += proposal[0]
    proposal[0] = 0.0
    with pytest.raises(ValueError, match="support"):
        importance_sampling(sampler, 100, 1, proposal=proposal)
    with pytest.raises(ValueError, match="probability vector"):
        importance_sampling(sampler, 100, 1, proposal=proposal * 2)


# --- Stratification, QMC and general behaviour ----------------------------------------


@given(
    st.lists(st.floats(0, 1), min_size=2, max_size=50).filter(lambda w: sum(w) > 0.01),
    st.integers(0, 5000),
)
def test_allocation(weights: list[float], extra: int) -> None:
    total = 2 * len(weights) + extra
    counts = allocate(np.array(weights), total)
    assert counts.sum() == total
    assert np.min(counts) >= 2


def test_allocation_is_proportional() -> None:
    assert allocate(np.array([0.5, 0.3, 0.2]), 1000).tolist() == [500, 300, 200]
    with pytest.raises(ValueError, match="at least"):
        allocate(np.ones(5), 9)


def test_qmc_uses_balanced_point_sets_and_does_not_mutate_the_seed() -> None:
    sampler = DealSampler(spot(*VALIDATION_SPOTS["flop_range"]))
    seed = np.random.SeedSequence(9)
    first = quasi_monte_carlo(sampler, 5000, seed)
    second = quasi_monte_carlo(sampler, 5000, seed)
    assert first.estimate == second.estimate
    assert first.samples == 32 * 128
    single = quasi_monte_carlo(sampler, 4096, 9, scrambles=1)
    assert single.samples == 4096
    assert math.isnan(single.se)


@pytest.mark.parametrize("method", list(ESTIMATORS))
def test_same_seed_same_result(method: str) -> None:
    sampler = DealSampler(spot(*VALIDATION_SPOTS["flop_range"]))
    a, b = (run_estimator(method, sampler, 2000, 42) for _ in range(2))
    assert (a.estimate, a.se, a.samples) == (b.estimate, b.se, b.samples)
    assert run_estimator(method, sampler, 2000, 43).estimate != a.estimate
    assert a.samples <= 2000


@pytest.mark.parametrize("method", [m for m in ESTIMATORS if m != "plain"])
def test_complete_board_leaves_only_plain(method: str) -> None:
    sampler = DealSampler(spot(*VALIDATION_SPOTS["river_range"]))
    with pytest.raises(NotApplicableError):
        run_estimator(method, sampler, 1000, 1)


def test_unknown_method() -> None:
    with pytest.raises(ValueError, match="unknown method"):
        run_estimator("magic", DealSampler(spot(("AsKs", "QQ"))), 10, 1)


@pytest.mark.parametrize(
    ("method", "players", "board"),
    [
        ("stratified_neyman", ("7s7h", "AA, KK:0.5"), "7d7c2s"),
        ("importance", ("2c2d", "AA"), "Ah7s9d"),
    ],
)
def test_adaptive_standard_errors_are_not_starved(
    method: str, players: tuple[str, ...], board: str
) -> None:
    """A pilot that sees no variance must not leave the main stage blind to it.

    On near-deterministic spots the typical (median) reported SE has to be of the order of
    the actual spread of the estimates.
    """
    sampler = DealSampler(spot(players, board))
    runs = [
        run_estimator(method, sampler, 16_384, s)
        for s in np.random.SeedSequence((SEED_ROOT, 5)).spawn(300)
    ]
    spread = np.std([r.estimate for r in runs], ddof=1)
    typical = np.median([r.se for r in runs])
    assert typical / spread > (0.5 if method == "stratified_neyman" else 0.8)


@pytest.mark.parametrize("method", list(ESTIMATORS))
def test_every_estimate_carries_the_wilson_interval_of_its_used_samples(method: str) -> None:
    sampler = DealSampler(spot(*VALIDATION_SPOTS["flop_range"]))
    run = run_estimator(method, sampler, 4096, 8)
    used = run.samples - int(run.diagnostics.get("pilot_samples", 0))
    if method in ("stratified_neyman", "importance", "importance_self_normalised"):
        assert used < run.samples
    else:
        assert used == run.samples
    assert run.wilson_interval == wilson(run.estimate, used)

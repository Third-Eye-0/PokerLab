"""Beta-Binomial statistics, empirical Bayes, changepoints and profiling."""

import itertools
import math

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.special import betaln

from pokerlab.opponent.bots import STYLES, BoardPool, sample_player, simulate_matches
from pokerlab.opponent.changepoint import alarms, run_lengths
from pokerlab.opponent.hierarchical import fit, log_marginal
from pokerlab.opponent.profiling import TYPES, fit_types
from pokerlab.opponent.records import ActionRecord, HandRecord
from pokerlab.opponent.stats import Beta, count_stats, hand_outcomes

# Fixed before the first run; not to be changed to make a test pass.
ALPHA, BETA, PLAYERS, TRIALS, SEED = 6.0, 14.0, 400, 80, 20261205


def population(
    rng: np.random.Generator,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    rates = rng.beta(ALPHA, BETA, PLAYERS)
    return rng.binomial(TRIALS, rates), np.full(PLAYERS, TRIALS)


@pytest.mark.xfail(
    reason="Not met at the pre-registered seed: z(alpha) = -2.19, z(beta) = -1.94. The "
    "estimator is calibrated (2 SE coverage about 96% over 3,000 replicates)."
)
def test_hierarchical_fit_recovers_alpha_and_beta_within_two_standard_errors() -> None:
    """The recovery check, literally: one fit at a seed fixed before the first run."""
    result = fit(*population(np.random.default_rng(SEED)))
    assert not result.degenerate
    assert abs(result.prior.alpha - ALPHA) <= 2 * result.se_alpha
    assert abs(result.prior.beta - BETA) <= 2 * result.se_beta


def test_standard_errors_have_the_right_coverage() -> None:
    inside = np.zeros(2)
    replicates = 300
    for child in np.random.SeedSequence(SEED).spawn(replicates):
        result = fit(*population(np.random.default_rng(child)))
        inside += [
            abs(result.prior.alpha - ALPHA) <= 2 * result.se_alpha,
            abs(result.prior.beta - BETA) <= 2 * result.se_beta,
        ]
    # Nominal 95.4%; the binomial SE with 300 replicates is 1.2 points.
    assert np.all(inside / replicates > 0.91)
    assert np.all(inside / replicates < 0.99)


def test_maximum_likelihood_and_no_overdispersion() -> None:
    successes, trials = population(np.random.default_rng(1))
    k, n = successes.astype(np.float64), trials.astype(np.float64)
    result = fit(k, n)
    a, b = result.prior.alpha, result.prior.beta
    best = log_marginal(a, b, k, n)
    for da, db in itertools.product((-0.01, 0.01), repeat=2):
        assert log_marginal(a * (1 + da), b * (1 + db), k, n) <= best + 1e-9
    same = fit(np.full(50, 20), np.full(50, 80))
    assert same.degenerate
    assert math.isnan(same.se_alpha)
    assert same.estimate(5, 5) == pytest.approx(0.25, abs=1e-3)


@settings(max_examples=200, deadline=None, derandomize=True)
@given(st.floats(0.1, 100), st.floats(0.1, 100), st.integers(0, 500), st.data())
def test_shrinkage_identity(a: float, b: float, n: int, data: st.DataObject) -> None:
    k = data.draw(st.integers(0, n))
    weight = n / (n + a + b)
    raw = k / n if n else 0.0
    expected = weight * raw + (1 - weight) * a / (a + b)
    assert Beta(a, b).posterior(k, n).mean == pytest.approx(expected, abs=1e-12)


def test_credible_interval_and_forgetting() -> None:
    posterior = Beta(1, 1).posterior(2, 2)
    low, high = posterior.interval(0.9)
    assert posterior.mean == 0.75  # two bluffs of two is not 100%
    assert low == pytest.approx(0.05 ** (1 / 3))
    assert high == pytest.approx(0.95 ** (1 / 3))
    assert Beta(2, 3).forget(4, 10, 1.0) == Beta(2, 3).posterior(4, 10)
    faded = Beta(2, 3)
    for _ in range(200):
        faded = faded.forget(5, 10, 0.9)
    assert faded.alpha == pytest.approx(50, rel=1e-6)  # k / (1 - decay): prior gone
    with pytest.raises(ValueError, match="successes"):
        Beta(1, 1).posterior(3, 2)


def brute_force_run_lengths(
    x: list[int], hazard: float, a: float, b: float
) -> npt.NDArray[np.float64]:
    """P(r_T) by summing over every placement of changepoints."""
    total = np.zeros(len(x) + 1)
    for cuts in itertools.product((0, 1), repeat=len(x)):
        weight = 1.0
        start = 0
        for t, cut in enumerate(cuts, 1):
            weight *= hazard if cut else 1 - hazard
            if cut or t == len(x):
                segment = x[start:t]
                ones = sum(segment)
                weight *= math.exp(betaln(a + ones, b + len(segment) - ones) - betaln(a, b))
                start = t
        last = max((t for t, cut in enumerate(cuts, 1) if cut), default=0)
        total[len(x) - last] += weight
    result: npt.NDArray[np.float64] = total / total.sum()
    return result


@pytest.mark.parametrize("seed", range(4))
def test_changepoint_recursion_matches_enumeration(seed: int) -> None:
    rng = np.random.default_rng(seed)
    x = [int(v) for v in rng.integers(0, 2, 10)]
    result = run_lengths(x, hazard=0.13, alpha=1.5, beta=0.7, prune=0.0)
    for t in range(1, 11):
        exact = brute_force_run_lengths(x[:t], 0.13, 1.5, 0.7)
        np.testing.assert_allclose(result.posterior[t - 1], exact, atol=1e-12)


def test_changepoint_is_located_after_a_switch() -> None:
    rng = np.random.default_rng(8)
    x = np.concatenate((rng.random(200) < 0.1, rng.random(200) < 0.9)).astype(int)
    result = run_lengths(x, hazard=0.01, prune=0.0)
    recent = result.recent(20)
    assert recent[189] < 0.2
    assert recent[214] > 0.9
    assert recent[299] < 0.3
    # 40 observations on, the most likely run starts next to the true switch.
    assert abs((240 - result.most_likely()[239]) - 200) <= 5
    # Alarms are rising edges after the burn-in; false alarms are measured in E2.3.
    found = alarms(x, hazard=0.01, window=20, threshold=0.5, burn_in=40)
    above = recent > 0.5
    assert found == [t for t in range(41, 401) if above[t - 1] and (t == 41 or not above[t - 2])]
    pruned = run_lengths(x, hazard=0.01)
    full = run_lengths(x, hazard=0.01, prune=0.0)
    np.testing.assert_allclose(pruned.recent(20), full.recent(20), atol=1e-8)
    with pytest.raises(ValueError, match="burn_in"):
        alarms(x, hazard=0.01, window=20, threshold=0.5, burn_in=5)


def action(seq: int, street: int, seat: int, name: str) -> ActionRecord:
    return ActionRecord(seq, street, seat, name, 0.0, 1.5, 0.0, True)


def test_statistics_of_one_hand_by_hand() -> None:
    record = HandRecord(
        0,
        (7, 9),
        ((0, 1), (2, 3)),
        (4, 5, 6),
        (
            action(0, 0, 0, "raise"),
            action(1, 0, 1, "call"),
            action(2, 1, 1, "check"),
            action(3, 1, 0, "bet"),
            action(4, 1, 1, "fold"),
        ),
        (False, False),
        (3.0, -3.0),
        100.0,
    )
    button = hand_outcomes(record, 0)
    blind = hand_outcomes(record, 1)
    assert button["vpip"] == button["pfr"] == (1, 1)
    assert (blind["vpip"], blind["pfr"], blind["three_bet"]) == ((1, 1), (0, 1), (0, 1))
    assert blind["fold_to_cbet"] == (1, 1)
    assert button["aggression"] == (1, 1)
    assert blind["went_to_showdown"] == (0, 1)
    totals = count_stats([record, record], [7])
    assert list(totals) == [7]
    assert totals[7]["pfr"] == (2, 2)


def test_profiling_assigns_each_style_its_own_type() -> None:
    rng = np.random.default_rng(4)
    pool = BoardPool(4, 100)
    styles = [STYLES[i % 4] for i in range(24)]
    models = {i: sample_player(s, rng, 0.5) for i, s in enumerate(styles)}
    records = simulate_matches(models, range(24), 600, pool, rng)
    counts = count_stats(records, list(range(24)))
    features = [
        [counts[i][s][0] / counts[i][s][1] for s in ("vpip", "pfr", "aggression")]
        for i in range(24)
    ]
    model = fit_types(features, seed=1)
    member = model.memberships(features)
    np.testing.assert_allclose(member.sum(axis=1), 1.0)
    for j, style in enumerate(TYPES):
        average = member[[i for i, s in enumerate(styles) if s == style]].mean(axis=0)
        assert int(np.argmax(average)) == j
        assert average[j] > 0.8

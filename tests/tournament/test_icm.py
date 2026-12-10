"""ICM methods against hand computation, enumeration, each other and a simulator."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import stats

from pokerlab.tournament import malmuth_weitzman
from pokerlab.tournament.icm_dp import finishing_probabilities, icm
from pokerlab.tournament.icm_mc import sample_icm
from pokerlab.tournament.icm_naive import equities as naive_equities
from pokerlab.tournament.icm_naive import finishing_probabilities as naive_places
from pokerlab.tournament.risk_premium import all_in
from pokerlab.tournament.simulator import simulate_places

STACKS = st.lists(st.floats(1, 1000), min_size=1, max_size=7)


def test_three_players_by_hand() -> None:
    """Stacks 50, 30, 20 and prizes 50, 30, 20.

    P(A second) = .3 * 5/7 + .2 * 5/8; P(B second) = .5 * 3/5 + .2 * 3/8.
    """
    first = np.array([0.5, 0.3, 0.2])
    second = np.array([0.3 * 5 / 7 + 0.2 * 5 / 8, 0.5 * 3 / 5 + 0.2 * 3 / 8, 0.0])
    second[2] = 1 - second[:2].sum()
    expected = 50 * first + 30 * second + 20 * (1 - first - second)
    for found in (
        naive_equities([50, 30, 20], [50, 30, 20]),
        icm([50, 30, 20], [50, 30, 20]).equity,
    ):
        assert found == pytest.approx(expected, abs=1e-12)
    assert expected[0] == pytest.approx(38.392857142857, abs=1e-9)


@pytest.mark.parametrize("n", range(2, 10))
def test_programme_equals_enumeration(n: int) -> None:
    stacks = np.random.default_rng(n).integers(1, 500, n)
    np.testing.assert_allclose(
        finishing_probabilities(stacks), naive_places(stacks), rtol=0, atol=1e-12
    )


@settings(max_examples=60, deadline=None)
@given(STACKS, st.floats(0.5, 100))
def test_invariants(stacks: list[float], extra: float) -> None:
    n = len(stacks)
    prizes = sorted(range(1, n + 1), reverse=True)
    result = icm(stacks, prizes)
    np.testing.assert_allclose(result.places.sum(axis=0), 1, atol=1e-9)
    np.testing.assert_allclose(result.places.sum(axis=1), 1, atol=1e-9)
    assert result.equity.sum() == pytest.approx(sum(prizes))
    np.testing.assert_allclose(result.places[:, 0], np.array(stacks) / sum(stacks), rtol=1e-9)
    richer = [stacks[0] + extra, *stacks[1:]]
    assert icm(richer, prizes).equity[0] >= result.equity[0] - 1e-9


def test_equal_stacks_share_equally() -> None:
    result = icm([7.0] * 9, [50, 30, 20])
    np.testing.assert_allclose(result.equity, 100 / 9)
    np.testing.assert_allclose(result.places, 1 / 9)


def test_busted_players() -> None:
    prizes = [60, 30, 10]
    result = icm([100, 0, 0], prizes, starting=[40, 40, 20])
    assert result.equity == pytest.approx([60, 30, 10])
    tied = icm([100, 0, 0], prizes, starting=[60, 20, 20])
    assert tied.equity == pytest.approx([60, 20, 20])
    with pytest.raises(ValueError, match="chips"):
        icm([0, 0], prizes[:2])


def test_monte_carlo_matches_the_programme() -> None:
    stacks = [500, 300, 120, 50, 30]
    prizes = [50, 30, 20]
    exact = icm(stacks, prizes)
    sampled = sample_icm(stacks, prizes, 400_000, np.random.default_rng(1))
    z = stats.norm.ppf(1 - 0.01 / (2 * (5 + 15)))
    assert np.all(np.abs(sampled.equity - exact.equity) <= z * sampled.standard_error)
    error = np.sqrt(exact.places[:, :3] * (1 - exact.places[:, :3]) / sampled.samples)
    assert np.all(np.abs(sampled.places - exact.places[:, :3]) <= z * error + 1e-12)
    again = sample_icm(stacks, prizes, 1000, np.random.default_rng(1))
    np.testing.assert_array_equal(
        again.equity, sample_icm(stacks, prizes, 1000, np.random.default_rng(1)).equity
    )


def test_simulated_win_probability_is_chip_proportional() -> None:
    """The only place where the chip process and Malmuth-Harville must agree."""
    stacks = np.array([50, 30, 15, 5])
    games = 200_000
    counts = simulate_places(stacks, games, np.random.default_rng(2))
    assert np.all(counts.sum(axis=0) == games)
    assert np.all(counts.sum(axis=1) == games)
    p = stacks / stacks.sum()
    z = stats.norm.ppf(1 - 0.01 / 8)
    assert np.all(np.abs(counts[:, 0] / games - p) <= z * np.sqrt(p * (1 - p) / games))


def test_two_player_simulation_is_exact_icm() -> None:
    counts = simulate_places([3, 1], 100_000, np.random.default_rng(4))
    assert counts[0, 0] / 100_000 == pytest.approx(0.75, abs=0.005)
    with pytest.raises(ValueError, match="whole"):
        simulate_places([1.5, 1], 10, np.random.default_rng(0))


def test_malmuth_weitzman() -> None:
    np.testing.assert_allclose(malmuth_weitzman.finishing_probabilities([3, 1])[:, 0], [0.75, 0.25])
    places = malmuth_weitzman.finishing_probabilities([5, 3, 2])
    np.testing.assert_allclose(places.sum(axis=0), 1)
    total = 1 / 5 + 1 / 3 + 1 / 2
    np.testing.assert_allclose(places[:, 2], np.array([1 / 5, 1 / 3, 1 / 2]) / total)
    assert malmuth_weitzman.equities([5, 3, 2], [1]).sum() == pytest.approx(1)


def test_all_in_with_two_players_is_chip_ev() -> None:
    spot = all_in([60, 40], [70, 30], 0, 1, posted=[1, 0.5])
    assert spot.required == pytest.approx(spot.chip_required)
    assert spot.chip_required == pytest.approx((59 - 20) / (100 - 20))
    assert spot.risk_premium == pytest.approx(0, abs=1e-12)


def test_bubble_creates_a_risk_premium() -> None:
    spot = all_in([3000, 3000, 3000, 1000], [50, 30, 20], 0, 1)
    assert spot.chip_required == pytest.approx(0.5)
    assert spot.risk_premium > 0.1
    assert spot.required == pytest.approx(spot.bubble_factor / (1 + spot.bubble_factor))
    assert spot.equity_fold == pytest.approx(spot.equity_now)
    winner_takes_all = all_in([3000, 3000, 3000, 1000], [100], 0, 1)
    assert winner_takes_all.bubble_factor == pytest.approx(1)


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (([1, 2], [1], 0, 0), "different"),
        (([1], [1], 0, 1), "two players"),
        (([1, 2], [1, 2], 0, 1), "increase"),
        (([1, 2], [1, 1], 0, 1), "worth more"),
    ],
)
def test_invalid(arguments: tuple[list[int], list[int], int, int], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        all_in(*arguments)

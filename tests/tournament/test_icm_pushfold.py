"""ICM push/fold: pot settlement, card tables, reductions to the chip game, and a
card-by-card simulation of the three-handed solution."""

import itertools

import numpy as np
import pytest

from pokerlab.core.card import COMBOS
from pokerlab.core.evaluator import evaluate_batch
from pokerlab.core.notation import parse_range
from pokerlab.game_theory.games.pushfold import PushFold, class_tables, solve_lp
from pokerlab.opponent.ranges import CELL, cell_label
from pokerlab.probability.enumeration import enumerate_equity
from pokerlab.tournament.icm_dp import icm
from pokerlab.tournament.icm_pushfold import FOLDED, settle, solve_blinds, solve_three_handed
from pokerlab.tournament.three_way import ORDERS, three_way_tables

LABELS = [cell_label(r, c) for r in range(13) for c in range(13)]
PRIZES = [50.0, 30.0, 20.0]


def after(stacks: list[float], committed: list[float], ranks: list[int]) -> list[float]:
    return list(settle(np.array(stacks, float), np.array(committed, float), ranks))


def test_side_pots_by_hand() -> None:
    # Short stack best: wins the main pot of 30; the middle hand wins the side pot of 20.
    assert after([10, 20, 30], [10, 20, 20], [2, 1, 0]) == [30, 20, 10]
    # Biggest hand takes everything.
    assert after([10, 20, 30], [10, 20, 20], [0, 1, 2]) == [0, 0, 60]
    # Tie for the main pot, the side pot to the covering winner.
    assert after([10, 20, 30], [10, 20, 20], [1, 0, 1]) == [15, 0, 45]
    # An uncalled bet returns to the bettor; a folded blind stays in the pot.
    assert after([10, 10, 10], [10, 0.5, 1], [0, FOLDED, FOLDED]) == [11.5, 9.5, 9]
    # A folded blind larger than a short all-in: the excess goes back.
    assert after([0.5 + 0.25, 10], [0.75, 1], [0, FOLDED]) == [1.5, 9.25]


def test_pair_ties_match_enumeration() -> None:
    equity, tie, _ = class_tables()
    for first, second in (("AA", "KK"), ("AKs", "AKo"), ("A2o", "A3o")):
        result = enumerate_equity([parse_range(first), parse_range(second)])
        i, j = LABELS.index(first), LABELS.index(second)
        assert equity[i, j] == pytest.approx(result.equity[0], abs=1e-12)
        assert tie[i, j] == pytest.approx(result.tie[0], abs=1e-12)


def test_triple_counts_by_brute_force() -> None:
    counts, _ = three_way_tables()
    assert counts.sum() == 1326 * 1225 * 1128
    for names in (("AA", "AKs", "AKo"), ("72o", "72o", "72o"), ("QQ", "JTs", "QJo")):
        i, j, k = (LABELS.index(n) for n in names)
        found = 0
        for a, b, c in itertools.product(*(np.flatnonzero(v == CELL) for v in (i, j, k))):
            found += len({*COMBOS[a], *COMBOS[b], *COMBOS[c]}) == 6
        assert counts[i, j, k] == found


@pytest.mark.parametrize("names", [("AA", "KK", "QQ"), ("AKs", "76s", "22"), ("AKo", "AKo", "T9s")])
def test_sampled_three_way_equity_against_enumeration(names: tuple[str, str, str]) -> None:
    """Pot shares implied by the 13 order probabilities against exact enumeration, within
    5 standard errors of 1,000 deals."""
    _, orders = three_way_tables()
    i, j, k = (LABELS.index(n) for n in names)
    p = orders[:, i, j, k].astype(np.float64)
    assert p.sum() == pytest.approx(1, abs=1e-5)
    exact = enumerate_equity([parse_range(n) for n in names]).equity
    for seat in range(3):
        share = np.array(
            [(o[seat] == max(o)) / sum(v == max(o) for v in o) for o in ORDERS], dtype=float
        )
        error = np.sqrt(max(p @ share**2 - (p @ share) ** 2, 1e-4) / 1000)
        assert p @ share == pytest.approx(exact[seat], abs=5 * error)


def test_order_table_is_consistent_under_seat_permutation() -> None:
    _, orders = three_way_tables()
    a, b, c = LABELS.index("AA"), LABELS.index("AKs"), LABELS.index("72o")
    for index, order in enumerate(ORDERS):
        swapped = ORDERS.index((order[1], order[0], order[2]))
        assert orders[index, a, b, c] == orders[swapped, b, a, c]


@pytest.mark.parametrize(
    ("stacks", "prizes"),
    [([10.0, 10.0], None), ([10.0, 10.0], [70, 30]), ([10.0, 10.0, 25.0, 7.0], [100])],
)
def test_linear_payoffs_reproduce_the_chip_equilibrium(
    stacks: list[float], prizes: list[float] | None
) -> None:
    """With two players, or a winner-take-all prize, equity is linear in chips, so the
    game is the chip push/fold game: the value lies within the best-response gains of its LP."""
    result = solve_blinds(stacks, prizes)
    assert result.converged
    lp = solve_lp(PushFold.at(10))
    pool = sum(stacks)
    if prizes is None:
        slope, base = 1.0, 0.0
    else:
        top, second = prizes[0], prizes[1] if len(prizes) > 1 else 0
        slope = (top - second) / pool
        base = second if len(stacks) == 2 else 0
    expected = base + slope * (10 + lp.value)
    low = expected - result.gains[0]
    high = expected + result.gains[1]
    assert low - 1e-9 <= result.values[0] <= high + 1e-9
    assert result.shares["small blind push"] == pytest.approx(0.583, abs=0.02)


def test_bubble_tightens_calling() -> None:
    chips = solve_blinds([10, 10, 10, 10], None)
    money = solve_blinds([10, 10, 10, 10], PRIZES)
    assert money.converged
    assert money.shares["big blind call"] < 0.5 * chips.shares["big blind call"]
    assert money.values.sum() == pytest.approx(100)
    assert chips.values.sum() == pytest.approx(40)
    assert money.values[2] == pytest.approx(money.values[3])


def simulate(
    stacks: list[float], prizes: list[float], strategies: dict[str, np.ndarray], deals: int
) -> tuple[np.ndarray, np.ndarray]:
    """Deal real cards, follow the strategies, settle and value every hand."""
    rng = np.random.default_rng(77)
    s = np.array(stacks, float)
    totals = np.zeros(s.size)
    squares = np.zeros(s.size)
    cards = np.argsort(rng.random((deals, 52)), axis=1)[:, :11]
    index = {tuple(sorted(c)): h for h, c in enumerate(COMBOS.tolist())}
    holes = cards[:, :6].reshape(deals, 3, 2)
    strength = np.stack(
        [evaluate_batch(np.hstack((holes[:, p], cards[:, 6:11]))) for p in range(3)], axis=1
    )
    uniform = rng.random((deals, 3))
    cache: dict[tuple[object, ...], np.ndarray] = {}
    for n in range(deals):
        i, j, k = (CELL[index[tuple(sorted(holes[n, p].tolist()))]] for p in range(3))
        committed = [0.0, 0.5, 1.0]
        live = [False, False, False]
        if uniform[n, 0] < strategies["button push"][i]:
            committed[0], live[0] = s[0], True
            if uniform[n, 1] < strategies["small blind call"][j]:
                committed[1], live[1] = min(s[1], s[0]), True
                if uniform[n, 2] < strategies["big blind overcall"][k]:
                    committed[2], live[2] = min(s[2], max(s[0], committed[1])), True
            elif uniform[n, 2] < strategies["big blind call v button"][k]:
                committed[2], live[2] = min(s[2], s[0]), True
        elif uniform[n, 1] < strategies["small blind push"][j]:
            committed[1], live[1] = s[1], True
            if uniform[n, 2] < strategies["big blind call v small"][k]:
                committed[2], live[2] = min(s[2], s[1]), True
        else:
            live[2] = True
        ranks = [int(strength[n, p]) if live[p] else FOLDED for p in range(3)] + [FOLDED]
        full = [*committed, 0.0]
        # The settlement depends on the strengths only through their order and who folded.
        order = tuple(np.unique(ranks, return_inverse=True)[1].tolist())
        key = (tuple(full), order, tuple(r == FOLDED for r in ranks))
        if key not in cache:
            cache[key] = icm(settle(s, np.array(full), ranks), prizes, s).equity
        totals += cache[key]
        squares += cache[key] ** 2
    mean = totals / deals
    return mean, np.sqrt((squares / deals - mean**2) / deals)


def test_three_handed_values_against_dealt_hands() -> None:
    """Independent of the tensor algebra. Two-way pots ignore the folded hand's cards
    , so a small allowance is added to the sampling error."""
    stacks = [12.0, 8.0, 15.0, 10.0]
    result = solve_three_handed(stacks, PRIZES)
    assert result.converged
    assert result.values.sum() == pytest.approx(100, abs=1e-6)
    mean, error = simulate(stacks, PRIZES, result.strategies, 300_000)
    assert np.all(np.abs(mean - result.values) <= 4 * error + 0.02), (mean - result.values, error)


def test_three_handed_chip_game() -> None:
    result = solve_three_handed([10, 10, 10], None)
    assert result.converged
    assert result.values.sum() == pytest.approx(30, abs=1e-6)
    aces = LABELS.index("AA")
    for name, strategy in result.strategies.items():
        assert strategy[aces] > 0.99, name


@pytest.mark.parametrize(
    ("stacks", "seats", "message"),
    [([0.5, 10], (0, 1), "big blind"), ([10, 10], (1, 1), "different")],
)
def test_invalid(stacks: list[float], seats: tuple[int, int], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        solve_blinds(stacks, None, *seats)

"""Property tests of the range update and range utilities."""

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pokerlab.core.card import COMBOS, NUM_COMBOS, combo_index
from pokerlab.core.notation import parse_cards, parse_range
from pokerlab.opponent.bayes_update import (
    ImpossibleEvidenceError,
    normalise,
    remove_cards,
    update,
)
from pokerlab.opponent.ranges import (
    CELL_SIZE,
    OPENING_SHARE,
    cell_label,
    class_means,
    class_totals,
    from_grid,
    preset,
    top_share,
)
from pokerlab.probability.strength import preflop_equity

seeds = st.integers(0, 2**32 - 1)
card_sets = st.lists(st.integers(0, 51), min_size=0, max_size=7, unique=True)


def vectors(seed: int, count: int) -> list[npt.NDArray[np.float64]]:
    rng = np.random.default_rng(seed)
    return [rng.random(NUM_COMBOS) * (rng.random(NUM_COMBOS) > 0.2) for _ in range(count)]


@settings(max_examples=60, deadline=None, derandomize=True)
@given(seeds, card_sets)
def test_posterior_is_a_distribution_without_blocked_combos(seed: int, cards: list[int]) -> None:
    prior, likelihood = vectors(seed, 2)
    posterior = remove_cards(update(normalise(prior), likelihood), cards)
    assert posterior.sum() == pytest.approx(1.0, abs=1e-12)
    assert np.min(posterior) >= 0
    blocked = np.isin(COMBOS, cards).any(axis=1)
    assert np.all(posterior[blocked] == 0)
    assert np.all(posterior[(likelihood == 0) | (prior == 0)] == 0)


@settings(max_examples=40, deadline=None, derandomize=True)
@given(seeds, card_sets, st.permutations(range(4)))
def test_order_of_independent_evidence_is_irrelevant(
    seed: int, cards: list[int], order: list[int]
) -> None:
    prior, *likelihoods = vectors(seed, 4)
    steps = [*likelihoods, None]  # None stands for the card removal

    def apply(sequence: list[int]) -> npt.NDArray[np.float64]:
        current = normalise(prior)
        for index in sequence:
            factor = steps[index]
            current = remove_cards(current, cards) if factor is None else update(current, factor)
        return current

    np.testing.assert_allclose(apply(order), apply([0, 1, 2, 3]), rtol=1e-9, atol=1e-15)


def test_matches_bayes_theorem_by_hand() -> None:
    prior = np.zeros(NUM_COMBOS)
    prior[:3] = [0.5, 0.3, 0.2]
    likelihood = np.zeros(NUM_COMBOS)
    likelihood[:3] = [0.1, 0.5, 1.0]
    assert update(prior, likelihood)[:3] == pytest.approx([0.125, 0.375, 0.5])
    tiny = update(prior, likelihood * 1e-300)
    assert tiny[:3] == pytest.approx([0.125, 0.375, 0.5])


def test_impossible_evidence_is_an_error() -> None:
    prior = np.zeros(NUM_COMBOS)
    prior[combo_index(0, 1)] = 1
    with pytest.raises(ImpossibleEvidenceError):
        update(prior, np.zeros(NUM_COMBOS))
    with pytest.raises(ImpossibleEvidenceError):
        remove_cards(prior, [0])
    with pytest.raises(ValueError, match="finite"):
        update(prior, -np.ones(NUM_COMBOS))


def test_grid_layout() -> None:
    aces = class_totals(parse_range("AA"))
    assert aces[0, 0] == 6
    assert aces.sum() == 6
    assert class_totals(parse_range("AKs"))[0, 1] == 4
    assert class_totals(parse_range("AKo"))[1, 0] == 12
    assert class_totals(parse_range("32o"))[12, 11] == 12
    assert (cell_label(0, 0), cell_label(0, 1), cell_label(1, 0)) == ("AA", "AKs", "AKo")
    assert CELL_SIZE.sum() == NUM_COMBOS
    grid = np.random.default_rng(1).random((13, 13))
    np.testing.assert_allclose(class_means(from_grid(grid)), grid)


def test_presets_select_the_strongest_share() -> None:
    for position, share in OPENING_SHARE.items():
        chosen = preset(position)
        assert chosen.sum() / NUM_COMBOS == pytest.approx(share, abs=1e-12)
    strength = preflop_equity()
    top = top_share(0.1)
    assert strength[top == 1].min() >= strength[top == 0].max()
    assert top[combo_index(*parse_cards("AsAh"))] == 1
    with pytest.raises(ValueError, match="position"):
        preset("XYZ")

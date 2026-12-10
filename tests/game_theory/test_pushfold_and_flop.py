"""Push/fold with its equity matrix, and the flop subgame."""

import math

import numpy as np
import pytest

from pokerlab.core.notation import parse_cards, parse_range
from pokerlab.game_theory.best_response import best_response, game_value
from pokerlab.game_theory.cfr import VANILLA
from pokerlab.game_theory.cfr_plus import CFR_PLUS
from pokerlab.game_theory.dcfr import DCFR
from pokerlab.game_theory.exploitability import exploitability
from pokerlab.game_theory.games.flop_subgame import (
    FlopSubgame,
    Spec,
    SubgameSolver,
    best_response_value,
    subgame_exploitability,
    subgame_value,
)
from pokerlab.game_theory.games.pushfold import PushFold, class_equity, solve_cfr, solve_lp
from pokerlab.game_theory.sequence_form_lp import solve_lp as solve_tree_lp
from pokerlab.game_theory.tree import build
from pokerlab.opponent.ranges import cell_label
from pokerlab.probability.enumeration import enumerate_equity

LABELS = [cell_label(r, c) for r in range(13) for c in range(13)]


def test_equity_matrix_identities() -> None:
    equity, counts = class_equity()
    np.testing.assert_allclose(equity + equity.T, 1.0, atol=1e-12)
    np.testing.assert_allclose(np.diag(equity), 0.5, atol=1e-12)
    assert counts.sum() == 1326 * math.comb(50, 2)


def test_matrix_entries_equal_direct_enumeration() -> None:
    equity, _ = class_equity()
    rng = np.random.default_rng(20261205)
    pairs = [("AA", "KK"), ("AKs", "QQ")]
    pairs += [(LABELS[i], LABELS[j]) for i, j in rng.integers(0, 169, (8, 2))]
    for first, second in pairs:
        exact = enumerate_equity([parse_range(first), parse_range(second)]).equity[0]
        assert equity[LABELS.index(first), LABELS.index(second)] == pytest.approx(exact, abs=1e-12)


@pytest.mark.parametrize("stack", [2.0, 5.0, 10.0, 25.0])
def test_push_fold_equilibrium(stack: float) -> None:
    game = PushFold.at(stack)
    solution = solve_lp(game)
    assert solution.value == pytest.approx(solution.value_call_side, abs=1e-9)
    assert solution.exploitability < 1e-9
    assert game.value(solution.push, solution.call) == pytest.approx(solution.value, abs=1e-9)
    cross = solve_cfr(game, 1500)
    assert cross.exploitability < 1e-5
    assert cross.value == pytest.approx(solution.value, abs=2 * cross.exploitability)
    aces = LABELS.index("AA")
    assert solution.push[aces] == pytest.approx(1)
    assert solution.call[aces] == pytest.approx(1)


def test_push_fold_by_hand() -> None:
    game = PushFold.at(10.0)
    nobody = np.zeros(169)
    everybody = np.ones(169)
    assert game.value(nobody, everybody) == pytest.approx(-0.5)
    assert game.value(everybody, nobody) == pytest.approx(1.0)
    assert game.value(everybody, everybody) == pytest.approx(0, abs=1e-9)  # symmetric
    with pytest.raises(ValueError, match="stack"):
        PushFold.at(0.5)


def small_game(stack: float = 20.0) -> FlopSubgame:
    spec = Spec(
        parse_cards("Ks8h3d")[:3],  # type: ignore[arg-type]
        pot=10.0,
        stack=stack,
    )
    return FlopSubgame(spec, (parse_range("AsAh, 7c6c"), parse_range("KdQd, JhTh, 9s9c")))


@pytest.fixture(scope="module")
def game() -> FlopSubgame:
    return small_game()


def test_public_tree_solver_agrees_with_the_generic_game(game: FlopSubgame) -> None:
    """The same abstract game, history by history: LP value and exploitability."""
    tree = build(game)
    lp = solve_tree_lp(tree)
    solver = SubgameSolver(game, CFR_PLUS)
    solver.run(150)
    strategy = solver.average()
    flat = tree.uniform()
    for i, key in enumerate(tree.keys):
        player, hand, node = (int(v) for v in key.split(":"))
        start = tree.arrays.offset[i]
        flat[start : start + tree.arrays.size[i]] = strategy[node][hand]
    assert game_value(tree, flat) == pytest.approx(subgame_value(game, strategy), abs=1e-9)
    for player in (0, 1):
        assert best_response(tree, flat, player).value == pytest.approx(
            best_response_value(game, strategy, player), abs=1e-9
        )
    gap = exploitability(tree, flat)
    assert gap == pytest.approx(subgame_exploitability(game, strategy), abs=1e-9)
    assert abs(subgame_value(game, strategy) - lp.value) <= 2 * gap + 1e-9
    assert gap < 0.1


def test_exploitability_falls(game: FlopSubgame) -> None:
    solver = SubgameSolver(game, DCFR)
    seen: list[int] = []

    def record(done: int) -> bool:
        seen.append(done)
        return True

    solver.run(5, record)
    early = subgame_exploitability(game, solver.average())
    solver.run(100)
    assert subgame_exploitability(game, solver.average()) < early / 5
    assert seen == [1, 2, 3, 4, 5]
    solver.run(10, lambda done: False)
    assert solver.iterations == 106


def test_all_in_and_invalid_input() -> None:
    shallow = small_game(stack=0.0)
    assert not shallow.decisions
    value = subgame_value(shallow, {})
    assert -5 <= value <= 5
    with pytest.raises(ValueError, match="alternating"):
        SubgameSolver(shallow, VANILLA)
    with pytest.raises(ValueError, match="at least 5"):
        FlopSubgame(Spec((0, 1, 2), turn_cards=2), (parse_range("AA"), parse_range("KK")))
    with pytest.raises(ValueError, match="compatible"):
        FlopSubgame(
            Spec(parse_cards("AsAhAd")[:3]),  # type: ignore[arg-type]
            (parse_range("AsAh"), parse_range("KK")),
        )

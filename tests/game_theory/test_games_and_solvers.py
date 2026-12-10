"""Kuhn and Leduc against closed forms, brute force, the linear programme and a slow CFR."""

import itertools
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pytest

from pokerlab.game_theory import kernels
from pokerlab.game_theory.best_response import best_response, combine, game_value
from pokerlab.game_theory.cfr import VANILLA, Solver, Variant
from pokerlab.game_theory.cfr_plus import CFR_PLUS
from pokerlab.game_theory.dcfr import DCFR, LINEAR_CFR
from pokerlab.game_theory.exploitability import bracket, exploitability, milli_blinds
from pokerlab.game_theory.fictitious_play import FictitiousPlay
from pokerlab.game_theory.games.base import CHANCE, TERMINAL, State
from pokerlab.game_theory.games.kuhn import VALUE, Kuhn, equilibrium
from pokerlab.game_theory.games.leduc import Leduc
from pokerlab.game_theory.mccfr import MonteCarloSolver, exact_regrets, regret_estimates
from pokerlab.game_theory.reference import ReferenceSolver
from pokerlab.game_theory.rnr import restricted_response
from pokerlab.game_theory.sequence_form_lp import (
    behaviour,
    reach_weights,
    realisation_plan,
    sequence_form,
    solve_lp,
)
from pokerlab.game_theory.tree import Tree, build

FloatArray = npt.NDArray[np.float64]
KUHN = build(Kuhn())
LEDUC = build(Leduc())
VARIANTS = (VANILLA, CFR_PLUS, DCFR, LINEAR_CFR)


def family(alpha: float) -> FloatArray:
    return KUHN.strategy({k: [1 - p, p] for k, p in equilibrium(alpha).items()})


def random_strategy(tree: Tree, seed: int) -> FloatArray:
    weights = np.random.default_rng(seed).random(tree.slots) + 0.05
    totals = np.add.reduceat(weights, tree.arrays.offset)
    result: FloatArray = weights / np.repeat(totals, tree.arrays.size)
    return result


def test_game_sizes() -> None:
    assert (KUHN.histories, KUHN.information_sets) == (55, 12)
    assert (LEDUC.information_sets, LEDUC.slots) == (288, 672)


@pytest.mark.parametrize("alpha", [0.0, 1 / 6, 1 / 3])
def test_known_kuhn_equilibria(alpha: float) -> None:
    """Independent of any solver: the closed-form family has value -1/18 and no leak."""
    strategy = family(alpha)
    assert game_value(KUHN, strategy) == pytest.approx(VALUE, abs=1e-12)
    assert exploitability(KUHN, strategy) == pytest.approx(0, abs=1e-12)


@pytest.mark.parametrize("seed", range(4))
def test_best_response_against_every_pure_strategy(seed: int) -> None:
    strategy = random_strategy(KUHN, seed)
    for player in (0, 1):
        keys = [i for i in range(12) if KUHN.arrays.owner[i] == player]
        best = -np.inf
        for choice in itertools.product((0, 1), repeat=len(keys)):
            pure = strategy.copy()
            for i, a in zip(keys, choice, strict=True):
                start = KUHN.arrays.offset[i]
                pure[start : start + 2] = 0
                pure[start + a] = 1
            value = game_value(KUHN, pure)
            best = max(best, value if player == 0 else -value)
        result = best_response(KUHN, strategy, player)
        assert result.value == pytest.approx(best, abs=1e-12)
        value = game_value(KUHN, result.strategy)
        assert (value if player == 0 else -value) == pytest.approx(result.value, abs=1e-12)


@pytest.mark.parametrize("tree", [KUHN, LEDUC], ids=["kuhn", "leduc"])
def test_linear_programme_has_no_exploitability(tree: Tree) -> None:
    solution = solve_lp(tree)
    assert solution.value == pytest.approx(solution.value_second, abs=1e-9)
    assert exploitability(tree, solution.strategy) < 1e-9
    assert game_value(tree, solution.strategy) == pytest.approx(solution.value, abs=1e-9)


def test_kuhn_linear_programme_value() -> None:
    assert solve_lp(KUHN).value == pytest.approx(VALUE, abs=1e-10)


@pytest.mark.parametrize("variant", VARIANTS, ids=lambda v: v.name)
@pytest.mark.parametrize("game", [Kuhn(), Leduc()], ids=["kuhn", "leduc"])
def test_compiled_cfr_equals_the_reference(game: Kuhn | Leduc, variant: Variant) -> None:
    tree = build(game)
    iterations = 20 if tree.name == "leduc" else 60
    fast = Solver(tree, variant)
    fast.run(7)
    fast.run(iterations - 7)
    slow = ReferenceSolver(game, variant)
    slow.run(iterations)
    expected = tree.strategy(slow.average())
    np.testing.assert_allclose(fast.average(), expected, rtol=0, atol=1e-12)


def test_kuhn_cfr_reaches_the_value_and_the_family() -> None:
    """Kuhn: exploitability below 1e-3 chips, value -1/18, strategies in the family."""
    solver = Solver(KUHN, VANILLA)
    solver.run(100_000)
    average = solver.average()
    assert exploitability(KUHN, average) < 1e-3
    low, high = bracket(KUHN, average)
    assert low - 1e-12 <= VALUE <= high + 1e-12
    bet = {
        key: table[next(a for a in table if a in ("bet", "call"))]
        for key, table in KUHN.table(average).items()
    }
    alpha = bet["J"]
    assert -0.01 <= alpha <= 1 / 3 + 0.01
    assert bet["K"] == pytest.approx(3 * alpha, abs=0.02)
    assert bet["Q"] == pytest.approx(0, abs=0.01)
    assert bet["Qpb"] == pytest.approx(alpha + 1 / 3, abs=0.02)
    for key, p in equilibrium(0.0).items():
        if key.endswith("p") or (key.endswith("b") and not key.endswith("pb")):
            assert bet[key] == pytest.approx(p, abs=0.01), key  # player 1 is unique


@pytest.mark.parametrize("tree", [KUHN, LEDUC], ids=["kuhn", "leduc"])
def test_cfr_and_linear_programme_agree(tree: Tree) -> None:
    """The pre-registered form of "agree within measured exploitability"."""
    lp = solve_lp(tree)
    solver = Solver(tree, CFR_PLUS)
    solver.run(2000)
    average = solver.average()
    low, high = bracket(tree, average)
    assert low - 1e-9 <= lp.value <= high + 1e-9
    assert abs(game_value(tree, average) - lp.value) <= 2 * exploitability(tree, average) + 1e-9
    for mixed in (combine(tree, average, lp.strategy), combine(tree, lp.strategy, average)):
        assert low - 1e-9 <= game_value(tree, mixed) <= high + 1e-9
    assert exploitability(tree, average) < 1e-3


def test_exploitability_units() -> None:
    assert milli_blinds(KUHN, 0.002) == pytest.approx(2.0)
    uniform = KUHN.uniform()
    assert exploitability(KUHN, uniform) > 0.1
    with pytest.raises(ValueError, match="sum to 1"):
        exploitability(KUHN, uniform * 0.5)


@pytest.mark.parametrize("scheme", ["external", "outcome"])
@pytest.mark.parametrize("player", [0, 1])
def test_sampled_regrets_are_unbiased(scheme: str, player: int) -> None:
    strategy = random_strategy(KUHN, 11)
    exact = exact_regrets(KUHN, strategy, player)
    samples = 200_000
    mean, variance = regret_estimates(
        KUHN, strategy, player, scheme, samples, np.random.default_rng(5 + player)
    )
    mine = np.repeat(KUHN.arrays.owner == player, KUHN.arrays.size)
    # Bonferroni over the 12 slots of the player at family-wise 99%: z = 3.34.
    assert np.all(np.abs(mean - exact)[mine] <= 3.34 * np.sqrt(variance[mine] / samples) + 1e-12)
    assert np.all(mean[~mine] == 0)


@pytest.mark.parametrize("scheme", ["external", "outcome"])
def test_monte_carlo_cfr_converges(scheme: str) -> None:
    early = MonteCarloSolver(KUHN, scheme, np.random.default_rng(1))
    early.run(100)
    late = MonteCarloSolver(KUHN, scheme, np.random.default_rng(1))
    late.run(200_000)
    assert exploitability(KUHN, late.average()) < min(0.02, exploitability(KUHN, early.average()))
    again = MonteCarloSolver(KUHN, scheme, np.random.default_rng(1))
    again.run(100)
    np.testing.assert_array_equal(again.average(), early.average())


@dataclass(frozen=True)
class _Matrix:
    """A zero-sum matrix game as a tree: the second player does not see the first move."""

    history: tuple[int, ...] = ()
    rows: tuple[tuple[float, ...], ...] = ((2.0, -1.0), (-1.0, 1.0))

    def player(self) -> int:
        return TERMINAL if len(self.history) == 2 else len(self.history)

    def chance(self) -> Sequence[tuple[float, State]]:
        assert self.player() == CHANCE
        return []

    def actions(self) -> tuple[str, str]:
        return ("a", "b")

    def child(self, action: int) -> State:
        return _Matrix((*self.history, action), self.rows)

    def information_set(self) -> str:
        return f"p{len(self.history)}"

    def payoff(self) -> float:
        return self.rows[self.history[0]][self.history[1]]


@dataclass(frozen=True)
class _MatrixGame:
    name: str = "matrix"
    ante: float = 1.0

    def root(self) -> State:
        return _Matrix()


def test_matrix_game_by_hand() -> None:
    """Mixing 2/5 on the first row gives both columns 1/5."""
    tree = build(_MatrixGame())
    lp = solve_lp(tree)
    assert lp.value == pytest.approx(0.2)
    assert lp.strategy == pytest.approx([0.4, 0.6, 0.4, 0.6])
    play = FictitiousPlay(tree)
    play.run(20_000)
    assert play.average() == pytest.approx([0.4, 0.6, 0.4, 0.6], abs=0.01)
    solver = Solver(tree, VANILLA)
    solver.run(20_000)
    assert solver.average() == pytest.approx([0.4, 0.6, 0.4, 0.6], abs=0.01)
    assert solver.average_regret() < 0.02


def test_fictitious_play_on_kuhn() -> None:
    play = FictitiousPlay(KUHN)
    play.run(3000)
    assert exploitability(KUHN, play.average()) < 0.01


def test_realisation_plans_round_trip() -> None:
    form = sequence_form(LEDUC)
    strategy = random_strategy(LEDUC, 3)
    plans = (
        realisation_plan(LEDUC, form, strategy, 0),
        realisation_plan(LEDUC, form, strategy, 1),
    )
    for p in (0, 1):
        rhs = np.zeros(form.constraint[p].shape[0])
        rhs[0] = 1
        np.testing.assert_allclose(form.constraint[p] @ plans[p], rhs, atol=1e-12)
    assert plans[0] @ (form.payoff @ plans[1]) == pytest.approx(game_value(LEDUC, strategy))
    np.testing.assert_allclose(behaviour(LEDUC, form, plans), strategy, atol=1e-9)
    weights = reach_weights(LEDUC, strategy)
    assert weights[0] > 0
    assert kernels.reaches(strategy, LEDUC.arrays).shape == (3, LEDUC.histories)


def calling_station(tree: Tree, base: FloatArray, share: float) -> FloatArray:
    """The base strategy mixed towards always calling or checking."""
    out = base.copy()
    for i, names in enumerate(tree.actions):
        start = tree.arrays.offset[i]
        passive = names.index("call") if "call" in names else names.index("check")
        out[start : start + len(names)] *= 1 - share
        out[start + passive] += share
    return out


@pytest.mark.parametrize("tree", [KUHN, LEDUC], ids=["kuhn", "leduc"])
def test_restricted_nash_response(tree: Tree) -> None:
    lp = solve_lp(tree)
    model = calling_station(tree, lp.strategy, 0.5)
    frontier = [restricted_response(tree, model, p) for p in (0.0, 0.25, 0.5, 0.75, 1.0)]
    nash, full = frontier[0], frontier[-1]
    assert nash.guarantee == pytest.approx(lp.value, abs=1e-8)
    assert full.against_model == pytest.approx(best_response(tree, model, 0).value, abs=1e-8)
    gains = [r.against_model for r in frontier]
    floors = [r.guarantee for r in frontier]
    assert all(b >= a - 1e-8 for a, b in itertools.pairwise(gains))
    assert all(b <= a + 1e-8 for a, b in itertools.pairwise(floors))
    other = restricted_response(tree, model, 0.0, hero=1)
    assert other.guarantee == pytest.approx(-lp.value, abs=1e-8)


def test_monte_carlo_kernels_survive_a_second_process() -> None:
    """Recursive kernels must not be reloaded from Numba's disk cache (it segfaults)."""
    script = (
        "import numpy as np\n"
        "from pokerlab.game_theory.games.kuhn import Kuhn\n"
        "from pokerlab.game_theory.mccfr import MonteCarloSolver\n"
        "from pokerlab.game_theory.tree import build\n"
        "for scheme in ('external', 'outcome'):\n"
        "    MonteCarloSolver(build(Kuhn()), scheme, np.random.default_rng(1)).run(100)\n"
    )
    for _ in range(2):
        subprocess.run([sys.executable, "-c", script], check=True, timeout=300)

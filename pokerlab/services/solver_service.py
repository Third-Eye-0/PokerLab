"""Solver service: run solvers, read strategies, solve the programme.

Runs are stored in the ``solver_runs`` table. A progress callback receives every checkpoint
and may return False to stop the run.
"""

import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from typing import Any, Final

import numpy as np
import numpy.typing as npt

from pokerlab.core.card import COMBOS
from pokerlab.core.notation import format_cards, parse_cards, parse_range
from pokerlab.db.models import SolverRun
from pokerlab.db.session import session
from pokerlab.game_theory.best_response import best_response, combine, game_value
from pokerlab.game_theory.cfr import VANILLA, Solver, Variant
from pokerlab.game_theory.cfr_plus import CFR_PLUS
from pokerlab.game_theory.dcfr import DCFR, LINEAR_CFR
from pokerlab.game_theory.exploitability import bracket, milli_blinds
from pokerlab.game_theory.fictitious_play import FictitiousPlay
from pokerlab.game_theory.games.flop_subgame import (
    FlopSubgame,
    Spec,
    SubgameSolver,
    best_response_value,
    subgame_value,
)
from pokerlab.game_theory.games.kuhn import Kuhn
from pokerlab.game_theory.games.leduc import Leduc
from pokerlab.game_theory.games.pushfold import PushFold
from pokerlab.game_theory.games.pushfold import solve_lp as solve_push_fold
from pokerlab.game_theory.mccfr import MonteCarloSolver
from pokerlab.game_theory.sequence_form_lp import LPSolution, reach_weights, solve_lp
from pokerlab.game_theory.tree import Tree, build
from pokerlab.opponent.ranges import cell_label

FloatArray = npt.NDArray[np.float64]
TREE_GAMES: Final = ("kuhn", "leduc")
FLOP: Final = "flop subgame"
GAMES: Final = (*TREE_GAMES, FLOP)
_DETERMINISTIC: Final[dict[str, Variant]] = {
    v.name: v for v in (VANILLA, CFR_PLUS, DCFR, LINEAR_CFR)
}
SAMPLING: Final = {"MCCFR external sampling": "external", "MCCFR outcome sampling": "outcome"}
FICTITIOUS: Final = "fictitious play"
VARIANTS: Final = (*_DETERMINISTIC, *SAMPLING, FICTITIOUS)
FLOP_VARIANTS: Final = (CFR_PLUS.name, DCFR.name, LINEAR_CFR.name)
LIMITS: Final = {"kuhn": 1_000_000, "leduc": 200_000, FLOP: 2000}
DEFAULT_SEED: Final = 20261205
DEFAULT_FLOP: Final = "Ks 8h 3d"
DEFAULT_RANGES: Final = ("77-99, AJs+, KQs, AKo", "TT+, ATs+, KJs+, AQo+")

__all__ = [
    "DEFAULT_FLOP",
    "DEFAULT_RANGES",
    "DEFAULT_SEED",
    "FLOP",
    "FLOP_VARIANTS",
    "GAMES",
    "LIMITS",
    "VARIANTS",
    "BestResponseRow",
    "Checkpoint",
    "LPComparison",
    "LPResult",
    "PushFoldChart",
    "RunResult",
    "StrategyRow",
    "load_run",
    "lp_solve",
    "push_fold",
    "run",
    "strategy",
]


@dataclass(frozen=True)
class Checkpoint:
    """Exploitability in thousandths of the ante (chips for the flop subgame times 1000);
    ``value`` is the first player's expected chips under the average strategy."""

    iteration: int
    exploitability: float
    current_exploitability: float | None
    average_regret: float | None
    value: float
    seconds: float


@dataclass(frozen=True)
class StrategyRow:
    """The average strategy at one information set, the best response to the opponent's
    average strategy there, and the linear programme's strategy (``None`` without one)."""

    information_set: str
    player: int
    actions: tuple[str, ...]
    probabilities: tuple[float, ...]
    reach: float
    best_response: str
    lp: tuple[float, ...] | None = None


@dataclass(frozen=True)
class LPComparison:
    """The run against the sequence-form programme. ``distance`` is the reach-weighted
    total variation distance between the two strategies (equilibria need not be unique)."""

    lp_value: float
    run_value: float
    lower: float
    upper: float
    distance: float

    @property
    def consistent(self) -> bool:
        """Whether the LP value lies within the solver's bracket."""
        return self.lower - 1e-9 <= self.lp_value <= self.upper + 1e-9


@dataclass(frozen=True)
class BestResponseRow:
    """For one player: expected chips under the average strategies, the most a best
    response to the opponent's average strategy would get, and the difference."""

    player: int
    value: float
    best_response_value: float

    @property
    def gain(self) -> float:
        """What a best response gains over the strategy's value."""
        return self.best_response_value - self.value


@dataclass(frozen=True)
class RunResult:
    """A stored solver run: settings, whether it was stopped and its convergence curve."""

    run_id: int
    game: str
    variant: str
    iterations: int
    seed: int
    stopped: bool
    curve: tuple[Checkpoint, ...]
    strategy: tuple[StrategyRow, ...]
    lp: LPComparison | None
    best_responses: tuple[BestResponseRow, ...] = ()


Progress = Callable[[Checkpoint, int], bool]


def _checkpoints(iterations: int, count: int = 30) -> list[int]:
    points = np.unique(np.rint(np.geomspace(1, iterations, count)).astype(np.int64))
    return [int(p) for p in points]


@dataclass(frozen=True)
class LPResult:
    """The game's value and equilibrium strategy from the linear programme."""

    game: str
    value: float
    strategy: tuple[tuple[str, tuple[str, ...], tuple[float, ...]], ...]


def _tree(game: str) -> Tree:
    if game not in TREE_GAMES:
        raise ValueError(f"the linear programme is offered for {', '.join(TREE_GAMES)}")
    return build(Kuhn() if game == "kuhn" else Leduc())


def lp_solve(game: str) -> LPResult:
    """Value and an equilibrium of Kuhn or Leduc from the sequence-form programme."""
    tree = _tree(game)
    solution = solve_lp(tree)
    rows = tuple(
        (key, tuple(table), tuple(table.values()))
        for key, table in tree.table(solution.strategy).items()
    )
    return LPResult(game, solution.value, rows)


def _rows(tree: Tree, average: FloatArray, lp: FloatArray) -> tuple[StrategyRow, ...]:
    reach = reach_weights(tree, average)
    replies = combine(
        tree,
        best_response(tree, average, 0).strategy,
        best_response(tree, average, 1).strategy,
    )
    out = []
    for i, key in enumerate(tree.keys):
        slots = tree.slots_of(key)
        out.append(
            StrategyRow(
                key,
                int(tree.arrays.owner[i]),
                tree.actions[i],
                tuple(float(v) for v in average[slots]),
                float(reach[i]),
                tree.actions[i][int(np.argmax(replies[slots]))],
                tuple(float(v) for v in lp[slots]),
            )
        )
    return tuple(out)


def _comparison(tree: Tree, average: FloatArray, lp: LPSolution) -> LPComparison:
    low, high = bracket(tree, average)
    reach = reach_weights(tree, average)
    variation = 0.5 * np.add.reduceat(np.abs(average - lp.strategy), tree.arrays.offset)
    return LPComparison(
        lp.value,
        game_value(tree, average),
        low,
        high,
        float(reach @ variation / reach.sum()),
    )


def _run_tree(
    run_id: int, game: str, variant: str, iterations: int, seed: int, progress: Progress | None
) -> RunResult:
    tree = _tree(game)
    solver: Solver | MonteCarloSolver | FictitiousPlay
    if variant in _DETERMINISTIC:
        solver = Solver(tree, _DETERMINISTIC[variant])
    elif variant in SAMPLING:
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(71,)))
        solver = MonteCarloSolver(tree, SAMPLING[variant], rng)
    else:
        solver = FictitiousPlay(tree)
    curve: list[Checkpoint] = []
    start = time.perf_counter()
    stopped = False
    for target in _checkpoints(iterations):
        solver.run(target - solver.iterations)
        average = solver.average()
        low, high = bracket(tree, average)
        current = regret = None
        if isinstance(solver, Solver):
            c_low, c_high = bracket(tree, solver.current())
            current = milli_blinds(tree, 0.5 * (c_high - c_low))
            regret = solver.average_regret()
        point = Checkpoint(
            target,
            milli_blinds(tree, 0.5 * (high - low)),
            current,
            regret,
            game_value(tree, average),
            time.perf_counter() - start,
        )
        curve.append(point)
        if progress is not None and not progress(point, iterations):
            stopped = target < iterations
            break
    average = solver.average()
    lp = solve_lp(tree)
    return RunResult(
        run_id,
        game,
        variant,
        solver.iterations,
        seed,
        stopped,
        tuple(curve),
        _rows(tree, average, lp.strategy),
        _comparison(tree, average, lp),
        tuple(
            BestResponseRow(
                p,
                (1 - 2 * p) * game_value(tree, average),
                best_response(tree, average, p).value,
            )
            for p in (0, 1)
        ),
    )


def _run_flop(
    run_id: int,
    variant: str,
    iterations: int,
    seed: int,
    progress: Progress | None,
    flop: str,
    ranges: tuple[str, str],
    pot: float,
    stack: float,
) -> RunResult:
    cards = parse_cards(flop)
    if len(cards) != 3:
        raise ValueError("a flop has three cards")
    parsed = (parse_range(ranges[0]), parse_range(ranges[1]))
    if max(int((r > 0).sum()) for r in parsed) > 300:
        raise ValueError("use ranges of at most 300 combos")
    game = FlopSubgame(
        Spec((cards[0], cards[1], cards[2]), pot=pot, stack=stack, seed=seed), parsed
    )
    solver = SubgameSolver(game, _DETERMINISTIC[variant])
    curve: list[Checkpoint] = []
    start = time.perf_counter()
    stopped = False
    for target in _checkpoints(iterations, 15):
        solver.run(target - solver.iterations)
        average = solver.average()
        gap = 0.5 * (best_response_value(game, average, 0) + best_response_value(game, average, 1))
        point = Checkpoint(
            target,
            1000 * gap,
            None,
            None,
            subgame_value(game, average),
            time.perf_counter() - start,
        )
        curve.append(point)
        if progress is not None and not progress(point, iterations):
            stopped = target < iterations
            break
    root = game.tree
    table = solver.average()[root.index]
    rows = tuple(
        StrategyRow(
            format_cards(tuple(int(c) for c in COMBOS[combo])),
            0,
            root.actions,
            tuple(float(v) for v in table[i]),
            float(game.weights(())[i].sum()),
            "",
        )
        for i, combo in enumerate(game.hands[0])
    )
    average = solver.average()
    value = subgame_value(game, average)
    replies = tuple(
        BestResponseRow(p, (1 - 2 * p) * value, best_response_value(game, average, p))
        for p in (0, 1)
    )
    return RunResult(
        run_id, FLOP, variant, solver.iterations, seed, stopped, tuple(curve), rows, None, replies
    )


def run(
    game: str,
    variant: str,
    iterations: int,
    seed: int = DEFAULT_SEED,
    progress: Progress | None = None,
    *,
    flop: str = DEFAULT_FLOP,
    ranges: tuple[str, str] = DEFAULT_RANGES,
    pot: float = 10.0,
    stack: float = 50.0,
) -> RunResult:
    """Solve ``game`` with ``variant``. For the flop subgame the strategy rows are the
    first decision of the player out of position."""
    if game not in GAMES:
        raise ValueError(f"unknown game {game!r}")
    allowed = FLOP_VARIANTS if game == FLOP else VARIANTS
    if variant not in allowed:
        raise ValueError(f"{variant!r} is not available for {game}; use {', '.join(allowed)}")
    if not 1 <= iterations <= LIMITS[game]:
        raise ValueError(f"iterations must be between 1 and {LIMITS[game]:,} for {game}")
    run_id = 0  # assigned by the database below
    if game == FLOP:
        result = _run_flop(run_id, variant, iterations, seed, progress, flop, ranges, pot, stack)
    else:
        result = _run_tree(run_id, game, variant, iterations, seed, progress)
    return _store(result)


def _store(result: RunResult) -> RunResult:
    row = SolverRun(
        game=result.game,
        variant=result.variant,
        iterations=result.iterations,
        seed=result.seed,
        exploitability_curve=[asdict(p) for p in result.curve],
        strategy=[asdict(r) for r in result.strategy],
        details={
            "stopped": result.stopped,
            "lp": None if result.lp is None else asdict(result.lp),
            "best_responses": [asdict(r) for r in result.best_responses],
        },
    )
    with session() as db:
        db.add(row)
    return replace(result, run_id=row.id)


def _strategy_row(data: dict[str, Any]) -> StrategyRow:
    return StrategyRow(
        data["information_set"],
        data["player"],
        tuple(data["actions"]),
        tuple(data["probabilities"]),
        data["reach"],
        data["best_response"],
        None if data["lp"] is None else tuple(data["lp"]),
    )


def load_run(run_id: int) -> RunResult:
    """A stored run."""
    with session() as db:
        row = db.get(SolverRun, run_id)
    if row is None:
        raise ValueError(f"no run {run_id} is stored")
    lp = row.details["lp"]
    return RunResult(
        row.id,
        row.game,
        row.variant,
        row.iterations,
        row.seed,
        row.details["stopped"],
        tuple(Checkpoint(**p) for p in row.exploitability_curve),
        tuple(_strategy_row(r) for r in row.strategy),
        None if lp is None else LPComparison(**lp),
        tuple(BestResponseRow(**r) for r in row.details.get("best_responses", ())),
    )


def strategy(run_id: int) -> tuple[StrategyRow, ...]:
    """The average strategy of a stored run."""
    return load_run(run_id).strategy


@dataclass(frozen=True)
class PushFoldChart:
    """13 x 13 push and call frequencies; value in big blinds to the small blind."""

    stack: float
    labels: tuple[tuple[str, ...], ...]
    push: tuple[tuple[float, ...], ...]
    call: tuple[tuple[float, ...], ...]
    push_share: float
    call_share: float
    value: float
    exploitability: float


def push_fold(stack: float) -> PushFoldChart:
    """Equilibrium push/fold strategies at an effective stack in big blinds."""
    game = PushFold.at(stack)
    solved = solve_push_fold(game)

    def grid(values: FloatArray) -> tuple[tuple[float, ...], ...]:
        return tuple(tuple(float(v) for v in values[13 * r : 13 * r + 13]) for r in range(13))

    return PushFoldChart(
        stack,
        tuple(tuple(cell_label(r, c) for c in range(13)) for r in range(13)),
        grid(solved.push),
        grid(solved.call),
        float(game.joint.sum(axis=1) @ solved.push),
        float(game.joint.sum(axis=0) @ solved.call),
        solved.value,
        solved.exploitability,
    )

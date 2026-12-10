"""Decision service: ranked actions, risk, utility and sensitivities.

Chips are the unit of every amount; EV and certainty equivalents are relative to folding.
"""

import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Final

import numpy as np
import numpy.typing as npt

from pokerlab.core.card import NUM_COMBOS
from pokerlab.core.game_state import GameState, Rake
from pokerlab.core.notation import parse_cards, parse_range
from pokerlab.decision.betting import Abstraction, Showdowns, TreeBuilder, TreeTooLargeError
from pokerlab.decision.game_tree import Random, Solved, Terminal, solve, walk
from pokerlab.decision.policy import AGGRESSIVE, FrequencyPolicy, mass_slice
from pokerlab.decision.pot_odds import fold_equity_needed, pot_odds, required_equity
from pokerlab.decision.sensitivity import Sensitivity, equity_delta
from pokerlab.decision.utility import Utility
from pokerlab.decision.whatif import (
    ActionReport,
    Evaluation,
    Scenario,
    evaluate,
    indifference_fold,
    report,
    sensitivities,
)

FloatArray = npt.NDArray[np.float64]
FLOP_BUCKETS: Final = 8

__all__ = [
    "FLOP_BUCKETS",
    "ActionReport",
    "DecisionRequest",
    "DecisionResult",
    "Evaluation",
    "InputSwing",
    "Scenario",
    "Sensitivity",
    "TreeReport",
    "TreeRow",
    "TreeTooLargeError",
    "WhatIf",
    "analyze",
    "indifference_curve",
    "solve_tree",
    "what_if",
]


@dataclass(frozen=True)
class DecisionRequest:
    """Hero's decision against one opponent on the flop or later.

    ``pot`` includes the bet faced (``to_call``); ``stack`` is the effective stack behind
    for both players. The opponent is described by frequencies applied to the range by
    hand strength. ``buckets`` of None keeps every card. ``gamma`` None is risk neutral;
    otherwise CRRA utility of ``bankroll`` plus profit.
    """

    hand: str
    villain_range: str
    board: str
    pot: float
    to_call: float = 0.0
    stack: float = 100.0
    hero_in_position: bool = True
    dead: str = ""
    fold_to_bet: float = 0.4
    raise_vs_bet: float = 0.1
    bet_when_checked_to: float = 0.4
    bluff_share: float = 0.3
    range_kept: float = 1.0
    bet_sizes: tuple[float, ...] = (0.5, 1.0)
    raise_sizes: tuple[float, ...] = (1.0,)
    all_in: bool = True
    max_raises: int = 1
    buckets: int | None = FLOP_BUCKETS
    rake_rate: float = 0.0
    rake_cap: float | None = None
    gamma: float | None = None
    bankroll: float = 0.0
    loss_threshold: float = 0.0
    with_sensitivities: bool = True
    villain_weights: tuple[float, ...] | None = None
    """1,326 combo weights in place of ``villain_range`` (an updated range)."""
    villain_stack: float | None = None
    """The opponent's chips behind, if they differ from hero's ``stack``."""


@dataclass(frozen=True)
class InputSwing:
    """EV of the best action when one input moves, with the others unchanged."""

    name: str
    base: float
    low: float
    high: float
    at_low: float
    at_high: float


@dataclass(frozen=True)
class TreeRow:
    """One edge near the root: ``path`` of actions, who moved, and the value below."""

    path: str
    mover: str
    probability: float | None
    value: float
    chosen: bool


@dataclass(frozen=True)
class DecisionResult:
    """Ranked actions with risk measures, equity, required equity and the fold frequency each bet
    needs."""

    actions: tuple[ActionReport, ...]
    best: str
    equity: float
    required_equity: float | None
    pot_odds: float | None
    call_delta: float | None
    fold_needed: tuple[tuple[str, float], ...]
    swings: tuple[InputSwing, ...]
    tree: tuple[TreeRow, ...]
    nodes: int
    seconds: float
    risk_neutral_best: str

    @property
    def reversed_by_utility(self) -> bool:
        """Whether the chosen utility picks another action than expected value does."""
        return self.best != self.risk_neutral_best


def _utility(request: DecisionRequest) -> Utility:
    if request.gamma is None:
        return Utility()
    return Utility(request.gamma, request.bankroll)


def _state(request: DecisionRequest) -> GameState:
    hero = parse_cards(request.hand)
    if len(hero) != 2:
        raise ValueError("hero's hand must be exactly two cards")
    board = parse_cards(request.board)
    if len(board) < 3:
        raise ValueError("the decision tree needs a flop, turn or river board")
    cap = float("inf") if request.rake_cap is None else request.rake_cap
    return GameState(
        (hero[0], hero[1]),
        board,
        request.pot,
        request.to_call,
        request.stack,
        request.stack if request.villain_stack is None else request.villain_stack,
        request.hero_in_position,
        parse_cards(request.dead),
        Rake(request.rake_rate, cap),
    )


def _kept(vector: FloatArray, strength: FloatArray, share: float) -> FloatArray:
    """The strongest ``share`` of the range by mass."""
    if not 0.0 < share <= 1.0:
        raise ValueError("range_kept must be in (0, 1]")
    if share == 1.0:
        return vector
    total = vector.sum()
    result: FloatArray = vector * mass_slice(vector / total, strength, 1.0 - share, 1.0)
    return result


def _solve(request: DecisionRequest, showdowns: Showdowns) -> tuple[TreeBuilder, Solved]:
    state = _state(request)
    policy = FrequencyPolicy(
        request.fold_to_bet,
        request.raise_vs_bet,
        request.bet_when_checked_to,
        request.bluff_share,
    )
    if request.villain_weights is None:
        weights = parse_range(request.villain_range)
    else:
        weights = np.asarray(request.villain_weights, dtype=np.float64)
        if weights.shape != (NUM_COMBOS,) or np.any(weights < 0):
            raise ValueError("villain_weights must be 1,326 non-negative numbers")
    vector = np.where(showdowns.live(state.board), weights, 0.0)
    if vector.sum() <= 0:
        raise ValueError("no combo of the opponent range is compatible with the known cards")
    vector = _kept(vector, policy.strength(state.board), request.range_kept)
    abstraction = Abstraction(
        request.bet_sizes,
        request.raise_sizes,
        request.all_in,
        request.max_raises,
        request.buckets if len(state.board) < 5 else None,
    )
    builder = TreeBuilder(state, vector, policy, abstraction, showdowns)
    return builder, solve(builder.build(), _utility(request))


_SWINGS: Final[Mapping[str, float]] = {
    "fold_to_bet": 0.1,
    "raise_vs_bet": 0.05,
    "bluff_share": 0.15,
    "bet_when_checked_to": 0.15,
    "range_kept": 0.25,
}


def _swings(request: DecisionRequest, showdowns: Showdowns) -> list[InputSwing]:
    bars = []
    for name, width in _SWINGS.items():
        value = float(getattr(request, name))
        upper = 1.0
        if name == "fold_to_bet":
            upper = 1.0 - request.raise_vs_bet
        elif name == "raise_vs_bet":
            upper = 1.0 - request.fold_to_bet
        low = max(0.05 if name == "range_kept" else 0.0, value - width)
        high = min(upper, value + width)
        ends = []
        for end in (low, high):
            changed = replace(request, **{name: end})  # type: ignore[arg-type]
            ends.append(_certainty(_solve(changed, showdowns)[1], _utility(request)))
        bars.append(InputSwing(name, value, low, high, ends[0], ends[1]))
    return sorted(bars, key=lambda b: abs(b.at_high - b.at_low), reverse=True)


def _certainty(solved: Solved, utility: Utility) -> float:
    return utility.certainty_equivalent(solved.value)


def _tree_rows(solved: Solved, utility: Utility, depth: int) -> list[TreeRow]:
    rows: list[TreeRow] = []

    def visit(at: Solved, path: str, level: int) -> None:
        node = at.node
        if isinstance(node, Terminal) or level >= depth:
            return
        if isinstance(node, Random) and node.kind == "chance":
            return
        labels = node.actions if not isinstance(node, Random) else node.labels
        for i, (label, child) in enumerate(zip(labels, at.children, strict=True)):
            random = isinstance(node, Random)
            probability = node.probabilities[i] if isinstance(node, Random) else None
            where = f"{path} > {label}" if path else label
            rows.append(
                TreeRow(
                    where,
                    "opponent" if random else "hero",
                    probability,
                    _certainty(child, utility),
                    at.choice == i,
                )
            )
            visit(child, where, level + 1)

    visit(solved, "", 0)
    return rows


def analyze(request: DecisionRequest) -> DecisionResult:
    """Solve the tree and report every root action, ranked by certainty equivalent."""
    start = time.perf_counter()
    state = _state(request)
    showdowns = Showdowns(state.hero, state.dead)
    utility = _utility(request)
    builder, solved = _solve(request, showdowns)
    actions = builder.root_actions()
    reports = [
        report(a.label, child.outcomes, utility, request.loss_threshold)
        for a, child in zip(actions, solved.children, strict=True)
    ]
    # With utility, the tree value is the certainty equivalent of the optimal policy.
    ranked = sorted(reports, key=lambda r: r.certainty_equivalent, reverse=True)
    assert solved.choice is not None
    best = actions[solved.choice].label
    equity = showdowns.equity(state.board, builder.probabilities)
    facing = state.to_call > 0
    needed = tuple(
        (a.label, fold_equity_needed(state.pot, a.amount)) for a in actions if a.kind in AGGRESSIVE
    )
    swings = _swings(request, showdowns) if request.with_sensitivities else []
    neutral = best
    if request.gamma is not None:
        by_value = _solve(replace(request, gamma=None), showdowns)[1]
        assert by_value.choice is not None
        neutral = actions[by_value.choice].label
    return DecisionResult(
        actions=tuple(ranked),
        best=best,
        equity=equity,
        required_equity=required_equity(state.pot, state.to_call) if facing else None,
        pot_odds=pot_odds(state.pot, state.to_call) if facing else None,
        call_delta=equity_delta(state.pot, state.to_call) if facing else None,
        fold_needed=needed,
        swings=tuple(swings),
        tree=tuple(_tree_rows(solved, utility, 3)),
        nodes=sum(1 for _ in walk(solved.node)),
        seconds=time.perf_counter() - start,
        risk_neutral_best=neutral,
    )


@dataclass(frozen=True)
class TreeReport:
    """First moves of the solved game tree, its size and its value."""

    rows: tuple[TreeRow, ...]
    nodes: int
    value: float


def solve_tree(request: DecisionRequest, depth: int = 3) -> TreeReport:
    """Backward induction on the abstracted tree of ``request`` (its state, opponent and
    abstraction): the edges to ``depth`` and the certainty equivalent at the root."""
    if depth < 1:
        raise ValueError("depth must be at least 1")
    showdowns = Showdowns(_state(request).hero, _state(request).dead)
    _, solved = _solve(request, showdowns)
    utility = _utility(request)
    return TreeReport(
        tuple(_tree_rows(solved, utility, depth)),
        sum(1 for _ in walk(solved.node)),
        _certainty(solved, utility),
    )


@dataclass(frozen=True)
class WhatIf:
    """A what-if scenario: evaluation, sensitivity bars and the best-action map over bluff and fold
    frequencies."""

    evaluation: Evaluation
    call_bars: tuple[Sensitivity, ...]
    raise_bars: tuple[Sensitivity, ...]
    bluff_grid: tuple[float, ...]
    fold_grid: tuple[float, ...]
    best_map: tuple[tuple[str, ...], ...]
    boundary: tuple[tuple[float, float], ...]
    required_equity: float
    call_delta: float
    fold_needed: float
    risk_neutral_best: str


def indifference_curve(scenario: Scenario, points: int = 101) -> list[tuple[float, float]]:
    """(bluff, fold) pairs where calling and raising have equal EV."""
    pairs = []
    for bluff in np.linspace(0.0, 1.0, points):
        fold = indifference_fold(scenario, float(bluff))
        if fold is not None:
            pairs.append((float(bluff), fold))
    return pairs


def what_if(
    scenario: Scenario, gamma: float | None = None, bankroll: float = 0.0, grid: int = 41
) -> WhatIf:
    """Everything the What-if page shows. The map ranks actions by certainty equivalent."""
    utility = Utility() if gamma is None else Utility(gamma, bankroll)
    axis = np.linspace(0.0, 1.0, grid)
    best = tuple(
        tuple(
            evaluate(replace(scenario, bluff=float(b), fold=float(f)), utility).best for b in axis
        )
        for f in axis
    )
    pot = scenario.pot_before_bet + scenario.bet
    return WhatIf(
        risk_neutral_best=evaluate(scenario).best,
        evaluation=evaluate(scenario, utility),
        call_bars=tuple(sensitivities(scenario, "call")),
        raise_bars=tuple(sensitivities(scenario, "raise")),
        bluff_grid=tuple(float(x) for x in axis),
        fold_grid=tuple(float(x) for x in axis),
        best_map=best,
        boundary=tuple(indifference_curve(scenario)),
        required_equity=required_equity(pot, scenario.bet),
        call_delta=equity_delta(pot, scenario.bet),
        fold_needed=fold_equity_needed(
            pot,
            scenario.raise_to,
            scenario.called_equity,
            scenario.pot_before_bet + 2 * scenario.raise_to,
        ),
    )

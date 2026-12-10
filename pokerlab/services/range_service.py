"""Range service: presets and sequential updates.

Probabilities are over the 1,326 combos; grids are 13 x 13 with the ace first, suited
hands above the diagonal. The acting player is described by one of the simulator's
archetypes or by any :class:`PlayerModel`.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt

from pokerlab.core.card import COMBOS, NUM_COMBOS, cards_to_mask
from pokerlab.core.notation import format_card, format_cards, parse_cards, parse_range
from pokerlab.opponent.bayes_update import normalise, remove_cards, update
from pokerlab.opponent.bots import ARCHETYPES, STYLES
from pokerlab.opponent.likelihood import AGGRESS, CALL, CHECK, FOLD, PlayerModel, action_matrix
from pokerlab.opponent.ranges import (
    CELL,
    CELL_SIZE,
    GRID_RANKS,
    OPENING_SHARE,
    cell_label,
    class_totals,
    preset,
    top_share,
)
from pokerlab.opponent.replay import Strengths
from pokerlab.probability.analysis import equity_by_opponent_combo
from pokerlab.probability.enumeration import hand_weights
from pokerlab.probability.monte_carlo import DealSampler, Spot, plain

FloatArray = npt.NDArray[np.float64]
POSITIONS: Final[tuple[str, ...]] = tuple(OPENING_SHARE)
ACTIONS: Final[tuple[str, ...]] = ("fold", "check", "call", "bet", "raise")
_CODE: Final = {"fold": FOLD, "check": CHECK, "call": CALL, "bet": AGGRESS, "raise": AGGRESS}
_STRENGTHS = Strengths()
VERSUS_BUDGET: Final = 300_000_000
"""Largest number of (matchup, runout) cases that :func:`versus` enumerates."""

__all__ = [
    "ACTIONS",
    "GRID_RANKS",
    "POSITIONS",
    "STYLES",
    "VERSUS_BUDGET",
    "RangeAction",
    "RangeGrid",
    "RangeView",
    "Versus",
    "grid",
    "presets",
    "toggle_cell",
    "top_percent",
    "update_range",
    "versus",
]


@dataclass(frozen=True)
class RangeAction:
    """An observed action: ``board`` is the board at that moment, empty before the flop."""

    action: str
    board: str = ""
    facing_bet: bool = False


@dataclass(frozen=True)
class RangeView:
    """A range after some evidence.

    ``probability[row][column]`` is the probability of that hand class; ``per_combo`` the
    probability of one combo of it; ``effective_combos`` is exp(entropy).
    """

    label: str
    probability: tuple[tuple[float, ...], ...]
    per_combo: tuple[tuple[float, ...], ...]
    labels: tuple[tuple[str, ...], ...]
    live_combos: int
    effective_combos: float
    expression: str
    """The same distribution in range notation, scaled so the likeliest combo has weight 1."""


def _view(label: str, probabilities: FloatArray) -> RangeView:
    totals = class_totals(probabilities)
    positive = probabilities[probabilities > 0]
    return RangeView(
        label,
        tuple(tuple(float(v) for v in row) for row in totals),
        tuple(tuple(float(v) for v in row) for row in totals / CELL_SIZE.reshape(13, 13)),
        tuple(tuple(cell_label(r, c) for c in range(13)) for r in range(13)),
        int(positive.size),
        float(np.exp(-(positive * np.log(positive)).sum())),
        _expression(probabilities / np.max(probabilities)),
    )


def _prior(prior: str, dead: str) -> FloatArray:
    weights = preset(prior) if prior.upper() in OPENING_SHARE else parse_range(prior)
    return remove_cards(normalise(weights), parse_cards(dead))


def presets(position: str) -> RangeView:
    """The opening range of a position."""
    return _view(f"{position.upper()} opening range", _prior(position, ""))


def update_range(
    prior: str,
    actions: Sequence[RangeAction],
    *,
    player: str | PlayerModel = "tight-aggressive",
    dead: str = "",
) -> list[RangeView]:
    """The range before any action and after each one.

    ``prior`` is a position name or a range expression; ``dead`` holds cards known to the
    observer. Raises ``ValueError`` for an action the model gives probability zero.
    """
    if isinstance(player, str):
        if player not in ARCHETYPES:
            raise ValueError(f"unknown player type {player!r}")
        player = ARCHETYPES[player]
    current = _prior(prior, dead)
    views = [_view("prior", current)]
    for step in actions:
        if step.action not in _CODE:
            raise ValueError(f"unknown action {step.action!r}")
        board = parse_cards(step.board)
        if len(board) not in (0, 3, 4, 5):
            raise ValueError("a board has 0, 3, 4 or 5 cards")
        facing = step.facing_bet or step.action in ("fold", "call")
        if facing and step.action in ("check", "bet"):
            raise ValueError(f"{step.action!r} is impossible when facing a bet")
        current = remove_cards(current, board)
        table = action_matrix(player.street(0 if not board else 1), _STRENGTHS(board), facing)
        current = update(current, table[:, _CODE[step.action]])
        views.append(_view(f"{step.action} {step.board}".strip(), current))
    return views


@dataclass(frozen=True)
class RangeGrid:
    """A range on the grid. ``weight`` is the mean weight of a cell's combos, ``blocked``
    the share of them that use a dead card; ``combos`` counts weighted combos that are
    still possible and ``share`` is that count over all possible combos."""

    expression: str
    weight: tuple[tuple[float, ...], ...]
    blocked: tuple[tuple[float, ...], ...]
    labels: tuple[tuple[str, ...], ...]
    combos: float
    removed: float
    share: float


def _weights(expression: str) -> FloatArray:
    if not expression.strip():
        return np.zeros(NUM_COMBOS)
    return parse_range(expression)


def _live(dead: str) -> npt.NDArray[np.bool_]:
    mask = cards_to_mask(parse_cards(dead))
    masks = (np.int64(1) << COMBOS[:, 0]) | (np.int64(1) << COMBOS[:, 1])
    result: npt.NDArray[np.bool_] = masks & mask == 0
    return result


def _expression(weights: FloatArray) -> str:
    """Range notation for a weight vector: one token per uniform cell, else per combo."""
    tokens = []
    for cell in range(169):
        members = np.flatnonzero(cell == CELL)
        values = weights[members]
        if not np.any(values > 0):
            continue
        if np.allclose(values, values[0]):
            tokens.append(_token(cell_label(cell // 13, cell % 13), float(values[0])))
        else:
            for combo, value in zip(members, values, strict=True):
                if value > 0:
                    name = format_cards(tuple(int(c) for c in COMBOS[combo]))
                    tokens.append(_token(name, float(value)))
    return ", ".join(tokens)


def _token(name: str, weight: float) -> str:
    return name if weight == 1.0 else f"{name}:{weight:.12g}"


def grid(expression: str, dead: str = "") -> RangeGrid:
    """A range expression on the 13 x 13 grid with card removal from ``dead``."""
    weights = _weights(expression)
    live = _live(dead)
    sizes = CELL_SIZE.reshape(13, 13)
    mean = class_totals(weights) / sizes
    blocked = class_totals((~live).astype(np.float64)) / sizes
    combos = float(weights[live].sum())
    return RangeGrid(
        expression,
        tuple(tuple(float(v) for v in row) for row in mean),
        tuple(tuple(float(v) for v in row) for row in blocked),
        tuple(tuple(cell_label(r, c) for c in range(13)) for r in range(13)),
        combos,
        float(weights[~live].sum()),
        combos / float(live.sum()),
    )


def toggle_cell(expression: str, row: int, column: int, weight: float = 1.0) -> str:
    """The range with a grid cell removed if all its combos already have ``weight``, and
    set to ``weight`` otherwise."""
    if not (0 <= row < 13 and 0 <= column < 13) or not 0 < weight <= 1:
        raise ValueError("need a cell of the grid and a weight in (0, 1]")
    weights = _weights(expression).copy()
    members = row * 13 + column == CELL
    weights[members] = 0.0 if np.allclose(weights[members], weight) else weight
    return _expression(weights)


def top_percent(percent: float) -> str:
    """The strongest ``percent`` of combos before the flop, as a range expression."""
    if not 0 < percent <= 100:
        raise ValueError("the percentage is in (0, 100]")
    return _expression(top_share(percent / 100))


@dataclass(frozen=True)
class Versus:
    """Range against range. ``equities[i]`` is the equity of the first range's combo
    ``combos[i]`` against the second range, ``weights[i]`` its probability among the first
    range's combos that can be dealt, and ``equity`` their weighted mean. ``exact`` is False
    when each combo was estimated from ``samples`` Monte Carlo deals; ``se`` is then the
    standard error of ``equity``, sqrt(sum P(h)^2 se_h^2), and 0 otherwise."""

    equity: float
    combos: tuple[str, ...]
    equities: tuple[float, ...]
    weights: tuple[float, ...]
    exact: bool
    samples: int
    seed: int
    se: float


def versus(
    first: str,
    second: str,
    board: str = "",
    dead: str = "",
    *,
    samples: int = 1000,
    seed: int = 20261205,
) -> Versus:
    """Equity of every combo of ``first`` against ``second``.

    Exact enumeration if it needs at most ``VERSUS_BUDGET`` cases, else plain Monte Carlo
    with ``samples`` deals per combo. A combo's probability is proportional to its weight
    times the weight of the opponent combos it leaves possible.
    """
    if not 100 <= samples <= 100_000:
        raise ValueError("use 100-100,000 samples per combo")
    mine, theirs = _weights(first), _weights(second)
    cards, gone = parse_cards(board), parse_cards(dead)
    if len(cards) not in (0, 3, 4, 5):
        raise ValueError("a board has 0, 3, 4 or 5 cards")
    Spot.of([mine, theirs], cards, gone)
    live = _live(board + " " + dead)
    members = np.flatnonzero((mine > 0) & live)
    unseen = 52 - len(cards) - len(gone) - 4
    cases = len(members) * int((theirs[live] > 0).sum()) * math.comb(unseen, 5 - len(cards))
    exact = cases <= VERSUS_BUDGET
    names: list[str] = []
    equities: list[float] = []
    mass: list[float] = []
    errors: list[float] = []
    for index, combo in enumerate(members):
        hole = (int(COMBOS[combo, 0]), int(COMBOS[combo, 1]))
        open_to = theirs * live * _live(format_card(hole[0]) + format_card(hole[1]))
        total = float(open_to.sum())
        if total == 0:
            continue
        if exact:
            found = equity_by_opponent_combo(hole, theirs, cards, gone)
            value, error = float(found.probabilities @ found.equity), 0.0
        else:
            spot = Spot.of([hand_weights(hole), theirs], cards, gone)
            sequence = np.random.SeedSequence(seed, spawn_key=(80, index))
            run = plain(DealSampler(spot), samples, sequence)
            value, error = run.estimate, run.se
        names.append(format_cards(hole))
        equities.append(value)
        errors.append(error)
        mass.append(float(mine[combo]) * total)
    if not names:
        raise ValueError("no pair of combos can be dealt together")
    probability = np.array(mass) / sum(mass)
    return Versus(
        float(probability @ np.array(equities)),
        tuple(names),
        tuple(equities),
        tuple(float(v) for v in probability),
        exact,
        0 if exact else samples,
        seed,
        float(np.sqrt(np.sum(np.square(probability * np.array(errors))))),
    )

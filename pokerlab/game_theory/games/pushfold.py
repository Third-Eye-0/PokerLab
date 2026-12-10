"""Heads-up push-or-fold Hold'em.

Blinds 0.5 and 1, effective stack S big blinds. The small blind (player 0) moves all in or
folds; the big blind calls or folds. No limping. In big blinds to the small blind:

    fold -> -0.5;   push, fold -> +1;   push, call -> S (2 E_ij - 1),

with E_ij the equity of starting-hand class i against class j. Classes are the 169 cells of
the 13 x 13 grid; E_ij averages over all combo pairs that share no card, and the joint
probability of (i, j) is the number n_ij of such pairs divided by their total.

The matrices are computed exactly from one board per suit class: a relabelling of suits
maps every class pair onto itself. They are cached on disk, not stored in the repository.
"""

import functools
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt
from scipy import optimize

from pokerlab.core.card import COMBOS, NUM_COMBOS
from pokerlab.core.evaluator import add_card, strength_of_state
from pokerlab.core.jit import compiled, compiled_parallel, prange
from pokerlab.opponent.ranges import CELL
from pokerlab.probability.strength import canonical_boards

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
CLASSES: Final = 169
BOARDS_PER_PAIR: Final = math.comb(48, 5)
CACHE: Final = Path(__file__).resolve().parents[3] / "data" / "cache" / "pushfold_equity_v2.npz"
_CHUNKS: Final = 48


@compiled
def _board_pairs(
    board: IntArray,
    weight: float,
    combos: IntArray,
    masks: IntArray,
    cell: IntArray,
    wins: FloatArray,
    ties: FloatArray,
    totals: FloatArray,
) -> None:
    state = (0, 0, 0, 0, 0, 0, 0, 0)
    used = 0
    for k in range(5):
        state = add_card(state, board[k])
        used |= 1 << board[k]
    n = 0
    ids = np.empty(combos.shape[0], dtype=np.int64)
    strength = np.empty(combos.shape[0], dtype=np.int64)
    for h in range(combos.shape[0]):
        if masks[h] & used == 0:
            ids[n] = h
            strength[n] = strength_of_state(add_card(add_card(state, combos[h, 0]), combos[h, 1]))
            n += 1
    for a in range(n):
        mask = masks[ids[a]]
        mine = strength[a]
        i = cell[ids[a]]
        for b in range(a + 1, n):
            if mask & masks[ids[b]]:
                continue
            j = cell[ids[b]]
            share = 1.0 if mine > strength[b] else (0.5 if mine == strength[b] else 0.0)
            wins[i, j] += weight * share
            wins[j, i] += weight * (1.0 - share)
            totals[i, j] += weight
            totals[j, i] += weight
            if mine == strength[b]:
                ties[i, j] += weight
                ties[j, i] += weight


@compiled_parallel
def _all_boards(
    boards: IntArray,
    sizes: IntArray,
    combos: IntArray,
    masks: IntArray,
    cell: IntArray,
    wins: FloatArray,
    ties: FloatArray,
    totals: FloatArray,
) -> None:
    chunks = wins.shape[0]
    for c in prange(chunks):
        for r in range(c, boards.shape[0], chunks):
            _board_pairs(
                boards[r], float(sizes[r]), combos, masks, cell, wins[c], ties[c], totals[c]
            )


def pair_counts() -> FloatArray:
    """n_ij: ordered pairs of non-overlapping combos of classes i and j."""
    masks = (np.int64(1) << COMBOS).sum(axis=1)
    free = (masks[:, None] & masks[None, :]) == 0
    one_hot = np.zeros((NUM_COMBOS, CLASSES))
    one_hot[np.arange(NUM_COMBOS), CELL] = 1
    result: FloatArray = one_hot.T @ free @ one_hot
    return result


def compute_class_equity() -> tuple[FloatArray, FloatArray, FloatArray]:
    """(equity, tie probability, weighted number of showdowns) of every class pair."""
    boards, sizes = canonical_boards()
    masks = (np.int64(1) << COMBOS).sum(axis=1)
    wins = np.zeros((_CHUNKS, CLASSES, CLASSES))
    ties = np.zeros((_CHUNKS, CLASSES, CLASSES))
    totals = np.zeros((_CHUNKS, CLASSES, CLASSES))
    _all_boards(boards, sizes, COMBOS, masks, CELL, wins, ties, totals)
    total = totals.sum(axis=0)
    equity: FloatArray = wins.sum(axis=0) / total
    tie: FloatArray = ties.sum(axis=0) / total
    return equity, tie, total


@functools.cache
def class_tables(cache: Path = CACHE) -> tuple[FloatArray, FloatArray, FloatArray]:
    """(E, T, n): the 169 x 169 equity, tie probability and non-overlapping pair counts,
    computed once."""
    counts = pair_counts()
    if cache.exists():
        stored = np.load(cache)
        equity, tie, total = stored["equity"], stored["tie"], stored["total"]
    else:
        equity, tie, total = compute_class_equity()
        cache.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache.with_name(f"{cache.stem}.partial.npz")
        np.savez(temporary, equity=equity, tie=tie, total=total)
        temporary.replace(cache)
    if not np.array_equal(total, counts * BOARDS_PER_PAIR):
        raise RuntimeError(f"the cached matrix is damaged; delete {cache}")
    for table in (equity, tie, counts):
        table.setflags(write=False)
    return equity, tie, counts


def class_equity(cache: Path = CACHE) -> tuple[FloatArray, FloatArray]:
    """(E, n) of :func:`class_tables`."""
    equity, _, counts = class_tables(cache)
    return equity, counts


@dataclass(frozen=True, eq=False)
class PushFold:
    """The game at one stack depth, in sequence-form-free bilinear form."""

    stack: float
    equity: FloatArray
    joint: FloatArray  # probability of the class pair

    @staticmethod
    def at(stack: float, cache: Path = CACHE) -> "PushFold":
        """The push-or-fold game at an effective stack, with the exact class equities (cached on
        disk)."""
        if not 1 <= stack <= 1000:
            raise ValueError("the effective stack must be between 1 and 1000 big blinds")
        equity, counts = class_equity(cache)
        return PushFold(stack, equity, counts / counts.sum())

    def _showdown(self) -> FloatArray:
        result: FloatArray = self.stack * (2 * self.equity - 1)
        return result

    def value(self, push: FloatArray, call: FloatArray) -> float:
        """Expected big blinds won by the small blind."""
        gain = 1.5 + call[None, :] * (self._showdown() - 1)
        return float(-0.5 + np.sum(self.joint * push[:, None] * gain))

    def push_advantage(self, call: FloatArray) -> FloatArray:
        """Per class, the small blind's value of pushing minus folding (times its
        probability)."""
        gain = 1.5 + call[None, :] * (self._showdown() - 1)
        result: FloatArray = np.sum(self.joint * gain, axis=1)
        return result

    def call_advantage(self, push: FloatArray) -> FloatArray:
        """Per class, the big blind's value of calling minus folding."""
        result: FloatArray = np.sum(self.joint * push[:, None] * (1 - self._showdown()), axis=0)
        return result

    def exploitability(self, push: FloatArray, call: FloatArray) -> float:
        """Half the sum of the best-response gains, in big blinds."""
        best_push = self.value((self.push_advantage(call) > 0).astype(np.float64), call)
        best_call = self.value(push, (self.call_advantage(push) > 0).astype(np.float64))
        return 0.5 * (best_push - best_call)


@dataclass(frozen=True, eq=False)
class PushFoldSolution:
    """Push and call frequencies of the 169 classes, the game's value from both sides and the
    exploitability."""

    stack: float
    push: FloatArray
    call: FloatArray
    value: float
    value_call_side: float
    exploitability: float


def solve_lp(game: PushFold) -> PushFoldSolution:
    """One linear programme per player. With M_ij = P_ij (S (2 E_ij - 1) - 1) the value is
    -1/2 + 3/2 sum_i p_i x_i + x^T M y."""
    matrix = game.joint * (game._showdown() - 1)
    marginal = game.joint.sum(axis=1)
    identity = np.eye(CLASSES)

    def run(
        cost: FloatArray,
        upper: FloatArray,
        rhs: FloatArray,
        free: tuple[float | None, float | None],
    ) -> tuple[float, FloatArray]:
        result = optimize.linprog(
            cost,
            A_ub=upper,
            b_ub=rhs,
            bounds=[(0, 1)] * CLASSES + [free] * CLASSES,
            method="highs",
        )
        if not result.success or result.x is None or result.fun is None:
            raise RuntimeError(f"the linear programme failed: {result.message}")
        return float(result.fun), np.clip(result.x[:CLASSES], 0.0, 1.0)

    # Small blind: maximise 3/2 p.x + sum_j z_j with z_j <= min(0, (M^T x)_j).
    cost = np.concatenate((-1.5 * marginal, -np.ones(CLASSES)))
    upper = np.hstack((-matrix.T, identity))
    objective, push = run(cost, upper, np.zeros(CLASSES), (None, 0.0))
    value = -0.5 - objective
    # Big blind: minimise sum_i w_i with w_i >= max(0, 3/2 p_i + (M y)_i).
    cost = np.concatenate((np.zeros(CLASSES), np.ones(CLASSES)))
    upper = np.hstack((matrix, -identity))
    objective, call = run(cost, upper, -1.5 * marginal, (0.0, None))
    other = -0.5 + objective
    return PushFoldSolution(game.stack, push, call, value, other, game.exploitability(push, call))


def solve_cfr(game: PushFold, iterations: int) -> PushFoldSolution:
    """CFR+ on the 338 information sets (each with two actions), as a cross-check."""
    if iterations < 1:
        raise ValueError("need at least one iteration")
    marginal = (game.joint.sum(axis=1), game.joint.sum(axis=0))
    regret = [np.zeros((2, CLASSES)), np.zeros((2, CLASSES))]
    total = [np.zeros(CLASSES), np.zeros(CLASSES)]

    def current(player: int) -> FloatArray:
        positive = np.maximum(regret[player], 0)
        norm = positive.sum(axis=0)
        result: FloatArray = np.where(norm > 0, positive[1] / np.where(norm > 0, norm, 1), 0.5)
        return result

    for t in range(1, iterations + 1):
        for player in (0, 1):
            mine, theirs = current(player), current(1 - player)
            advantage = game.push_advantage(theirs) if player == 0 else game.call_advantage(theirs)
            instant = np.stack((-mine * advantage, (1 - mine) * advantage))
            regret[player] = np.maximum(regret[player] + instant, 0)
            total[player] += t * mine * marginal[player]
    weight = iterations * (iterations + 1) / 2
    push: FloatArray = total[0] / (weight * marginal[0])
    call: FloatArray = total[1] / (weight * marginal[1])
    value = game.value(push, call)
    return PushFoldSolution(game.stack, push, call, value, value, game.exploitability(push, call))

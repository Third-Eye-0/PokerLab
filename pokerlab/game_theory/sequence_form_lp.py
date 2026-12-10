"""The sequence-form linear programme (Koller, Megiddo and von Stengel, 1994).

With realisation plans x, y (E x = e, F y = f) and payoff matrix A of player 0, player 0
solves

    max_{x, v} f^T v   subject to   F^T v <= A^T x,  E x = e,  x >= 0.

Player 1 solves the same programme with payoffs -A^T. Each player's programme is solved
separately with HiGHS.
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy import optimize, sparse

from pokerlab.game_theory.best_response import check
from pokerlab.game_theory.kernels import reaches
from pokerlab.game_theory.tree import Tree

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


@dataclass(frozen=True, eq=False)
class SequenceForm:
    """``sequence[s]`` is the sequence index (of its owner) that slot s extends to;
    sequence 0 is the empty one. ``constraint[p]`` is E (or F) and ``payoff`` is A."""

    sequence: IntArray
    parent: IntArray
    constraint: tuple[sparse.csr_matrix, sparse.csr_matrix]
    payoff: sparse.csr_matrix


def parent_slots(tree: Tree) -> IntArray:
    """For each information set, the slot of its owner's previous action (-1 if none).
    Raises if histories of a set disagree, i.e. without perfect recall."""
    a = tree.arrays
    n = tree.histories
    last = np.full((2, n), -1, dtype=np.int64)
    out = np.full(tree.information_sets, -2, dtype=np.int64)
    for h in range(n):
        if h:
            above = a.parent[h]
            last[:, h] = last[:, above]
            if a.player[above] >= 0:
                last[a.player[above], h] = a.slot[h]
        mover = a.player[h]
        if mover >= 0:
            i = a.infoset[h]
            if out[i] == -2:
                out[i] = last[mover, h]
            elif out[i] != last[mover, h]:
                raise ValueError("the game does not have perfect recall")
    return out


def sequence_form(tree: Tree) -> SequenceForm:
    """The sequence-form constraint matrices of both players and the payoff matrix of a tree."""
    a = tree.arrays
    parent = parent_slots(tree)
    sequence = np.zeros(tree.slots, dtype=np.int64)
    sizes = [1, 1]
    for i in range(tree.information_sets):
        p = int(a.owner[i])
        for s in range(a.offset[i], a.offset[i] + a.size[i]):
            sequence[s] = sizes[p]
            sizes[p] += 1
    constraints = []
    for p in (0, 1):
        mine = np.flatnonzero(a.owner == p)
        matrix = sparse.lil_matrix((mine.size + 1, sizes[p]))
        matrix[0, 0] = 1
        for row, j in enumerate(mine, 1):
            matrix[row, 0 if parent[j] < 0 else sequence[parent[j]]] = -1
            for s in range(a.offset[j], a.offset[j] + a.size[j]):
                matrix[row, sequence[s]] = 1
        constraints.append(matrix.tocsr())
    n = tree.histories
    current = np.zeros((2, n), dtype=np.int64)
    chance = np.ones(n)
    for h in range(1, n):
        above = a.parent[h]
        current[:, h] = current[:, above]
        chance[h] = chance[above]
        if a.player[above] >= 0:
            current[a.player[above], h] = sequence[a.slot[h]]
        else:
            chance[h] *= a.chance[h]
    leaves = np.flatnonzero(a.player == -2)
    payoff = sparse.csr_matrix(
        (chance[leaves] * a.payoff[leaves], (current[0, leaves], current[1, leaves])),
        shape=(sizes[0], sizes[1]),
    )
    return SequenceForm(sequence, parent, (constraints[0], constraints[1]), payoff)


def realisation_plan(
    tree: Tree, form: SequenceForm, strategy: FloatArray, player: int
) -> FloatArray:
    """x with x[0] = 1 and x[sequence of (I, a)] = x[parent of I] sigma(I, a)."""
    sigma = check(tree, strategy)
    a = tree.arrays
    plan = np.zeros(form.constraint[player].shape[1])
    plan[0] = 1
    # Information sets are numbered breadth first, so parents come before children.
    for i in range(tree.information_sets):
        if a.owner[i] != player:
            continue
        above = 1.0 if form.parent[i] < 0 else plan[form.sequence[form.parent[i]]]
        for s in range(a.offset[i], a.offset[i] + a.size[i]):
            plan[form.sequence[s]] = above * sigma[s]
    return plan


def behaviour(tree: Tree, form: SequenceForm, plans: tuple[FloatArray, FloatArray]) -> FloatArray:
    """The behaviour strategy of two realisation plans; uniform where a set is not reached."""
    a = tree.arrays
    out = tree.uniform()
    for i in range(tree.information_sets):
        plan = plans[a.owner[i]]
        slots = slice(a.offset[i], a.offset[i] + a.size[i])
        weights = np.maximum(plan[form.sequence[slots]], 0.0)
        total = weights.sum()
        if total > 1e-12:
            out[slots] = weights / total
    return out


def solve_player(
    own: sparse.csr_matrix, other: sparse.csr_matrix, payoff: sparse.csr_matrix
) -> tuple[float, FloatArray]:
    """max f^T v s.t. F^T v - B^T x <= 0, E x = e, x >= 0, where B = ``payoff`` is own x
    other, E = ``own`` and F = ``other``. Returns the value and x."""
    n_x = own.shape[1]
    n_v = other.shape[0]
    cost = np.zeros(n_x + n_v)
    cost[n_x] = -1.0
    upper = sparse.hstack((-payoff.T, other.T), format="csr")
    equal = sparse.hstack((own, sparse.csr_matrix((own.shape[0], n_v))), format="csr")
    rhs = np.zeros(own.shape[0])
    rhs[0] = 1.0
    result = optimize.linprog(
        cost,
        A_ub=upper,
        b_ub=np.zeros(upper.shape[0]),
        A_eq=equal,
        b_eq=rhs,
        bounds=[(0, None)] * n_x + [(None, None)] * n_v,
        method="highs",
    )
    if not result.success or result.x is None or result.fun is None:
        raise RuntimeError(f"the linear programme failed: {result.message}")
    return float(-result.fun), np.asarray(result.x[:n_x], dtype=np.float64)


@dataclass(frozen=True, eq=False)
class LPSolution:
    """``value`` is the game value for player 0; ``value_second`` the same from player 1's
    programme."""

    value: float
    value_second: float
    strategy: FloatArray
    form: SequenceForm


def solve_lp(tree: Tree) -> LPSolution:
    """Both players' equilibrium values and strategies from the sequence-form linear programmes."""
    form = sequence_form(tree)
    first, x = solve_player(form.constraint[0], form.constraint[1], form.payoff)
    second, y = solve_player(form.constraint[1], form.constraint[0], -form.payoff.T.tocsr())
    return LPSolution(first, -second, behaviour(tree, form, (x, y)), form)


def reach_weights(tree: Tree, strategy: FloatArray) -> FloatArray:
    """Probability that each information set is reached under ``strategy``."""
    reach = reaches(check(tree, strategy), tree.arrays)
    total = reach[0] * reach[1] * reach[2]
    inside = tree.arrays.infoset >= 0
    out: FloatArray = np.bincount(
        tree.arrays.infoset[inside], weights=total[inside], minlength=tree.information_sets
    )
    return out

"""Compiled passes over a :class:`~pokerlab.game_theory.tree.Arrays` tree."""

import numpy as np
import numpy.typing as npt

from pokerlab.core.jit import compiled
from pokerlab.game_theory.tree import Arrays

FloatArray = npt.NDArray[np.float64]


@compiled
def regret_matching(regrets: FloatArray, tree: Arrays) -> FloatArray:
    """sigma(I, a) proportional to max(R(I, a), 0), uniform if no regret is positive."""
    out = np.empty(regrets.shape[0])
    for i in range(tree.owner.shape[0]):
        start = tree.offset[i]
        stop = start + tree.size[i]
        total = 0.0
        for s in range(start, stop):
            total += max(regrets[s], 0.0)
        for s in range(start, stop):
            out[s] = max(regrets[s], 0.0) / total if total > 0 else 1.0 / tree.size[i]
    return out


@compiled
def reaches(sigma: FloatArray, tree: Arrays) -> FloatArray:
    """Reach probability of every history, factored as rows player 0, player 1, chance."""
    n = tree.player.shape[0]
    out = np.ones((3, n))
    for h in range(1, n):
        above = tree.parent[h]
        for k in range(3):
            out[k, h] = out[k, above]
        mover = tree.player[above]
        if mover == -1:
            out[2, h] *= tree.chance[h]
        else:
            out[mover, h] *= sigma[tree.slot[h]]
    return out


@compiled
def values(sigma: FloatArray, tree: Arrays) -> FloatArray:
    """Expected payoff to player 0 from every history."""
    n = tree.player.shape[0]
    out = tree.payoff.copy()
    for h in range(n - 1, 0, -1):
        above = tree.parent[h]
        weight = tree.chance[h] if tree.player[above] == -1 else sigma[tree.slot[h]]
        out[above] += weight * out[h]
    return out


@compiled
def accumulate(
    sigma: FloatArray,
    tree: Arrays,
    player: int,
    regret: FloatArray,
    average: FloatArray,
    weight: float,
) -> None:
    """One traversal for ``player``: add the counterfactual regrets of ``sigma`` to
    ``regret`` and ``weight`` times own reach times ``sigma`` to ``average``."""
    reach = reaches(sigma, tree)
    value = values(sigma, tree)
    sign = 1.0 if player == 0 else -1.0
    for h in range(1, tree.player.shape[0]):
        above = tree.parent[h]
        if tree.player[above] != player:
            continue
        s = tree.slot[h]
        counterfactual = reach[1 - player, above] * reach[2, above]
        regret[s] += counterfactual * sign * (value[h] - value[above])
        average[s] += weight * reach[player, above] * sigma[s]


@compiled
def best_response(sigma: FloatArray, tree: Arrays, player: int) -> tuple[float, FloatArray]:
    """The value for ``player`` of a best response to the opponent's part of ``sigma``, and
    that response as a pure strategy on the player's slots.

    The choice at an information set maximises the sum over its histories of
    counterfactual reach (opponent and chance) times the value of each action.
    """
    reach = reaches(sigma, tree)
    sign = 1.0 if player == 0 else -1.0
    value = sign * tree.payoff
    gathered = np.zeros(sigma.shape[0])
    choice = np.full(tree.owner.shape[0], -1)
    for depth in range(tree.depths.shape[0] - 2, -1, -1):
        low = tree.depths[depth]
        high = tree.depths[depth + 1]
        for h in range(low, high):
            if tree.player[h] == player:
                weight = reach[1 - player, h] * reach[2, h]
                for a in range(tree.degree[h]):
                    gathered[tree.offset[tree.infoset[h]] + a] += weight * value[tree.first[h] + a]
        for h in range(low, high):
            mover = tree.player[h]
            if mover == player:
                i = tree.infoset[h]
                if choice[i] < 0:
                    start = tree.offset[i]
                    best = 0
                    for a in range(1, tree.size[i]):
                        if gathered[start + a] > gathered[start + best]:
                            best = a
                    choice[i] = best
                value[h] = value[tree.first[h] + choice[i]]
            elif mover != -2:
                total = 0.0
                for c in range(tree.first[h], tree.first[h] + tree.degree[h]):
                    total += (tree.chance[c] if mover == -1 else sigma[tree.slot[c]]) * value[c]
                value[h] = total
    response = sigma.copy()
    for i in range(tree.owner.shape[0]):
        if tree.owner[i] == player:
            start = tree.offset[i]
            for a in range(tree.size[i]):
                response[start + a] = 1.0 if a == max(choice[i], 0) else 0.0
    return value[0], response

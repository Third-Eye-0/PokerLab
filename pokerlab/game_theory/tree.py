"""Compiling a game into flat arrays.

Histories are numbered breadth first, so a parent precedes its children, the children of a
history are contiguous and each depth is a contiguous block. Every information set owns a
block of ``action slots``; a strategy is one probability per slot (a behaviour strategy of
both players).
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from pokerlab.game_theory.games.base import CHANCE, TERMINAL, Game, State

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


class Arrays(NamedTuple):
    """The arrays compiled kernels use. Histories: ``player``, ``parent``, ``first`` child,
    ``degree`` (number of children), ``infoset``, ``chance`` probability of the edge into the
    history, ``slot`` of the action leading to it (-1 after chance), ``payoff``.
    Information sets: ``owner``, ``offset`` and ``size`` of their slots."""

    player: IntArray
    parent: IntArray
    first: IntArray
    degree: IntArray
    infoset: IntArray
    chance: FloatArray
    slot: IntArray
    payoff: FloatArray
    owner: IntArray
    offset: IntArray
    size: IntArray
    depths: IntArray
    """Histories of depth d are ``depths[d] .. depths[d + 1] - 1``."""


@dataclass(frozen=True, eq=False)
class Tree:
    """A game compiled to arrays, with information-set keys and action names."""

    name: str
    ante: float
    arrays: Arrays
    keys: tuple[str, ...]
    actions: tuple[tuple[str, ...], ...]
    root_state: State

    @property
    def histories(self) -> int:
        """Number of histories (nodes)."""
        return int(self.arrays.player.size)

    @property
    def information_sets(self) -> int:
        """Number of information sets."""
        return len(self.keys)

    @property
    def slots(self) -> int:
        """Number of (information set, action) pairs, the length of a strategy vector."""
        return int(self.arrays.size.sum())

    def uniform(self) -> FloatArray:
        """The strategy that plays every action with equal probability."""
        out: FloatArray = np.repeat(1.0 / self.arrays.size, self.arrays.size)
        return out

    def slots_of(self, key: str) -> slice:
        """Positions of an information set's actions in a strategy vector."""
        i = self.keys.index(key)
        start = int(self.arrays.offset[i])
        return slice(start, start + int(self.arrays.size[i]))

    def strategy(self, table: Mapping[str, Sequence[float]]) -> FloatArray:
        """A slot vector from probabilities per information set; others are uniform."""
        out = self.uniform()
        for key, probabilities in table.items():
            at = self.slots_of(key)
            values = np.asarray(probabilities, dtype=np.float64)
            if values.shape != (at.stop - at.start,) or abs(values.sum() - 1) > 1e-9:
                raise ValueError(f"{key}: need {at.stop - at.start} probabilities summing to 1")
            out[at] = values
        return out

    def table(self, strategy: FloatArray) -> dict[str, dict[str, float]]:
        """A strategy as {information set: {action: probability}}."""
        out = {}
        for i, key in enumerate(self.keys):
            start = int(self.arrays.offset[i])
            out[key] = {a: float(strategy[start + j]) for j, a in enumerate(self.actions[i])}
        return out


def build(game: Game, *, max_histories: int = 5_000_000) -> Tree:
    """Traverse the game breadth first."""
    states: list[State] = [game.root()]
    player: list[int] = []
    parent = [-1]
    chance = [1.0]
    slot = [-1]
    depth = [0]
    first: list[int] = []
    count: list[int] = []
    infoset: list[int] = []
    payoff: list[float] = []
    index: dict[str, int] = {}
    owner: list[int] = []
    offset: list[int] = []
    sizes: list[int] = []
    names: list[tuple[str, ...]] = []
    level: list[int] = []
    slots = 0
    at = 0
    while at < len(states):
        state = states[at]
        mover = state.player()
        player.append(mover)
        first.append(len(states))
        infoset.append(-1)
        payoff.append(0.0)
        children: list[tuple[State, float, int]] = []
        if mover == TERMINAL:
            payoff[at] = state.payoff()
        elif mover == CHANCE:
            outcomes = state.chance()
            if abs(sum(p for p, _ in outcomes) - 1) > 1e-9:
                raise ValueError("chance probabilities must sum to 1")
            children = [(s, p, -1) for p, s in outcomes]
        else:
            key = state.information_set()
            actions = tuple(state.actions())
            if key not in index:
                index[key] = len(names)
                owner.append(mover)
                offset.append(slots)
                sizes.append(len(actions))
                names.append(actions)
                level.append(depth[at])
                slots += len(actions)
            i = index[key]
            if owner[i] != mover or names[i] != actions or level[i] != depth[at]:
                raise ValueError(f"inconsistent information set {key!r}")
            infoset[at] = i
            children = [(state.child(a), 1.0, offset[i] + a) for a in range(len(actions))]
        count.append(len(children))
        for successor, probability, edge in children:
            states.append(successor)
            parent.append(at)
            chance.append(probability)
            slot.append(edge)
            depth.append(depth[at] + 1)
        if len(states) > max_histories:
            raise ValueError(f"the game has more than {max_histories:,} histories")
        at += 1
    depths = np.searchsorted(np.array(depth), np.arange(depth[-1] + 2)).astype(np.int64)

    def integers(values: Sequence[int]) -> IntArray:
        return np.array(values, dtype=np.int64)

    arrays = Arrays(
        integers(player),
        integers(parent),
        integers(first),
        integers(count),
        integers(infoset),
        np.array(chance),
        integers(slot),
        np.array(payoff),
        integers(owner),
        integers(offset),
        integers(sizes),
        depths,
    )
    return Tree(game.name, game.ante, arrays, tuple(index), tuple(names), game.root())

"""Push-or-fold equilibria with payoffs in prize money.

Blinds 0.5 and 1. "Heads-up": the small blind pushes or folds, the big blind calls or
folds, and any other players keep their stacks but share in the payouts. "3-handed": the
button acts first; the blinds then call or push as the action requires. Payoffs are ICM
equities of the resulting stacks, or the stacks themselves for the chip-EV comparison.

The prize-money games are not zero-sum, so equilibrium is not guaranteed by the method:
regret matching+ with linear averaging is run and the result is certified by each player's
best-response gain.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt

from pokerlab.game_theory.games.pushfold import class_tables
from pokerlab.tournament.icm_dp import icm
from pokerlab.tournament.three_way import ORDERS, three_way_tables

FloatArray = npt.NDArray[np.float64]
SMALL_BLIND: Final = 0.5
BIG_BLIND: Final = 1.0
TOLERANCE: Final = 1e-5
"""Largest accepted best-response gain, as a share of the total payoff."""
MAX_ITERATIONS: Final = 5000
FOLDED: Final = -1


def settle(stacks: FloatArray, committed: FloatArray, ranks: Sequence[int]) -> FloatArray:
    """Stacks after a hand: the pot is split into layers at each commitment level; each
    layer goes to the best rank among the players who reached it and have not folded
    (rank :data:`FOLDED`), shared equally on ties."""
    after: FloatArray = stacks - committed
    previous = 0.0
    for level in np.unique(committed[committed > 0]):
        inside = [int(i) for i in np.flatnonzero(committed >= level - 1e-12)]
        pot = (level - previous) * len(inside)
        live = [i for i in inside if ranks[i] != FOLDED]
        if live:
            best = max(ranks[i] for i in live)
            winners = [i for i in live if ranks[i] == best]
        else:
            winners = inside
        for i in winners:
            after[i] += pot / len(winners)
        previous = level
    after[np.abs(after) < 1e-9] = 0.0
    return after


Payoff = Callable[[FloatArray], FloatArray]


def _payoff(stacks: FloatArray, prizes: npt.ArrayLike | None) -> tuple[Payoff, float]:
    """Value of final stacks for every player, and the total value."""
    if prizes is None:
        return (lambda after: after), float(stacks.sum())
    money = np.asarray(prizes, dtype=np.float64)
    if money.size == 0 or money.sum() <= 0:
        raise ValueError("give at least one positive prize")
    value: Payoff = lambda after: icm(after, money, stacks).equity  # noqa: E731
    return value, float(money.sum())


def _check(stacks: npt.ArrayLike, seats: Sequence[int]) -> FloatArray:
    s = np.asarray(stacks, dtype=np.float64)
    if s.ndim != 1 or np.any(s < BIG_BLIND):
        raise ValueError("every stack must be at least one big blind")
    if len(set(seats)) != len(seats) or not all(0 <= i < s.size for i in seats):
        raise ValueError("the seats must be different players")
    return s


@dataclass(frozen=True, eq=False)
class Equilibrium:
    """``strategies`` holds the push or call probability per starting-hand class at each
    decision; ``values`` the expected payoff of every player; ``gains`` the best-response
    gain of each acting player, in payoff units."""

    seats: tuple[int, ...]
    strategies: dict[str, FloatArray]
    shares: dict[str, float]
    values: FloatArray
    gains: tuple[float, ...]
    total: float
    iterations: int

    @property
    def converged(self) -> bool:
        """Whether no player can gain more than the tolerance (a share of the prize pool) by
        deviating."""
        return max(self.gains) <= TOLERANCE * self.total


Advantages = Callable[[str, dict[str, FloatArray]], FloatArray]
"""Value of acting minus folding per class, weighted by the probability of the class and of
reaching the decision, at one decision given everyone's strategies."""


def _iterate(
    decisions: Sequence[tuple[int, str]],
    advantages: Advantages,
    total: float,
    max_iterations: int,
) -> tuple[dict[str, FloatArray], tuple[float, ...], int]:
    names = [n for _, n in decisions]
    players = sorted({p for p, _ in decisions})
    regret = {n: np.zeros((2, 169)) for n in names}
    sums = {n: np.zeros(169) for n in names}
    current = {n: np.full(169, 0.5) for n in names}
    average = dict(current)
    gains: tuple[float, ...] = tuple(np.inf for _ in players)
    done = 0
    for t in range(1, max_iterations + 1):
        done = t
        for player in players:
            mine = [n for p, n in decisions if p == player]
            found = {n: advantages(n, current) for n in mine}
            for n in mine:
                x = current[n]
                regret[n] = np.maximum(
                    regret[n] + np.stack((-x * found[n], (1 - x) * found[n])), 0.0
                )
                norm = regret[n].sum(axis=0)
                current[n] = np.where(norm > 0, regret[n][1] / np.where(norm > 0, norm, 1), 0.5)
        for n in names:
            sums[n] += t * current[n]
        if t % 25 == 0 or t == max_iterations:
            average = {n: np.clip(sums[n] / (t * (t + 1) / 2), 0.0, 1.0) for n in names}
            measured = []
            for player in players:
                gain = 0.0
                for p, n in decisions:
                    if p == player:
                        a = advantages(n, average)
                        gain += float(np.sum(np.maximum(a, 0.0) - average[n] * a))
                measured.append(gain)
            gains = tuple(measured)
            if max(gains) <= TOLERANCE * total:
                break
    return average, gains, done


def _two_way(
    value: Payoff,
    stacks: FloatArray,
    committed: FloatArray,
    first: int,
    second: int,
) -> FloatArray:
    """Payoffs (player, class of ``first``, class of ``second``) of a two-way all-in."""
    equity, tie, _ = class_tables()
    outcomes = []
    for ranks in ((1, 0), (0, 0), (0, 1)):
        full = [FOLDED] * stacks.size
        full[first], full[second] = ranks
        outcomes.append(value(settle(stacks, committed, full)))
    win, split, lose = outcomes
    probabilities = (equity - tie / 2, tie, 1 - equity - tie / 2)
    result: FloatArray = sum(  # type: ignore[assignment]
        v[:, None, None] * p[None, :, :]
        for v, p in zip((win, split, lose), probabilities, strict=True)
    )
    return result


def _commit(stacks: FloatArray, amounts: dict[int, float]) -> FloatArray:
    out = np.zeros(stacks.size)
    for player, amount in amounts.items():
        out[player] = min(amount, stacks[player])
    return out


def _alone(stacks: FloatArray, committed: FloatArray, winner: int) -> FloatArray:
    ranks = [FOLDED] * stacks.size
    ranks[winner] = 0
    return settle(stacks, committed, ranks)


def solve_blinds(
    stacks: npt.ArrayLike,
    prizes: npt.ArrayLike | None,
    small: int = 0,
    big: int = 1,
    *,
    max_iterations: int = MAX_ITERATIONS,
) -> Equilibrium:
    """Small blind against big blind. ``prizes=None`` plays for chips."""
    s = _check(stacks, (small, big))
    value, total = _payoff(s, prizes)
    _, _, counts = class_tables()
    joint = counts / counts.sum()
    blinds = _commit(s, {small: SMALL_BLIND, big: BIG_BLIND})
    folded = value(_alone(s, blinds, big))
    uncalled = value(_alone(s, _commit(s, {small: s[small], big: BIG_BLIND}), small))
    allin = _two_way(value, s, _commit(s, {small: s[small], big: s[small]}), small, big)

    def advantages(name: str, x: dict[str, FloatArray]) -> FloatArray:
        if name == "small blind push":
            call = x["big blind call"]
            gain = (1 - call) * (uncalled[small] - folded[small]) + call * (
                allin[small] - folded[small]
            )
            out: FloatArray = np.sum(joint * gain, axis=1)
            return out
        push = x["small blind push"]
        out = np.sum(joint * push[:, None] * (allin[big] - uncalled[big]), axis=0)
        return out

    decisions = ((small, "small blind push"), (big, "big blind call"))
    found, gains, iterations = _iterate(decisions, advantages, total, max_iterations)
    push, call = found["small blind push"], found["big blind call"]
    reach = joint * push[:, None]
    values = np.array(
        [
            np.sum(joint * (1 - push[:, None])) * folded[p]
            + np.sum(reach * (1 - call[None, :])) * uncalled[p]
            + np.sum(reach * call[None, :] * allin[p])
            for p in range(s.size)
        ]
    )
    shares = {
        "small blind push": float(joint.sum(axis=1) @ push),
        "big blind call": float(np.sum(reach * call[None, :]) / max(reach.sum(), 1e-300)),
    }
    return Equilibrium((small, big), found, shares, values, gains, total, iterations)


def solve_three_handed(
    stacks: npt.ArrayLike,
    prizes: npt.ArrayLike | None,
    button: int = 0,
    small: int = 1,
    big: int = 2,
    *,
    max_iterations: int = MAX_ITERATIONS,
) -> Equilibrium:
    """Button, small blind and big blind. ``prizes=None`` plays for chips."""
    s = _check(stacks, (button, small, big))
    value, total = _payoff(s, prizes)
    counts, orders = three_way_tables()
    joint: FloatArray = counts / counts.sum()
    # Payoffs of the uncontested endings.
    walk = value(_alone(s, _commit(s, {small: SMALL_BLIND, big: BIG_BLIND}), big))
    steal_sb = value(_alone(s, _commit(s, {small: s[small], big: BIG_BLIND}), small))
    steal_btn = value(
        _alone(s, _commit(s, {button: s[button], small: SMALL_BLIND, big: BIG_BLIND}), button)
    )
    # Two-way all-ins, indexed by (earlier player's class, later player's class).
    blinds_in = _two_way(value, s, _commit(s, {small: s[small], big: s[small]}), small, big)
    btn_bb = _two_way(
        value, s, _commit(s, {button: s[button], small: SMALL_BLIND, big: s[button]}), button, big
    )
    btn_sb = _two_way(
        value, s, _commit(s, {button: s[button], small: s[button], big: BIG_BLIND}), button, small
    )
    called = min(s[small], s[button])
    three = _commit(s, {button: s[button], small: called, big: max(s[button], called)})
    outcome = []
    for order in ORDERS:
        ranks = [FOLDED] * s.size
        ranks[button], ranks[small], ranks[big] = order
        outcome.append(value(settle(s, three, ranks)))
    weighted: dict[int, FloatArray] = {}

    def contested(player: int) -> FloatArray:
        """joint probability times the expected three-way payoff of ``player``."""
        if player not in weighted:
            table = np.zeros(joint.shape)
            for index in range(len(ORDERS)):
                table += orders[index] * outcome[index][player]
            weighted[player] = table * joint
        return weighted[player]

    # Axes of the joint tensor: i button, j small blind, k big blind.
    joint_ikj: FloatArray = np.ascontiguousarray(joint.transpose(0, 2, 1))

    def over_j(w: FloatArray) -> FloatArray:
        out: FloatArray = joint_ikj @ w
        return out

    def over_k(w: FloatArray) -> FloatArray:
        out: FloatArray = joint @ w
        return out

    def over_i(w: FloatArray) -> FloatArray:
        out: FloatArray = np.tensordot(w, joint, 1)
        return out

    def button_push(p: int, x: dict[str, FloatArray]) -> FloatArray:
        """Per button class: joint-weighted payoff of ``p`` after the button pushes."""
        sb, bb, both = x["small blind call"], x["big blind call v button"], x["big blind overcall"]
        folds = over_j(1 - sb)
        out: FloatArray = steal_btn[p] * (folds @ (1 - bb)) + (folds * btn_bb[p]) @ bb
        out += (over_k(1 - both) * btn_sb[p]) @ sb
        out += (contested(p) @ both) @ sb
        return out

    def button_fold(p: int, x: dict[str, FloatArray]) -> FloatArray:
        push, bb = x["small blind push"], x["big blind call v small"]
        out: FloatArray = walk[p] * (over_k(np.ones(169)) @ (1 - push))
        out += steal_sb[p] * (over_k(1 - bb) @ push)
        out += np.tensordot(joint, push[:, None] * bb[None, :] * blinds_in[p], 2)
        return out

    def advantages(name: str, x: dict[str, FloatArray]) -> FloatArray:
        out: FloatArray
        if name == "button push":
            return button_push(button, x) - button_fold(button, x)
        a = x["button push"]
        if name == "small blind call":
            bb, both = x["big blind call v button"], x["big blind overcall"]
            out = a @ (btn_sb[small] * over_k(1 - both))
            out += a @ (contested(small) @ both)
            out -= steal_btn[small] * np.tensordot(a[:, None] * (1 - bb)[None, :], joint_ikj, 2)
            out -= np.tensordot(a[:, None] * bb[None, :] * btn_bb[small], joint_ikj, 2)
            return out
        if name == "big blind call v button":
            folds = over_j(1 - x["small blind call"])
            out = a @ (folds * (btn_bb[big] - steal_btn[big]))
            return out
        if name == "big blind overcall":
            pair = a[:, None] * x["small blind call"][None, :]
            out = np.tensordot(pair, contested(big), 2)
            out -= np.tensordot(pair * btn_sb[big], joint, 2)
            return out
        reach = over_i(1 - a)  # (j, k)
        if name == "small blind push":
            bb = x["big blind call v small"]
            out = np.sum(
                reach
                * (
                    (1 - bb) * (steal_sb[small] - walk[small])
                    + bb * (blinds_in[small] - walk[small])
                ),
                axis=1,
            )
            return out
        push = x["small blind push"]
        out = push @ (reach * (blinds_in[big] - steal_sb[big]))
        return out

    decisions = (
        (button, "button push"),
        (small, "small blind call"),
        (small, "small blind push"),
        (big, "big blind call v button"),
        (big, "big blind overcall"),
        (big, "big blind call v small"),
    )
    found, gains, iterations = _iterate(decisions, advantages, total, max_iterations)
    a = found["button push"]
    values = np.array(
        [float(a @ button_push(p, found) + (1 - a) @ button_fold(p, found)) for p in range(s.size)]
    )
    marginal = joint.sum(axis=(1, 2))
    shares = {"button push": float(marginal @ a)}
    for name in ("small blind call", "small blind push"):
        shares[name] = float(joint.sum(axis=(0, 2)) @ found[name])
    for name in ("big blind call v button", "big blind overcall", "big blind call v small"):
        shares[name] = float(joint.sum(axis=(0, 1)) @ found[name])
    return Equilibrium((button, small, big), found, shares, values, gains, total, iterations)

"""Per-combo opponent behaviour (the interface between ranges and the game tree).

At an opponent node a policy returns a matrix of shape (1326, actions) with
P(a | h, s) in row h. The tree builder derives P(a) = sum_h pi(h) P(a|h) and the posterior
range after a, so calling and raising ranges differ from the range before the action.
:class:`FrequencyPolicy` fills the matrix from target frequencies; the learned action
likelihood of the opponent model fills the same matrix.
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt

from pokerlab.core.card import NUM_COMBOS
from pokerlab.probability.strength import uniform_equity

FloatArray = npt.NDArray[np.float64]
AGGRESSIVE = ("bet", "raise")


@dataclass(frozen=True)
class Action:
    """``kind`` is fold, check, call, bet or raise; ``amount`` is the chips put in now."""

    kind: str
    amount: float
    label: str


@dataclass(frozen=True, eq=False)
class OpponentContext:
    """What the opponent's behaviour may depend on. ``to_call`` is the bet faced."""

    board: tuple[int, ...]
    probabilities: FloatArray
    actions: tuple[Action, ...]
    pot: float
    to_call: float


class Policy(Protocol):
    """Opponent behaviour: probabilities of each action for each of the 1,326 combos."""

    def action_probabilities(self, context: OpponentContext) -> FloatArray:
        """Matrix (1326, len(context.actions)); rows of live combos sum to 1."""
        ...


def mass_slice(
    probabilities: FloatArray, strength: FloatArray, low: float, high: float
) -> FloatArray:
    """Fraction of each combo lying between quantiles ``low`` and ``high`` of strength.

    Combos are ordered by increasing ``strength`` and carry mass ``probabilities``; combos
    of equal strength are split in the same proportion.
    """
    live = np.flatnonzero(probabilities > 0)
    levels, group = np.unique(strength[live], return_inverse=True)
    mass = np.bincount(group, weights=probabilities[live], minlength=levels.size)
    upper = np.cumsum(mass) / mass.sum()
    lower = upper - mass / mass.sum()
    inside = np.clip(np.minimum(upper, high) - np.maximum(lower, low), 0.0, None)
    out = np.zeros(probabilities.shape)
    out[live] = np.clip(inside / (upper - lower), 0.0, 1.0)[group]
    return out


class FrequencyPolicy:
    """An opponent who acts by hand strength with fixed overall frequencies.

    Facing a bet: the strongest ``raise_vs_bet`` share of the current range raises, the
    weakest ``fold_to_bet`` share folds, the rest calls. When it may bet: it bets
    ``bet_when_checked_to`` of the range, a ``bluff_share`` of those bets taken from the
    weakest hands and the rest from the strongest. Strength is equity against a uniform
    hand on the current board. Probability for several sizes is split equally between them.
    """

    def __init__(
        self,
        fold_to_bet: float = 0.4,
        raise_vs_bet: float = 0.1,
        bet_when_checked_to: float = 0.4,
        bluff_share: float = 0.3,
    ) -> None:
        values = (fold_to_bet, raise_vs_bet, bet_when_checked_to, bluff_share)
        if min(values) < 0 or max(values) > 1 or fold_to_bet + raise_vs_bet > 1 + 1e-12:
            raise ValueError("frequencies must be probabilities with fold + raise <= 1")
        self.fold_to_bet = fold_to_bet
        self.raise_vs_bet = raise_vs_bet
        self.bet_when_checked_to = bet_when_checked_to
        self.bluff_share = bluff_share
        self._strength: dict[tuple[int, ...], FloatArray] = {}

    def strength(self, board: tuple[int, ...]) -> FloatArray:
        """Equity of every combo against a random hand on this board (cached by board)."""
        key = tuple(sorted(board))
        if key not in self._strength:
            self._strength[key] = np.nan_to_num(uniform_equity(key), nan=0.0)
        return self._strength[key]

    def action_probabilities(self, context: OpponentContext) -> FloatArray:
        """Matrix (1326, actions): the weakest combos fold and the strongest raise, in the shares
        given by the frequencies; bluffs come from the weakest combos."""
        pi = context.probabilities
        strength = self.strength(context.board)
        kinds = [a.kind for a in context.actions]
        aggressive = [i for i, k in enumerate(kinds) if k in AGGRESSIVE]
        matrix = np.zeros((NUM_COMBOS, len(kinds)))
        if context.to_call > 0:
            fold = mass_slice(pi, strength, 0.0, self.fold_to_bet)
            top = mass_slice(pi, strength, 1.0 - self.raise_vs_bet, 1.0)
            raising = top if aggressive else np.zeros(NUM_COMBOS)
            matrix[:, kinds.index("fold")] = fold
            matrix[:, kinds.index("call")] = np.clip(1.0 - fold - raising, 0.0, 1.0)
        else:
            bets = self.bet_when_checked_to if aggressive else 0.0
            raising = mass_slice(pi, strength, 0.0, bets * self.bluff_share) + mass_slice(
                pi, strength, 1.0 - bets * (1.0 - self.bluff_share), 1.0
            )
            matrix[:, kinds.index("check")] = np.clip(1.0 - raising, 0.0, 1.0)
        for i in aggressive:
            matrix[:, i] = raising / len(aggressive)
        return matrix

"""Building a heads-up post-flop game tree from a state, a range and an opponent policy.

Action abstraction: bets of given fractions of the pot, raises by given fractions of the
pot after calling, and all-in; amounts are capped at the effective stack and duplicates
merged. At most ``max_raises`` raises per street (the first bet is not a raise).

Card abstraction: with ``buckets = k`` the next cards are sorted by hero's equity against
the current range, cut into at most k groups of about equal probability, and each group is
represented by its card nearest the group's mean equity. ``buckets = None`` keeps every
card and is exact.

Payoffs are hero's profit in chips relative to folding at the root.
"""

import math
from dataclasses import dataclass, replace

import numpy as np
import numpy.typing as npt

from pokerlab.core.card import COMBOS, NUM_COMBOS, cards_to_mask, remaining_cards
from pokerlab.core.evaluator import evaluate_batch
from pokerlab.core.game_state import GameState
from pokerlab.core.notation import format_card
from pokerlab.decision.game_tree import Decision, Node, Random, Terminal
from pokerlab.decision.policy import AGGRESSIVE, Action, OpponentContext, Policy
from pokerlab.decision.risk import Lottery
from pokerlab.opponent.bayes_update import mask_cards, update
from pokerlab.probability.analysis import equity_by_opponent_combo

FloatArray = npt.NDArray[np.float64]
_TINY = 1e-12


@dataclass(frozen=True)
class Abstraction:
    """Sizes are fractions of the pot; see the module docstring."""

    bet_sizes: tuple[float, ...] = (0.33, 0.5, 0.75, 1.0)
    raise_sizes: tuple[float, ...] = (1.0,)
    all_in: bool = True
    max_raises: int = 1
    buckets: int | None = None
    max_nodes: int = 2_000_000

    def __post_init__(self) -> None:
        if any(s <= 0 for s in (*self.bet_sizes, *self.raise_sizes)):
            raise ValueError("bet and raise sizes must be positive fractions of the pot")
        if self.max_raises < 0 or (self.buckets is not None and self.buckets < 1):
            raise ValueError("max_raises must be >= 0 and buckets >= 1")


class TreeTooLargeError(ValueError):
    """Raised when a tree would exceed ``Abstraction.max_nodes``."""


class Showdowns:
    """Hero's win and tie probability against each opponent combo, cached per board."""

    def __init__(self, hero: tuple[int, int], dead: tuple[int, ...] = ()) -> None:
        self.hero = hero
        self.dead = dead
        self._cache: dict[tuple[int, ...], tuple[FloatArray, FloatArray]] = {}

    def live(self, board: tuple[int, ...]) -> npt.NDArray[np.bool_]:
        """Which combos share no card with hero, the board or the dead cards."""
        open_cards = np.zeros(52, dtype=bool)
        open_cards[remaining_cards(cards_to_mask((*self.hero, *board, *self.dead)))] = True
        result: npt.NDArray[np.bool_] = open_cards[COMBOS[:, 0]] & open_cards[COMBOS[:, 1]]
        return result

    def __call__(self, board: tuple[int, ...]) -> tuple[FloatArray, FloatArray]:
        """Hero's win and tie probability against each combo on this board, exact over the
        remaining cards when the board is incomplete (cached)."""
        key = tuple(sorted(board))
        if key not in self._cache:
            win = np.zeros(NUM_COMBOS)
            tie = np.zeros(NUM_COMBOS)
            live = np.flatnonzero(self.live(key))
            if len(key) == 5:
                shared = np.broadcast_to(np.array(key, dtype=np.int64), (live.size, 5))
                theirs = evaluate_batch(np.hstack((COMBOS[live], shared)))
                mine = evaluate_batch(np.array([(*self.hero, *key)]))[0]
                win[live] = theirs < mine
                tie[live] = theirs == mine
            else:
                result = equity_by_opponent_combo(self.hero, np.ones(NUM_COMBOS), key, self.dead)
                a, b = result.combos[:, 0], result.combos[:, 1]
                index = b * (b - 1) // 2 + a
                win[index] = result.win
                tie[index] = result.tie
            self._cache[key] = (win, tie)
        return self._cache[key]

    def equity(self, board: tuple[int, ...], probabilities: FloatArray) -> float:
        """Hero's equity on this board against the opponent's combo probabilities."""
        win, tie = self(board)
        return float(probabilities @ (win + 0.5 * tie))


@dataclass(frozen=True, eq=False)
class _Position:
    board: tuple[int, ...]
    probabilities: FloatArray
    pot: float
    invested: float  # chips hero has put in since the root
    to_call: float
    hero_stack: float
    villain_stack: float
    hero_to_act: bool
    raises: int
    checked: bool


def actions_for(
    abstraction: Abstraction,
    pot: float,
    to_call: float,
    own_stack: float,
    other_stack: float,
    raises: int,
) -> tuple[Action, ...]:
    """The abstract actions of the player to move."""
    actions: list[Action] = []
    if to_call > 0:
        actions.append(Action("fold", 0.0, "fold"))
        actions.append(Action("call", min(to_call, own_stack), "call"))
        limit = min(own_stack - to_call, other_stack)
        if raises >= abstraction.max_raises or limit <= _TINY:
            return tuple(actions)
        kind, base, offset, sizes = "raise", pot + to_call, to_call, abstraction.raise_sizes
    else:
        actions.append(Action("check", 0.0, "check"))
        limit = min(own_stack, other_stack)
        if limit <= _TINY:
            return tuple(actions)
        kind, base, offset, sizes = "bet", pot, 0.0, abstraction.bet_sizes
    seen: list[float] = []
    options = [(s * base, f"{kind} {s:g}x pot") for s in sizes]
    if abstraction.all_in:
        options.append((limit, f"{kind} all-in"))
    for size, label in options:
        extra = min(size, limit)
        if all(abs(extra - other) > 1e-9 for other in seen):
            seen.append(extra)
            if extra >= limit - 1e-9:
                label = f"{kind} all-in"
            actions.append(Action(kind, offset + extra, label))
    return tuple(actions)


class TreeBuilder:
    """Builds the tree below one :class:`GameState`."""

    def __init__(
        self,
        state: GameState,
        opponent_range: npt.ArrayLike,
        policy: Policy,
        abstraction: Abstraction = Abstraction(),
        showdowns: Showdowns | None = None,
    ) -> None:
        if len(state.board) < 3:
            raise ValueError("game trees start on the flop or later")
        self.state = state
        self.policy = policy
        self.abstraction = abstraction
        self.showdowns = showdowns or Showdowns(state.hero, state.dead)
        vector = np.asarray(opponent_range, dtype=np.float64)
        if vector.shape != (NUM_COMBOS,) or np.any(vector < 0):
            raise ValueError("the opponent range is a vector of 1,326 non-negative weights")
        vector = np.where(self.showdowns.live(state.board), vector, 0.0)
        if vector.sum() <= 0:
            raise ValueError("no combo of the opponent range is compatible with the known cards")
        self.probabilities: FloatArray = vector / vector.sum()
        self.nodes = 0

    def _root_position(self) -> _Position:
        s = self.state
        return _Position(
            s.board,
            self.probabilities,
            s.pot,
            0.0,
            s.to_call,
            s.hero_stack,
            s.villain_stack,
            True,
            0,
            s.to_call == 0 and s.hero_in_position,
        )

    def build(self) -> Decision:
        """The whole tree; its root is hero's decision."""
        self.nodes = 0
        root = self._node(self._root_position())
        assert isinstance(root, Decision)
        return root

    def root_actions(self) -> tuple[Action, ...]:
        """Hero's actions at the root under the action abstraction."""
        p = self._root_position()
        return actions_for(
            self.abstraction, p.pot, p.to_call, p.hero_stack, p.villain_stack, p.raises
        )

    def _count(self) -> None:
        self.nodes += 1
        if self.nodes > self.abstraction.max_nodes:
            raise TreeTooLargeError(
                f"the tree exceeds {self.abstraction.max_nodes:,} nodes; "
                "use fewer sizes, fewer raises or card buckets"
            )

    def _node(self, at: _Position) -> Node:
        self._count()
        own, other = (
            (at.hero_stack, at.villain_stack)
            if at.hero_to_act
            else (at.villain_stack, at.hero_stack)
        )
        actions = actions_for(self.abstraction, at.pot, at.to_call, own, other, at.raises)
        if at.hero_to_act:
            children = tuple(self._after(at, a, at.probabilities) for a in actions)
            return Decision(tuple(a.label for a in actions), children)
        matrix = self.policy.action_probabilities(
            OpponentContext(at.board, at.probabilities, actions, at.pot, at.to_call)
        )
        if matrix.shape != (NUM_COMBOS, len(actions)):
            raise ValueError("the policy returned a matrix of the wrong shape")
        rows = matrix[at.probabilities > 0]
        if np.any(rows < -1e-12) or np.any(np.abs(rows.sum(axis=1) - 1) > 1e-9):
            raise ValueError("the policy's rows must be probability distributions")
        joint = at.probabilities[:, None] * matrix
        marginal = joint.sum(axis=0)
        kept = [i for i in range(len(actions)) if marginal[i] > _TINY]
        total = math.fsum(float(marginal[i]) for i in kept)
        return Random(
            "opponent",
            tuple(actions[i].label for i in kept),
            tuple(float(marginal[i]) / total for i in kept),
            tuple(
                self._after(at, actions[i], update(at.probabilities, matrix[:, i])) for i in kept
            ),
        )

    def _after(self, at: _Position, action: Action, probabilities: FloatArray) -> Node:
        """The node reached when the player to move takes ``action``."""
        rake = self.state.rake
        if action.kind == "fold":
            self._count()
            if at.hero_to_act:
                return Terminal(Lottery.certain(-at.invested))
            matched = at.pot - at.to_call
            return Terminal(Lottery.certain(at.pot - rake.amount(matched) - at.invested))
        pot = at.pot + action.amount
        invested = at.invested + (action.amount if at.hero_to_act else 0.0)
        hero_stack = at.hero_stack - (action.amount if at.hero_to_act else 0.0)
        villain_stack = at.villain_stack - (0.0 if at.hero_to_act else action.amount)
        moved = replace(
            at,
            probabilities=probabilities,
            pot=pot,
            invested=invested,
            hero_stack=hero_stack,
            villain_stack=villain_stack,
            hero_to_act=not at.hero_to_act,
        )
        if action.kind in AGGRESSIVE:
            return self._node(
                replace(
                    moved,
                    to_call=action.amount - at.to_call,
                    raises=at.raises + (action.kind == "raise"),
                )
            )
        if action.kind == "check" and not at.checked:
            return self._node(replace(moved, checked=True))
        return self._end_of_street(replace(moved, to_call=0.0))

    def _end_of_street(self, at: _Position) -> Node:
        all_in = min(at.hero_stack, at.villain_stack) <= 1e-9
        if len(at.board) == 5 or all_in:
            return self._showdown(at)
        return self._deal(at)

    def _showdown(self, at: _Position) -> Terminal:
        self._count()
        win, tie = self.showdowns(at.board)
        p_win = float(at.probabilities @ win)
        p_tie = float(at.probabilities @ tie)
        awarded = at.pot - self.state.rake.amount(at.pot)
        probabilities = np.array([max(0.0, 1.0 - p_win - p_tie), p_tie, p_win])
        values = [-at.invested, awarded / 2 - at.invested, awarded - at.invested]
        return Terminal(Lottery.of(values, probabilities / probabilities.sum()))

    def _deal(self, at: _Position) -> Node:
        self._count()
        deck = remaining_cards(cards_to_mask((*self.state.hero, *at.board, *self.state.dead)))
        unseen = deck.size - 2  # the opponent's two cards are also unavailable
        cards: list[int] = []
        weights: list[float] = []
        posteriors: list[FloatArray] = []
        for card in deck:
            kept = mask_cards(at.probabilities, (int(card),))
            mass = float(kept.sum())
            if mass > _TINY:
                cards.append(int(card))
                weights.append(mass / unseen)
                posteriors.append(kept / mass)
        chosen = list(range(len(cards)))
        probability = list(weights)
        buckets = self.abstraction.buckets
        if buckets is not None and buckets < len(cards):
            equity = np.array(
                [
                    self.showdowns.equity((*at.board, c), q)
                    for c, q in zip(cards, posteriors, strict=True)
                ]
            )
            chosen, probability = bucket_cards(equity, np.array(weights), buckets)
        total = math.fsum(probability)
        first = replace(at, hero_to_act=not self.state.hero_in_position, raises=0, checked=False)
        children = tuple(
            self._node(replace(first, board=(*at.board, cards[i]), probabilities=posteriors[i]))
            for i in chosen
        )
        return Random(
            "chance",
            tuple(format_card(cards[i]) for i in chosen),
            tuple(p / total for p in probability),
            children,
        )


def bucket_cards(
    equity: FloatArray, weights: FloatArray, buckets: int
) -> tuple[list[int], list[float]]:
    """Representative indices and bucket probabilities for equity bucketing."""
    order = np.argsort(equity, kind="stable")
    mass = weights[order] / weights.sum()
    midpoint = np.cumsum(mass) - mass / 2
    label = np.minimum((midpoint * buckets).astype(np.int64), buckets - 1)
    representatives: list[int] = []
    probability: list[float] = []
    for bucket in np.unique(label):
        members = order[label == bucket]
        share = float(weights[members].sum())
        mean = float(equity[members] @ weights[members]) / share
        representatives.append(int(members[np.argmin(np.abs(equity[members] - mean))]))
        probability.append(share)
    return representatives, probability

"""An abstracted heads-up flop subgame with real cards.

Both players start with a range on a given flop and contest a pot with equal remaining
stacks. Player 0 is out of position and acts first on every street. Betting abstraction:
bets of fixed fractions of the pot and raises of fixed fractions of the pot after calling,
at most ``max_raises`` raises per street. Card abstraction: the turn comes from a fixed set
of cards and each turn has a fixed set of rivers, drawn once with a seed; for a pair of
hands the next card is uniform over the cards of the set that neither player holds.
Payoffs are relative to splitting the starting pot, so the game is zero-sum.

The solver works on the public tree with one reach vector per player; for a board B the
pair weights form a matrix, so showdowns are matrix-vector products. :meth:`FlopSubgame.root`
exposes the same game history by history, as an independent check on small ranges.
"""

import functools
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from pokerlab.core.card import COMBOS, NUM_COMBOS, cards_to_mask, remaining_cards
from pokerlab.core.evaluator import evaluate_batch
from pokerlab.core.notation import format_cards
from pokerlab.decision.betting import Abstraction, actions_for
from pokerlab.game_theory.cfr import Variant
from pokerlab.game_theory.cfr_plus import CFR_PLUS
from pokerlab.game_theory.games.base import CHANCE, TERMINAL, State

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
Runout = tuple[int, ...]
"""Indices of the turn card and, for its set, the river card dealt so far."""


@dataclass(frozen=True, eq=False)
class Node:
    """A public history. ``kind`` is decision, chance, fold or showdown."""

    index: int
    kind: str
    runout: Runout
    history: str
    player: int = -1
    actions: tuple[str, ...] = ()
    children: tuple["Node", ...] = ()
    payoff: float = 0.0
    """fold: chips to player 0; showdown: chips the winner takes."""


@dataclass(frozen=True)
class Spec:
    """Settings of a flop subgame: flop, pot, stack, bet and raise sizes, raise cap and the number
    of turn cards sampled."""

    flop: tuple[int, int, int]
    pot: float = 10.0
    stack: float = 50.0
    bet_sizes: tuple[float, ...] = (0.75,)
    raise_sizes: tuple[float, ...] = (1.0,)
    max_raises: int = 1
    turn_cards: int = 5
    river_cards: int = 5
    seed: int = 20261205


@dataclass(frozen=True, eq=False)
class _Betting:
    runout: Runout
    history: str
    committed: tuple[float, float]  # total put in since the flop
    street: tuple[float, float]  # on this street
    actor: int
    raises: int
    checked: bool


@dataclass(eq=False)
class FlopSubgame:
    """An abstracted heads-up flop subgame between two ranges, with sampled turn and river cards."""

    spec: Spec
    ranges: tuple[FloatArray, FloatArray]
    name: str = "flop subgame"
    ante: float = 1.0
    nodes: list[Node] = field(default_factory=list)

    def __post_init__(self) -> None:
        spec = self.spec
        if spec.pot <= 0 or spec.stack < 0:
            raise ValueError("the pot must be positive and the stack non-negative")
        if spec.turn_cards < 5 or spec.river_cards < 5:
            raise ValueError("at least 5 turn and river cards, so that one is always unblocked")
        blocked = cards_to_mask(spec.flop)
        deck = remaining_cards(blocked)
        rng = np.random.default_rng(np.random.SeedSequence(spec.seed, spawn_key=(70,)))
        self.turns = tuple(int(c) for c in rng.choice(deck, spec.turn_cards, replace=False))
        self.rivers = tuple(
            tuple(int(c) for c in rng.choice(deck[deck != turn], spec.river_cards, replace=False))
            for turn in self.turns
        )
        hands, weights = [], []
        for vector in self.ranges:
            values = np.asarray(vector, dtype=np.float64)
            if values.shape != (NUM_COMBOS,) or np.any(values < 0):
                raise ValueError("a range is a vector of 1,326 non-negative weights")
            live = (values > 0) & ~np.isin(COMBOS, spec.flop).any(axis=1)
            if not live.any():
                raise ValueError("a range has no combo compatible with the flop")
            hands.append(np.flatnonzero(live))
            weights.append(values[live])
        self.hands: tuple[IntArray, IntArray] = (hands[0], hands[1])
        masks = [(np.int64(1) << COMBOS[h]).sum(axis=1) for h in self.hands]
        disjoint = (masks[0][:, None] & masks[1][None, :]) == 0
        base = np.outer(weights[0], weights[1]) * disjoint
        if base.sum() <= 0:
            raise ValueError("the ranges cannot be dealt together")
        self._masks = (masks[0], masks[1])
        self._base: FloatArray = base / base.sum()
        self.nodes = []
        self.tree = self._street(_Betting((), "", (0.0, 0.0), (0.0, 0.0), 0, 0, False))
        self.weights = functools.cache(self._weights)
        self.signs = functools.cache(self._signs)

    # --- cards ----------------------------------------------------------------------

    def board(self, runout: Runout) -> tuple[int, ...]:
        """Board cards after a runout: the flop, then the chosen turn and river."""
        board: tuple[int, ...] = self.spec.flop
        if runout:
            board += (self.turns[runout[0]],)
        if len(runout) == 2:
            board += (self.rivers[runout[0]][runout[1]],)
        return board

    def _next_cards(self, runout: Runout) -> tuple[int, ...]:
        return self.turns if not runout else self.rivers[runout[0]]

    def _weights(self, runout: Runout) -> FloatArray:
        """Probability of the pair of hands (i, j) together with the cards of ``runout``."""
        if not runout:
            return self._base
        before = runout[:-1]
        cards = np.array(self._next_cards(before), dtype=np.int64)
        free = [((m[:, None] >> cards[None, :]) & 1) == 0 for m in self._masks]
        available = free[0].astype(np.float64) @ free[1].T.astype(np.float64)
        chosen = runout[-1]
        share = np.outer(free[0][:, chosen], free[1][:, chosen]) / available
        result: FloatArray = self.weights(before) * share
        return result

    def _signs(self, runout: Runout) -> FloatArray:
        """Pair weight times +1, 0 or -1 as player 0 wins, ties or loses."""
        board = self.board(runout)
        strength = []
        for hands in self.hands:
            cards = np.hstack((COMBOS[hands], np.broadcast_to(board, (hands.size, 5))))
            clash = np.isin(COMBOS[hands], board).any(axis=1)
            values = np.zeros(hands.size, dtype=np.int64)
            values[~clash] = evaluate_batch(cards[~clash])
            strength.append(values)
        result: FloatArray = self.weights(runout) * np.sign(
            strength[0][:, None] - strength[1][None, :]
        )
        return result

    # --- public tree -----------------------------------------------------------------

    def _add(self, kind: str, runout: Runout, history: str, **extra: object) -> Node:
        node = Node(len(self.nodes), kind, runout, history, **extra)  # type: ignore[arg-type]
        self.nodes.append(node)
        return node

    def _street(self, at: _Betting) -> Node:
        spec = self.spec
        left = spec.stack - max(at.committed)
        pot = spec.pot + sum(at.committed)
        to_call = at.street[1 - at.actor] - at.street[at.actor]
        abstraction = Abstraction(
            bet_sizes=spec.bet_sizes,
            raise_sizes=spec.raise_sizes,
            all_in=False,
            max_raises=spec.max_raises,
        )
        actions = actions_for(
            abstraction,
            pot,
            max(to_call, 0.0),
            spec.stack - at.committed[at.actor],
            spec.stack - at.committed[1 - at.actor],
            at.raises,
        )
        if left <= 1e-9 and to_call <= 1e-9:
            return self._advance(at)
        children = []
        for action in actions:
            history = f"{at.history} {action.label};"
            committed = list(at.committed)
            street = list(at.street)
            committed[at.actor] += action.amount
            street[at.actor] += action.amount
            moved = _Betting(
                at.runout,
                history,
                (committed[0], committed[1]),
                (street[0], street[1]),
                1 - at.actor,
                at.raises + (action.kind == "raise"),
                at.checked or action.kind == "check",
            )
            if action.kind == "fold":
                lost = spec.pot / 2 + at.committed[at.actor]
                payoff = -lost if at.actor == 0 else lost
                children.append(self._add("fold", at.runout, history, payoff=payoff))
            elif action.kind == "call" or (action.kind == "check" and at.checked):
                children.append(self._advance(moved))
            else:
                children.append(self._street(moved))
        return self._add(
            "decision",
            at.runout,
            at.history,
            player=at.actor,
            actions=tuple(a.label for a in actions),
            children=tuple(children),
        )

    def _advance(self, at: _Betting) -> Node:
        """The betting on this street is over."""
        if len(at.runout) == 2:
            amount = self.spec.pot / 2 + at.committed[0]
            return self._add("showdown", at.runout, at.history, payoff=amount)
        children = []
        for i, card in enumerate(self._next_cards(at.runout)):
            history = f"{at.history} [{format_cards((card,))}]"
            fresh = _Betting((*at.runout, i), history, at.committed, (0.0, 0.0), 0, 0, False)
            children.append(self._street(fresh))
        return self._add("chance", at.runout, at.history, children=tuple(children))

    @property
    def decisions(self) -> tuple[Node, ...]:
        """The decision nodes of the betting tree."""
        return tuple(n for n in self.nodes if n.kind == "decision")

    # --- history-by-history view ------------------------------------------------------

    def root(self) -> State:
        """The deal of the two players' hands."""
        return _Deal(self)


@dataclass(frozen=True, eq=False)
class _Deal:
    game: FlopSubgame

    def player(self) -> int:
        """The chance player."""
        return CHANCE

    def chance(self) -> Sequence[tuple[float, State]]:
        """Every pair of non-conflicting hands, with its probability."""
        base = self.game._base
        return [
            (float(base[i, j]), _History(self.game, self.game.tree, int(i), int(j)))
            for i, j in zip(*np.nonzero(base), strict=True)
        ]

    def actions(self) -> tuple[str, ...]:
        """A chance history has no actions."""
        raise TypeError("a chance history has no actions")

    def child(self, action: int) -> State:
        """A chance history has no actions."""
        raise TypeError("a chance history has no actions")

    def information_set(self) -> str:
        """A chance history has no information set."""
        raise TypeError("a chance history has no information set")

    def payoff(self) -> float:
        """A chance history has no payoff."""
        raise TypeError("a chance history has no payoff")


@dataclass(frozen=True, eq=False)
class _History:
    game: FlopSubgame
    node: Node
    first: int
    second: int

    def player(self) -> int:
        """The player to act, or the chance or terminal marker."""
        if self.node.kind == "decision":
            return self.node.player
        return CHANCE if self.node.kind == "chance" else TERMINAL

    def chance(self) -> Sequence[tuple[float, State]]:
        """The next board cards possible for these hands, with probabilities."""
        out: list[tuple[float, State]] = []
        pair = (self.first, self.second)
        for child in self.node.children:
            share = (
                self.game.weights(child.runout)[pair] / self.game.weights(self.node.runout)[pair]
            )
            if share > 0:
                out.append((float(share), _History(self.game, child, *pair)))
        return out

    def actions(self) -> tuple[str, ...]:
        """Actions at this betting node."""
        return self.node.actions

    def child(self, action: int) -> State:
        """The history after action number ``action``."""
        return _History(self.game, self.node.children[action], self.first, self.second)

    def information_set(self) -> str:
        """The acting player's hand and the betting node, as a key."""
        hand = self.first if self.node.player == 0 else self.second
        return f"{self.node.player}:{hand}:{self.node.index}"

    def payoff(self) -> float:
        """Payoff to the first player: the fold amount, or the showdown amount signed by who
        wins."""
        if self.node.kind == "fold":
            return self.node.payoff
        pair = (self.first, self.second)
        sign = self.game.signs(self.node.runout)[pair] / self.game.weights(self.node.runout)[pair]
        return float(self.node.payoff * sign)


# --- Solving on the public tree --------------------------------------------------------

Strategy = dict[int, FloatArray]
"""Decision node index -> (hands of the acting player, actions) probabilities."""


def _matched(regret: FloatArray) -> FloatArray:
    positive = np.maximum(regret, 0.0)
    total = positive.sum(axis=1, keepdims=True)
    result: FloatArray = np.where(
        total > 0, positive / np.where(total > 0, total, 1.0), 1.0 / regret.shape[1]
    )
    return result


class SubgameSolver:
    """CFR on the public tree. Only the alternating variants are offered."""

    def __init__(self, game: FlopSubgame, variant: Variant = CFR_PLUS) -> None:
        if not variant.alternating:
            raise ValueError("the public-tree solver uses alternating updates")
        self.game = game
        self.variant = variant
        self.iterations = 0
        shapes = {n.index: (game.hands[n.player].size, len(n.actions)) for n in game.decisions}
        self.regret: Strategy = {k: np.zeros(s) for k, s in shapes.items()}
        self.sums: Strategy = {k: np.zeros(s) for k, s in shapes.items()}

    def _walk(
        self, node: Node, player: int, own: FloatArray, other: FloatArray, weight: float
    ) -> FloatArray:
        """Counterfactual values of ``player``'s hands; updates ``player``'s regrets."""
        game = self.game
        if node.kind in ("fold", "showdown"):
            table = game.weights(node.runout) if node.kind == "fold" else game.signs(node.runout)
            sign = 1.0 if player == 0 else -1.0
            matrix = table if player == 0 else table.T
            result: FloatArray = sign * node.payoff * (matrix @ other)
            return result
        if node.kind == "chance":
            return sum(  # type: ignore[return-value]
                self._walk(c, player, own, other, weight) for c in node.children
            )
        sigma = _matched(self.regret[node.index])
        if node.player != player:
            return sum(  # type: ignore[return-value]
                self._walk(c, player, own, other * sigma[:, a], weight)
                for a, c in enumerate(node.children)
            )
        results = np.stack(
            [
                self._walk(c, player, own * sigma[:, a], other, weight)
                for a, c in enumerate(node.children)
            ],
            axis=1,
        )
        value: FloatArray = np.sum(sigma * results, axis=1)
        regret = self.regret[node.index]
        regret += results - value[:, None]
        sums = self.sums[node.index]
        sums += weight * own[:, None] * sigma
        t = self.iterations
        if self.variant.floor:
            np.maximum(regret, 0.0, out=regret)
        if self.variant.discount is not None:
            alpha, beta, gamma = self.variant.discount
            power = np.where(regret > 0, t**alpha, t**beta)
            regret *= power / (power + 1.0)
            sums *= (t / (t + 1.0)) ** gamma
        return value

    def run(self, iterations: int, progress: Callable[[int], bool] | None = None) -> None:
        """``progress(done)`` is called after each iteration; returning False stops."""
        if iterations < 0:
            raise ValueError("iterations must be non-negative")
        sizes = [h.size for h in self.game.hands]
        for _ in range(iterations):
            self.iterations += 1
            weight = float(self.iterations) if self.variant.linear else 1.0
            for player in (0, 1):
                self._walk(
                    self.game.tree,
                    player,
                    np.ones(sizes[player]),
                    np.ones(sizes[1 - player]),
                    weight,
                )
            if progress is not None and not progress(self.iterations):
                break

    def average(self) -> Strategy:
        """The average strategy at every information set."""
        return {k: _matched(v) for k, v in self.sums.items()}


def _evaluate(
    game: FlopSubgame,
    node: Node,
    player: int,
    other: FloatArray,
    strategy: Strategy,
    respond: bool,
) -> FloatArray:
    """Values of ``player``'s hands against reach ``other``, best responding or following
    ``strategy``."""
    if node.kind in ("fold", "showdown"):
        table = game.weights(node.runout) if node.kind == "fold" else game.signs(node.runout)
        sign = 1.0 if player == 0 else -1.0
        matrix = table if player == 0 else table.T
        result: FloatArray = sign * node.payoff * (matrix @ other)
        return result
    if node.kind == "decision" and node.player == player:
        results = np.stack(
            [_evaluate(game, c, player, other, strategy, respond) for c in node.children], axis=1
        )
        if respond:
            best: FloatArray = np.max(results, axis=1)
            return best
        followed: FloatArray = np.sum(strategy[node.index] * results, axis=1)
        return followed
    parts = [
        _evaluate(
            game,
            child,
            player,
            other * strategy[node.index][:, a] if node.kind == "decision" else other,
            strategy,
            respond,
        )
        for a, child in enumerate(node.children)
    ]
    total: FloatArray = np.sum(parts, axis=0)
    return total


def subgame_value(game: FlopSubgame, strategy: Strategy) -> float:
    """Expected chips to player 0."""
    other = np.ones(game.hands[1].size)
    return float(_evaluate(game, game.tree, 0, other, strategy, False).sum())


def best_response_value(game: FlopSubgame, strategy: Strategy, player: int) -> float:
    """Value to ``player`` of a best response against ``strategy``."""
    other = np.ones(game.hands[1 - player].size)
    return float(_evaluate(game, game.tree, player, other, strategy, True).sum())


def subgame_exploitability(game: FlopSubgame, strategy: Strategy) -> float:
    """Half the sum of the best-response values, in chips, within the abstraction."""
    return 0.5 * (best_response_value(game, strategy, 0) + best_response_value(game, strategy, 1))

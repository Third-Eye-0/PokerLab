"""A plain recursive implementation of the CFR variants over :class:`~games.base.State`
objects. It shares no code with the compiled kernels and exists to check them."""

from dataclasses import dataclass, field

from pokerlab.game_theory.cfr import Variant
from pokerlab.game_theory.games.base import CHANCE, TERMINAL, Game, State


@dataclass
class _Node:
    player: int
    regret: list[float]
    average: list[float] = field(default_factory=list)

    def strategy(self) -> list[float]:
        """Regret matching: positive regrets normalised, uniform when none is positive."""
        positive = [max(r, 0.0) for r in self.regret]
        total = sum(positive)
        return [p / total for p in positive] if total > 0 else [1 / len(positive)] * len(positive)


class ReferenceSolver:
    """Plain recursive CFR over game states, used only to check the compiled solvers."""

    def __init__(self, game: Game, variant: Variant) -> None:
        self.game = game
        self.variant = variant
        self.nodes: dict[str, _Node] = {}
        self.iterations = 0

    def _node(self, state: State) -> _Node:
        key = state.information_set()
        if key not in self.nodes:
            n = len(state.actions())
            self.nodes[key] = _Node(state.player(), [0.0] * n, [0.0] * n)
        return self.nodes[key]

    def _walk(
        self,
        state: State,
        player: int,
        sigma: dict[str, list[float]],
        own: float,
        other: float,
        weight: float,
    ) -> float:
        """Value for player 0; adds ``player``'s regrets and average weights."""
        mover = state.player()
        if mover == TERMINAL:
            return state.payoff()
        if mover == CHANCE:
            return sum(
                p * self._walk(child, player, sigma, own, other * p, weight)
                for p, child in state.chance()
            )
        node = self._node(state)
        key = state.information_set()
        if key not in sigma:
            sigma[key] = node.strategy()
        probabilities = sigma[key]
        results = []
        for a, p in enumerate(probabilities):
            child = state.child(a)
            if mover == player:
                results.append(self._walk(child, player, sigma, own * p, other, weight))
            else:
                results.append(self._walk(child, player, sigma, own, other * p, weight))
        value = sum(p * r for p, r in zip(probabilities, results, strict=True))
        if mover == player:
            sign = 1.0 if player == 0 else -1.0
            for a, r in enumerate(results):
                node.regret[a] += other * sign * (r - value)
                node.average[a] += weight * own * probabilities[a]
        return value

    def _discover(self, state: State) -> None:
        mover = state.player()
        if mover == CHANCE:
            for _, child in state.chance():
                self._discover(child)
        elif mover != TERMINAL:
            self._node(state)
            for a in range(len(state.actions())):
                self._discover(state.child(a))

    def run(self, iterations: int) -> None:
        """Run ``iterations`` more iterations of the variant."""
        v = self.variant
        if not self.nodes:
            self._discover(self.game.root())
        for _ in range(iterations):
            self.iterations += 1
            t = self.iterations
            sigma = {k: n.strategy() for k, n in self.nodes.items()}
            for player in (0, 1):
                if v.alternating and player == 1:
                    sigma = {k: n.strategy() for k, n in self.nodes.items()}
                self._walk(self.game.root(), player, sigma, 1.0, 1.0, float(t) if v.linear else 1.0)
                for node in self.nodes.values():
                    if node.player != player:
                        continue
                    for a in range(len(node.regret)):
                        if v.floor:
                            node.regret[a] = max(node.regret[a], 0.0)
                        if v.discount is not None:
                            alpha, beta, gamma = v.discount
                            power = t ** (alpha if node.regret[a] > 0 else beta)
                            node.regret[a] *= power / (power + 1)
                            node.average[a] *= (t / (t + 1)) ** gamma

    def average(self) -> dict[str, list[float]]:
        """The average strategy at every information set."""
        out = {}
        for key, node in self.nodes.items():
            total = sum(node.average)
            n = len(node.average)
            out[key] = [a / total for a in node.average] if total > 0 else [1 / n] * n
        return out

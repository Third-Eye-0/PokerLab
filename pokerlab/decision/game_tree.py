"""Game trees solved by backward induction.

V(n) = max_a V(child) at hero decisions, sum_a P(a|n) V(child) at opponent and chance
nodes, and the expected utility of the payoff at terminals. With CRRA utility the
recursion runs on expected utility of terminal wealth, so hero's choices can differ from
the risk-neutral ones. This is a best response to a fixed opponent model.

``best_by_enumeration`` computes the same value by a different route (every pure hero
strategy, evaluated forward from the root) and exists to check the recursion.
"""

import itertools
import math
from collections.abc import Iterator
from dataclasses import dataclass

from pokerlab.decision.risk import Lottery
from pokerlab.decision.utility import RISK_NEUTRAL, Utility

TIE_TOLERANCE = 1e-12
"""Relative gap below which two actions count as equal; the first listed is then chosen."""


@dataclass(frozen=True, eq=False)
class Terminal:
    """End of the hand: a distribution of hero's profit (a showdown is a lottery)."""

    outcomes: Lottery


@dataclass(frozen=True, eq=False)
class Decision:
    """Hero chooses an action."""

    actions: tuple[str, ...]
    children: tuple["Node", ...]

    def __post_init__(self) -> None:
        if not self.actions or len(self.actions) != len(self.children):
            raise ValueError("a decision needs one child per action")


@dataclass(frozen=True, eq=False)
class Random:
    """The opponent (``kind`` "opponent") or the deck ("chance") moves at random."""

    kind: str
    labels: tuple[str, ...]
    probabilities: tuple[float, ...]
    children: tuple["Node", ...]

    def __post_init__(self) -> None:
        if not self.children or not (
            len(self.labels) == len(self.probabilities) == len(self.children)
        ):
            raise ValueError("a random node needs a label and probability per child")
        if min(self.probabilities) < 0 or abs(math.fsum(self.probabilities) - 1) > 1e-9:
            raise ValueError("probabilities must be non-negative and sum to 1")


Node = Terminal | Decision | Random


@dataclass(frozen=True, eq=False)
class Solved:
    """A solved subtree: expected utility, hero's choice and the outcome distribution."""

    node: Node
    value: float
    outcomes: Lottery
    children: tuple["Solved", ...] = ()
    choice: int | None = None


def solve(node: Node, utility: Utility = RISK_NEUTRAL) -> Solved:
    """Backward induction."""
    if isinstance(node, Terminal):
        return Solved(node, utility.expected(node.outcomes), node.outcomes)
    children = tuple(solve(child, utility) for child in node.children)
    if isinstance(node, Decision):
        best = max(child.value for child in children)
        gap = TIE_TOLERANCE * max(1.0, abs(best))
        choice = next(i for i, child in enumerate(children) if child.value >= best - gap)
        chosen = children[choice]
        return Solved(node, chosen.value, chosen.outcomes, children, choice)
    value = math.fsum(p * c.value for p, c in zip(node.probabilities, children, strict=True))
    outcomes = Lottery.mixture([c.outcomes for c in children], node.probabilities)
    return Solved(node, value, outcomes, children)


def value_under(truth: Node, plan: Solved, utility: Utility = RISK_NEUTRAL) -> tuple[float, int]:
    """Expected utility in ``truth`` of the choices solved in another tree.

    The two trees describe the same game under different beliefs, so hero's information
    sets are matched by the labels on the path. Returns the value and the number of
    decisions of ``truth`` reached through a move the plan's tree did not contain; there
    hero takes the second action listed if it is a call, otherwise the first (a check).
    """
    missing = 0

    def passive(node: Node) -> float:
        nonlocal missing
        if isinstance(node, Terminal):
            return utility.expected(node.outcomes)
        if isinstance(node, Decision):
            missing += 1
            index = node.actions.index("call") if "call" in node.actions else 0
            return passive(node.children[index])
        pairs = zip(node.probabilities, node.children, strict=True)
        return math.fsum(p * passive(c) for p, c in pairs)

    def value(node: Node, solved: Solved) -> float:
        if isinstance(node, Terminal):
            return utility.expected(node.outcomes)
        if isinstance(node, Decision):
            planned = solved.node
            assert isinstance(planned, Decision)
            assert solved.choice is not None
            label = planned.actions[solved.choice]
            return value(node.children[node.actions.index(label)], solved.children[solved.choice])
        other = solved.node
        assert isinstance(other, Random)
        total = []
        for label, p, child in zip(node.labels, node.probabilities, node.children, strict=True):
            if label in other.labels:
                total.append(p * value(child, solved.children[other.labels.index(label)]))
            else:
                total.append(p * passive(child))
        return math.fsum(total)

    return value(truth, plan), missing


def walk(node: Node) -> Iterator[Node]:
    """Every node of the tree, parents before children."""
    yield node
    if not isinstance(node, Terminal):
        for child in node.children:
            yield from walk(child)


def best_by_enumeration(
    root: Node, utility: Utility = RISK_NEUTRAL, *, max_strategies: int = 1_000_000
) -> float:
    """The largest expected utility over all pure hero strategies, by forward evaluation."""
    decisions = [n for n in walk(root) if isinstance(n, Decision)]
    count = math.prod(len(n.actions) for n in decisions)
    if count > max_strategies:
        raise ValueError(f"{count:,} pure strategies exceed the limit of {max_strategies:,}")
    best = -math.inf
    for choices in itertools.product(*(range(len(n.actions)) for n in decisions)):
        strategy = {id(n): c for n, c in zip(decisions, choices, strict=True)}
        total = 0.0
        stack: list[tuple[Node, float]] = [(root, 1.0)]
        while stack:
            node, reach = stack.pop()
            if isinstance(node, Terminal):
                total += reach * utility.expected(node.outcomes)
            elif isinstance(node, Decision):
                stack.append((node.children[strategy[id(node)]], reach))
            else:
                pairs = zip(node.children, node.probabilities, strict=True)
                stack.extend((child, reach * p) for child, p in pairs)
        best = max(best, total)
    return best

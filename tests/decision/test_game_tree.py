"""Backward induction against enumeration of every pure strategy."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pokerlab.decision.game_tree import (
    Decision,
    Node,
    Random,
    Terminal,
    best_by_enumeration,
    solve,
)
from pokerlab.decision.risk import Lottery
from pokerlab.decision.utility import Utility


def pay(value: float) -> Terminal:
    return Terminal(Lottery.certain(value))


def flip(a: float, b: float, p: float = 0.5) -> Terminal:
    return Terminal(Lottery.of([a, b], [p, 1 - p]))


# Dyadic probabilities and integer payoffs: floating-point arithmetic is exact here.
TREES: tuple[Node, ...] = (
    Decision(("fold", "call"), (pay(0), flip(180, -40, 0.25))),
    Decision(
        ("check", "bet"),
        (
            Random(
                "opponent",
                ("check", "bet"),
                (0.625, 0.375),
                (flip(64, -16), Decision(("fold", "call"), (pay(0), flip(128, -32, 0.375)))),
            ),
            Random(
                "opponent",
                ("fold", "call"),
                (0.25, 0.75),
                (
                    pay(64),
                    Random(
                        "chance",
                        ("a", "b"),
                        (0.5, 0.5),
                        (
                            Decision(("check", "bet"), (flip(96, -32), flip(160, -96, 0.25))),
                            Decision(("check", "bet"), (flip(96, -32, 0.125), pay(-16))),
                        ),
                    ),
                ),
            ),
        ),
    ),
    Random(
        "chance",
        ("x", "y", "z"),
        (0.5, 0.25, 0.25),
        (
            Decision(("a", "b", "c"), (pay(8), flip(40, -24), pay(-8))),
            Decision(("a", "b"), (pay(-8), flip(32, -16, 0.75))),
            Decision(("a", "b"), (pay(0), pay(0))),
        ),
    ),
)


@pytest.mark.parametrize("tree", TREES)
def test_backward_induction_equals_best_pure_strategy_exactly(tree: Node) -> None:
    assert solve(tree).value == best_by_enumeration(tree)
    assert solve(tree).value == solve(tree).outcomes.mean


def test_values_by_hand() -> None:
    solved = solve(TREES[0])
    assert (solved.value, solved.choice) == (15.0, 1)
    assert solve(TREES[2]).value == 0.5 * 8 + 0.25 * 20 + 0.25 * 0
    # Equal actions: the first listed is chosen.
    assert solve(TREES[2]).children[2].choice == 0


@pytest.mark.parametrize("gamma", [1.0, 3.0])
@pytest.mark.parametrize("tree", TREES)
def test_utility_induction_equals_best_pure_strategy(tree: Node, gamma: float) -> None:
    utility = Utility(gamma, 200.0)
    solved = solve(tree, utility)
    assert solved.value == pytest.approx(best_by_enumeration(tree, utility), abs=1e-12)
    assert solved.value == pytest.approx(utility.expected(solved.outcomes), abs=1e-12)


def test_risk_aversion_can_change_the_choice() -> None:
    tree = Decision(("fold", "call"), (pay(0), flip(110, -90)))
    assert solve(tree).choice == 1
    assert solve(tree, Utility(1.0, 100.0)).choice == 0
    assert solve(tree, Utility(1.0, 100_000.0)).choice == 1


probability = st.integers(1, 99)
terminals = st.builds(
    lambda a, b, p: flip(a, b, p / 100), st.integers(-50, 50), st.integers(-50, 50), probability
)


def inner(children: st.SearchStrategy[Node]) -> st.SearchStrategy[Node]:
    pairs = st.lists(children, min_size=2, max_size=3)
    decision = pairs.map(lambda c: Decision(tuple(map(str, range(len(c)))), tuple(c)))

    def random_node(c: list[Node], seed: int) -> Random:
        p = np.random.default_rng(seed).dirichlet(np.ones(len(c)))
        return Random("opponent", tuple(map(str, range(len(c)))), tuple(p.tolist()), tuple(c))

    return decision | st.builds(random_node, pairs, st.integers(0, 10_000))


@settings(max_examples=60, deadline=None, derandomize=True)
@given(st.recursive(terminals, inner, max_leaves=9))
def test_random_trees(tree: Node) -> None:
    assert solve(tree).value == pytest.approx(best_by_enumeration(tree), abs=1e-9)


def test_invalid_nodes() -> None:
    with pytest.raises(ValueError, match="child per action"):
        Decision(("a",), ())
    with pytest.raises(ValueError, match="sum to 1"):
        Random("chance", ("a",), (0.5,), (pay(0),))
    with pytest.raises(ValueError, match="pure strategies"):
        best_by_enumeration(TREES[1], max_strategies=2)

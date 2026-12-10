"""The tree builder against the single-street formulas and direct enumeration."""

import numpy as np
import numpy.typing as npt
import pytest

from pokerlab.core.card import COMBOS, NUM_COMBOS
from pokerlab.core.game_state import GameState, Rake
from pokerlab.core.notation import parse_cards, parse_range
from pokerlab.decision.betting import (
    Abstraction,
    Showdowns,
    TreeBuilder,
    TreeTooLargeError,
    actions_for,
    bucket_cards,
)
from pokerlab.decision.ev import ev_call, ev_raise
from pokerlab.decision.game_tree import Random, Terminal, best_by_enumeration, solve, walk
from pokerlab.decision.policy import FrequencyPolicy, OpponentContext, mass_slice
from pokerlab.probability.enumeration import enumerate_equity, hand_weights

HERO = (parse_cards("AhJh")[0], parse_cards("AhJh")[1])
RIVER = parse_cards("Jd8h4c2sKd")
TURN = RIVER[:4]
FLOP = RIVER[:3]
VILLAIN = parse_range("99+, AJs+, KQs, 76s, QTs:0.5")
FOLD_CALL = Abstraction(bet_sizes=(1.0,), all_in=False, max_raises=0)


def equity_against(weights: npt.NDArray[np.float64], board: tuple[int, ...]) -> float:
    return float(enumerate_equity([hand_weights(HERO), weights], board).equity[0])


@pytest.mark.parametrize("board", [FLOP, TURN, RIVER])
def test_all_in_call_reproduces_ev_call(board: tuple[int, ...]) -> None:
    # Hero faces an all-in of 40 into a pot of 140: calling is a single-street decision.
    state = GameState(HERO, board, 140, 40, 40, 0)
    solved = solve(TreeBuilder(state, VILLAIN, FrequencyPolicy(), FOLD_CALL).build())
    fold, call = solved.children
    assert fold.value == 0
    assert call.value == pytest.approx(ev_call(equity_against(VILLAIN, board), 140, 40), abs=1e-9)


@pytest.mark.parametrize("rake", [Rake(), Rake(0.05, 4.0)])
def test_raise_reproduces_ev_raise_with_the_calling_range(rake: Rake) -> None:
    # River, raise all-in to 120; the opponent folds or calls according to hand strength.
    state = GameState(HERO, RIVER, 140, 40, 120, 80, rake=rake)
    policy = FrequencyPolicy(fold_to_bet=0.45, raise_vs_bet=0.0)
    abstraction = Abstraction(raise_sizes=(1.0,), all_in=True, max_raises=1)
    builder = TreeBuilder(state, VILLAIN, policy, abstraction)
    solved = solve(builder.build())
    labels = [a.label for a in builder.root_actions()]
    assert labels == ["fold", "call", "raise all-in"]
    node = solved.children[2].node
    assert isinstance(node, Random)
    assert node.labels == ("fold", "call")
    live = np.where(builder.showdowns.live(RIVER), VILLAIN, 0.0)
    pi = live / live.sum()
    matrix = policy.action_probabilities(
        OpponentContext(RIVER, pi, actions_for(abstraction, 260, 80, 80, 0, 1), 260, 80)
    )
    folds = float(pi @ matrix[:, 0])
    assert folds == pytest.approx(0.45, abs=1e-12)
    calling = pi * matrix[:, 1] / (1 - folds)
    called_equity = equity_against(calling, RIVER)
    assert called_equity < equity_against(VILLAIN, RIVER)  # the calling range is stronger
    expected = ev_raise(folds, 140, called_equity, 340, 120, to_call=40, rake=rake)
    assert solved.children[2].value == pytest.approx(expected, abs=1e-9)
    assert solved.children[1].value == pytest.approx(
        ev_call(equity_against(VILLAIN, RIVER), 140, 40, rake), abs=1e-9
    )


def test_river_deal_averages_over_cards_with_removal() -> None:
    # No bet and no chips behind: the value is the pot times current equity.
    state = GameState(HERO, TURN, 100, 0, 0, 0)
    solved = solve(TreeBuilder(state, VILLAIN, FrequencyPolicy(), FOLD_CALL).build())
    assert solved.value == pytest.approx(100 * equity_against(VILLAIN, TURN), abs=1e-9)
    # Checking down through the river deal gives the same value.
    checked = GameState(HERO, TURN, 100, 0, 50, 50)
    quiet = Abstraction(bet_sizes=(), all_in=False)
    root = TreeBuilder(checked, VILLAIN, FrequencyPolicy(), quiet).build()
    deals = [n for n in walk(root) if isinstance(n, Random) and n.kind == "chance"]
    assert len(deals) == 1
    assert len(deals[0].children) == 46
    assert sum(deals[0].probabilities) == pytest.approx(1, abs=1e-12)
    assert solve(root).value == pytest.approx(100 * equity_against(VILLAIN, TURN), abs=1e-9)


def test_flop_check_down_value() -> None:
    state = GameState(HERO, FLOP, 100, 0, 50, 50)
    quiet = Abstraction(bet_sizes=(), all_in=False)
    solved = solve(TreeBuilder(state, VILLAIN, FrequencyPolicy(), quiet).build())
    assert solved.value == pytest.approx(100 * equity_against(VILLAIN, FLOP), abs=1e-9)


@pytest.mark.parametrize("in_position", [True, False])
def test_small_built_tree_matches_strategy_enumeration(in_position: bool) -> None:
    state = GameState(HERO, RIVER, 100, 0, 100, 100, hero_in_position=in_position)
    abstraction = Abstraction(bet_sizes=(0.5, 1.0), all_in=False, max_raises=1)
    root = TreeBuilder(state, VILLAIN, FrequencyPolicy(), abstraction).build()
    assert solve(root).value == pytest.approx(best_by_enumeration(root), abs=1e-9)
    assert all(isinstance(n, (Terminal, Random, type(root))) for n in walk(root))


def test_exact_buckets_equal_enough_buckets() -> None:
    state = GameState(HERO, TURN, 100, 0, 100, 100)
    sizes = Abstraction(bet_sizes=(0.75,), all_in=False, max_raises=0)
    exact = solve(TreeBuilder(state, VILLAIN, FrequencyPolicy(), sizes).build()).value
    many = Abstraction(bet_sizes=(0.75,), all_in=False, max_raises=0, buckets=200)
    assert solve(TreeBuilder(state, VILLAIN, FrequencyPolicy(), many).build()).value == exact
    few = Abstraction(bet_sizes=(0.75,), all_in=False, max_raises=0, buckets=4)
    builder = TreeBuilder(state, VILLAIN, FrequencyPolicy(), few)
    coarse = solve(builder.build()).value
    assert abs(coarse - exact) < 15
    root = builder.build()
    assert max(len(n.children) for n in walk(root) if isinstance(n, Random)) <= 4


def test_bucket_cards_keeps_probability() -> None:
    equity = np.array([0.9, 0.1, 0.5, 0.52, 0.12])
    representatives, probability = bucket_cards(equity, np.full(5, 0.2), 3)
    assert sum(probability) == pytest.approx(1)
    assert len(representatives) == 3
    assert sorted(representatives)[0] in (0, 1)


def test_action_abstraction_caps_and_merges() -> None:
    sizes = Abstraction(bet_sizes=(0.5, 1.0, 2.0), max_raises=1)
    labels = [(a.label, a.amount) for a in actions_for(sizes, 100, 0, 80, 200, 0)]
    assert labels == [("check", 0.0), ("bet 0.5x pot", 50.0), ("bet all-in", 80)]
    facing = actions_for(sizes, 150, 50, 500, 100, 0)
    assert [(a.label, a.amount) for a in facing[:3]] == [
        ("fold", 0.0),
        ("call", 50),
        ("raise all-in", 150.0),
    ]
    assert [a.kind for a in actions_for(sizes, 150, 50, 500, 100, 1)] == ["fold", "call"]
    assert [a.kind for a in actions_for(sizes, 150, 50, 50, 100, 0)] == ["fold", "call"]
    assert [a.kind for a in actions_for(sizes, 100, 0, 0, 100, 0)] == ["check"]


def test_mass_slice_splits_mass_and_ties() -> None:
    pi = np.zeros(NUM_COMBOS)
    pi[:4] = [0.25, 0.25, 0.25, 0.25]
    strength = np.zeros(NUM_COMBOS)
    strength[:4] = [0.1, 0.5, 0.5, 0.9]
    assert mass_slice(pi, strength, 0.0, 0.5)[:4] == pytest.approx([1, 0.5, 0.5, 0])
    assert mass_slice(pi, strength, 0.75, 1.0)[:4] == pytest.approx([0, 0, 0, 1])


def test_frequency_policy_hits_its_frequencies() -> None:
    showdowns = Showdowns(HERO)
    live = np.where(showdowns.live(RIVER), VILLAIN, 0.0)
    pi = live / live.sum()
    policy = FrequencyPolicy(0.4, 0.1, 0.5, 0.2)
    abstraction = Abstraction(bet_sizes=(0.5, 1.0), all_in=False)
    for to_call, expected in ((50.0, (0.4, 0.5, 0.1)), (0.0, (0.5, 0.25, 0.25))):
        actions = actions_for(abstraction, 150, to_call, 500, 500, 0)
        matrix = policy.action_probabilities(OpponentContext(RIVER, pi, actions, 150, to_call))
        marginal = pi @ matrix
        grouped = [marginal[0], marginal[1], marginal[2:].sum()] if to_call else list(marginal)
        assert grouped == pytest.approx(expected, abs=1e-12)
        assert matrix[pi > 0].sum(axis=1) == pytest.approx(1)
    assert COMBOS.shape == (NUM_COMBOS, 2)


def test_node_limit_and_preflop() -> None:
    state = GameState(HERO, FLOP, 100, 0, 1000, 1000)
    with pytest.raises(TreeTooLargeError):
        TreeBuilder(state, VILLAIN, FrequencyPolicy(), Abstraction(max_nodes=50)).build()
    with pytest.raises(ValueError, match="flop"):
        TreeBuilder(GameState(HERO, (), 100, 0, 10, 10), VILLAIN, FrequencyPolicy())
    with pytest.raises(ValueError, match="compatible"):
        TreeBuilder(state, hand_weights(HERO), FrequencyPolicy())

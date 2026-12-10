"""Evaluator validation: exact counts, edge cases, independent reference."""

import itertools
import json
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pokerlab.core.evaluator import (
    Category,
    category_counts,
    category_of,
    describe_hand,
    evaluate,
    evaluate_batch,
)
from pokerlab.core.notation import parse_cards
from pokerlab.core.tables import POPCOUNT, STRAIGHT_HIGH
from tests.support.reference_evaluator import Key, score

ROOT = Path(__file__).resolve().parents[2]

# Ordered from high card to straight flush.
FIVE_CARD_COUNTS = [1302540, 1098240, 123552, 54912, 10200, 5108, 3744, 624, 40]
SEVEN_CARD_COUNTS = [23294460, 58627800, 31433400, 6461620, 6180020, 4047644, 3473184,
                     224848, 41584]  # fmt: skip


@pytest.mark.parametrize(("size", "expected"), [(5, FIVE_CARD_COUNTS), (7, SEVEN_CARD_COUNTS)])
def test_exact_category_counts(size: int, expected: list[int]) -> None:
    assert category_counts(size).tolist() == expected


def test_six_card_counts_cover_every_hand() -> None:
    assert category_counts(6).sum() == 20_358_520  # C(52, 6)


def assert_order_isomorphic(strengths: Sequence[int], keys: Sequence[Key]) -> int:
    """Strengths must order hands, ties included, exactly as the reference keys do."""
    by_key: dict[Key, int] = {}
    for key, strength in zip(keys, strengths, strict=True):
        assert by_key.setdefault(key, strength) == strength, key
    ordered = [by_key[key] for key in sorted(by_key)]
    assert all(a < b for a, b in itertools.pairwise(ordered))
    assert all(category_of(s) == key[0] for key, s in by_key.items())
    return len(by_key)


def test_every_five_card_hand_matches_reference() -> None:
    hands = np.array(list(itertools.combinations(range(52), 5)), dtype=np.int64)
    strengths = evaluate_batch(hands).tolist()
    classes = assert_order_isomorphic(strengths, [score(h) for h in hands.tolist()])
    # Distinct five-card hand values: https://en.wikipedia.org/wiki/Poker_probability
    assert classes == 7462


@pytest.mark.parametrize("size", [6, 7])
def test_random_larger_hands_match_reference(size: int) -> None:
    rng = np.random.default_rng(20261205 + size)
    hands = rng.permuted(np.tile(np.arange(52), (20_000, 1)), axis=1)[:, :size]
    assert_order_isomorphic(evaluate_batch(hands).tolist(), [score(h) for h in hands.tolist()])


deals = st.permutations(list(range(52)))


@settings(max_examples=300, deadline=None)
@given(deals)
def test_comparisons_match_reference_on_shared_board(deck: list[int]) -> None:
    board, first, second = deck[:5], deck[5:7], deck[7:9]
    mine = evaluate(first + board), evaluate(second + board)
    truth = score(first + board), score(second + board)
    assert (mine[0] > mine[1]) == (truth[0] > truth[1])
    assert (mine[0] == mine[1]) == (truth[0] == truth[1])


@settings(max_examples=200, deadline=None)
@given(
    deals,
    st.integers(5, 7).flatmap(lambda n: st.permutations(list(range(n)))),
    st.permutations(list(range(4))),
)
def test_invariances_and_best_five(deck: list[int], order: list[int], suits: list[int]) -> None:
    hand = deck[: len(order)]
    strength = evaluate(hand)
    assert evaluate([hand[i] // 4 * 4 + suits[hand[i] % 4] for i in order]) == strength
    report = describe_hand(hand)
    assert set(report.best_five) <= set(hand)
    assert len(set(report.best_five)) == 5
    assert evaluate(report.best_five) == strength == report.strength


@pytest.mark.parametrize(
    ("cards", "category", "best", "description"),
    [
        ("Ah2c3d4s5h9cKd", Category.STRAIGHT, "5h4s3d2cAh", "Straight, Five high"),
        ("Ah2h3h4h5h9cKd", Category.STRAIGHT_FLUSH, "5h4h3h2hAh", "Straight flush, Five high"),
        ("AsKsQsJsTs2c3d", Category.STRAIGHT_FLUSH, "AsKsQsJsTs", "Royal flush"),
        # Three pairs: the kicker comes from the third pair.
        ("AsAdKsKdQsQd2c", Category.TWO_PAIR, "AsAdKsKdQs", "Two pair, Aces and Kings"),
        # Two sets of trips make a full house.
        ("7s7h7d4s4h4d2c", Category.FULL_HOUSE, "7s7h7d4s4h", "Full house, Sevens over Fours"),
        # Trips with two pairs: the higher pair is used.
        ("5s5h5dKsKh9s9h", Category.FULL_HOUSE, "5s5h5dKsKh", "Full house, Fives over Kings"),
        # Quads with trips: the trips supply the kicker.
        ("6s6h6d6cJsJhJd", Category.FOUR_OF_A_KIND, "6s6h6d6cJs", "Four of a kind, Sixes"),
        ("2h4h6h8hThQhAh", Category.FLUSH, "AhQhTh8h6h", "Flush, Ace high"),
        # A flush beats the straight present in the same seven cards.
        ("2h5h6h7hKh8c9d", Category.FLUSH, "Kh7h6h5h2h", "Flush, King high"),
        # 5-9 in spades with the ten of hearts: the straight flush is within the suit.
        ("5s6s7s8s9sTh2d", Category.STRAIGHT_FLUSH, "9s8s7s6s5s", "Straight flush, Nine high"),
        # Flush and straight but no straight flush.
        ("5s6s7s8h9sTs2d", Category.FLUSH, "Ts9s7s6s5s", "Flush, Ten high"),
        ("AcKd9h7s5c3d2h", Category.HIGH_CARD, "AcKd9h7s5c", "High card, Ace (K975)"),
    ],
)
def test_edge_cases(cards: str, category: Category, best: str, description: str) -> None:
    report = describe_hand(parse_cards(cards))
    assert report.category is category
    assert sorted(report.best_five) == sorted(parse_cards(best))
    assert report.description == description


def strength(text: str) -> int:
    return evaluate(parse_cards(text))


def test_wheel_is_the_lowest_straight() -> None:
    assert strength("Ah2c3d4s5h") < strength("2c3d4s5h6c")
    assert strength("AsKsQsJsTs") > strength("9sKsQsJsTs") > strength("Ah2h3h4h5h")


def test_no_wrap_around_straight() -> None:
    assert category_of(strength("QsKdAh2c3d")) is Category.HIGH_CARD


@pytest.mark.parametrize(
    ("winner", "loser"),
    [
        ("AsAdKc7h2s", "AhAcQc7d2d"),  # pair kicker
        ("AsAdKc7h3s", "AhAcKd7d2d"),  # third pair kicker
        ("KsKdQcQh3s", "KhKcQdQs2d"),  # two pair kicker
        ("9s9d9cAh2s", "9h9d9cKdQd"),  # trips kicker
        ("AsKsQsJs9s", "AhKhQhJh8h"),  # flush fifth card
        ("8s8d8c8h3s", "8s8d8c8h2s"),  # quads kicker
    ],
)
def test_kickers(winner: str, loser: str) -> None:
    assert strength(winner) > strength(loser)


def test_counterfeited_two_pair() -> None:
    # The board pairs kings: 4-3 still makes kings and fours, which beats ace-queen.
    board = "4d3cKsKh9d"
    assert describe_hand(parse_cards("4s3s" + board)).description == "Two pair, Kings and Fours"
    assert strength("AhQc" + board) < strength("4s3s" + board)
    # Counterfeit: with TTJJ on board, pocket threes no longer play and the ace wins.
    board = "TsThJdJc2d"
    assert strength("As5h" + board) > strength("3s3h" + board)


def test_board_plays_and_splits() -> None:
    board = "AsKdQhJcTs"
    assert strength("2c3d" + board) == strength("4h5s" + board)


@pytest.mark.parametrize("cards", ["AsKs", "AsKsQsJsTs9s8s7s"])
def test_wrong_size_rejected(cards: str) -> None:
    with pytest.raises(ValueError, match="5 to 7"):
        evaluate(parse_cards(cards))


@pytest.mark.parametrize(
    "hands", [[[0, 1, 2, 3, 3]], [[0, 1, 2, 3, 52]], [[-1, 1, 2, 3, 4]], [[0, 1, 2, 3]]]
)
def test_batch_validates_input(hands: list[list[int]]) -> None:
    with pytest.raises(ValueError, match=r"."):
        evaluate_batch(hands)


def test_tables_by_brute_force() -> None:
    for mask in range(1 << 13):
        ranks = {r for r in range(13) if mask >> r & 1}
        runs = [h for h in range(4, 13) if set(range(h - 4, h + 1)) <= ranks]
        wheel = [3] if {12, 0, 1, 2, 3} <= ranks else []
        assert STRAIGHT_HIGH[mask] == max(runs + wheel, default=-1)
        assert POPCOUNT[mask] == len(ranks)


_FALLBACK_SCRIPT = """
import json
import numpy as np
from pokerlab.core.evaluator import evaluate_batch, strength_of_state
from pokerlab.core.notation import parse_cards, parse_range
from pokerlab.probability.enumeration import enumerate_equity, hand_weights
from pokerlab.probability.monte_carlo import DealSampler, Spot
from pokerlab.probability.variance_reduction import run_estimator

print(hasattr(strength_of_state, "py_func"))
rng = np.random.default_rng(7)
out = {}
for size in (5, 6, 7):
    hands = rng.permuted(np.tile(np.arange(52), (1500, 1)), axis=1)[:, :size]
    out[str(size)] = evaluate_batch(hands).tolist()
result = enumerate_equity(
    [hand_weights(parse_cards("AsKs")), parse_range("QQ"), parse_range("JTs")],
    parse_cards("QsJs2d"),
)
out["equity"] = result.equity.tolist()
sampler = DealSampler(Spot.of([parse_range("AsKs"), parse_range("QQ, JTs")]))
for method in ("plain", "conditional", "control_variate"):
    out[method] = [run_estimator(method, sampler, 300, 11).estimate]
print(json.dumps(out))
"""


def test_pure_python_fallback_is_equivalent() -> None:
    def run(disable: str) -> dict[str, list[float]]:
        env = {**os.environ, "NUMBA_DISABLE_JIT": disable}
        done = subprocess.run(
            [sys.executable, "-c", _FALLBACK_SCRIPT],
            env=env,
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        assert done.returncode == 0, done.stderr
        compiled_flag, payload = done.stdout.splitlines()
        assert compiled_flag == str(disable == "0")
        result: dict[str, list[float]] = json.loads(payload)
        return result

    compiled, pure = run("0"), run("1")
    assert pure.keys() == compiled.keys()
    for key in compiled:
        np.testing.assert_allclose(pure[key], compiled[key], rtol=0, atol=1e-12)
    assert pure["plain"] == compiled["plain"]  # same uniforms, same cards, bit for bit


def test_best_five_is_ordered_by_significance() -> None:
    report = describe_hand(parse_cards("2c9s9h9d4c4dAs"))
    assert [c // 4 for c in report.best_five] == [7, 7, 7, 2, 2]

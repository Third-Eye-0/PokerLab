"""Exact breakdowns of a spot: by opponent combo, by street and outs."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from pokerlab.core.card import COMBOS, cards_to_mask, remaining_cards
from pokerlab.core.evaluator import (
    CATEGORY_SHIFT,
    EMPTY_STATE,
    NUM_CATEGORIES,
    Category,
    State,
    add_card,
    describe_hand,
    evaluate,
    strength_of_state,
)
from pokerlab.core.jit import compiled
from pokerlab.probability.enumeration import (
    EnumerationResult,
    EnumerationTooLargeError,
    enumerate_equity,
    hand_weights,
    joint_deals,
    tally_deals,
)
from pokerlab.probability.monte_carlo import FloatArray, IntArray, Spot


@dataclass(frozen=True, eq=False)
class ComboEquity:
    """Hero's exact equity against each opponent combo that survives card removal.

    ``probabilities`` is the opponent's range after removal, so
    ``probabilities @ equity`` is hero's equity against the range.
    """

    combos: IntArray
    probabilities: FloatArray
    equity: FloatArray
    win: FloatArray
    tie: FloatArray


def equity_by_opponent_combo(
    hero: Sequence[int],
    opponent: npt.ArrayLike,
    board: Sequence[int] = (),
    dead: Sequence[int] = (),
    *,
    max_cases: int | None = None,
) -> ComboEquity:
    """Heads-up equity of ``hero`` against every combo of ``opponent`` separately."""
    spot = Spot.of([hand_weights(hero), opponent], board, dead)
    if set(hero) & {*board, *dead}:
        raise ValueError("hero's cards also appear on the board or among the dead cards")
    deals, weights = joint_deals(spot.ranges, spot.blocked_mask)
    unseen = 52 - len(spot.board) - len(spot.dead) - 4
    cases = deals.shape[0] * math.comb(unseen, spot.unknown)
    if max_cases is not None and cases > max_cases:
        raise EnumerationTooLargeError(f"{cases:,} cases exceed the budget of {max_cases:,}")
    holes = COMBOS[deals]
    tallies = tally_deals(
        holes,
        np.array(spot.board, dtype=np.int64),
        remaining_cards(spot.blocked_mask),
        spot.unknown,
    )
    runouts = math.comb(unseen, spot.unknown)
    win = tallies[:, 0, 1] / runouts
    tie = tallies[:, 0, 2] / runouts
    return ComboEquity(holes[:, 1], weights / weights.sum(), win + 0.5 * tie, win, tie)


@dataclass(frozen=True, eq=False)
class NextCard:
    """Equities after one particular next board card, with the card's probability."""

    card: int
    probability: float
    equity: FloatArray


def next_card_runout(spot: Spot, *, max_cases: int | None = None) -> list[NextCard]:
    """Exact equities for every possible next board card.

    P(card) is proportional to the total weight of the deals not holding it, so the
    probability-weighted average of the equities equals the current equity.
    """
    if spot.unknown == 0:
        raise ValueError("the board is complete")
    deals, weights = joint_deals(spot.ranges, spot.blocked_mask)
    holes = COMBOS[deals].reshape(deals.shape[0], -1)
    results: list[tuple[int, float, EnumerationResult]] = []
    for card in remaining_cards(spot.blocked_mask):
        mass = float(weights[~(holes == card).any(axis=1)].sum())
        if mass > 0:
            outcome = enumerate_equity(
                spot.ranges, (*spot.board, int(card)), spot.dead, max_cases=max_cases
            )
            results.append((int(card), mass, outcome))
    total = sum(mass for _, mass, _ in results)
    return [NextCard(card, mass / total, r.equity) for card, mass, r in results]


def street_equities(spot: Spot, *, max_cases: int | None = None) -> list[tuple[str, FloatArray]]:
    """Exact equities at each street reached by the known board: preflop, flop, turn, river.

    Cards of later streets are unknown at earlier ones.
    """
    streets = (("Preflop", 0), ("Flop", 3), ("Turn", 4), ("River", 5))
    return [
        (
            name,
            enumerate_equity(spot.ranges, spot.board[:size], spot.dead, max_cases=max_cases).equity,
        )
        for name, size in streets
        if size <= len(spot.board)
    ]


@dataclass(frozen=True)
class Out:
    """A next card that changes who is ahead, and the first player's hand after it."""

    card: int
    category: Category
    ties: bool


@dataclass(frozen=True)
class Outs:
    """Outs of the first player against specific opposing hands on the flop or turn.

    ``ahead`` is true if the first player's current hand is already strictly best, in
    which case there are no outs by definition. Otherwise an out is an unseen card after
    which that hand is strictly best, or (``ties``) is tied for best having been behind.
    """

    ahead: bool
    tied: bool
    unseen: int
    outs: tuple[Out, ...]


def find_outs(
    hands: Sequence[Sequence[int]], board: Sequence[int], dead: Sequence[int] = ()
) -> Outs:
    """Outs of ``hands[0]``; "unseen" excludes every known hand, the board and dead cards."""
    if len(board) not in (3, 4):
        raise ValueError("outs are defined on the flop or turn")
    if len(hands) < 2 or any(len(h) != 2 for h in hands):
        raise ValueError("outs need two or more specific two-card hands")
    known = [*board, *dead, *(c for h in hands for c in h)]
    unseen = remaining_cards(cards_to_mask(known))

    def standing(cards: Sequence[int]) -> tuple[bool, bool]:
        hero = evaluate((*hands[0], *cards))
        best_other = max(evaluate((*h, *cards)) for h in hands[1:])
        return hero > best_other, hero == best_other

    ahead, tied = standing(board)
    outs = []
    if not ahead:
        for card in unseen:
            wins, ties = standing((*board, int(card)))
            if wins or (ties and not tied):
                category = describe_hand((*hands[0], *board, int(card))).category
                outs.append(Out(int(card), category, not wins))
    return Outs(ahead, tied, int(unseen.size), tuple(outs))


# --- Final hand categories --------------------------------------------------------------


@compiled
def _final_counts(state: State, available: IntArray, k: int, counts: npt.NDArray[np.int64]) -> None:
    """Tally the category of ``state`` plus every ``k``-subset of ``available`` (k <= 5).

    Subsets are visited in lexicographic order of their indices; none is materialised."""
    n = available.size
    if k == 0:
        counts[strength_of_state(state) >> CATEGORY_SHIFT] += 1
        return
    index = np.arange(k)
    while True:
        current = state
        for j in range(k):
            current = add_card(current, available[index[j]])
        counts[strength_of_state(current) >> CATEGORY_SHIFT] += 1
        i = k - 1
        while i >= 0 and index[i] == n - k + i:
            i -= 1
        if i < 0:
            return
        index[i] += 1
        for j in range(i + 1, k):
            index[j] = index[j - 1] + 1


def final_categories(
    hero: Sequence[int], board: Sequence[int] = (), dead: Sequence[int] = ()
) -> FloatArray:
    """Probability of each :class:`Category` for hero's best hand once the board is complete.

    Exact: every completion of the board from the cards not held by hero, on the board or
    dead is counted (at most C(50, 5) = 2,118,760 before the flop). Opponents' cards are
    unknown and therefore not removed. Returns an array of length 9 indexed by Category.
    """
    known = [*hero, *board, *dead]
    if len(hero) != 2:
        raise ValueError("hero holds exactly two cards")
    if len(board) not in (0, 3, 4, 5):
        raise ValueError("a board has 0, 3, 4 or 5 cards")
    if len(set(known)) != len(known) or not all(0 <= c < 52 for c in known):
        raise ValueError("cards must be distinct and in 0..51")
    state = EMPTY_STATE
    for card in (*hero, *board):
        state = add_card(state, int(card))
    available = remaining_cards(cards_to_mask(known))
    k = 5 - len(board)
    if available.size < k:
        raise ValueError("not enough cards left to complete the board")
    counts = np.zeros(NUM_CATEGORIES, dtype=np.int64)
    _final_counts(state, available, k, counts)
    result: FloatArray = counts / counts.sum()
    return result

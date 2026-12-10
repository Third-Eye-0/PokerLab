"""Exact equity by complete enumeration.

For n >= 2 players, with k players tied for the best hand each receiving 1/k of the pot,

    Equity = P(win) + sum_{k >= 2} (1/k) P(among k tied for best).

Terminology
-----------
A *deal* assigns one two-card combo to every player without card conflicts. A *runout*
completes the board from the unseen cards. A *case* is a (deal, runout) pair.

Range weighting convention
--------------------------
A deal's weight is the product of its players' combo weights, over conflict-free deals
only; every deal has the same number of runouts, so

    P(event) = sum_d w_d n_d(event) / (R * sum_d w_d),

with ``R`` runouts per deal. For one hand against a range this removes the blocked
combos and renormalises the rest.

Suit symmetry
-------------
Relabelling suits does not change any outcome. Deals that are images of one another under
a suit permutation fixing both the board and the dead cards are enumerated once and
weighted by the total weight of their orbit members. This is exact, not an approximation.
"""

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt

from pokerlab.core.card import COMBOS, NUM_COMBOS, cards_to_mask, combo_index, remaining_cards
from pokerlab.core.evaluator import State, add_card, strength_of_state
from pokerlab.core.jit import compiled, compiled_parallel, prange, thread_count

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

MAX_DEALS: Final = 20_000_000
"""Upper limit on the joint combo assignments materialised in memory."""

_DEAL_BATCH: Final = 200_000  # bounds the memory used by per-deal tallies

_MAX_PLAYERS_FOR_REDUCTION: Final = 6  # 1326**6 still fits in a signed 64-bit key


class EnumerationTooLargeError(ValueError):
    """Raised when complete enumeration would exceed the requested budget."""


class NoDealError(ValueError):
    """Raised when the players' ranges cannot all be dealt at once without sharing a card,
    for example six players who all hold aces or kings."""


@dataclass(frozen=True)
class EnumerationResult:
    """Exact outcome probabilities, one entry per player (probabilities in [0, 1]).

    ``tie_by_ways[p, k]`` is the probability that player ``p`` is one of exactly ``k``
    players tied for best (``k >= 2``); columns 0 and 1 are zero. ``tallies`` holds exact
    integer case counts with the same layout, column 1 counting outright wins; it is
    ``None`` when deals carry unequal weights. ``cases`` counts all (deal, runout) pairs
    represented; ``evaluated_cases`` counts those actually evaluated after suit reduction.
    """

    win: FloatArray
    tie: FloatArray
    loss: FloatArray
    equity: FloatArray
    tie_by_ways: FloatArray
    tallies: IntArray | None
    deals: int
    runouts_per_deal: int
    cases: int
    evaluated_cases: int


def hand_weights(cards: Sequence[int]) -> FloatArray:
    """Weight vector over the 1,326 combos selecting one specific two-card hand."""
    if len(cards) != 2:
        raise ValueError("a hand is exactly two cards")
    weights = np.zeros(NUM_COMBOS)
    weights[combo_index(cards[0], cards[1])] = 1.0
    return weights


# --- Kernels --------------------------------------------------------------------------


@compiled
def _load(states: IntArray, row: int) -> State:
    s = states[row]
    return s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]


@compiled
def _store(states: IntArray, row: int, state: State) -> None:
    for i in range(8):
        states[row, i] = state[i]


@compiled
def _score(board: State, holes: IntArray, strengths: IntArray, tally: IntArray) -> None:
    """Evaluate every player on a complete board and tally the winners by tie size."""
    best = -1
    ways = 0
    for p in range(holes.shape[0]):
        value = strength_of_state(add_card(add_card(board, holes[p, 0]), holes[p, 1]))
        strengths[p] = value
        if value > best:
            best = value
            ways = 1
        elif value == best:
            ways += 1
    for p in range(holes.shape[0]):
        if strengths[p] == best:
            tally[p, ways] += 1


@compiled
def _runouts(
    holes: IntArray,
    board: IntArray,
    deck: IntArray,
    need: int,
    first: int,
    tally: IntArray,
) -> None:
    """Tally runouts of ``need`` cards from ``deck``.

    ``first >= 0`` restricts to runouts whose lowest deck position is ``first``;
    ``first < 0`` enumerates all of them.
    """
    strengths = np.empty(holes.shape[0], dtype=np.int64)
    state = (0, 0, 0, 0, 0, 0, 0, 0)
    for i in range(board.shape[0]):
        state = add_card(state, board[i])
    if need == 0:
        _score(state, holes, strengths, tally)
        return
    states = np.empty((need + 1, 8), dtype=np.int64)
    _store(states, 0, state)
    position = np.empty(need, dtype=np.int64)
    position[0] = first - 1 if first >= 0 else -1
    depth = 0
    size = deck.shape[0]
    while depth >= 0:
        position[depth] += 1
        index = position[depth]
        if index > size - need + depth or (depth == 0 and first >= 0 and index > first):
            depth -= 1
            continue
        state = add_card(_load(states, depth), deck[index])
        if depth == need - 1:
            _score(state, holes, strengths, tally)
        else:
            _store(states, depth + 1, state)
            depth += 1
            position[depth] = index


@compiled
def _deck_for(holes: IntArray, available: IntArray) -> IntArray:
    """Cards of ``available`` not held by any player."""
    deck = np.empty(available.shape[0], dtype=np.int64)
    size = 0
    for card in available:
        held = False
        for p in range(holes.shape[0]):
            if holes[p, 0] == card or holes[p, 1] == card:
                held = True
        if not held:
            deck[size] = card
            size += 1
    return deck[:size]


@compiled_parallel
def _tally_many_deals(
    holes: IntArray, board: IntArray, available: IntArray, need: int, tallies: IntArray
) -> None:
    """Parallel over deals."""
    for d in prange(holes.shape[0]):
        _runouts(holes[d], board, _deck_for(holes[d], available), need, -1, tallies[d])


@compiled_parallel
def _tally_split_runouts(
    holes: IntArray, board: IntArray, deck: IntArray, need: int, parts: IntArray
) -> None:
    """One deal, parallel over the first runout card; ``parts[i]`` gets that slice."""
    for first in prange(parts.shape[0]):
        _runouts(holes, board, deck, need, first, parts[first])


def tally_deals(holes: IntArray, board: IntArray, available: IntArray, need: int) -> IntArray:
    """Per-deal tallies ``(deals, players, players + 1)`` for ``holes (deals, players, 2)``.

    Many deals are spread across threads; few deals are processed one at a time with
    their runouts spread across threads instead.
    """
    count, players = holes.shape[:2]
    tallies = np.zeros((count, players, players + 1), dtype=np.int64)
    if need == 0 or count >= 4 * thread_count():
        _tally_many_deals(holes, board, available, need, tallies)
        return tallies
    for d in range(count):
        deck = _deck_for(holes[d], available)
        parts = np.zeros((deck.shape[0] - need + 1, players, players + 1), dtype=np.int64)
        _tally_split_runouts(holes[d], board, deck, need, parts)
        tallies[d] = parts.sum(axis=0)
    return tallies


# --- Deal construction ----------------------------------------------------------------


def _combo_masks() -> IntArray:
    masks: IntArray = (np.int64(1) << COMBOS[:, 0]) | (np.int64(1) << COMBOS[:, 1])
    return masks


def joint_deals(ranges: Sequence[FloatArray], blocked: int) -> tuple[IntArray, FloatArray]:
    """All conflict-free assignments ``(deals, n_players)`` of combo indices, with weights."""
    masks = _combo_masks()
    deals = np.empty((1, 0), dtype=np.int64)
    used = np.zeros(1, dtype=np.int64)
    weights = np.ones(1)
    for player, vector in enumerate(ranges):
        options = np.flatnonzero((vector > 0) & (masks & blocked == 0))
        if options.size == 0:
            raise ValueError(f"player {player} has no combo compatible with the dead cards")
        pieces: list[tuple[IntArray, IntArray, FloatArray]] = []
        total = 0
        block = max(1, 4_000_000 // options.size)
        for start in range(0, used.size, block):
            chunk = slice(start, start + block)
            rows, cols = np.nonzero((used[chunk, None] & masks[options]) == 0)
            rows += start
            total += rows.size
            if total > MAX_DEALS:
                raise EnumerationTooLargeError(f"more than {MAX_DEALS:,} joint deals")
            chosen = options[cols]
            pieces.append(
                (
                    np.column_stack((deals[rows], chosen)),
                    used[rows] | masks[chosen],
                    weights[rows] * vector[chosen],
                )
            )
        deals = np.concatenate([p[0] for p in pieces])
        used = np.concatenate([p[1] for p in pieces])
        weights = np.concatenate([p[2] for p in pieces])
        if used.size == 0:
            raise NoDealError("the players' ranges admit no conflict-free deal")
    return deals, weights


def _stabilising_permutations(masks: Sequence[int]) -> list[IntArray]:
    """Combo-index maps of the suit permutations that leave every card set in ``masks`` fixed."""
    maps: list[IntArray] = []
    cards = np.arange(52)
    lo_cards, hi_cards = COMBOS[:, 0], COMBOS[:, 1]
    for permutation in itertools.permutations(range(4)):
        image = cards // 4 * 4 + np.array(permutation)[cards % 4]
        fixed = all(
            cards_to_mask(int(image[c]) for c in range(52) if mask >> c & 1) == mask
            for mask in masks
        )
        if fixed:
            first, second = image[lo_cards], image[hi_cards]
            low, high = np.minimum(first, second), np.maximum(first, second)
            maps.append(high * (high - 1) // 2 + low)
    return maps


def _reduce_by_suit(
    deals: IntArray, weights: FloatArray, maps: Sequence[IntArray]
) -> tuple[IntArray, FloatArray, IntArray]:
    """Merge suit-isomorphic deals; return representatives, summed weights and multiplicities."""
    players = deals.shape[1]
    powers = NUM_COMBOS ** np.arange(players - 1, -1, -1, dtype=np.int64)
    keys: IntArray | None = None
    for mapping in maps:
        key = mapping[deals] @ powers
        keys = key if keys is None else np.minimum(keys, key)
    assert keys is not None  # the identity always stabilises
    unique, inverse = np.unique(keys, return_inverse=True)
    representatives = (unique[:, None] // powers) % NUM_COMBOS
    summed = np.bincount(inverse, weights=weights, minlength=unique.size)
    multiplicity = np.bincount(inverse, minlength=unique.size)
    return representatives, summed, multiplicity.astype(np.int64)


def check_ranges(ranges: Sequence[npt.ArrayLike]) -> list[FloatArray]:
    """Validate two or more ranges, each a vector of 1,326 finite non-negative weights."""
    if len(ranges) < 2:
        raise ValueError("need at least two players")
    checked = []
    for vector in ranges:
        array = np.asarray(vector, dtype=np.float64)
        if array.shape != (NUM_COMBOS,):
            raise ValueError(f"a range is a vector of {NUM_COMBOS} weights")
        if not np.all(np.isfinite(array)) or np.any(array < 0):
            raise ValueError("range weights must be finite and non-negative")
        checked.append(array)
    return checked


def enumerate_equity(
    ranges: Sequence[npt.ArrayLike],
    board: Sequence[int] = (),
    dead: Sequence[int] = (),
    *,
    max_cases: int | None = None,
    reduce_suits: bool = True,
) -> EnumerationResult:
    """Exact win, tie, loss and equity for each player.

    Parameters
    ----------
    ranges:
        One weight vector over the 1,326 combos per player (see :func:`hand_weights`).
    board, dead:
        Known board cards (0..5) and further cards removed from the deck.
    max_cases:
        If given, raise :class:`EnumerationTooLargeError` before evaluating when the number
        of cases to be evaluated exceeds it.
    reduce_suits:
        Exploit suit symmetry (exact; disable only to cross-check).
    """
    vectors = check_ranges(ranges)
    players = len(vectors)
    if len(board) > 5:
        raise ValueError("the board has at most five cards")
    board_mask = cards_to_mask(board)
    dead_mask = cards_to_mask(dead)
    if board_mask & dead_mask:
        raise ValueError("board and dead cards overlap")
    need = 5 - len(board)
    unseen = 52 - len(board) - len(dead) - 2 * players
    if unseen < need:
        raise ValueError("not enough cards left to complete the board")
    runouts = math.comb(unseen, need)

    deals, weights = joint_deals(vectors, board_mask | dead_mask)
    total_deals = deals.shape[0]
    uniform = bool(np.all(weights == weights[0]))
    multiplicity = np.ones(total_deals, dtype=np.int64)
    if reduce_suits and total_deals > 1 and players <= _MAX_PLAYERS_FOR_REDUCTION:
        maps = _stabilising_permutations((board_mask, dead_mask))
        deals, weights, multiplicity = _reduce_by_suit(deals, weights, maps)
    evaluated = deals.shape[0] * runouts
    if max_cases is not None and evaluated > max_cases:
        raise EnumerationTooLargeError(
            f"enumeration needs {evaluated:,} cases, above the budget of {max_cases:,}"
        )

    board_array = np.array(board, dtype=np.int64)
    available = remaining_cards(board_mask | dead_mask)
    weighted = np.zeros((players, players + 1))
    counted = np.zeros((players, players + 1), dtype=np.int64)
    for start in range(0, deals.shape[0], _DEAL_BATCH):
        batch = slice(start, start + _DEAL_BATCH)
        tallies = tally_deals(COMBOS[deals[batch]], board_array, available, need)
        weighted += np.tensordot(weights[batch], tallies, axes=1)
        counted += np.tensordot(multiplicity[batch], tallies, axes=1)

    probabilities: FloatArray = weighted / (weights.sum() * runouts)
    ways = np.arange(1, players + 1)
    equity = probabilities[:, 1:] @ (1.0 / ways)
    win = probabilities[:, 1].copy()
    tie_by_ways = probabilities.copy()
    tie_by_ways[:, :2] = 0.0
    tie = tie_by_ways.sum(axis=1)
    return EnumerationResult(
        win=win,
        tie=tie,
        loss=1.0 - win - tie,
        equity=equity,
        tie_by_ways=tie_by_ways,
        # With equal deal weights every orbit member counts once.
        tallies=counted if uniform else None,
        deals=total_deals,
        runouts_per_deal=runouts,
        cases=total_deals * runouts,
        evaluated_cases=evaluated,
    )

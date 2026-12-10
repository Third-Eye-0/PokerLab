"""Equity of every two-card combo against a uniformly random opposing hand.

For a board of known cards, e(h) is the expected pot share of combo h against an opponent
holding any two other unseen cards, over all completions of the board (the
hand-strength argument of the action likelihood).

Method: for each completion, sort the strengths of all live combos once; the number of
weaker (tied) opponents of h = {a, b} follows by inclusion-exclusion from the counts of
weaker (tied) combos in total and of those containing a or b. This is exact.
"""

import functools
import itertools
import math

import numpy as np
import numpy.typing as npt

from pokerlab.core.card import COMBOS, NUM_COMBOS, cards_to_mask, remaining_cards
from pokerlab.core.evaluator import add_card, strength_of_state
from pokerlab.core.jit import compiled, compiled_parallel, prange

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

_CHUNKS = 64


@compiled
def _one_board(
    board: IntArray, combos: IntArray, live: IntArray, score: FloatArray, count: FloatArray
) -> None:
    """Add the result of one complete board to each live combo's score and opponent count."""
    used = np.zeros(52, dtype=np.bool_)
    state = (0, 0, 0, 0, 0, 0, 0, 0)
    for k in range(5):
        used[board[k]] = True
        state = add_card(state, board[k])
    ids = np.empty(live.shape[0], dtype=np.int64)
    n = 0
    for k in range(live.shape[0]):
        h = live[k]
        if not (used[combos[h, 0]] or used[combos[h, 1]]):
            ids[n] = h
            n += 1
    strengths = np.empty(n, dtype=np.int64)
    containing = np.zeros(52, dtype=np.int64)
    for k in range(n):
        h = ids[k]
        strengths[k] = strength_of_state(add_card(add_card(state, combos[h, 0]), combos[h, 1]))
        containing[combos[h, 0]] += 1
        containing[combos[h, 1]] += 1
    order = np.argsort(strengths)
    weaker = np.zeros(52, dtype=np.int64)
    tied = np.zeros(52, dtype=np.int64)
    i = 0
    while i < n:
        j = i
        while j < n and strengths[order[j]] == strengths[order[i]]:
            h = ids[order[j]]
            tied[combos[h, 0]] += 1
            tied[combos[h, 1]] += 1
            j += 1
        for k in range(i, j):
            h = ids[order[k]]
            a = combos[h, 0]
            b = combos[h, 1]
            wins = i - weaker[a] - weaker[b]
            ties = (j - i) - tied[a] - tied[b] + 1
            score[h] += wins + 0.5 * ties
            count[h] += n - containing[a] - containing[b] + 1
        for k in range(i, j):
            h = ids[order[k]]
            for card in (combos[h, 0], combos[h, 1]):
                weaker[card] += 1
                tied[card] = 0
        i = j


@compiled_parallel
def _all_boards(
    boards: IntArray, combos: IntArray, live: IntArray, score: FloatArray, count: FloatArray
) -> None:
    chunks = score.shape[0]
    for c in prange(chunks):
        for r in range(c, boards.shape[0], chunks):
            _one_board(boards[r], combos, live, score[c], count[c])


def canonical_boards() -> tuple[IntArray, IntArray]:
    """One five-card board per class under relabelling of suits, with the class sizes."""
    count = math.comb(52, 5)
    flat = itertools.chain.from_iterable(itertools.combinations(range(52), 5))
    boards = np.fromiter(flat, dtype=np.int64, count=5 * count).reshape(count, 5)
    keys = np.full(count, np.iinfo(np.int64).max)
    for permutation in itertools.permutations(range(4)):
        image = boards // 4 * 4 + np.array(permutation)[boards % 4]
        np.minimum(keys, (np.int64(1) << image).sum(axis=1), out=keys)
    _, first, size = np.unique(keys, return_index=True, return_counts=True)
    return boards[first], size.astype(np.int64)


def _starting_classes() -> IntArray:
    """Class label of each combo: same ranks and same suitedness."""
    ranks = COMBOS // 4
    suited = (COMBOS[:, 0] % 4 == COMBOS[:, 1] % 4).astype(np.int64)
    labels: IntArray = ranks.min(axis=1) * 26 + ranks.max(axis=1) * 2 + suited
    return np.unique(labels, return_inverse=True)[1].astype(np.int64)


@functools.cache
def preflop_equity() -> FloatArray:
    """e(h) before the flop for all 1,326 combos (read-only, computed once per process).

    A relabelling of suits maps each starting class onto itself, so the class totals of
    score and opponent count can be accumulated over one board per suit class, weighted by
    the class size. All combos of a class share the resulting equity. This is exact.
    """
    boards, sizes = canonical_boards()
    classes = _starting_classes()
    live = np.arange(NUM_COMBOS)
    score_total = np.zeros(int(np.max(classes)) + 1)
    count_total = np.zeros_like(score_total)
    for size in np.unique(sizes):
        group = boards[sizes == size]
        chunks = min(_CHUNKS, group.shape[0])
        score = np.zeros((chunks, NUM_COMBOS))
        count = np.zeros((chunks, NUM_COMBOS))
        _all_boards(group, COMBOS, live, score, count)
        np.add.at(score_total, classes, size * score.sum(axis=0))
        np.add.at(count_total, classes, size * count.sum(axis=0))
    result: FloatArray = (score_total / count_total)[classes]
    result.setflags(write=False)
    return result


def uniform_equity(board: tuple[int, ...] = (), dead: tuple[int, ...] = ()) -> FloatArray:
    """e(h) for all 1,326 combos; NaN for combos blocked by the board or dead cards.

    ``board`` has 0 or 3-5 cards. The empty board without dead cards uses suit symmetry
    (see :func:`preflop_equity`).
    """
    if len(board) not in (0, 3, 4, 5):
        raise ValueError("the board has 0, 3, 4 or 5 cards")
    if not board and not dead:
        return preflop_equity().copy()
    blocked = cards_to_mask((*board, *dead))
    deck = remaining_cards(blocked)
    need = 5 - len(board)
    completions = np.array(list(itertools.combinations(deck.tolist(), need)), dtype=np.int64)
    completions = completions.reshape(math.comb(deck.size, need), need)
    boards = np.empty((completions.shape[0], 5), dtype=np.int64)
    boards[:, : len(board)] = np.array(board, dtype=np.int64)
    boards[:, len(board) :] = completions
    open_cards = np.zeros(52, dtype=bool)
    open_cards[deck] = True
    live = np.flatnonzero(open_cards[COMBOS[:, 0]] & open_cards[COMBOS[:, 1]])
    chunks = min(_CHUNKS, boards.shape[0])
    score = np.zeros((chunks, NUM_COMBOS))
    count = np.zeros((chunks, NUM_COMBOS))
    _all_boards(boards, COMBOS, live, score, count)
    total = count.sum(axis=0)
    out = np.full(NUM_COMBOS, np.nan)
    out[live] = score.sum(axis=0)[live] / total[live]
    return out

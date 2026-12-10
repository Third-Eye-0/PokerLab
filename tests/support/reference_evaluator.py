"""Independent, deliberately naive hand evaluator used only as ground truth in tests.

It sorts and counts ranks and takes the best of all five-card subsets. It shares no code
or tables with :mod:`pokerlab.core.evaluator`. Keys are comparable tuples.
"""

from collections import Counter
from collections.abc import Sequence
from itertools import combinations

Key = tuple[int, ...]


def score_five(cards: Sequence[int]) -> Key:
    """Return ``(category, tie-break ranks...)`` for exactly five cards."""
    ranks = sorted((c // 4 for c in cards), reverse=True)
    flush = len({c % 4 for c in cards}) == 1
    grouped = sorted(Counter(ranks).items(), key=lambda item: (item[1], item[0]), reverse=True)
    shape = [count for _, count in grouped]
    ordered = [rank for rank, _ in grouped]
    straight_high = -1
    if len(grouped) == 5:
        if ranks[0] - ranks[4] == 4:
            straight_high = ranks[0]
        elif ranks == [12, 3, 2, 1, 0]:
            straight_high = 3
    if straight_high >= 0 and flush:
        return (8, straight_high)
    if shape == [4, 1]:
        return (7, *ordered)
    if shape == [3, 2]:
        return (6, *ordered)
    if flush:
        return (5, *ranks)
    if straight_high >= 0:
        return (4, straight_high)
    if shape == [3, 1, 1]:
        return (3, *ordered)
    if shape == [2, 2, 1]:
        return (2, *ordered)
    if shape == [2, 1, 1, 1]:
        return (1, *ordered)
    return (0, *ranks)


def score(cards: Sequence[int]) -> Key:
    """Best five-card key among five or more cards."""
    return max(score_five(five) for five in combinations(cards, 5))

"""Exact moments of the pot share, computed by enumeration, as ground truth for tests."""

from pokerlab.probability.enumeration import EnumerationResult, enumerate_equity
from pokerlab.probability.monte_carlo import Spot


def second_moment(result: EnumerationResult, player: int = 0) -> float:
    """E[X^2] = P(win) + sum_k P(k-way tie) / k^2."""
    value = float(result.win[player])
    for k in range(2, result.tie_by_ways.shape[1]):
        value += float(result.tie_by_ways[player, k]) / k**2
    return value


def exact(spot: Spot) -> EnumerationResult:
    return enumerate_equity(spot.ranges, spot.board, spot.dead)

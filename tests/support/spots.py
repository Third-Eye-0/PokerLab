"""Spots used by the Monte Carlo validation tests, fixed before any results were seen."""

from typing import Final

from pokerlab.core.notation import parse_cards, parse_range
from pokerlab.probability.monte_carlo import Spot

SEED_ROOT: Final = 20261205


def spot(players: tuple[str, ...], board: str = "") -> Spot:
    return Spot.of([parse_range(p) for p in players], parse_cards(board))


VALIDATION_SPOTS: Final[dict[str, tuple[tuple[str, ...], str]]] = {
    "flop_draw": (("AsKs", "QhQd"), "JsTs2h"),
    "flop_range": (("AsKs", "QQ+, JTs:0.5, 87s"), "Qs7s2d"),
    "preflop_coinflip": (("AhKd", "QcQs"), ""),
    "preflop_multiway": (("9h9d", "AsKs", "QJo"), ""),
    "turn_range": (("AhQh", "TT+, AK, KhJh"), "Th7h2cKs"),
    "flop_three_way": (("AcAd", "KhQh", "76s"), "9h8h2s"),
    "river_range": (("AsJd", "random"), "Ah7c4d9s2h"),
    "preflop_weighted": (("TsTc", "AA:0.3, AKo, 55:0.7"), ""),
}

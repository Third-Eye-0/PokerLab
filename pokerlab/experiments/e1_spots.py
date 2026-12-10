"""The 50 benchmark spots of experiments E1.1-E1.3.

The first range of each spot is the hero. Spots start preflop or on the flop so that every
estimator has board cards to draw. Opponents are mostly weighted ranges, so that
importance sampling is defined; single known hands are kept where that is the usual case.
"""

from dataclasses import dataclass
from typing import Final

from pokerlab.core.notation import parse_cards, parse_range
from pokerlab.probability.monte_carlo import Spot

SPOT_TYPES: Final[tuple[str, ...]] = ("made", "draw", "coinflip", "multiway")


@dataclass(frozen=True)
class BenchmarkSpot:
    """A benchmark spot: its kind, the players' hands or ranges and the board."""

    kind: str
    players: tuple[str, ...]
    board: str = ""

    @property
    def label(self) -> str:
        """A short description such as ``AsKs v QhQd | JsTs2h``."""
        return f"{' v '.join(self.players)} | {self.board or 'preflop'}"

    def build(self) -> Spot:
        """The spot as a Monte Carlo :class:`Spot`."""
        return Spot.of([parse_range(p) for p in self.players], parse_cards(self.board))


def _spots(kind: str, rows: list[tuple[tuple[str, ...], str]]) -> list[BenchmarkSpot]:
    return [BenchmarkSpot(kind, players, board) for players, board in rows]


MADE: Final = _spots(
    "made",
    [
        (("AsAh", "KK-99, AKo"), "7c4d2s"),
        (("7s7h", "AA, KK:0.5"), "7d7c2s"),
        (("QsQh", "AK, AQs:0.5, JTs"), "Qd8c3h"),
        (("AsKd", "KQ, KJs:0.5, QQ"), "Kh7s2c"),
        (("9s9h", "AA-TT, A9s:0.5"), "9d5c2h"),
        (("AhQh", "AA:0.5, QJ, QTs"), "Qs7d4c"),
        (("JsTs", "AA, KK, AJo:0.5"), "JhTd4c"),
        (("KsKh", "AA:0.2, QQ, AQ"), "8d5s2c"),
        (("AcAd", "76s, 65s:0.5, 88"), "5h4s3d"),
        (("8s8h", "AK:0.3, JJ, TT"), "8d8c3s"),
        (("As2s", "AK, AQ, KK:0.4"), "AdAc7h"),
        (("TsTh", "JJ, 99:0.5"), "9c5d2h"),
        (("KdQd", "AsAh"), "KhKs3c"),
    ],
)

DRAW: Final = _spots(
    "draw",
    [
        (("AsKs", "QhQd"), "JsTs2h"),
        (("AsKs", "QQ+, JTs:0.5, 87s"), "Qs7s2d"),
        (("JhTh", "AA, KK, AQo:0.5"), "9h8c2h"),
        (("9s8s", "AK:0.5, KK, QQ"), "7d6c2h"),
        (("Ah5h", "KK-TT, AKo:0.4"), "Kh9h3s"),
        (("QcJc", "AA, A9s, 99:0.5"), "Tc9d2s"),
        (("6d5d", "AA-QQ"), "Ad7d2c"),
        (("KsQs", "AK, 77:0.5, A7s"), "As7s3h"),
        (("AdKd", "22-55, T9s:0.3"), "Tc9s4h"),
        (("7h6h", "AA, AKs, KK:0.6"), "5h4s2h"),
        (("Th9h", "AsAd"), "8c7d2s"),
        (("5s4s", "KK, AK:0.5, QJs"), "Kd3h2c"),
        (("2c2d", "AA"), "Ah7s9d"),
    ],
)

COINFLIP: Final = _spots(
    "coinflip",
    [
        (("AhKd", "QcQs"), ""),
        (("2s2h", "AdKc"), ""),
        (("8h8s", "AK, AQ:0.5"), ""),
        (("AsKs", "JJ, TT:0.5"), ""),
        (("TsTh", "AK, KQs:0.3"), ""),
        (("AhQh", "99-77"), ""),
        (("KcQc", "55, 66:0.5, AJo:0.2"), ""),
        (("JsJh", "AKs, AKo:0.5, AQs:0.3"), ""),
        (("AdJd", "QQ:0.2, KTs, 44"), ""),
        (("AsTs", "99, KQ:0.6"), "Ks9d4s"),
        (("QhJh", "AA:0.3, AK"), "Th9c2h"),
        (("8c7c", "AK, AQ:0.7"), "9c6d2c"),
    ],
)

MULTIWAY: Final = _spots(
    "multiway",
    [
        (("9h9d", "AsKs", "QJo"), ""),
        (("AsAh", "KQs", "77:0.5, 88"), ""),
        (("AhKh", "QQ", "JTs, T9s:0.5"), ""),
        (("TsTc", "AKo:0.5, AQs", "55"), ""),
        (("AcAd", "KhQh", "76s"), "9h8h2s"),
        (("AsKs", "QQ, JJ:0.5", "87s"), "Qs7d2s"),
        (("KdKc", "AhQh", "JJ:0.4, AJs"), "Jd8h3h"),
        (("JhTh", "AA", "99, 22:0.5"), "9c8h2d"),
        (("7s7d", "AK:0.3, KQs", "A5s"), "Kh7c5s"),
        (("QsQd", "AsKh", "JcJd", "T9s"), "8s6h2c"),
        (("AhJh", "KsKd", "QTs:0.5, 98s"), "Kh9h4d"),
        (("5c5d", "AsKs", "QhJh"), "Ts9s2h"),
    ],
)

BENCHMARK_SPOTS: Final[tuple[BenchmarkSpot, ...]] = (*MADE, *DRAW, *COINFLIP, *MULTIWAY)

"""Features of single decisions.

Everything describing the actor comes from earlier hands only, and everything about the
current hand from before the action. The bet size is that of the bet *faced*: the actor's
own size would give the action away. The columns of :data:`CARD_FEATURES` need the actor's
cards and therefore exist only where all cards are known.
"""

from collections.abc import Iterable, Mapping, Sequence
from typing import Final

import numpy as np
import numpy.typing as npt
import pandas as pd

from pokerlab.core.card import combo_index, rank_of, suit_of
from pokerlab.ml.hands import TableHand
from pokerlab.opponent.hierarchical import fit
from pokerlab.opponent.replay import Strengths
from pokerlab.opponent.stats import STATS, Beta, hand_outcomes

FloatArray = npt.NDArray[np.float64]
MAX_SPR: Final = 50.0
STATE_FEATURES: Final[tuple[str, ...]] = (
    "street",
    "position",
    "button",
    "players_dealt",
    "players_in_hand",
    "facing",
    "raise_allowed",
    "log_pot",
    "stack_to_pot",
    "bet_faced",
    "pot_odds",
    "own_aggression_street",
    "other_aggression_street",
    "own_aggression_hand",
    "other_aggression_hand",
    "preflop_aggressor",
    "board_paired",
    "board_monotone",
    "board_two_tone",
    "board_connected",
    "board_high",
)
STAT_FEATURES: Final[tuple[str, ...]] = (*(f"stat_{s}" for s in STATS), "log_hands_seen")
PUBLIC_FEATURES: Final = STATE_FEATURES + STAT_FEATURES
CARD_FEATURES: Final[tuple[str, ...]] = ("equity", "equity_squared")
ALL_FEATURES: Final = PUBLIC_FEATURES + CARD_FEATURES
META: Final[tuple[str, ...]] = ("hand_id", "seq", "player", "seat", "action", "shown")
DEFAULT_PRIOR: Final = Beta(1.0, 1.0)


def board_texture(board: Sequence[int]) -> tuple[float, float, float, float, float]:
    """(paired, monotone, two-tone, connected, highest rank 0-12). *Connected*: some three
    distinct ranks span at most four, the ace counting high or low."""
    if not board:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    ranks = [rank_of(c) for c in board]
    suits = [suit_of(c) for c in board]
    most = max(suits.count(s) for s in set(suits))
    distinct = sorted(set(ranks) | ({-1} if 12 in ranks else set()))
    connected = any(distinct[i + 2] - distinct[i] <= 4 for i in range(len(distinct) - 2))
    return (
        float(len(set(ranks)) < len(ranks)),
        float(most == len(board)),
        float(most == 2 and len(board) == 3),
        float(connected),
        float(max(ranks)),
    )


def fit_priors(hands: Iterable[TableHand], players: set[int] | None = None) -> dict[str, Beta]:
    """Empirical-Bayes prior of every statistic over the players of ``hands``, or over
    those of them listed in ``players``."""
    totals: dict[int, dict[str, list[int]]] = {}
    for hand in hands:
        for seat, player in enumerate(hand.players):
            if players is not None and player not in players:
                continue
            entry = totals.setdefault(player, {s: [0, 0] for s in STATS})
            for name, (k, n) in hand_outcomes(hand, seat).items():
                entry[name][0] += k
                entry[name][1] += n
    out = {}
    for name in STATS:
        successes = np.array([entry[name][0] for entry in totals.values()], dtype=np.int64)
        trials = np.array([entry[name][1] for entry in totals.values()], dtype=np.int64)
        usable = np.count_nonzero(trials) >= 2
        out[name] = fit(successes, trials).prior if usable else DEFAULT_PRIOR
    return out


class History:
    """Running counts of every player's statistics."""

    def __init__(self, priors: Mapping[str, Beta]) -> None:
        self.priors = dict(priors)
        self._counts: dict[int, FloatArray] = {}
        self._hands: dict[int, int] = {}

    def features(self, player: int) -> list[float]:
        """A player's shrunk statistics and log(1 + hands seen), from earlier hands only."""
        counts = self._counts.get(player)
        values = []
        for i, name in enumerate(STATS):
            k, n = (0.0, 0.0) if counts is None else (counts[i, 0], counts[i, 1])
            values.append(self.priors[name].posterior(k, n).mean)
        return [*values, float(np.log1p(self._hands.get(player, 0)))]

    def add(self, hand: TableHand) -> None:
        """Add a finished hand to every seated player's counts."""
        for seat, player in enumerate(hand.players):
            counts = self._counts.setdefault(player, np.zeros((len(STATS), 2)))
            for i, (k, n) in enumerate(hand_outcomes(hand, seat)[s] for s in STATS):
                counts[i, 0] += k
                counts[i, 1] += n
            self._hands[player] = self._hands.get(player, 0) + 1


def state_rows(hand: TableHand) -> list[list[float]]:
    """:data:`STATE_FEATURES` of every action of one hand, in order."""
    players = len(hand.players)
    left = [s - p for s, p in zip(hand.stacks, hand.posted, strict=True)]
    live = [True] * players
    own_street = [0] * players
    own_hand = [0] * players
    last_preflop: int | None = None
    street = 0
    rows = []
    for action in hand.actions:
        if action.street != street:
            street = action.street
            own_street = [0] * players
        seat = action.seat
        pot = max(action.pot_before, 1e-9)
        others = [left[i] for i in range(players) if i != seat and live[i]]
        effective = min(left[seat], max(others, default=0.0))
        before = action.pot_before - action.to_call
        rows.append(
            [
                float(street),
                float(seat),
                float(seat == 0),
                float(players),
                float(sum(live)),
                float(action.to_call > 0),
                float(action.raise_allowed),
                float(np.log(pot)),
                min(effective / pot, MAX_SPR),
                min(action.to_call / before, MAX_SPR) if before > 0 else 0.0,
                action.to_call / (action.pot_before + action.to_call) if action.to_call else 0.0,
                float(own_street[seat]),
                float(sum(own_street) - own_street[seat]),
                float(own_hand[seat]),
                float(sum(own_hand) - own_hand[seat]),
                float(street > 0 and last_preflop == seat),
                *board_texture(hand.board[: (0, 3, 4, 5)[street]]),
            ]
        )
        left[seat] -= action.amount
        if action.action == "fold":
            live[seat] = False
        if action.action in ("bet", "raise"):
            own_street[seat] += 1
            own_hand[seat] += 1
            if street == 0:
                last_preflop = seat
    return rows


def decision_table(
    hands: Sequence[TableHand],
    priors: Mapping[str, Beta],
    strengths: Strengths | None = None,
) -> pd.DataFrame:
    """One row per action, in the order of ``hands``, which must be chronological.

    The statistics of a row use the hands before its own. ``strengths`` fills the card
    columns and is accepted only when every player's cards are known in every hand: in
    recorded play cards are known mostly at showdown, so a missing value would reveal how
    the hand ended.
    """
    if strengths is not None and any(c is None for h in hands for c in h.hole):
        raise ValueError("card features need every player's cards in every hand")
    history = History(priors)
    rows = []
    for hand in hands:
        seen = [history.features(p) for p in hand.players]
        for action, state in zip(hand.actions, state_rows(hand), strict=True):
            cards = hand.hole[action.seat]
            equity = np.nan
            if strengths is not None:
                assert cards is not None
                board = hand.board[: (0, 3, 4, 5)[action.street]]
                equity = float(strengths(board)[combo_index(*cards)])
            rows.append(
                (
                    hand.hand_id,
                    action.seq,
                    hand.players[action.seat],
                    action.seat,
                    action.action,
                    hand.shown[action.seat],
                    *state,
                    *seen[action.seat],
                    equity,
                    equity * equity,
                )
            )
        history.add(hand)
    return pd.DataFrame(rows, columns=[*META, *ALL_FEATURES])

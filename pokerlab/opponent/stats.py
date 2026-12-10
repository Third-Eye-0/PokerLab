"""Behavioural statistics as Beta-Binomial models.

Each statistic is k successes in n opportunities:

- ``vpip``: hands in which the player voluntarily put chips in before the flop (call or
  raise), of the hands in which they had a preflop decision.
- ``pfr``: hands with a preflop raise by the player, of the same hands.
- ``three_bet``: raises when first facing a preflop raise, of those occasions.
- ``fold_to_cbet``: folds when facing a continuation bet (a first flop bet by the last
  preflop raiser, not yet raised by anyone else), of those occasions.
- ``went_to_showdown``: hands in which the player was still in at the end against at least
  one other (whether or not the cards were shown), of the hands in which the player saw
  the flop.
- ``aggression``: bets and raises, of bets, raises and calls, after the flop. This is a
  proportion, not the ratio "aggression factor".
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Final, Protocol

from scipy import stats

from pokerlab.opponent.records import ActionRecord, HandRecord

STATS: Final[tuple[str, ...]] = (
    "vpip",
    "pfr",
    "three_bet",
    "fold_to_cbet",
    "went_to_showdown",
    "aggression",
)


class ObservedHand(Protocol):
    """What the statistics of one hand need."""

    @property
    def actions(self) -> tuple[ActionRecord, ...]:
        """The hand's actions in order."""

    @property
    def board(self) -> tuple[int, ...]:
        """The board cards dealt."""

    @property
    def shown(self) -> Sequence[bool]:
        """For each seat, whether its cards were shown."""


def hand_outcomes(record: ObservedHand, seat: int) -> dict[str, tuple[int, int]]:
    """(successes, opportunities) of every statistic in one hand."""
    out = {name: [0, 0] for name in STATS}
    preflop = [a for a in record.actions if a.street == 0]
    mine = [a for a in preflop if a.seat == seat]
    if mine:
        out["vpip"] = [int(any(a.action in ("call", "raise") for a in mine)), 1]
        out["pfr"] = [int(any(a.action == "raise" for a in mine)), 1]
    raised = False
    for action in preflop:
        if action.seat == seat and raised:
            out["three_bet"] = [int(action.action == "raise"), 1]
            break
        raised = raised or (action.seat != seat and action.action == "raise")
    aggressor = next((a.seat for a in reversed(preflop) if a.action == "raise"), None)
    flop = [a for a in record.actions if a.street == 1]
    if aggressor is not None and aggressor != seat:
        bet = next((i for i, a in enumerate(flop) if a.action == "bet"), None)
        if bet is not None and flop[bet].seat == aggressor:
            after = flop[bet + 1 :]
            where = next((i for i, a in enumerate(after) if a.seat == seat), None)
            if where is not None and not any(a.action == "raise" for a in after[:where]):
                reply = after[where]
                out["fold_to_cbet"] = [int(reply.action == "fold"), 1]
    out_of_hand = {a.seat for a in record.actions if a.action == "fold"}
    showdown = seat not in out_of_hand and len(record.shown) - len(out_of_hand) >= 2
    folded_before_flop = any(a.action == "fold" and a.seat == seat for a in preflop)
    if len(record.board) >= 3 and not folded_before_flop:
        out["went_to_showdown"] = [int(showdown), 1]
    for action in record.actions:
        if action.seat == seat and action.street > 0 and action.action in ("bet", "raise", "call"):
            out["aggression"][0] += action.action != "call"
            out["aggression"][1] += 1
    return {name: (k, n) for name, (k, n) in out.items()}


def count_stats(
    records: Iterable[HandRecord], players: Sequence[int] | None = None
) -> dict[int, dict[str, tuple[int, int]]]:
    """Totals per player over the records."""
    wanted = None if players is None else set(players)
    totals: dict[int, dict[str, list[int]]] = {}
    if players is not None:
        totals = {p: {s: [0, 0] for s in STATS} for p in players}
    for record in records:
        for seat, player in enumerate(record.players):
            if wanted is not None and player not in wanted:
                continue
            entry = totals.setdefault(player, {s: [0, 0] for s in STATS})
            for name, (k, n) in hand_outcomes(record, seat).items():
                entry[name][0] += k
                entry[name][1] += n
    return {p: {s: (v[0], v[1]) for s, v in entry.items()} for p, entry in totals.items()}


@dataclass(frozen=True)
class Beta:
    """A Beta(alpha, beta) distribution of a frequency."""

    alpha: float
    beta: float

    def __post_init__(self) -> None:
        if self.alpha <= 0 or self.beta <= 0:
            raise ValueError("alpha and beta must be positive")

    @property
    def mean(self) -> float:
        """Mean alpha / (alpha + beta)."""
        return self.alpha / (self.alpha + self.beta)

    def interval(self, level: float = 0.9) -> tuple[float, float]:
        """Equal-tailed credible interval."""
        low, high = stats.beta.interval(level, self.alpha, self.beta)
        return float(low), float(high)

    def posterior(self, successes: float, trials: float) -> "Beta":
        """p | k, n ~ Beta(alpha + k, beta + n - k)."""
        if not 0 <= successes <= trials:
            raise ValueError("need 0 <= successes <= trials")
        return Beta(self.alpha + successes, self.beta + trials - successes)

    def forget(self, successes: float, trials: float, decay: float) -> "Beta":
        """Exponential forgetting: alpha <- decay alpha + k, beta <- decay beta + n - k.

        With decay < 1 the prior is discounted together with old evidence, so it washes
        out as updates accumulate.
        """
        if not 0 < decay <= 1 or not 0 <= successes <= trials:
            raise ValueError("need 0 < decay <= 1 and 0 <= successes <= trials")
        return Beta(
            max(decay * self.alpha + successes, 1e-12),
            max(decay * self.beta + trials - successes, 1e-12),
        )

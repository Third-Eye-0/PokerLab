"""Your hand: one hand taken through every engine, for the guided "Your hand" page.

Each function takes a :class:`HandSetup` (your cards, the board, how many opponents and what
they hold) and answers one question: your chances now, what the next card does, the hand you
end with, whether to call a bet, how the number of opponents matters, and what to do with a
short stack. Probabilities are fractions of 1; amounts are in chips (or big blinds where
stated).
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np

from pokerlab.core.evaluator import Category, describe_hand
from pokerlab.core.notation import parse_cards
from pokerlab.probability.analysis import final_categories
from pokerlab.probability.enumeration import NoDealError, hand_weights
from pokerlab.probability.strength import preflop_equity
from pokerlab.services import cards_service, equity_service, range_service, solver_service

DEFAULT_SEED: Final = equity_service.DEFAULT_SEED
BUDGET: Final = 30_000_000
"""Largest number of (deal, runout) cases enumerated exactly; larger spots are sampled."""
SAMPLES: Final = 200_000
"""Monte Carlo samples when a spot is too large to enumerate."""
COUNT_SAMPLES: Final = 50_000
"""Samples per opponent count in :func:`by_opponents`."""
MAX_OPPONENTS: Final = 8
SHORT_STACK: Final = 30.0
"""Largest stack, in big blinds, for which the push-or-fold answer is given."""

CUSTOM: Final = "custom range"
HOLDINGS: Final[dict[str, str]] = {
    "any two cards": "random",
    "tight (top 15%)": range_service.top_percent(15),
    "average (top 30%)": range_service.top_percent(30),
    "loose (top 50%)": range_service.top_percent(50),
}
"""What opponents may hold, from widest to the named shares of the strongest hands."""
STYLES: Final = range_service.STYLES
"""How an opponent plays: used to narrow the range when they bet."""

CATEGORY_NAMES: Final = (
    "High card",
    "One pair",
    "Two pair",
    "Three of a kind",
    "Straight",
    "Flush",
    "Full house",
    "Four of a kind",
    "Straight flush",
)


@dataclass(frozen=True)
class HandSetup:
    """Your two cards, the board so far, and the opponents still in the hand.

    Every opponent holds a hand from the same range: one of :data:`HOLDINGS`, or
    ``custom_range`` when ``holding`` is :data:`CUSTOM`. ``style`` is used only when an
    opponent bets.
    """

    hand: str
    board: str = ""
    opponents: int = 1
    holding: str = "any two cards"
    custom_range: str = ""
    style: str = "tight-aggressive"
    seed: int = DEFAULT_SEED

    def __post_init__(self) -> None:
        if not 1 <= self.opponents <= MAX_OPPONENTS:
            raise ValueError(f"between 1 and {MAX_OPPONENTS} opponents")
        if self.holding != CUSTOM and self.holding not in HOLDINGS:
            raise ValueError(f"unknown holding {self.holding!r}")
        if self.holding == CUSTOM and not self.custom_range.strip():
            raise ValueError("enter the opponents' range")
        if self.style not in STYLES:
            raise ValueError(f"unknown style {self.style!r}")
        if len(parse_cards(self.hand)) != 2:
            raise ValueError("pick exactly two cards for your hand")
        if len(parse_cards(self.board)) not in (0, 3, 4, 5):
            raise ValueError("the board has 0, 3, 4 or 5 cards")

    @property
    def range(self) -> str:
        """The opponents' range in range notation."""
        return self.custom_range if self.holding == CUSTOM else HOLDINGS[self.holding]

    @property
    def street(self) -> str:
        """``preflop``, ``flop``, ``turn`` or ``river``."""
        return ("preflop", "", "", "flop", "turn", "river")[len(parse_cards(self.board))]

    def request(
        self, opponents: int | None = None, samples: int = SAMPLES
    ) -> equity_service.EquityRequest:
        """The equity request against ``opponents`` copies of the range (default: all)."""
        count = self.opponents if opponents is None else opponents
        return equity_service.EquityRequest(
            hand=self.hand,
            ranges=(self.range,) * count,
            board=self.board,
            budget=BUDGET,
            samples=samples,
            seed=self.seed,
        )


# --- Your chances now -----------------------------------------------------------------


@dataclass(frozen=True)
class Chances:
    """Win, split and lose probabilities and equity now, with the method used.

    ``se`` is the standard error of the equity when it was sampled, else None.
    ``starting_hand`` is the class such as ``AKs``; ``top_share`` the share of the 1,326
    starting hands at least as strong as yours against one random hand. ``made_hand``
    describes your best five cards once there is a flop.
    """

    win: float
    tie: float
    lose: float
    equity: float
    se: float | None
    exact: bool
    method: str
    starting_hand: str
    top_share: float
    made_hand: str | None


def starting_hand(hand: str) -> str:
    """The starting-hand class: ``AA``, ``AKs`` or ``AKo``."""
    first, second = sorted(parse_cards(hand), reverse=True)
    high, low = "23456789TJQKA"[first // 4], "23456789TJQKA"[second // 4]
    if first // 4 == second // 4:
        return high + low
    if first // 4 < second // 4:
        high, low = low, high
    return high + low + ("s" if first % 4 == second % 4 else "o")


def top_share(hand: str) -> float:
    """Share of the 1,326 starting hands whose equity against one random hand is at least
    that of ``hand`` (exact table)."""
    table = preflop_equity()
    cards = parse_cards(hand)
    index = int(np.flatnonzero(hand_weights(cards))[0])
    return float(np.mean(table >= table[index] - 1e-12))


def chances(setup: HandSetup) -> Chances:
    """Your chances against every opponent at once: exact if the spot is small enough,
    otherwise Monte Carlo with :data:`SAMPLES` samples."""
    result = equity_service.equity(setup.request())
    hero = result.players[0]
    board = parse_cards(setup.board)
    made = (
        describe_hand((*parse_cards(setup.hand), *board)).description if len(board) >= 3 else None
    )
    return Chances(
        hero.win,
        hero.tie,
        hero.loss,
        hero.equity,
        None if result.exact else hero.se,
        result.exact,
        result.method,
        starting_hand(setup.hand),
        top_share(setup.hand),
        made,
    )


# --- The hand you end with ------------------------------------------------------------


@dataclass(frozen=True)
class FinalHand:
    """Probability that your best hand on the river is ``name`` (or at least ``name``)."""

    name: str
    probability: float
    at_least: float


def final_hand(setup: HandSetup) -> tuple[FinalHand, ...]:
    """The distribution of your final hand over every way the board can be completed.

    Exact. It does not depend on the opponents, whose cards are unknown.
    """
    found = final_categories(parse_cards(setup.hand), parse_cards(setup.board))
    at_least = np.cumsum(found[::-1])[::-1]
    return tuple(
        FinalHand(CATEGORY_NAMES[c], float(found[c]), float(at_least[c])) for c in Category
    )


# --- What the next card does ----------------------------------------------------------


@dataclass(frozen=True)
class NextCard:
    """One possible next card, such as ``As``, its probability and your equity after it.

    Probabilities differ between cards when an opponent holds a range: hands that hold a
    card make it less likely to come."""

    card: str
    probability: float
    equity: float


@dataclass(frozen=True)
class NextCards:
    """Your equity now and after each possible next card (flop and turn only).

    ``better`` and ``worse`` are the probabilities that the next card raises or lowers
    your equity by more than one percentage point.
    """

    street: str
    equity_now: float
    cards: tuple[NextCard, ...]
    better: float
    worse: float


def next_cards(setup: HandSetup) -> NextCards | None:
    """Exact next-card equities, or None before the flop, on the river, or when the spot is
    too large to enumerate."""
    if setup.street not in ("flop", "turn"):
        return None
    parts = equity_service.breakdown(setup.request())
    if parts.next_cards is None:
        return None
    now = chances(setup).equity
    plain = {symbol: letter for letter, symbol in cards_service.SYMBOLS.items()}
    cards = tuple(
        NextCard(card[:-1] + plain[card[-1]], probability, equity)
        for card, probability, equity in parts.next_cards
    )
    weights = np.array([c.probability for c in cards])
    values = np.array([c.equity for c in cards])
    return NextCards(
        "turn" if setup.street == "flop" else "river",
        now,
        cards,
        float(weights[values > now + 0.01].sum()),
        float(weights[values < now - 0.01].sum()),
    )


# --- Facing a bet ---------------------------------------------------------------------


@dataclass(frozen=True)
class BetAnswer:
    """Whether calling a bet pays.

    ``required`` is the equity a call needs: bet / (pot + 2 bet), with ``pot`` the pot
    before the bet. ``ev_call`` is the average result of calling, measured from folding:
    equity x (pot + 2 bet) - bet. The ``_betting`` fields use the opponent's range after
    the bet, narrowed by Bayes' rule for their style; they are None with several
    opponents. ``hands`` and ``hands_betting`` are the effective numbers of hands in the
    range, exp(entropy): narrowing reweights hands rather than removing them, so this, not a
    count of combos, shows how much the bet tells you.
    """

    pot: float
    bet: float
    required: float
    equity: float
    ev_call: float
    equity_betting: float | None
    ev_call_betting: float | None
    hands: float
    hands_betting: float | None


def _ev(equity: float, pot: float, bet: float) -> float:
    return equity * (pot + 2 * bet) - bet


def facing_bet(setup: HandSetup, pot: float, bet: float) -> BetAnswer:
    """Price a call of ``bet`` into ``pot`` against the whole range and, heads-up, against
    the range of hands that bet."""
    if pot <= 0 or bet <= 0:
        raise ValueError("the pot and the bet must be positive")
    whole = chances(setup).equity
    betting_equity = betting_ev = betting_hands = None
    if setup.opponents == 1:
        preflop = setup.street == "preflop"
        views = range_service.update_range(
            setup.range,
            [
                range_service.RangeAction(
                    "raise" if preflop else "bet", setup.board, facing_bet=preflop
                )
            ],
            player=setup.style,
            dead=f"{setup.hand} {setup.board}",
        )
        narrowed = equity_service.EquityRequest(
            hand=setup.hand,
            ranges=(views[-1].expression,),
            board=setup.board,
            budget=BUDGET,
            samples=SAMPLES,
            seed=setup.seed,
        )
        result = equity_service.equity(narrowed)
        betting_equity = result.players[0].equity
        betting_ev = _ev(betting_equity, pot, bet)
        betting_hands = views[-1].effective_combos
    return BetAnswer(
        pot,
        bet,
        bet / (pot + 2 * bet),
        whole,
        _ev(whole, pot, bet),
        betting_equity,
        betting_ev,
        range_service.update_range(setup.range, [], dead=f"{setup.hand} {setup.board}")[
            0
        ].effective_combos,
        betting_hands,
    )


# --- More or fewer opponents ----------------------------------------------------------


@dataclass(frozen=True)
class OpponentCount:
    """Your equity against ``opponents`` players holding the same range."""

    opponents: int
    equity: float
    se: float | None


def by_opponents(
    setup: HandSetup, counts: Sequence[int] = (1, 2, 3, 4, 5, 6)
) -> tuple[OpponentCount, ...]:
    """Equity against each number of opponents, in increasing order (sampled when not
    small enough to enumerate, with :data:`COUNT_SAMPLES` samples each).

    The list stops at the first count the range cannot supply: with ``QQ+, AK`` and your
    AsKs there are too few aces, kings and queens left for six such hands. Adding a player
    never makes a deal possible, so larger counts are impossible too."""
    out = []
    for count in sorted(counts):
        if not 1 <= count <= MAX_OPPONENTS:
            raise ValueError(f"between 1 and {MAX_OPPONENTS} opponents")
        try:
            result = equity_service.equity(setup.request(count, COUNT_SAMPLES))
        except NoDealError:
            break
        hero = result.players[0]
        out.append(OpponentCount(count, hero.equity, None if result.exact else hero.se))
    return tuple(out)


# --- Short stack: push or fold --------------------------------------------------------


@dataclass(frozen=True)
class ShortStack:
    """Heads-up push-or-fold equilibrium for your starting hand at an effective stack.

    ``push`` is how often the small blind moves all in with it; ``call`` how often the big
    blind calls an all-in with it. ``push_share`` and ``call_share`` are the shares of all
    hands that do so.
    """

    stack: float
    starting_hand: str
    push: float
    call: float
    push_share: float
    call_share: float


def short_stack(hand: str, stack: float) -> ShortStack:
    """The push-or-fold answer for ``hand`` at ``stack`` big blinds (1 to 30)."""
    if not 1 <= stack <= SHORT_STACK:
        raise ValueError(f"push or fold applies from 1 to {SHORT_STACK:g} big blinds")
    name = starting_hand(hand)
    chart = solver_service.push_fold(stack)
    for r, row in enumerate(chart.labels):
        for c, label in enumerate(row):
            if label == name:
                return ShortStack(
                    stack,
                    name,
                    chart.push[r][c],
                    chart.call[r][c],
                    chart.push_share,
                    chart.call_share,
                )
    raise AssertionError(f"{name} is not on the chart")  # every class is on the 13 x 13 grid

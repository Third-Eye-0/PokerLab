"""Hand histories: import, browse and review.

Only files the caller hands over are read. Screen names are replaced by hashes unless asked
otherwise. Amounts are reported in big blinds.

*Review*. Each decision of one player is re-solved with the decision engine of
Module 3 when it is on the flop or later and exactly two players remain. The opponent's
range starts uniform over the combos that avoid the player's cards and is updated through
the opponent's earlier actions of the hand with the likelihood model of Module 2, for a
chosen player type; the opponent's future behaviour in the tree is given by the frequencies
in :class:`ReviewSettings`. The action taken is part of the tree at its actual size. The EV
loss is the best EV less the EV of the action taken, within that model. Other decisions are
reported as not computed, with the reason.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Final

import numpy as np
import numpy.typing as npt
from sqlalchemy import func, select

from pokerlab.core.card import NUM_COMBOS
from pokerlab.core.notation import format_card, format_cards
from pokerlab.db.models import Hand, Note, Player, PlayerStat
from pokerlab.db.repositories import (
    StoredHands,
    refresh_player_stats,
    store_hands,
    stored_hands,
    to_parsed,
)
from pokerlab.db.session import session
from pokerlab.decision.betting import Abstraction, actions_for
from pokerlab.ml.parser import ParsedAction, ParsedHand, parse_text
from pokerlab.ml.writer import write_hands
from pokerlab.opponent.bayes_update import remove_cards, update
from pokerlab.opponent.bots import ARCHETYPES, STYLES, BoardPool, sample_player, simulate_matches
from pokerlab.opponent.likelihood import AGGRESS, CALL, CHECK, FOLD, action_matrix
from pokerlab.opponent.replay import Strengths
from pokerlab.opponent.stats import STATS, Beta
from pokerlab.services import decision_service as decision

FloatArray = npt.NDArray[np.float64]
OPPONENT_TYPES: Final = tuple(ARCHETYPES)
_CODE: Final = {"fold": FOLD, "check": CHECK, "call": CALL, "bet": AGGRESS, "raise": AGGRESS}
_STRENGTHS: Final = Strengths()
_BASE_SIZES: Final = (0.5, 1.0)
STREETS: Final = ("preflop", "flop", "turn", "river")

__all__ = [
    "OPPONENT_TYPES",
    "STREETS",
    "ActionView",
    "Alternative",
    "DecisionReview",
    "HandDetail",
    "HandFilter",
    "HandSummary",
    "ImportResult",
    "PlayerSummary",
    "Review",
    "ReviewSettings",
    "SeatView",
    "StatPosterior",
    "add_note",
    "get_hand",
    "import_files",
    "list_hands",
    "players",
    "results",
    "review",
    "sample_history",
]


SAMPLE_NAME: Final = "simulated_sample.txt"
SAMPLE_SEED: Final = 20261205


def sample_history(hands_each: int = 15, seed: int = SAMPLE_SEED) -> tuple[str, str]:
    """(file name, text) of a small history of **simulated** hands between four bots with
    invented names, for trying the Hand Review page without files of one's own. Each bot
    has the button in about half of its ``hands_each`` hands, and the history is written
    from the button's point of view."""
    if not 1 <= hands_each <= 500:
        raise ValueError("a sample has 1-500 hands for each bot")
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(90,)))
    models = {i: sample_player(STYLES[i % len(STYLES)], rng) for i in range(4)}
    records = simulate_matches(models, list(models), hands_each, BoardPool(seed, 40), rng)
    names = {0: "SimAsh", 1: "SimBirch", 2: "SimCedar", 3: "SimDune"}
    return SAMPLE_NAME, write_hands(records, names)


@dataclass(frozen=True)
class ImportResult:
    """Files read, hands imported, duplicates skipped, error messages and players stored."""

    files: int
    imported: int
    duplicates: int
    errors: tuple[str, ...]
    players: int
    """Players now stored."""


def import_files(files: Sequence[tuple[str, str]], *, anonymise: bool = True) -> ImportResult:
    """Parse and store (name, text) pairs, then refresh every player's statistics. Hands
    that cannot be read are listed, never guessed."""
    hands: list[ParsedHand] = []
    errors: list[str] = []
    for name, text in files:
        result = parse_text(text, name, anonymise=anonymise)
        hands += result.hands
        errors += [f"{name}: {e}" for e in result.errors]
    with session() as db:
        imported, duplicates = store_hands(db, hands)
        if imported:
            refresh_player_stats(db)
        count = db.scalar(select(func.count()).select_from(Player)) or 0
    return ImportResult(len(files), imported, duplicates, tuple(errors), count)


@dataclass(frozen=True)
class HandFilter:
    """``player`` is a stored name; ``minimum_pot`` is in big blinds."""

    player: str | None = None
    game_type: str | None = None
    minimum_pot: float = 0.0
    showdown_only: bool = False
    limit: int = 500


@dataclass(frozen=True)
class HandSummary:
    """A row of the hand list."""

    hand_id: int
    site_hand_id: str
    played_at: datetime
    game_type: str
    stakes: str
    players: tuple[str, ...]
    board: str
    pot: float
    showdown: bool
    source_file: str
    results: tuple[float, ...]


def _showdown(hand: ParsedHand) -> bool:
    folded = {a.player for a in hand.actions if a.action == "fold"}
    return len(hand.players) - len(folded) >= 2


def _summary(row: Hand) -> HandSummary:
    hand = to_parsed(row)
    unit = hand.big_blind
    return HandSummary(
        row.id,
        hand.site_hand_id,
        hand.played_at,
        hand.game_type,
        hand.stakes,
        tuple(p.name for p in hand.players),
        format_cards(hand.board),
        hand.total_pot / unit,
        _showdown(hand),
        hand.source_file,
        tuple(p.net_result / unit for p in hand.players),
    )


def list_hands(filters: HandFilter = HandFilter()) -> list[HandSummary]:
    """Stored hands in time order that pass the filters."""
    with session() as db:
        stored = stored_hands(db)
        out = []
        for row in stored.rows:
            summary = _summary(row)
            if filters.player is not None and filters.player not in summary.players:
                continue
            if filters.game_type is not None and summary.game_type != filters.game_type:
                continue
            if summary.pot < filters.minimum_pot or (
                filters.showdown_only and not summary.showdown
            ):
                continue
            out.append(summary)
    return out[: max(filters.limit, 0)]


@dataclass(frozen=True)
class SeatView:
    """A player in a hand: position, stack, cards, whether shown, result and blinds."""

    name: str
    position: str
    stack: float
    cards: str
    shown: bool
    result: float
    posted: float
    """Blinds and antes posted before the first action."""
    dealt: bool


@dataclass(frozen=True)
class ActionView:
    """An action with the pot and the amount to call before it."""

    seq: int
    street: int
    player: str
    action: str
    amount: float
    pot_before: float
    to_call: float
    all_in: bool


@dataclass(frozen=True)
class HandDetail:
    """A hand with its seats, actions, board and notes."""

    summary: HandSummary
    seats: tuple[SeatView, ...]
    actions: tuple[ActionView, ...]
    board: tuple[str, ...]
    notes: tuple[str, ...]


def _row(db_hand: Hand | None, hand_id: int) -> Hand:
    if db_hand is None:
        raise ValueError(f"no stored hand {hand_id}")
    return db_hand


def get_hand(hand_id: int) -> HandDetail:
    """Everything needed to replay one hand."""
    with session() as db:
        row = _row(db.get(Hand, hand_id), hand_id)
        summary = _summary(row)
        hand = to_parsed(row)
        notes = tuple(n.text for n in row.notes)
    unit = hand.big_blind
    seats = tuple(
        SeatView(
            p.name,
            p.position,
            p.start_stack / unit,
            "" if p.hole_cards is None else format_cards(p.hole_cards),
            p.shown,
            p.net_result / unit,
            p.posted / unit,
            p.dealt,
        )
        for p in hand.players
    )
    actions = tuple(
        ActionView(
            a.seq,
            a.street,
            hand.players[a.player].name,
            a.action,
            a.amount / unit,
            a.pot_before / unit,
            a.to_call / unit,
            a.all_in,
        )
        for a in hand.actions
    )
    return HandDetail(summary, seats, actions, tuple(format_card(c) for c in hand.board), notes)


def add_note(hand_id: int, text: str) -> None:
    """Attach a note to a stored hand."""
    if not text.strip():
        raise ValueError("an empty note")
    with session() as db:
        _row(db.get(Hand, hand_id), hand_id)
        db.add(Note(hand_id=hand_id, text=text.strip()))


@dataclass(frozen=True)
class StatPosterior:
    """A player's statistic: counts, posterior mean and 95% credible interval."""

    name: str
    successes: int
    trials: int
    mean: float
    low: float
    high: float


@dataclass(frozen=True)
class PlayerSummary:
    """A stored player's hands and statistics."""

    name: str
    hands: int
    stats: tuple[StatPosterior, ...]


def players() -> list[PlayerSummary]:
    """Stored players with their posterior frequencies (90% credible intervals), the most
    frequent first."""
    with session() as db:
        stored = stored_hands(db)
        found = list(db.scalars(select(PlayerStat)))
        names = {p.id: p.name for p in db.scalars(select(Player))}
    hands: dict[str, int] = {}
    for hand in stored.parsed:
        for p in hand.players:
            hands[p.name] = hands.get(p.name, 0) + 1
    by_player: dict[str, dict[str, StatPosterior]] = {}
    for s in found:
        posterior = Beta(s.alpha, s.beta)
        low, high = posterior.interval(0.9)
        by_player.setdefault(names[s.player_id], {})[s.stat_name] = StatPosterior(
            s.stat_name, s.successes, s.trials, posterior.mean, low, high
        )
    out = [
        PlayerSummary(name, hands.get(name, 0), tuple(stats[n] for n in STATS))
        for name, stats in by_player.items()
    ]
    return sorted(out, key=lambda p: (-p.hands, p.name))


def results(player: str) -> tuple[float, ...]:
    """The player's net result of every stored hand, in big blinds, in time order."""
    with session() as db:
        stored: StoredHands = stored_hands(db)
    out = tuple(
        p.net_result / hand.big_blind
        for hand in stored.parsed
        for p in hand.players
        if p.name == player
    )
    if not out:
        raise ValueError(f"no stored hands of {player!r}")
    return out


@dataclass(frozen=True)
class ReviewSettings:
    """``player`` of None means the player the file belongs to ("Dealt to"). A decision
    is flagged when its EV loss exceeds ``threshold`` big blinds."""

    player: str | None = None
    opponent_type: str = "tight-aggressive"
    fold_to_bet: float = 0.4
    raise_vs_bet: float = 0.1
    bet_when_checked_to: float = 0.4
    bluff_share: float = 0.3
    threshold: float = 1.0

    def __post_init__(self) -> None:
        if self.opponent_type not in ARCHETYPES:
            raise ValueError(f"unknown player type {self.opponent_type!r}")
        if self.threshold < 0:
            raise ValueError("the threshold must not be negative")


@dataclass(frozen=True)
class Alternative:
    """EV in big blinds relative to folding. ``amount`` is the chips the action puts in,
    in big blinds."""

    action: str
    ev: float
    sd: float
    taken: bool
    amount: float


@dataclass(frozen=True)
class DecisionReview:
    """One decision of a review: the alternatives' EVs, the EV lost and whether it is flagged."""

    seq: int
    street: int
    action: str
    alternatives: tuple[Alternative, ...]
    ev_loss: float | None
    flagged: bool
    not_computed: str


@dataclass(frozen=True)
class Review:
    """The review of one player's decisions in a hand."""

    hand_id: int
    player: str
    decisions: tuple[DecisionReview, ...]
    total_loss: float
    """Over the computed decisions."""


def _opponent_range(
    hand: ParsedHand, upto: int, opponent: int, hero_cards: tuple[int, int], kind: str
) -> FloatArray:
    model = ARCHETYPES[kind]
    current = remove_cards(np.full(NUM_COMBOS, 1.0 / NUM_COMBOS), hero_cards)
    for a in hand.actions[:upto]:
        board = hand.board[: (0, 3, 4, 5)[a.street]]
        current = remove_cards(current, board)
        if a.player != opponent:
            continue
        table = action_matrix(
            model.street(a.street), _STRENGTHS(board), a.to_call > 0, a.raise_allowed
        )
        current = update(current, table[:, _CODE[a.action]])
    return remove_cards(current, hand.board[: (0, 3, 4, 5)[hand.actions[upto].street]])


@dataclass(frozen=True)
class _Stakes:
    """The money of one two-player decision, in big blinds. ``hero`` and ``villain`` are
    the chips each has behind that can still matter."""

    pot: float
    to_call: float
    hero: float
    villain: float


def _stakes(hand: ParsedHand, index: int, hero: int, villain: int) -> _Stakes:
    """With H and V chips behind, only min(H, V + to_call) of hero's and
    min(V, H - to_call) of the opponent's can be wagered. A bet larger than H is reduced
    to H and the excess leaves the pot."""
    action = hand.actions[index]
    unit = hand.big_blind
    left = [
        (p.start_stack - p.posted - sum(a.amount for a in hand.actions[:index] if a.player == i))
        / unit
        for i, p in enumerate(hand.players)
    ]
    pot, to_call = action.pot_before / unit, action.to_call / unit
    mine, theirs = left[hero], max(left[villain], 0.0)
    if mine <= 0:
        raise ValueError("the player has no chips left")
    if to_call > mine:
        pot, to_call = pot - (to_call - mine), mine
    return _Stakes(pot, to_call, min(mine, theirs + to_call), min(theirs, mine - to_call))


def _review_decision(
    hand: ParsedHand, index: int, hero: int, settings: ReviewSettings
) -> tuple[tuple[Alternative, ...], float]:
    """The alternatives and the EV loss; raises ``ValueError`` with the reason if the
    decision cannot be computed."""
    action: ParsedAction = hand.actions[index]
    if action.street == 0:
        raise ValueError("preflop: the decision tree starts on the flop")
    cards = hand.players[hero].hole_cards
    if cards is None:
        raise ValueError("the player's cards are unknown")
    earlier = hand.actions[:index]
    folded = {a.player for a in earlier if a.action == "fold"}
    live = [i for i in range(len(hand.players)) if i not in folded]
    if len(live) != 2:
        raise ValueError("more than two players remain")
    villain = next(i for i in live if i != hero)
    unit = hand.big_blind
    money = _stakes(hand, index, hero, villain)
    pot, to_call = money.pot, money.to_call
    weights = _opponent_range(hand, index, villain, cards, settings.opponent_type)
    count = len(hand.players)
    # Post-flop the button acts last.
    in_position = (hero - 1) % count > (villain - 1) % count
    amount = action.amount / unit
    bets: tuple[float, ...] = _BASE_SIZES
    raises: tuple[float, ...] = (1.0,)
    if action.action == "bet" and not action.all_in:
        bets = (amount / pot, *_BASE_SIZES)
    if action.action == "raise" and not action.all_in:
        raises = ((amount - to_call) / (pot + to_call), 1.0)
    request = decision.DecisionRequest(
        hand=format_cards(cards).replace(" ", ""),
        villain_range="22+",
        villain_weights=tuple(float(w) for w in weights),
        board=format_cards(hand.board[: (0, 3, 4, 5)[action.street]]).replace(" ", ""),
        pot=pot,
        to_call=to_call,
        stack=money.hero,
        villain_stack=money.villain,
        hero_in_position=in_position,
        fold_to_bet=settings.fold_to_bet,
        raise_vs_bet=settings.raise_vs_bet,
        bet_when_checked_to=settings.bet_when_checked_to,
        bluff_share=settings.bluff_share,
        bet_sizes=bets,
        raise_sizes=raises,
        with_sensitivities=False,
    )
    result = decision.analyze(request)
    options = actions_for(Abstraction(bets, raises), pot, to_call, money.hero, money.villain, 0)
    if action.action in ("fold", "check", "call"):
        taken = action.action
        if taken == "fold" and to_call == 0:
            taken = ""
    else:
        kind = [o for o in options if o.kind == action.action]
        if not kind:
            raise ValueError("the action taken is not available in the two-player tree")
        extra = min(amount, money.hero)
        taken = min(kind, key=lambda o: abs(o.amount - extra)).label
    amounts = {o.label: o.amount for o in options}
    found = [
        Alternative(r.action, r.ev, r.sd, r.action == taken, amounts[r.action])
        for r in result.actions
    ]
    if taken == "":
        found.append(Alternative("fold", 0.0, 0.0, True, 0.0))
    chosen = next((a for a in found if a.taken), None)
    if chosen is None:
        raise ValueError("the action taken is not in the abstracted tree")
    ordered = tuple(sorted(found, key=lambda a: a.ev, reverse=True))
    return ordered, ordered[0].ev - chosen.ev


def review(hand_id: int, settings: ReviewSettings = ReviewSettings()) -> Review:
    """The EV of every alternative at each decision of one player in a stored hand."""
    with session() as db:
        hand = to_parsed(_row(db.get(Hand, hand_id), hand_id))
    if settings.player is None:
        hero = next((i for i, p in enumerate(hand.players) if p.dealt), None)
        if hero is None:
            raise ValueError("the file does not say whose hand this is; name a player")
    else:
        hero = next((i for i, p in enumerate(hand.players) if p.name == settings.player), None)
        if hero is None:
            raise ValueError("that player is not in the hand")
    decisions = []
    for index, action in enumerate(hand.actions):
        if action.player != hero:
            continue
        try:
            alternatives, loss = _review_decision(hand, index, hero, settings)
        except ValueError as error:
            decisions.append(
                DecisionReview(
                    action.seq, action.street, action.action, (), None, False, str(error)
                )
            )
            continue
        decisions.append(
            DecisionReview(
                action.seq,
                action.street,
                action.action,
                alternatives,
                loss,
                loss > settings.threshold,
                "",
            )
        )
    total = sum(d.ev_loss for d in decisions if d.ev_loss is not None)
    return Review(hand_id, hand.players[hero].name, tuple(decisions), total)

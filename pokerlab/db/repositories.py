"""Reading and writing hands. Callers own the transaction."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from pokerlab.core.notation import format_card, parse_cards
from pokerlab.db.models import Action, Board, Hand, HandPlayer, Player, PlayerStat, now
from pokerlab.ml.features import DEFAULT_PRIOR
from pokerlab.ml.hands import TableHand, chronological
from pokerlab.ml.parser import ParsedAction, ParsedHand, ParsedPlayer
from pokerlab.opponent.hierarchical import fit
from pokerlab.opponent.stats import STATS, hand_outcomes

SITE = "PokerStars"


def _cards(cards: Sequence[int]) -> str:
    return "".join(format_card(c) for c in cards)


def _player(session: Session, known: dict[str, Player], name: str, site: str) -> Player:
    if name not in known:
        found = session.scalar(select(Player).where(Player.site == site, Player.name == name))
        if found is None:
            found = Player(name=name, site=site)
            session.add(found)
            session.flush()
        known[name] = found
    return known[name]


def store_hands(session: Session, hands: Iterable[ParsedHand], site: str = SITE) -> tuple[int, int]:
    """Insert the hands not already stored. Returns (inserted, already present)."""
    present = set(session.scalars(select(Hand.site_hand_id).where(Hand.site == site)))
    players: dict[str, Player] = {}
    inserted = duplicates = 0
    for hand in hands:
        if hand.site_hand_id in present:
            duplicates += 1
            continue
        present.add(hand.site_hand_id)
        ids = [_player(session, players, p.name, site).id for p in hand.players]
        row = Hand(
            site=site,
            site_hand_id=hand.site_hand_id,
            played_at=hand.played_at,
            game_type=hand.game_type,
            stakes=hand.stakes,
            button_seat=hand.button_seat,
            source_file=hand.source_file,
            small_blind=hand.small_blind,
            big_blind=hand.big_blind,
            table_name=hand.table,
            total_pot=hand.total_pot,
            rake=hand.rake,
        )
        row.players = [
            HandPlayer(
                player_id=ids[i],
                seat=p.seat,
                position=p.position,
                start_stack=p.start_stack,
                hole_cards=None if p.hole_cards is None else _cards(p.hole_cards),
                net_result=p.net_result,
                order_index=i,
                posted=p.posted,
                shown=p.shown,
                dealt=p.dealt,
            )
            for i, p in enumerate(hand.players)
        ]
        row.actions = [
            Action(
                seq=a.seq,
                street=a.street,
                player_id=ids[a.player],
                action=a.action,
                amount=a.amount,
                pot_before=a.pot_before,
                to_call=a.to_call,
                raise_allowed=a.raise_allowed,
                all_in=a.all_in,
            )
            for a in hand.actions
        ]
        if hand.board:
            row.board = Board(
                flop=_cards(hand.board[:3]),
                turn=_cards(hand.board[3:4]) or None,
                river=_cards(hand.board[4:5]) or None,
            )
        session.add(row)
        inserted += 1
    session.flush()
    return inserted, duplicates


def to_parsed(row: Hand) -> ParsedHand:
    """The stored hand in the parser's shape."""
    index = {p.player_id: p.order_index for p in row.players}
    players = []
    for p in row.players:
        cards = None if p.hole_cards is None else parse_cards(p.hole_cards)
        players.append(
            ParsedPlayer(
                p.player.name,
                p.seat,
                p.position,
                p.start_stack,
                p.posted,
                None if cards is None else (cards[0], cards[1]),
                p.shown,
                p.net_result,
                p.dealt,
            )
        )
    board: tuple[int, ...] = ()
    if row.board is not None:
        board = parse_cards(row.board.flop + (row.board.turn or "") + (row.board.river or ""))
    return ParsedHand(
        row.site_hand_id,
        row.played_at,
        row.game_type,
        row.stakes,
        row.small_blind,
        row.big_blind,
        row.table_name,
        row.button_seat,
        tuple(players),
        tuple(
            ParsedAction(
                a.seq,
                a.street,
                index[a.player_id],
                a.action,
                a.amount,
                a.to_call,
                a.pot_before,
                a.raise_allowed,
                a.all_in,
            )
            for a in row.actions
        ),
        board,
        row.total_pot,
        row.rake,
        row.source_file,
    )


def hand_rows(session: Session) -> list[Hand]:
    """Every stored hand with its parts, in time order."""
    query = (
        select(Hand)
        .options(
            selectinload(Hand.players).selectinload(HandPlayer.player),
            selectinload(Hand.actions),
            selectinload(Hand.board),
        )
        .order_by(Hand.played_at, Hand.site_hand_id)
    )
    return list(session.scalars(query))


@dataclass(frozen=True)
class StoredHands:
    """All hands in time order, ready for features and statistics."""

    rows: tuple[Hand, ...]
    parsed: tuple[ParsedHand, ...]
    table: tuple[TableHand, ...]
    names: dict[str, int]


def stored_hands(session: Session) -> StoredHands:
    """Every stored hand as rows, as parsed hands and in the common table shape."""
    rows = hand_rows(session)
    parsed = [to_parsed(r) for r in rows]
    table, names = chronological(parsed)
    return StoredHands(tuple(rows), tuple(parsed), tuple(table), names)


def refresh_player_stats(session: Session) -> int:
    """Recompute every player's posteriors, with an empirical-Bayes prior over all stored
    players (uniform until two players have had the opportunity). Returns the number of
    players."""
    totals: dict[int, dict[str, list[int]]] = {}
    rows = hand_rows(session)
    for row in rows:
        table = chronological([to_parsed(row)])[0][0]
        for seat, player in enumerate(row.players):
            entry = totals.setdefault(player.player_id, {s: [0, 0] for s in STATS})
            for name, (k, n) in hand_outcomes(table, seat).items():
                entry[name][0] += k
                entry[name][1] += n
    existing = {(s.player_id, s.stat_name): s for s in session.scalars(select(PlayerStat))}
    for name in STATS:
        successes = [e[name][0] for e in totals.values()]
        trials = [e[name][1] for e in totals.values()]
        usable = sum(1 for n in trials if n > 0) >= 2
        prior = fit(successes, trials).prior if usable else DEFAULT_PRIOR
        for player_id, entry in totals.items():
            k, n = entry[name]
            posterior = prior.posterior(k, n)
            stat = existing.get((player_id, name))
            if stat is None:
                stat = PlayerStat(player_id=player_id, stat_name=name)
                session.add(stat)
            stat.alpha, stat.beta = posterior.alpha, posterior.beta
            stat.successes, stat.trials = k, n
            stat.updated_at = now()
    session.flush()
    return len(totals)

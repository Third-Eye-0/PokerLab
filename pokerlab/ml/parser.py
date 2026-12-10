"""Parser for PokerStars-style no-limit hold'em hand histories.

Only files the user chooses are read. Screen names belong to real people, so they are
replaced by salted hashes unless the caller says otherwise.

Amounts stay in the file's currency or tournament chips. For every hand two identities are
checked and a violation raises: the chips put in, less the uncalled bet, equal the
"Total pot" of the summary, and the players' net results sum to minus the rake.
"""

import hashlib
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime
from typing import Final

from pokerlab.core.notation import parse_cards

STREET_NAMES: Final = {"FLOP": 1, "TURN": 2, "RIVER": 3}
TOLERANCE: Final = 0.005
_NUMBER: Final = r"[$€£]?([\d,]+(?:\.\d+)?)"
_HEADER = re.compile(
    r"^PokerStars (?:Zoom |Home Game )?(?:Hand|Game) #(\d+):\s+(.*?) - "
    r"(\d{4}/\d{2}/\d{2} \d{1,2}:\d{2}:\d{2})"
)
_TABLE = re.compile(r"^Table '(.*)' .*Seat #(\d+) is the button")
_SEAT = re.compile(rf"^Seat (\d+): (.+) \({_NUMBER} in chips[^)]*\)(.*)$")
_BLINDS = re.compile(rf"\({_NUMBER}/{_NUMBER}(?: [A-Z]{{3}})?\)")
_UNCALLED = re.compile(rf"^Uncalled bet \({_NUMBER}\) returned to (.+)$")
_COLLECTED = re.compile(rf"^(.+) collected {_NUMBER} from (?:side |main )?pot(?:-\d+)?$")
_TOTAL = re.compile(rf"^Total pot {_NUMBER}.*\| Rake {_NUMBER}")
_CARDS = re.compile(r"\[([^\]]+)\]")
_CHATTER = re.compile(
    r"(said, \"|joins the table|leaves the table|is disconnected|is connected|has timed out|"
    r"was removed from the table|re-buys|finished the tournament|wins the tournament|"
    r"sits out|is sitting out|has returned|will be allowed to play|"
    r" wins the \$|receives \$|elimination)"
)


class ParseError(ValueError):
    """A hand that cannot be read, or whose amounts do not add up."""


@dataclass(frozen=True)
class ParsedPlayer:
    """One player of a parsed hand: name, seat, position, starting stack, blinds posted, hole cards
    if known."""

    name: str
    seat: int
    position: str
    start_stack: float
    posted: float
    hole_cards: tuple[int, int] | None
    shown: bool
    net_result: float
    dealt: bool
    """The file's own player ("Dealt to ..."): the one whose cards it always records."""


@dataclass(frozen=True)
class ParsedAction:
    """``player`` indexes :attr:`ParsedHand.players`; ``amount`` is what this action put
    in and ``to_call`` what the player faced."""

    seq: int
    street: int
    player: int
    action: str
    amount: float
    to_call: float
    pot_before: float
    raise_allowed: bool
    all_in: bool


@dataclass(frozen=True)
class ParsedHand:
    """``players`` are in clockwise order starting with the button."""

    site_hand_id: str
    played_at: datetime
    game_type: str
    stakes: str
    small_blind: float
    big_blind: float
    table: str
    button_seat: int
    players: tuple[ParsedPlayer, ...]
    actions: tuple[ParsedAction, ...]
    board: tuple[int, ...]
    total_pot: float
    rake: float
    source_file: str


def pseudonym(name: str, salt: str = "pokerlab") -> str:
    """A stable stand-in for a screen name."""
    return "p_" + hashlib.sha256(f"{salt}\x00{name}".encode()).hexdigest()[:12]


def _number(text: str) -> float:
    return float(text.replace(",", ""))


def positions(count: int) -> tuple[str, ...]:
    """Position names clockwise from the button."""
    if count == 2:
        return ("BTN", "BB")
    base = ["BTN", "SB", "BB"]
    others = count - 3
    if others <= 0:
        return tuple(base[:count])
    late = ["LJ", "HJ", "CO"]
    if others == 3:
        late = ["UTG", "HJ", "CO"]
    elif others < 3:
        late = late[3 - others :]
    else:
        early = ["UTG"] + [f"UTG+{i}" for i in range(1, others - 3)]
        late = early + late
    return tuple(base + late)


@dataclass
class _Seat:
    name: str
    seat: int
    stack: float
    away: bool
    left: float = 0.0
    street: float = 0.0
    invested: float = 0.0
    posted: float = 0.0
    received: float = 0.0
    folded: bool = False
    acted: bool = False
    hole: tuple[int, int] | None = None
    shown: bool = False
    dealt: bool = False

    def put(self, amount: float, live: bool = True) -> None:
        """Move chips from the stack into the pot, checking the stack is not exceeded."""
        if amount > self.left + TOLERANCE:
            raise ParseError(f"{self.name} puts in more than their stack")
        self.left -= amount
        self.invested += amount
        if live:
            self.street += amount


@dataclass
class _State:
    seats: dict[str, _Seat] = field(default_factory=dict)
    actions: list[tuple[int, str, str, float, float, float, bool, bool]] = field(
        default_factory=list
    )
    street: int = 0
    pot: float = 0.0

    def owner(self, line: str, separator: str) -> tuple[_Seat, str] | None:
        """The player whose name starts the line (the longest if several do)."""
        found = [s for s in self.seats.values() if line.startswith(s.name + separator)]
        if not found:
            return None
        seat = max(found, key=lambda s: len(s.name))
        return seat, line[len(seat.name) + len(separator) :]


def _hole(text: str) -> tuple[int, int] | None:
    cards = parse_cards(text)
    return (cards[0], cards[1]) if len(cards) == 2 else None


def _post(state: _State, seat: _Seat, text: str, blinds: tuple[float, float]) -> None:
    match = re.search(_NUMBER, text)
    if match is None:
        raise ParseError(f"unreadable post: {text}")
    amount = _number(match.group(1))
    seat.acted = True
    if "ante" in text:
        seat.put(amount, live=False)
    elif "small & big" in text:
        seat.put(amount - blinds[1], live=False)
        seat.put(blinds[1])
    else:
        seat.put(amount)
    seat.posted += amount
    state.pot += amount


def _act(state: _State, seat: _Seat, text: str) -> None:
    all_in = text.endswith(" and is all-in")
    text = text.removesuffix(" and is all-in").strip()
    verb, _, rest = text.partition(" ")
    highest = max(s.street for s in state.seats.values())
    to_call = highest - seat.street
    # Raising needs chips beyond the call and an opponent who can still put more in.
    can_raise = seat.left > to_call + TOLERANCE and any(
        o is not seat and not o.folded and (o.acted or not o.away) and o.left > TOLERANCE
        for o in state.seats.values()
    )
    amount = 0.0
    numbers = [_number(m) for m in re.findall(_NUMBER, rest.split("[")[0])]
    if verb == "folds":
        name = "fold"
        seat.folded = True
        cards = _CARDS.search(rest)
        if cards:
            seat.hole = _hole(cards.group(1))
    elif verb == "checks":
        name = "check"
        if to_call > TOLERANCE:
            raise ParseError(f"{seat.name} checks facing a bet")
    elif verb == "calls" and numbers:
        name, amount = "call", numbers[0]
    elif verb == "bets" and numbers:
        name, amount = "bet", numbers[0]
    elif verb == "raises" and len(numbers) >= 2:
        name, amount = "raise", numbers[1] - seat.street
    else:
        raise ParseError(f"unknown action: {seat.name}: {text}")
    state.actions.append(
        (state.street, seat.name, name, amount, max(to_call, 0.0), state.pot, can_raise, all_in)
    )
    seat.acted = True
    seat.put(amount)
    state.pot += amount


def parse_hand(
    text: str, source_file: str = "", *, anonymise: bool = True, salt: str = "pokerlab"
) -> ParsedHand:
    """Parse one hand."""
    lines = [line.rstrip() for line in text.strip().splitlines() if line.strip()]
    if not lines:
        raise ParseError("empty hand")
    header = _HEADER.match(lines[0].lstrip("﻿"))
    if header is None:
        raise ParseError(f"not a PokerStars hand header: {lines[0][:80]}")
    hand_id, description, when = header.groups()
    if "Hold'em" not in description or "Limit" not in description:
        raise ParseError("only Hold'em hands are supported")
    if "No Limit" not in description and "Pot Limit" not in description:
        raise ParseError("only no-limit and pot-limit hands are supported")
    blinds_found = _BLINDS.search(description)
    if blinds_found is None:
        raise ParseError("the header does not state the blinds")
    blinds = (_number(blinds_found.group(1)), _number(blinds_found.group(2)))
    table = _TABLE.match(lines[1]) if len(lines) > 1 else None
    if table is None:
        raise ParseError(f"hand {hand_id}: no table line")
    state = _State()
    board: tuple[int, ...] = ()
    total: tuple[float, float] | None = None
    uncalled = 0.0
    section = "play"
    for line in lines[2:]:
        if line.startswith("*** "):
            name = line.split("***")[1].strip()
            if name in STREET_NAMES:
                state.street = STREET_NAMES[name]
                for s in state.seats.values():
                    s.street = 0.0
                board = tuple(c for group in _CARDS.findall(line) for c in parse_cards(group))
            elif name == "SUMMARY":
                section = "summary"
            elif name not in ("HOLE CARDS", "SHOW DOWN"):
                raise ParseError(f"hand {hand_id}: unsupported section {name!r}")
            continue
        if section == "summary":
            found = _TOTAL.match(line)
            if found:
                total = (_number(found.group(1)), _number(found.group(2)))
            elif line.startswith("Seat "):
                number = int(line[5 : line.index(":")])
                seen = re.search(r"(?:showed|mucked) \[([^\]]+)\]", line)
                if seen:
                    for s in state.seats.values():
                        if s.seat == number:
                            s.hole = _hole(seen.group(1))
                            # Mucked cards are in the file but the table never saw them.
                            s.shown = s.shown or "showed [" in line
            continue
        seat_line = _SEAT.match(line)
        if seat_line and not state.actions and state.pot == 0:
            place, who, chips, rest = seat_line.groups()
            state.seats[who] = _Seat(who, int(place), _number(chips), "sitting out" in rest)
            state.seats[who].left = _number(chips)
            continue
        if line.startswith("Dealt to "):
            owner = state.owner(line[len("Dealt to ") :], " ")
            cards = _CARDS.search(line)
            if owner and cards:
                owner[0].hole = _hole(cards.group(1))
                owner[0].dealt = True
            continue
        returned = _UNCALLED.match(line)
        if returned:
            amount = _number(returned.group(1))
            who = returned.group(2)
            if who not in state.seats:
                raise ParseError(f"hand {hand_id}: uncalled bet returned to a stranger")
            state.seats[who].received += amount
            uncalled += amount
            continue
        collected = _COLLECTED.match(line)
        if collected and collected.group(1) in state.seats:
            state.seats[collected.group(1)].received += _number(collected.group(2))
            continue
        spoken = state.owner(line, ": ")
        if spoken:
            seat, said = spoken
            if said.startswith("posts"):
                _post(state, seat, said, blinds)
            elif said.startswith("shows"):
                cards = _CARDS.search(said)
                if cards:
                    seat.shown = True
                    seat.hole = _hole(cards.group(1)) or seat.hole
            elif said.startswith(("mucks hand", "doesn't show")):
                pass
            elif said.split(" ")[0] in ("folds", "checks", "calls", "bets", "raises"):
                _act(state, seat, said)
            elif not _CHATTER.search(said):
                raise ParseError(f"hand {hand_id}: unknown line {line!r}")
            continue
        if not _CHATTER.search(line):
            raise ParseError(f"hand {hand_id}: unknown line {line!r}")
    if total is None:
        raise ParseError(f"hand {hand_id}: the summary has no total pot")
    playing = [s for s in state.seats.values() if s.acted or not s.away]
    if len(playing) < 2:
        raise ParseError(f"hand {hand_id}: fewer than two players")
    put_in = sum(s.invested for s in playing)
    if abs(put_in - uncalled - total[0]) > TOLERANCE:
        raise ParseError(
            f"hand {hand_id}: chips put in ({put_in - uncalled:.2f}) differ from the total "
            f"pot ({total[0]:.2f})"
        )
    nets = {s.name: s.received - s.invested for s in playing}
    if abs(sum(nets.values()) + total[1]) > TOLERANCE:
        raise ParseError(f"hand {hand_id}: net results do not sum to minus the rake")
    button = int(table.group(2))
    ordered = sorted(playing, key=lambda s: s.seat)
    # Start at the button; if its seat is empty, at the last player before it.
    start = max((i for i, s in enumerate(ordered) if s.seat <= button), default=len(ordered) - 1)
    ordered = ordered[start:] + ordered[:start]
    names = positions(len(ordered))
    shown_name = {s.name: pseudonym(s.name, salt) if anonymise else s.name for s in ordered}
    players = tuple(
        ParsedPlayer(
            shown_name[s.name],
            s.seat,
            names[i],
            s.stack,
            s.posted,
            s.hole,
            s.shown,
            round(nets[s.name], 6),
            s.dealt,
        )
        for i, s in enumerate(ordered)
    )
    index = {s.name: i for i, s in enumerate(ordered)}
    actions = tuple(
        ParsedAction(n, street, index[who], verb, amount, to_call, pot, can_raise, all_in)
        for n, (street, who, verb, amount, to_call, pot, can_raise, all_in) in enumerate(
            state.actions
        )
    )
    return ParsedHand(
        hand_id,
        datetime.strptime(when, "%Y/%m/%d %H:%M:%S"),
        "tournament" if "Tournament" in description else "cash",
        f"{blinds[0]:g}/{blinds[1]:g}",
        blinds[0],
        blinds[1],
        table.group(1),
        button,
        players,
        actions,
        board,
        total[0],
        total[1],
        source_file,
    )


def split_hands(text: str) -> Iterator[str]:
    """The individual hands of a history file."""
    block: list[str] = []
    for line in text.lstrip("﻿").splitlines():
        if line.startswith("PokerStars ") and _HEADER.match(line) and block:
            yield "\n".join(block)
            block = []
        block.append(line)
    if any(line.strip() for line in block):
        yield "\n".join(block)


@dataclass(frozen=True)
class ParseResult:
    """The hands that passed every check, and one message per hand that did not."""

    hands: tuple[ParsedHand, ...]
    errors: tuple[str, ...]


def parse_text(
    text: str, source_file: str = "", *, anonymise: bool = True, salt: str = "pokerlab"
) -> ParseResult:
    """Parse a whole file; hands that fail are reported, not guessed."""
    hands = []
    errors = []
    for block in split_hands(text):
        try:
            hands.append(parse_hand(block, source_file, anonymise=anonymise, salt=salt))
        except ValueError as error:
            errors.append(str(error))
    return ParseResult(tuple(hands), tuple(errors))

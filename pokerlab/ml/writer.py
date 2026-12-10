"""Writing simulated heads-up hands as PokerStars-style text, for sample data and import
tests. Names are invented and the table is labelled as a simulation.

Amounts are rounded to cents, with calls recomputed from the rounded bets so that the
written hand adds up exactly.
"""

from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from typing import Final

from pokerlab.core.notation import format_card
from pokerlab.opponent.records import HandRecord

TABLE: Final = "PokerLab Simulation"
START: Final = datetime(2026, 1, 1, 12, 0, 0)


def _money(cents: int) -> str:
    return f"${cents / 100:,.2f}"


def _cards(cards: Sequence[int]) -> str:
    return " ".join(format_card(c) for c in cards)


def write_hand(record: HandRecord, names: Mapping[int, str], number: int) -> str:
    """One hand with blinds $0.50/$1.00; ``number`` is its hand id and sets its time."""
    seats = [names[p] for p in record.players]
    when = (START + timedelta(seconds=30 * number)).strftime("%Y/%m/%d %H:%M:%S")
    stack = round(100 * record.stack)
    lines = [
        f"PokerStars Hand #{number}:  Hold'em No Limit ($0.50/$1.00 USD) - {when} ET",
        f"Table '{TABLE}' 2-max Seat #1 is the button",
        *(f"Seat {i + 1}: {name} ({_money(stack)} in chips)" for i, name in enumerate(seats)),
        f"{seats[0]}: posts small blind $0.50",
        f"{seats[1]}: posts big blind $1.00",
        "*** HOLE CARDS ***",
        f"Dealt to {seats[0]} [{_cards(record.hole[0])}]",
    ]
    left = [stack - 50, stack - 100]
    street_put = [50, 100]
    invested = [50, 100]
    street = 0
    folded: int | None = None

    def deal(upto: int) -> None:
        nonlocal street
        while street < upto:
            street += 1
            shown = record.board[: (0, 3, 4, 5)[street]]
            name = ("FLOP", "TURN", "RIVER")[street - 1]
            if street == 1:
                lines.append(f"*** {name} *** [{_cards(shown)}]")
            else:
                lines.append(f"*** {name} *** [{_cards(shown[:-1])}] [{_cards(shown[-1:])}]")
            street_put[:] = [0, 0]

    for action in record.actions:
        deal(action.street)
        s = action.seat
        owed = max(street_put) - street_put[s]
        all_in = False
        if action.action == "fold":
            text, amount, folded = "folds", 0, s
        elif action.action == "check":
            text, amount = "checks", 0
        elif action.action == "call":
            amount = min(owed, left[s])
            all_in = amount == left[s]
            text = f"calls {_money(amount)}"
        else:
            amount = min(round(100 * action.amount), left[s])
            all_in = amount == left[s]
            if action.action == "bet":
                text = f"bets {_money(amount)}"
            else:
                total = street_put[s] + amount
                text = f"raises {_money(total - max(street_put))} to {_money(total)}"
        left[s] -= amount
        street_put[s] += amount
        invested[s] += amount
        lines.append(f"{seats[s]}: {text}{' and is all-in' if all_in else ''}")
    if folded is None:
        deal((0, 0, 0, 1, 2, 3)[len(record.board)])
    excess = abs(invested[0] - invested[1])
    leader = int(invested[1] > invested[0])
    if excess:
        lines.append(f"Uncalled bet ({_money(excess)}) returned to {seats[leader]}")
    pot = 2 * min(invested)
    if folded is not None:
        lines.append(f"{seats[1 - folded]} collected {_money(pot)} from pot")
    else:
        lines.append("*** SHOW DOWN ***")
        for s in (0, 1):
            lines.append(f"{seats[s]}: shows [{_cards(record.hole[s])}]")
        if record.net[0] == 0:
            for s in (0, 1):
                lines.append(f"{seats[s]} collected {_money(pot // 2)} from pot")
        else:
            lines.append(f"{seats[int(record.net[1] > 0)]} collected {_money(pot)} from pot")
    lines += ["*** SUMMARY ***", f"Total pot {_money(pot)} | Rake $0.00"]
    if record.board:
        lines.append(f"Board [{_cards(record.board)}]")
    return "\n".join(lines) + "\n"


def write_hands(records: Sequence[HandRecord], names: Mapping[int, str], first: int = 1) -> str:
    """Several simulated hands as one PokerStars-style text, numbered from ``first``."""
    return "\n\n".join(write_hand(r, names, first + i) for i, r in enumerate(records))

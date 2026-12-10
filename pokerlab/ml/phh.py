"""Hand histories in the PHH format (https://phh.readthedocs.io), as PokerStars-style text.

The PHH dataset (github.com/uoftcprg/phh-dataset, MIT licence) stores each hand as a TOML
file. Converting to the PokerStars layout lets :mod:`pokerlab.ml.parser` read it with its
own consistency checks (chips put in equal the pot; net results sum to minus the rake), so
an error in the conversion is caught as a parse error.

Supported: no-limit hold'em (variant ``NT``) with three or more players, no antes or
straddles. PHH convention: player 1 posts the small blind, player 2 the big blind, and the
last player has the button. Actions: ``d dh`` (hole cards, not written: only cards shown at
showdown are public), ``d db`` (board), ``f`` (fold), ``cc`` (check or call), ``cbr T``
(bet or raise to T on this street), ``sm [cards]`` (show, or muck without cards).

PHH files carry no time. Hands are given increasing times, one minute apart, in the order
of the paths passed in, so a chronological split follows that order.
"""

import tomllib
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Final

from pokerlab.core.notation import format_card, parse_cards

START: Final = datetime(2019, 1, 1)
"""Time of the first converted hand (synthetic)."""


class PhhError(ValueError):
    """A PHH hand that cannot be converted."""

    pass


def _amount(value: float) -> str:
    return f"{int(value)}" if float(value).is_integer() else f"{value:.2f}"


def _cards(text: str) -> str:
    return " ".join(format_card(c) for c in parse_cards(text))


def to_pokerstars(record: dict[str, Any], number: int, table: str) -> str:
    """One PHH hand as PokerStars text, with hand id ``number``."""
    if record.get("variant") != "NT":
        raise PhhError(f"only no-limit hold'em is supported, not {record.get('variant')!r}")
    names = [str(n) for n in record["players"]]
    count = len(names)
    start = [float(s) for s in record["starting_stacks"]]
    finish = [float(s) for s in record["finishing_stacks"]]
    blinds = [float(b) for b in record["blinds_or_straddles"]]
    if count < 3 or any(record.get("antes", [0] * count)) or any(blinds[2:]):
        raise PhhError("need three or more players, no antes and no straddles")
    when = START + timedelta(minutes=number)
    lines = [
        f"PokerStars Hand #{number}:  Hold'em No Limit "
        f"({_amount(blinds[0])}/{_amount(blinds[1])}) - {when:%Y/%m/%d %H:%M:%S} ET",
        f"Table '{table}' {count}-max Seat #{count} is the button",
    ]
    lines += [f"Seat {i + 1}: {names[i]} ({_amount(start[i])} in chips)" for i in range(count)]
    lines += [
        f"{names[0]}: posts small blind {_amount(blinds[0])}",
        f"{names[1]}: posts big blind {_amount(blinds[1])}",
        "*** HOLE CARDS ***",
    ]
    street_put = [blinds[0], blinds[1]] + [0.0] * (count - 2)
    invested = list(street_put)
    left = [s - p for s, p in zip(start, street_put, strict=True)]
    board: list[str] = []
    showdown = False
    for action in record["actions"]:
        parts = str(action).split()
        if parts[0] == "d":
            if parts[1] == "db":
                cards = _cards(parts[2]).split()
                shown = " ".join(board)
                board += cards
                street = {3: "FLOP", 4: "TURN", 5: "RIVER"}[len(board)]
                lines.append(
                    f"*** FLOP *** [{' '.join(board)}]"
                    if street == "FLOP"
                    else f"*** {street} *** [{shown}] [{' '.join(cards)}]"
                )
                street_put = [0.0] * count
            elif parts[1] != "dh":
                raise PhhError(f"unknown dealing action {action!r}")
            continue
        seat = int(parts[0][1:]) - 1
        name, verb = names[seat], parts[1]
        highest = max(street_put)
        if verb == "f":
            text = "folds"
        elif verb == "cc":
            owed = min(highest - street_put[seat], left[seat])
            text = "checks" if owed == 0 else f"calls {_amount(owed)}"
            street_put[seat] += owed
            invested[seat] += owed
            left[seat] -= owed
            if owed and left[seat] == 0:
                text += " and is all-in"
        elif verb == "cbr":
            target = float(parts[2])
            added = target - street_put[seat]
            if added <= 0 or added > left[seat] + 1e-9:
                raise PhhError(f"impossible bet {action!r}")
            text = (
                f"bets {_amount(added)}"
                if highest == 0
                else f"raises {_amount(target - highest)} to {_amount(target)}"
            )
            street_put[seat] = target
            invested[seat] += added
            left[seat] -= added
            if left[seat] <= 1e-9:
                text += " and is all-in"
        elif verb == "sm":
            if not showdown:
                lines.append("*** SHOW DOWN ***")
                showdown = True
            text = f"shows [{_cards(parts[2])}]" if len(parts) > 2 else "mucks hand"
        else:
            raise PhhError(f"unknown action {action!r}")
        lines.append(f"{name}: {text}")
    top = max(range(count), key=lambda i: invested[i])
    others = max(invested[i] for i in range(count) if i != top)
    uncalled = invested[top] - others
    if uncalled > 0:
        lines.append(f"Uncalled bet ({_amount(uncalled)}) returned to {names[top]}")
    received = [finish[i] - start[i] + invested[i] for i in range(count)]
    received[top] -= uncalled
    pot = sum(invested) - uncalled
    if abs(sum(received) - pot) > 1e-6 or min(received) < -1e-6:
        raise PhhError("finishing stacks do not match the chips put in")
    lines += [
        f"{names[i]} collected {_amount(r)} from pot" for i, r in enumerate(received) if r > 0
    ]
    lines += ["*** SUMMARY ***", f"Total pot {_amount(pot)} | Rake 0"]
    if board:
        lines.append(f"Board [{' '.join(board)}]")
    return "\n".join(lines) + "\n"


def ordered(paths: Sequence[Path]) -> list[Path]:
    """Folders in natural order (``30`` before ``100``, ``100`` before ``100b``), then hand
    numbers within a folder."""

    def key(path: Path) -> tuple[int, str, int, str]:
        folder = path.parent.name
        digits = "".join(c for c in folder if c.isdigit())
        stem = path.stem
        return (
            int(digits) if digits else -1,
            folder,
            int(stem) if stem.isdigit() else -1,
            stem,
        )

    return sorted(paths, key=key)


def convert(paths: Sequence[Path]) -> tuple[str, list[str]]:
    """PokerStars text for the given PHH files in :func:`ordered` order, and one message per
    file that could not be converted."""
    blocks: list[str] = []
    errors: list[str] = []
    for number, path in enumerate(ordered(paths), start=1):
        try:
            record = tomllib.loads(path.read_text(encoding="utf-8"))
            blocks.append(to_pokerstars(record, number, path.parent.name))
        except (PhhError, KeyError, ValueError, tomllib.TOMLDecodeError) as error:
            errors.append(f"{path.parent.name}/{path.name}: {error}")
    return "\n\n".join(blocks), errors

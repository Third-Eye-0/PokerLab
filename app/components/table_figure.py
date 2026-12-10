"""A poker table drawn with Plotly: seats, stacks, positions, cards, board and pot."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import plotly.graph_objects as go

from pokerlab.services import cards_service


@dataclass(frozen=True)
class Seat:
    """A seat to draw: player name, position, stack, cards, a note, and whether still in the
    hand."""

    name: str
    position: str = ""
    stack: float | None = None
    cards: str = ""
    note: str = ""
    active: bool = True


def _pretty(text: str) -> str:
    try:
        return " ".join(c[0] + cards_service.SYMBOLS[c[1]] for c in cards_service.split(text))
    except ValueError:
        return text


def figure(seats: Sequence[Seat], board: str, pot: float | None, unit: str = "") -> go.Figure:
    """The first seat sits at the bottom; the others follow clockwise."""
    table = go.Figure()
    table.add_shape(
        type="circle", x0=-1, x1=1, y0=-0.62, y1=0.62, fillcolor="#1B6B45", line={"width": 6}
    )
    centre = _pretty(board) or "no board"
    if pot is not None:
        centre += f"<br>pot {pot:g} {unit}".rstrip()
    table.add_annotation(
        x=0, y=0, text=centre, showarrow=False, font={"size": 18, "color": "#FFFFFF"}
    )
    for number, seat in enumerate(seats):
        angle = -math.pi / 2 - 2 * math.pi * number / max(len(seats), 2)
        lines = [f"<b>{seat.name}</b> {seat.position}".strip()]
        if seat.stack is not None:
            lines.append(f"{seat.stack:g} {unit}".rstrip())
        lines.append(_pretty(seat.cards) if seat.cards else "cards unknown")
        if seat.note:
            lines.append(seat.note)
        table.add_annotation(
            x=1.15 * math.cos(angle),
            y=0.84 * math.sin(angle),
            text="<br>".join(lines),
            showarrow=False,
            bgcolor="#FFFFFF" if seat.active else "#DDDDDD",
            bordercolor="#0072B2",
            borderwidth=2 if seat.active else 1,
            font={"color": "#1A1A1A"},
        )
    table.update_xaxes(visible=False, range=[-1.6, 1.6])
    table.update_yaxes(visible=False, range=[-1.15, 1.15])
    table.update_layout(height=380, margin={"l": 10, "r": 10, "t": 10, "b": 10})
    return table

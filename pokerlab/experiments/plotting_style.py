"""Shared Plotly style for app charts and report figures.

The categorical palette is the Okabe-Ito colour-blind-safe set (Okabe and Ito, 2008,
"Color Universal Design"), reordered so that the project accent comes first. Yellow is
omitted because it is illegible on a white background.
"""

from typing import Final

import plotly.graph_objects as go
import plotly.io as pio

TEMPLATE_NAME: Final = "pokerlab"
ACCENT: Final = "#0072B2"
COLORWAY: Final[tuple[str, ...]] = (
    ACCENT,
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
    "#000000",
)

_INK: Final = "#1A1A1A"
_GRID: Final = "#E5E5E5"
_PAPER: Final = "#FFFFFF"


def build_template() -> go.layout.Template:
    """Return a new PokerLab Plotly template (font sizes in px, margins in px)."""
    axis = {
        "showline": True,
        "linecolor": _INK,
        "linewidth": 1,
        "ticks": "outside",
        "gridcolor": _GRID,
        "zeroline": False,
        "automargin": True,
        "exponentformat": "power",
    }
    template = go.layout.Template()
    template.layout = go.Layout(
        colorway=list(COLORWAY),
        font={"family": "Helvetica, Arial, sans-serif", "size": 14, "color": _INK},
        paper_bgcolor=_PAPER,
        plot_bgcolor=_PAPER,
        xaxis=axis,
        yaxis=axis,
        legend={"bgcolor": "rgba(0,0,0,0)", "borderwidth": 0},
        margin={"l": 70, "r": 20, "t": 50, "b": 60},
        colorscale={"sequential": "Viridis", "diverging": "RdBu"},
    )
    template.data.scatter = [go.Scatter(line={"width": 2}, marker={"size": 7})]
    return template


def register_template(*, make_default: bool = True) -> str:
    """Register the template with Plotly and optionally make it the process default.

    Idempotent. Returns the template name for use as ``template=`` in figures.
    """
    pio.templates[TEMPLATE_NAME] = build_template()
    if make_default:
        pio.templates.default = TEMPLATE_NAME
    return TEMPLATE_NAME

"""The 13 x 13 range grid: heat map and click-to-edit buttons."""

from collections.abc import Sequence

import plotly.graph_objects as go
import streamlit as st

from pokerlab.services import range_service

Grid = Sequence[Sequence[float]]
Labels = Sequence[Sequence[str]]


def figure(
    values: Grid,
    labels: Labels,
    title: str,
    *,
    unit: str = "",
    maximum: float | None = None,
    blocked: Grid | None = None,
    height: int = 520,
) -> go.Figure:
    """A heat map with the ace first. ``blocked`` marks cells that lose combos to dead
    cards with a cross."""
    ranks = list(range_service.GRID_RANKS)
    heat = go.Figure(
        go.Heatmap(
            z=[list(row) for row in values],
            x=ranks,
            y=ranks,
            text=[list(row) for row in labels],
            texttemplate="%{text}",
            textfont={"size": 10},
            colorscale="Viridis",
            zmin=0,
            zmax=maximum,
            colorbar={"title": unit},
        )
    )
    if blocked is not None:
        hit = [(c, r) for r in range(13) for c in range(13) if blocked[r][c] > 0]
        heat.add_trace(
            go.Scatter(
                x=[ranks[c] for c, _ in hit],
                y=[ranks[r] for _, r in hit],
                mode="markers",
                marker={"symbol": "x-thin", "size": 18, "line": {"width": 2, "color": "#D55E00"}},
                name="loses combos to dead cards",
                text=[f"{100 * blocked[r][c]:.0f}% removed" for c, r in hit],
                hoverinfo="text",
            )
        )
        heat.update_layout(showlegend=True, legend={"orientation": "h", "y": -0.1})
    heat.update_xaxes(type="category")
    heat.update_yaxes(type="category", autorange="reversed")
    heat.update_layout(title=title, height=height)
    return heat


def _click(key: str, row: int, column: int) -> None:
    try:
        st.session_state[key] = range_service.toggle_cell(
            st.session_state.get(key, ""), row, column, st.session_state.get(f"{key}_weight", 1.0)
        )
    except ValueError as error:
        st.session_state[f"{key}_error"] = str(error)


def editor(key: str) -> None:
    """Buttons that add or remove a hand class in the range expression stored under
    ``key``."""
    st.slider("Weight given by a click", 0.05, 1.0, 1.0, 0.05, key=f"{key}_weight")
    try:
        shown = range_service.grid(st.session_state.get(key, ""))
    except ValueError as error:
        st.error(str(error))
        return
    for r in range(13):
        columns = st.columns(13, gap="small")
        for c in range(13):
            columns[c].button(
                shown.labels[r][c],
                key=f"{key}_cell_{r}_{c}",
                type="primary" if shown.weight[r][c] > 0 else "secondary",
                on_click=_click,
                args=(key, r, c),
            )
    message = st.session_state.pop(f"{key}_error", None)
    if message:
        st.error(message)

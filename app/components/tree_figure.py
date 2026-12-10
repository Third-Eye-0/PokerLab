"""The first moves of a solved game tree as a diagram."""

from collections.abc import Sequence

import plotly.graph_objects as go

from pokerlab.services import decision_service

_SEPARATOR = " > "


def figure(rows: Sequence[decision_service.TreeRow]) -> go.Figure:
    """Depth runs left to right. Hero's chosen edges are drawn thick; hover over a node
    for its value, and for the probability of an opponent's action."""
    children: dict[str, list[str]] = {"": []}
    for row in rows:
        parent = row.path.rpartition(_SEPARATOR)[0]
        children.setdefault(parent, []).append(row.path)
        children.setdefault(row.path, [])
    height: dict[str, float] = {}
    leaves = 0

    def place(path: str) -> float:
        nonlocal leaves
        if not children[path]:
            height[path] = float(leaves)
            leaves += 1
        else:
            found = [place(child) for child in children[path]]
            height[path] = sum(found) / len(found)
        return height[path]

    place("")

    def depth(path: str) -> int:
        return len(path.split(_SEPARATOR)) if path else 0

    tree = go.Figure()
    for row in rows:
        parent = row.path.rpartition(_SEPARATOR)[0]
        chosen = row.mover == "hero" and row.chosen
        tree.add_trace(
            go.Scatter(
                x=[depth(parent), depth(row.path)],
                y=[height[parent], height[row.path]],
                mode="lines",
                line={"width": 4 if chosen else 1, "color": "#0072B2" if chosen else "#999999"},
                hoverinfo="skip",
                showlegend=False,
            )
        )
    details = []
    labels = []
    for row in rows:
        label = row.path.split(_SEPARATOR)[-1]
        odds = "" if row.probability is None else f", probability {row.probability:.2f}"
        labels.append(label)
        details.append(f"{row.path}: value {row.value:.2f}{odds} ({row.mover} moves)")
    tree.add_trace(
        go.Scatter(
            x=[depth(r.path) for r in rows],
            y=[height[r.path] for r in rows],
            mode="markers+text",
            text=labels,
            textposition="top center",
            hovertext=details,
            hoverinfo="text",
            showlegend=False,
        )
    )
    tree.add_trace(
        go.Scatter(x=[0], y=[height[""]], mode="markers", marker={"size": 12}, showlegend=False)
    )
    tree.update_xaxes(visible=False)
    tree.update_yaxes(visible=False, range=[max(leaves, 1) - 0.5, -0.9])
    tree.update_layout(title="Game tree (first moves)", height=max(320, 22 * leaves))
    return tree

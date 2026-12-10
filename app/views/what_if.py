"""What-if: every assumption of a single decision on a slider."""

import plotly.graph_objects as go
import streamlit as st

from app.components import math_panel, state
from pokerlab.services import decision_service, scenario_service

PAGE = "whatif"
UTILITIES = ("risk neutral", "log", "CRRA")
DEFAULTS: dict[str, object] = {
    "w_pot": 100.0,
    "w_bet": 40.0,
    "w_raise": 120.0,
    "w_bluff": 0.25,
    "w_value": 0.0,
    "w_fold": 0.35,
    "w_called": 0.2,
    "w_utility": "risk neutral",
    "w_bank": 1000.0,
    "w_gamma": 2.0,
}
CHOICES: dict[str, tuple[object, ...]] = {"w_utility": UTILITIES}

COLOURS = {"fold": 0, "call": 1, "raise": 2}
SCALE = [
    [low + step / 3, colour]
    for low, colour in ((0.0, "#E5E5E5"), (1 / 3, "#0072B2"), (2 / 3, "#D55E00"))
    for step in (0.0, 1.0)
]


@st.cache_data(show_spinner=False)
def compute(
    scenario: decision_service.Scenario, gamma: float | None, bankroll: float
) -> decision_service.WhatIf:
    """The what-if analysis of a scenario (cached)."""
    return decision_service.what_if(scenario, gamma, bankroll)


def tornado_chart(bars: tuple[decision_service.Sensitivity, ...], title: str, key: str) -> None:
    """Horizontal bars of how the EV changes over each input's range."""
    ordered = list(reversed([b for b in bars if b.swing > 0]))
    figure = go.Figure()
    for label, end in (("input low", "at_low"), ("input high", "at_high")):
        figure.add_trace(
            go.Bar(
                y=[b.name for b in ordered],
                x=[getattr(b, end) for b in ordered],
                name=label,
                orientation="h",
            )
        )
    figure.update_layout(title=title, barmode="group")
    figure.update_xaxes(title="EV (chips)")
    st.plotly_chart(figure, theme=None, key=key)


def show(result: decision_service.WhatIf) -> None:
    """Best action, EVs, sensitivity charts and the best-action map."""
    scenario = result.evaluation.scenario
    summary, charts, math_tab = st.tabs(["Summary", "Charts", "Show the math"])
    with summary:
        if result.risk_neutral_best != result.evaluation.best:
            st.warning(
                f"Utility changes the decision: expected value prefers "
                f"{result.risk_neutral_best}, the chosen utility prefers {result.evaluation.best}."
            )
        columns = st.columns(3)
        columns[0].metric("Best action", result.evaluation.best)
        columns[1].metric("Break-even equity", f"{100 * result.required_equity:.2f}%")
        columns[2].metric("Folds needed to raise", f"{100 * result.fold_needed:.2f}%")
        rows = result.evaluation.actions
        st.dataframe(
            {
                "Action": [a.action for a in rows],
                "EV (chips)": [a.ev for a in rows],
                "SD (chips)": [a.sd for a in rows],
                "ES 5% (chips)": [a.shortfall for a in rows],
                "P(lose chips)": [a.loss_probability for a in rows],
                "Certainty equivalent": [a.certainty_equivalent for a in rows],
            },
            hide_index=True,
            width="stretch",
        )
    with charts:
        tornado_chart(result.call_bars, "EV of calling", "call_tornado")
        tornado_chart(result.raise_bars, "EV of raising", "raise_tornado")
        figure = go.Figure(
            go.Heatmap(
                x=list(result.bluff_grid),
                y=list(result.fold_grid),
                z=[[COLOURS[a] for a in row] for row in result.best_map],
                zmin=0,
                zmax=2,
                colorscale=SCALE,
                colorbar={"tickvals": [0.33, 1, 1.67], "ticktext": list(COLOURS)},
            )
        )
        figure.add_trace(
            go.Scatter(
                x=[b for b, _ in result.boundary],
                y=[f for _, f in result.boundary],
                mode="lines",
                name="EV(call) = EV(raise)",
                line={"color": "#000000", "dash": "dash"},
            )
        )
        figure.add_trace(
            go.Scatter(x=[scenario.bluff], y=[scenario.fold], mode="markers", name="current")
        )
        figure.update_layout(title="Best action", legend={"orientation": "h", "y": -0.2})
        figure.update_xaxes(title="bluff frequency", range=[0, 1])
        figure.update_yaxes(title="fold frequency", range=[0, 1])
        st.plotly_chart(figure, theme=None, key="indifference")
    with math_tab:
        call = next(a for a in result.evaluation.actions if a.action == "call")
        equity = scenario.bluff + (1 - scenario.bluff) * scenario.equity_vs_value
        math_panel.show(
            "Closed-form expected values of the three actions; the map re-ranks them on a "
            "grid of bluff and fold frequencies.",
            [
                r"\mathrm{EV(call)} = e\,(P+2B) - B,\quad e = b + (1-b)\,e_v",
                r"\mathrm{EV(raise)} = f\,(P+B) + (1-f)\,\big(e_c\,(P+2R) - R\big)",
                r"\frac{\partial\,\mathrm{EV(call)}}{\partial e} = P+2B",
                r"u_\gamma(W)=\frac{W^{1-\gamma}-1}{1-\gamma},\quad "
                r"\mathrm{CE}=u_\gamma^{-1}\big(\mathbb E[u_\gamma(W)]\big)",
            ],
            [
                rf"P={scenario.pot_before_bet:g},\ B={scenario.bet:g},\ R={scenario.raise_to:g},"
                rf"\ b={scenario.bluff:.2f},\ e_v={scenario.equity_vs_value:.2f},"
                rf"\ f={scenario.fold:.2f},\ e_c={scenario.called_equity:.2f}",
                rf"\mathrm{{EV(call)}}={equity:.4f}"
                rf"\times{scenario.pot_before_bet + 2 * scenario.bet:g}"
                rf"-{scenario.bet:g}={call.ev:.2f}",
                rf"\frac{{\partial\,\mathrm{{EV(call)}}}}{{\partial e}} = {result.call_delta:g}",
            ],
        )


def settings(
    values: dict[str, object],
) -> tuple[decision_service.Scenario, float | None, float]:
    """The scenario, risk aversion and bankroll described by widget values."""

    def number(key: str) -> float:
        return float(str(values.get(key, DEFAULTS[key])))

    scenario = decision_service.Scenario(
        number("w_pot"),
        number("w_bet"),
        number("w_bluff"),
        number("w_value"),
        number("w_fold"),
        number("w_called"),
        number("w_raise"),
    )
    utility = str(values.get("w_utility", "risk neutral"))
    if utility == "risk neutral":
        return scenario, None, 0.0
    gamma = 1.0 if utility == "log" else number("w_gamma")
    return scenario, gamma, number("w_bank")


def comparison() -> None:
    """Saved scenarios side by side."""
    saved = {s.name: s.values for s in scenario_service.list_scenarios(PAGE)}
    chosen = st.multiselect("Compare saved scenarios", list(saved), key="w_compare")
    if not chosen:
        return
    rows: dict[str, list[object]] = {
        key: []
        for key in ("Scenario", "EV fold", "EV call", "EV raise", "Best", "Break-even equity (%)")
    }
    for name in chosen:
        try:
            found = compute(*settings(dict(saved[name])))
        except ValueError as error:
            st.error(f"{name}: {error}")
            continue
        values = {a.action: a.ev for a in found.evaluation.actions}
        for key, value in zip(
            rows,
            (
                name,
                values["fold"],
                values["call"],
                values["raise"],
                found.evaluation.best,
                100 * found.required_equity,
            ),
            strict=True,
        ):
            rows[key].append(value)
    st.dataframe(rows, hide_index=True, width="stretch", key="comparison")


st.title("What-if")
st.caption("The opponent bets; vary every assumption and the ranking updates.")
state.init(PAGE, DEFAULTS, CHOICES)
left, right = st.columns(2)
left.number_input("Pot before the bet", min_value=1.0, key="w_pot")
right.number_input("Opponent's bet", min_value=1.0, key="w_bet")
left.number_input("Raise to (total)", min_value=1.0, key="w_raise")
right.slider("Bluff frequency", 0.0, 1.0, step=0.01, key="w_bluff")
left.slider("Equity against value hands", 0.0, 1.0, step=0.01, key="w_value")
right.slider("Fold to raise", 0.0, 1.0, step=0.01, key="w_fold")
left.slider("Equity when the raise is called", 0.0, 1.0, step=0.01, key="w_called")
utility = right.selectbox("Utility", UTILITIES, key="w_utility")
if utility != "risk neutral":
    left.number_input("Bankroll", min_value=1.0, key="w_bank")
    if utility == "CRRA":
        right.slider("gamma", 0.0, 8.0, key="w_gamma")
state.share(list(DEFAULTS))

try:
    outcome = compute(*settings({str(k): v for k, v in st.session_state.items()}))
except ValueError as error:
    st.error(str(error))
else:
    show(outcome)
state.scenarios(PAGE, list(DEFAULTS))
comparison()

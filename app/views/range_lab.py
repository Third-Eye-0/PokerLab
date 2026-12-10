"""Range Lab: edit ranges, compare them, and update one action by action."""

import plotly.graph_objects as go
import streamlit as st

from app.components import cards, math_panel, range_grid, state
from pokerlab.services import range_service

PAGE = "range"
STREET_ACTIONS = ("-", "check", "bet", "call", "raise", "fold")
STREETS = ("Preflop", "Flop", "Turn", "River")
DEFAULTS: dict[str, object] = {
    "range_a": "QQ+, AKs, AKo",
    "range_b": "22+, A2s+, KTs+, QJs",
    "range_dead": "",
    "range_board": "Ks 8h 3d",
    "range_preset": "BTN",
    "range_percent": 15.0,
    "range_samples": 1000,
    "range_seed": 20261205,
    "r_prior": "BTN",
    "r_player": "tight-aggressive",
    "r_dead": "AhKd",
    "r_board": "Qs 7s 2d 4c 9h",
    "r_preflop": "raise",
    "r_flop": "bet",
    "r_turn": "-",
    "r_river": "-",
}
CHOICES: dict[str, tuple[object, ...]] = {
    "range_preset": tuple(range_service.POSITIONS),
    "r_player": tuple(range_service.STYLES),
    **{f"r_{s.lower()}": STREET_ACTIONS for s in STREETS},
}


@st.cache_data(show_spinner=False)
def compute(
    prior: str, actions: tuple[range_service.RangeAction, ...], player: str, dead: str
) -> list[range_service.RangeView]:
    """The range after each entered action (cached)."""
    return range_service.update_range(prior, actions, player=player, dead=dead)


@st.cache_data(show_spinner=False)
def compare(first: str, second: str, board: str, samples: int, seed: int) -> range_service.Versus:
    """Equity of range A against range B (cached)."""
    return range_service.versus(first, second, board, samples=samples, seed=seed)


def use_preset() -> None:
    """Replace range A by the chosen position preset."""
    view = range_service.presets(st.session_state["range_preset"])
    st.session_state["range_a"] = view.expression


def use_percent() -> None:
    """Replace range A by the strongest share of hands."""
    st.session_state["range_a"] = range_service.top_percent(st.session_state["range_percent"])


def heat_map(view: range_service.RangeView, key: str) -> None:
    """13 x 13 heat map of a range."""
    figure = range_grid.figure(
        [[100 * v for v in row] for row in view.probability],
        view.labels,
        view.label,
        unit="% of range",
    )
    st.plotly_chart(figure, theme=None, key=key)


def editor() -> None:
    """Range A: presets, text, dead cards and the clickable grid."""
    left, right = st.columns(2)
    left.selectbox("Position preset", range_service.POSITIONS, key="range_preset")
    left.button("Use preset", key="use_preset", on_click=use_preset)
    right.slider("Strongest share of hands (%)", 0.5, 100.0, step=0.5, key="range_percent")
    right.button("Use this share", key="use_percent", on_click=use_percent)
    st.text_area("Range A", key="range_a")
    st.text_input("Dead cards", key="range_dead")
    cards.picker("the dead cards", "range_dead", (), 20)
    try:
        shown = range_service.grid(st.session_state["range_a"], st.session_state["range_dead"])
    except ValueError as error:
        st.error(str(error))
        return
    summary, charts, math_tab = st.tabs(["Summary", "Charts", "Show the math"])
    with summary:
        one, two, three = st.columns(3)
        one.metric("Combos", f"{shown.combos:g}")
        two.metric("Removed by dead cards", f"{shown.removed:g}")
        three.metric("Share of possible hands", f"{100 * shown.share:.2f}%")
        range_grid.editor("range_a")
    with charts:
        figure = range_grid.figure(
            shown.weight,
            shown.labels,
            "Range A: weight per combo",
            maximum=1.0,
            blocked=shown.blocked,
        )
        st.plotly_chart(figure, theme=None, key="range_grid")
    with math_tab:
        math_panel.show(
            "A range is a weight on each of the 1,326 combos. Combos using a dead card are "
            "removed; the share divides by the combos still possible.",
            [
                r"|R|=\sum_{h\cap D=\emptyset} w(h),\qquad "
                r"\text{share}=\frac{|R|}{\binom{52-|D|}{2}}"
            ],
            [rf"|R|={shown.combos:g},\qquad \text{{share}}={shown.share:.4f}"],
        )


def versus() -> None:
    """Range A against range B on a board."""
    with st.form("versus"):
        st.text_area("Range B", key="range_b")
        left, middle, right = st.columns(3)
        left.text_input("Board (0, 3, 4 or 5 cards)", key="range_board")
        middle.number_input("Samples per combo if not exact", 100, 100_000, key="range_samples")
        right.number_input("Seed", min_value=0, key="range_seed")
        submitted = st.form_submit_button("Compare A with B", type="primary", key="compare")
    if not submitted:
        return
    state.share(list(DEFAULTS))
    try:
        with st.spinner("Computing..."):
            found = compare(
                st.session_state["range_a"],
                st.session_state["range_b"],
                st.session_state["range_board"],
                int(st.session_state["range_samples"]),
                int(st.session_state["range_seed"]),
            )
    except ValueError as error:
        st.error(str(error))
        return
    summary, charts, math_tab = st.tabs(["Summary", "Charts", "Show the math"])
    how = "exact" if found.exact else f"Monte Carlo, {found.samples:,} deals per combo"
    with summary:
        cards.text_row(st.session_state["range_board"], "Board")
        shown = f"{100 * found.equity:.3f}%"
        if not found.exact:
            shown += f" ± {100 * found.se:.3f}"
        st.metric("Equity of range A" + ("" if found.exact else " (estimate ± 1 SE)"), shown)
        st.caption(f"{how}; {len(found.combos)} combos of range A.")
    with charts:
        figure = go.Figure(
            go.Histogram(
                x=[100 * e for e in found.equities],
                y=[100 * w for w in found.weights],
                histfunc="sum",
                xbins={"start": 0, "end": 100.0001, "size": 5},
            )
        )
        figure.update_layout(title="Distribution of range A's equity over its combos")
        figure.update_xaxes(title="equity (%)", range=[0, 100])
        figure.update_yaxes(title="share of range A (%)")
        st.plotly_chart(figure, theme=None, key="versus_histogram")
    with math_tab:
        math_panel.show(
            how.capitalize() + ", combo by combo. A combo's probability counts the opposing "
            "combos it leaves possible.",
            [
                r"E_A=\sum_{h\in A}P(h)\,E(h,B),\qquad "
                r"P(h)\propto w_A(h)\sum_{h'\cap h=\emptyset}w_B(h')"
            ],
            [rf"E_A={found.equity:.6f}"]
            + (
                []
                if found.exact
                else [
                    rf"\mathrm{{SE}}=\sqrt{{\sum_hP(h)^2\,\mathrm{{SE}}_h^2}}"
                    rf"={found.se:.6f}"
                ]
            ),
        )


def updating() -> None:
    """Update a range action by action."""
    with st.form("range"):
        left, right = st.columns(2)
        left.text_input("Prior: position or range", key="r_prior")
        right.selectbox("Player type", range_service.STYLES, key="r_player")
        left.text_input("Cards you hold", key="r_dead")
        right.text_input("Board", key="r_board")
        columns = st.columns(4)
        for column, name in zip(columns, STREETS, strict=True):
            column.selectbox(name, STREET_ACTIONS, key=f"r_{name.lower()}")
        submitted = st.form_submit_button("Update range", type="primary", key="update")
    if submitted:
        state.share(list(DEFAULTS))
        cards_text = str(st.session_state["r_board"]).replace(" ", "")
        chosen = [st.session_state[f"r_{name.lower()}"] for name in STREETS]
        steps = tuple(
            range_service.RangeAction(action, cards_text[: 2 * length])
            for action, length in zip(chosen, (0, 3, 4, 5), strict=True)
            if action != "-"
        )
        try:
            needed = max(
                (n for a, n in zip(chosen, (0, 3, 4, 5), strict=True) if a != "-"), default=0
            )
            if len(cards_text) < 2 * needed:
                raise ValueError("the board is too short for these actions")
            views = compute(
                st.session_state["r_prior"],
                steps,
                st.session_state["r_player"],
                st.session_state["r_dead"],
            )
        except ValueError as error:
            st.error(str(error))
            return
        st.session_state["range_views"] = views
    if "range_views" not in st.session_state:
        return
    views = st.session_state["range_views"]
    summary, charts, math_tab = st.tabs(["Summary", "Charts", "Show the math"])
    with summary:
        st.dataframe(
            {
                "After": [v.label for v in views],
                "Combos": [v.live_combos for v in views],
                "Effective combos": [v.effective_combos for v in views],
            },
            hide_index=True,
        )
    with charts:
        step = 0
        if len(views) > 1:
            step = st.slider("Step", 0, len(views) - 1, len(views) - 1, key="range_step")
        heat_map(views[step], "range_step_chart")
    with math_tab:
        last = views[-1]
        math_panel.show(
            "Bayes' rule over the combos, one action at a time, with the likelihood of the "
            "chosen player type and card removal.",
            [
                r"\pi_{t+1}(h)=\frac{P(a_t\mid h,s_t)\,\pi_t(h)}"
                r"{\sum_{h'}P(a_t\mid h',s_t)\,\pi_t(h')}",
                r"P(\text{bet}\mid h)=\rho_v\,\sigma(\kappa(e(h)-\theta_v))+"
                r"\rho_b\,\big(1-\sigma(\kappa(e(h)-\theta_b))\big),\quad\theta_b\le\theta_v",
                r"N_{\text{eff}}=\exp\Big(-\sum_h\pi(h)\ln\pi(h)\Big)",
            ],
            [rf"N_{{\text{{eff}}}}\ \text{{after the last action}}={last.effective_combos:.1f}"],
        )
        st.caption("e(h) is exact equity against a uniform hand on the current board.")


st.title("Range Lab")
state.init(PAGE, DEFAULTS, CHOICES)
edit_tab, compare_tab, update_tab = st.tabs(["Edit", "Range against range", "Update by actions"])
with edit_tab:
    editor()
with compare_tab:
    versus()
with update_tab:
    updating()
state.scenarios(PAGE, list(DEFAULTS))

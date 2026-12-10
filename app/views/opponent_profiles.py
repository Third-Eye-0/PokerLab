"""Opponent Profiles: statistics with intervals, types and changepoints."""

import plotly.graph_objects as go
import streamlit as st

from app.components import math_panel, state
from pokerlab.services import hands_service, opponent_service

PAGE = "opponent"
DEFAULTS: dict[str, object] = {
    "o_seed": opponent_service.DEFAULT_SEED,
    "o_players": 16,
    "o_hands": 400,
    "o_player": 1,
}


@st.cache_data(show_spinner=False)
def compute(player: int, seed: int, players: int, hands: int) -> opponent_service.Profile:
    """A simulated player's profile (cached)."""
    return opponent_service.profile(player, seed, players, hands)


def percent(value: float) -> str:
    """A probability as a percentage with one decimal."""
    return f"{100 * value:.1f}%"


def show(result: opponent_service.Profile) -> None:
    """Statistics with credible intervals, type memberships and changepoints."""
    summary, charts, math_tab = st.tabs(["Summary", "Charts", "Show the math"])
    with summary:
        st.metric("Hands observed", f"{result.hands:,}")
        st.dataframe(
            {
                "Statistic": [s.name for s in result.stats],
                "Count": [f"{s.successes} / {s.trials}" for s in result.stats],
                "Posterior mean": [percent(s.mean) for s in result.stats],
                "90% credible interval": [
                    f"{percent(s.low)} to {percent(s.high)}" for s in result.stats
                ],
                "Population mean": [percent(s.population_mean) for s in result.stats],
            },
            hide_index=True,
            width="stretch",
        )
        st.markdown(f"Simulated bot; its generating type is **{result.true_style}**.")
        for forecast in result.forecasts:
            truth = dict(forecast.true_probabilities)
            st.markdown(f"**Next decision, {forecast.situation}**")
            st.dataframe(
                {
                    "Action": [a for a, _ in forecast.probabilities],
                    "Fitted model": [percent(p) for _, p in forecast.probabilities],
                    "True bot": [percent(truth[a]) for a, _ in forecast.probabilities],
                },
                hide_index=True,
            )
    with charts:
        means = [100 * s.mean for s in result.stats]
        figure = go.Figure(
            go.Scatter(
                x=[s.name for s in result.stats],
                y=means,
                mode="markers",
                name="posterior mean, 90% interval",
                error_y={
                    "type": "data",
                    "symmetric": False,
                    "array": [100 * s.high - m for s, m in zip(result.stats, means, strict=True)],
                    "arrayminus": [
                        m - 100 * s.low for s, m in zip(result.stats, means, strict=True)
                    ],
                },
            )
        )
        figure.update_yaxes(title="frequency (%)", range=[0, 100])
        st.plotly_chart(figure, theme=None, key="stats_chart")
        types = go.Figure(
            go.Bar(
                x=[t for t, _ in result.memberships],
                y=[100 * p for _, p in result.memberships],
            )
        )
        types.update_layout(title="Player-type membership")
        types.update_yaxes(title="probability (%)", range=[0, 100])
        st.plotly_chart(types, theme=None, key="types_chart")
        change = go.Figure(go.Scatter(y=list(result.recent_change), mode="lines"))
        change.update_layout(title="Probability of a change in the last 20 hands (VPIP)")
        change.update_xaxes(title="hand with a preflop decision")
        change.update_yaxes(range=[0, 1])
        st.plotly_chart(change, theme=None, key="change_chart")
        names = [s.name for s in result.stats]
        chosen = st.selectbox("Posterior density of", names, key="o_density")
        stat = result.stats[names.index(chosen)]
        points = opponent_service.beta_density(stat.density_alpha, stat.density_beta)
        density = go.Figure(
            go.Scatter(x=[p for p, _ in points], y=[d for _, d in points], fill="tozeroy")
        )
        density.add_vline(
            x=stat.population_mean, line={"dash": "dash"}, annotation_text="population"
        )
        density.update_layout(title=f"Posterior of {chosen}", height=320)
        density.update_xaxes(title="frequency", range=[0, 1])
        density.update_yaxes(title="density")
        st.plotly_chart(density, theme=None, key="density_chart")
        if result.change_alarms:
            st.warning(f"Change flagged at hands {', '.join(map(str, result.change_alarms))}.")
    with math_tab:
        first = result.stats[0]
        prior_weight = first.density_alpha + first.density_beta - first.trials
        w = first.trials / (first.trials + prior_weight)
        math_panel.show(
            "Beta-Binomial posteriors under a population prior fitted by marginal likelihood; "
            "types from a Gaussian mixture; Bayesian online changepoint detection.",
            [
                r"p\mid k,n\sim\mathrm{Beta}(\alpha+k,\ \beta+n-k)",
                r"\mathbb E[p\mid k,n]=w\frac kn+(1-w)\frac{\alpha}{\alpha+\beta},\quad "
                r"w=\frac{n}{n+\alpha+\beta}",
                r"P(r_t=0,x_{1:t})=\sum_r P(r_{t-1}=r,x_{1:t-1})\,\pi_r(x_t)\,H",
            ],
            [
                rf"\text{{{s.name.replace('_', ' ')}}}:\ "
                rf"\mathrm{{Beta}}({s.density_alpha:.1f},\ {s.density_beta:.1f}),\ "
                rf"\text{{mean}}={s.mean:.4f},\ k/n={s.successes}/{s.trials}"
                for s in result.stats
            ]
            + [rf"w\ \text{{for {first.name.replace('_', ' ')}}}={w:.3f}"],
        )


def imported() -> None:
    """Statistics of the players in imported hands."""
    found = hands_service.players()
    if not found:
        st.info("No hands imported yet. Add some on the Hand Review page.")
        return
    st.dataframe(
        {"Player": [p.name for p in found], "Hands": [p.hands for p in found]},
        hide_index=True,
        key="imported_players",
    )
    by_name = {p.name: p for p in found}
    chosen = by_name[st.selectbox("Profile", list(by_name), key="o_imported")]
    summary, charts, math_tab = st.tabs(["Summary", "Charts", "Show the math"])
    with summary:
        st.dataframe(
            {
                "Statistic": [s.name for s in chosen.stats],
                "Count": [f"{s.successes} / {s.trials}" for s in chosen.stats],
                "Posterior mean": [percent(s.mean) for s in chosen.stats],
                "90% credible interval": [
                    f"{percent(s.low)} to {percent(s.high)}" for s in chosen.stats
                ],
            },
            hide_index=True,
            width="stretch",
        )
    with charts:
        means = [100 * s.mean for s in chosen.stats]
        figure = go.Figure(
            go.Scatter(
                x=[s.name for s in chosen.stats],
                y=means,
                mode="markers",
                error_y={
                    "type": "data",
                    "symmetric": False,
                    "array": [100 * s.high - m for s, m in zip(chosen.stats, means, strict=True)],
                    "arrayminus": [
                        m - 100 * s.low for s, m in zip(chosen.stats, means, strict=True)
                    ],
                },
            )
        )
        figure.update_layout(title=f"{chosen.name}: posterior means with 90% intervals")
        figure.update_yaxes(title="frequency (%)", range=[0, 100])
        st.plotly_chart(figure, theme=None, key="imported_chart")
    with math_tab:
        math_panel.show(
            "Beta-Binomial posterior of each frequency under a prior fitted to the imported "
            "players (a default prior if they are too few).",
            [r"p\mid k,n\sim\mathrm{Beta}(\alpha+k,\ \beta+n-k)"],
        )


st.title("Opponent Profiles")
state.init(PAGE, DEFAULTS)
bots, files = st.tabs(["Simulated players", "Imported players"])
with bots:
    st.caption("Simulated bots, so every profile can be compared with the truth.")
    with st.form("profile"):
        left, right = st.columns(2)
        left.number_input("Seed", min_value=0, key="o_seed")
        right.number_input("Players", 8, 60, key="o_players")
        left.number_input("Hands per player", 100, 3000, step=100, key="o_hands")
        right.number_input("Player to profile", 0, 59, key="o_player")
        submitted = st.form_submit_button("Build profile", type="primary", key="build")
    if submitted:
        state.share(list(DEFAULTS))
        try:
            with st.spinner("Simulating and fitting..."):
                st.session_state["o_result"] = compute(
                    int(st.session_state["o_player"]),
                    int(st.session_state["o_seed"]),
                    int(st.session_state["o_players"]),
                    int(st.session_state["o_hands"]),
                )
        except ValueError as error:
            st.session_state.pop("o_result", None)
            st.error(str(error))
    if "o_result" in st.session_state:
        show(st.session_state["o_result"])
with files:
    imported()
state.scenarios(PAGE, list(DEFAULTS))

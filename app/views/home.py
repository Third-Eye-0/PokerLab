"""Home: what is stored, recent runs, saved scenarios and the way to every page."""

import streamlit as st

from app.components import notice, state
from pokerlab.services import scenario_service

PAGES = {
    "hand": ("views/hand_analyzer.py", "Hand Analyzer"),
    "range": ("views/range_lab.py", "Range Lab"),
    "opponent": ("views/opponent_profiles.py", "Opponent Profiles"),
    "mc": ("views/monte_carlo_lab.py", "Monte Carlo Lab"),
    "bankroll": ("views/bankroll.py", "Bankroll and Risk"),
    "strategy": ("views/strategy_lab.py", "Strategy Lab"),
    "icm": ("views/tournament.py", "Tournament (ICM)"),
    "whatif": ("views/what_if.py", "What-if"),
    "ml": ("views/ml_lab.py", "ML Lab"),
}
OTHER = (
    ("views/hand_review.py", "Hand Review"),
    ("views/experiments.py", "Experiments"),
    ("views/reference.py", "Reference"),
)

st.title("PokerLab")
st.markdown(
    "Stochastic modelling, Monte Carlo methods and equilibrium computation for "
    "decisions under uncertainty, using Texas Hold'em as a test bed with exact ground truth."
)
notice.show()

activity = scenario_service.recent_activity()
columns = st.columns(len(activity.counts))
for column, (title, count) in zip(columns, activity.counts.items(), strict=True):
    column.metric(title, f"{count:,}")

st.header("Labs")
links = [*PAGES.values(), *OTHER]
grid = st.columns(4)
for number, (path, title) in enumerate(links):
    grid[number % 4].page_link(path, label=title)

st.header("Recent runs")
if activity.latest:
    st.dataframe(
        {
            "Kind": [k for k, _, _ in activity.latest],
            "Run": [d for _, d, _ in activity.latest],
            "When (UTC)": [t.strftime("%Y-%m-%d %H:%M") for _, _, t in activity.latest],
        },
        hide_index=True,
        width="stretch",
    )
else:
    st.caption("Nothing has been run yet.")

st.header("Saved scenarios")
saved = {s.name: s for s in scenario_service.list_scenarios()}
if saved:
    name = st.selectbox(
        "Scenario",
        list(saved),
        format_func=lambda n: f"{n} ({PAGES[saved[n].page][1]})",
        key="home_scenario",
    )
    left, right = st.columns(2)
    if left.button("Open", key="home_open"):
        st.session_state[state.PENDING] = (saved[name].page, saved[name].values)
        st.switch_page(PAGES[saved[name].page][0])
    if right.button("Delete", key="home_delete"):
        scenario_service.delete(name)
        st.rerun()
else:
    st.caption("Save one from any lab to reopen it here.")

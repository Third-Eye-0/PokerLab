"""Your hand: pick your cards and see, in one place, what every engine says about them.

Sections: your chances now, what the next card does, the hand you end with, whether to call
a bet, how the number of opponents matters, and push or fold with a short stack. Each has a
link to the page that goes deeper.
"""

import contextlib
import math
from collections.abc import Callable

import plotly.graph_objects as go
import streamlit as st

from app.components import cards, notice, state
from pokerlab.services import cards_service
from pokerlab.services import spot_service as spots

PAGE = "your_hand"
WIN, SPLIT, LOSE = "#009E73", "#E69F00", "#D55E00"
DEFAULTS: dict[str, object] = {
    "y_hand": "",
    "y_board": "",
    "y_opponents": 1,
    "y_holding": "any two cards",
    "y_custom": "QQ+, AK",
    "y_style": "tight-aggressive",
    "y_pot": 100.0,
    "y_bet": 75.0,
    "y_stack": 10.0,
}
CHOICES = {
    "y_holding": (*spots.HOLDINGS, spots.CUSTOM),
    "y_style": spots.STYLES,
}


@st.cache_data(show_spinner=False)
def chances(setup: spots.HandSetup) -> spots.Chances:
    """Cached :func:`spot_service.chances`."""
    return spots.chances(setup)


@st.cache_data(show_spinner=False)
def next_cards(setup: spots.HandSetup) -> spots.NextCards | None:
    """Cached :func:`spot_service.next_cards`."""
    return spots.next_cards(setup)


@st.cache_data(show_spinner=False)
def final_hand(setup: spots.HandSetup) -> tuple[spots.FinalHand, ...]:
    """Cached :func:`spot_service.final_hand`."""
    return spots.final_hand(setup)


@st.cache_data(show_spinner=False)
def facing_bet(setup: spots.HandSetup, pot: float, bet: float) -> spots.BetAnswer:
    """Cached :func:`spot_service.facing_bet`."""
    return spots.facing_bet(setup, pot, bet)


@st.cache_data(show_spinner=False)
def by_opponents(setup: spots.HandSetup) -> tuple[spots.OpponentCount, ...]:
    """Cached :func:`spot_service.by_opponents`."""
    return spots.by_opponents(setup)


@st.cache_data(show_spinner=False)
def short_stack(hand: str, stack: float) -> spots.ShortStack:
    """Cached :func:`spot_service.short_stack`."""
    return spots.short_stack(hand, stack)


def pct(value: float, digits: int = 1) -> str:
    """A probability as a percentage."""
    return f"{100 * value:.{digits}f}%"


def outcome_bar(found: spots.Chances) -> go.Figure:
    """One horizontal bar split into win, split and lose."""
    figure = go.Figure()
    for name, value, colour in (
        ("Win", found.win, WIN),
        ("Split", found.tie, SPLIT),
        ("Lose", found.lose, LOSE),
    ):
        figure.add_trace(
            go.Bar(
                x=[100 * value],
                y=[""],
                orientation="h",
                name=name,
                marker_color=colour,
                text=[pct(value) if value >= 0.04 else ""],
                textposition="inside",
                insidetextanchor="middle",
                hovertemplate=f"{name}: %{{x:.2f}}%<extra></extra>",
            )
        )
    figure.update_layout(
        barmode="stack",
        height=110,
        margin={"l": 10, "r": 10, "t": 10, "b": 10},
        legend={"orientation": "h", "y": -0.5, "x": 0, "traceorder": "normal"},
        xaxis={"range": [0, 100], "visible": False},
        yaxis={"visible": False},
    )
    return figure


def chances_section(setup: spots.HandSetup) -> spots.Chances:
    """Your chances now."""
    found = chances(setup)
    st.subheader("Your chances")
    columns = st.columns(4)
    columns[0].metric("Win", pct(found.win))
    columns[1].metric("Split", pct(found.tie))
    columns[2].metric("Lose", pct(found.lose))
    columns[3].metric(
        "Equity",
        pct(found.equity),
        help="Your share of the pot on average: win, plus your share of splits.",
    )
    st.plotly_chart(outcome_bar(found), theme=None, key="y_outcome")
    against = (
        "one opponent" if setup.opponents == 1 else f"{setup.opponents} opponents"
    ) + f" holding {setup.holding if setup.holding != spots.CUSTOM else setup.range}"
    if found.exact:
        how = "Exact: every possible deal and runout counted."
    else:
        assert found.se is not None
        how = (
            f"Estimated from {spots.SAMPLES:,} random deals; the equity is within "
            f"{200 * found.se:.2f} points of the exact value 95% of the time."
        )
    lines = [f"Against {against}. {how}"]
    lines.append(
        f"Starting hand **{found.starting_hand}**: among the strongest "
        f"{pct(found.top_share)} of the 1,326 starting hands (against one random hand)."
    )
    if found.made_hand is not None:
        lines.append(f"Right now you have: **{found.made_hand}**.")
    st.markdown("  \n".join(lines))
    return found


def deck_heat(found: spots.NextCards) -> go.Figure:
    """Your equity after each possible next card, laid out like the deck. The colour is the
    change from now (green up, red down, on a scale symmetric about zero); the number is the
    equity. Blank cells are cards already seen."""
    after = {c.card: c.equity for c in found.cards}
    deck = cards_service.deck()
    ranks = [card[0] for card in deck[:13]]
    suits = ["s", "h", "d", "c"]
    now = 100 * found.equity_now
    z: list[list[float | None]] = []
    text: list[list[str]] = []
    customdata: list[list[float | None]] = []
    for suit in suits:
        cells = [after.get(r + suit) for r in ranks]
        z.append([None if e is None else 100 * e - now for e in cells])
        text.append(["" if e is None else f"{100 * e:.0f}" for e in cells])
        customdata.append([None if e is None else 100 * e for e in cells])
    reach = max(1.0, *(abs(v) for row in z for v in row if v is not None))
    figure = go.Figure(
        go.Heatmap(
            z=z,
            x=["10" if r == "T" else r for r in ranks],
            y=[cards_service.SYMBOLS[s] for s in suits],
            text=text,
            texttemplate="%{text}",
            customdata=customdata,
            colorscale=[[0, LOSE], [0.5, "#F2F2F2"], [1, WIN]],
            zmin=-reach,
            zmax=reach,
            colorbar={"title": "change<br>(points)", "thickness": 12},
            hovertemplate=("%{x}%{y}: equity %{customdata:.1f}% (%{z:+.1f} points)<extra></extra>"),
            xgap=3,
            ygap=3,
        )
    )
    figure.update_layout(
        height=260,
        margin={"l": 40, "r": 10, "t": 10, "b": 30},
        yaxis={"type": "category", "autorange": "reversed", "showline": False, "ticks": ""},
        xaxis={"type": "category", "side": "top", "showline": False, "ticks": ""},
    )
    return figure


def next_card_section(setup: spots.HandSetup) -> None:
    """What the next card does (flop and turn)."""
    if setup.street not in ("flop", "turn"):
        return
    st.subheader("What the next card does")
    found = next_cards(setup)
    if found is None:
        st.caption(
            "Too many possible hands to list card by card with this many opponents; try one "
            "or two opponents or a narrower range."
        )
        return
    good = sorted(
        (c for c in found.cards if c.equity > found.equity_now + 0.01),
        key=lambda c: -c.equity,
    )
    st.markdown(
        f"Of the {len(found.cards)} possible {found.street} cards, **{pct(found.better)}** of "
        f"the time the next card lifts your equity (now {pct(found.equity_now)}) and "
        f"**{pct(found.worse)}** of the time it lowers it. Green cards help, red cards hurt; "
        "numbers are your equity after that card."
    )
    st.plotly_chart(deck_heat(found), theme=None, key="y_next")
    if good:
        cards.row([c.card for c in good[:12]], "The cards that help most")


def final_hand_section(setup: spots.HandSetup) -> None:
    """The hand you end with by the river."""
    if setup.street == "river":
        return
    st.subheader("The hand you end with")
    found = final_hand(setup)
    shown = [f for f in found if f.probability > 0]
    figure = go.Figure(
        go.Bar(
            x=[100 * f.probability for f in shown],
            y=[f.name for f in shown],
            orientation="h",
            marker_color="#0072B2",
            text=[pct(f.probability, 1 if f.probability >= 0.001 else 2) for f in shown],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}: %{x:.2f}%<extra></extra>",
        )
    )
    figure.update_layout(
        height=60 + 32 * len(shown),
        margin={"l": 10, "r": 60, "t": 10, "b": 30},
        xaxis={"title": "probability by the river (%)"},
    )
    left, right = st.columns([3, 2])
    left.plotly_chart(figure, theme=None, key="y_final")
    right.dataframe(
        {
            "Hand": [f.name for f in reversed(found)],
            "Exactly": [pct(f.probability, 2) for f in reversed(found)],
            "This or better": [pct(f.at_least, 2) for f in reversed(found)],
        },
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Your best five cards once all five board cards are out, counted over every way the "
        "board can be completed. It ignores the opponents, whose cards you cannot see."
    )


def bet_section(setup: spots.HandSetup) -> None:
    """Whether a call pays when an opponent bets."""
    st.subheader("If they raise" if setup.street == "preflop" else "If they bet")
    left, right = st.columns(2)
    left.number_input("Pot before their bet", min_value=1.0, step=10.0, key="y_pot")
    right.number_input("Their bet", min_value=1.0, step=5.0, key="y_bet")
    pot, bet = float(st.session_state["y_pot"]), float(st.session_state["y_bet"])
    found = facing_bet(setup, pot, bet)
    st.markdown(
        f"Calling costs **{bet:g}** to win **{pot + bet:g}**, so a call breaks even with "
        f"**{pct(found.required)}** equity."
    )
    columns = st.columns(2)
    columns[0].metric(
        "Against everything they could hold",
        pct(found.equity),
        f"{found.ev_call:+.1f} per call",
        delta_color="normal",
        help="Average result of calling, compared with folding.",
    )
    if found.equity_betting is not None and found.ev_call_betting is not None:
        assert found.hands_betting is not None
        columns[1].metric(
            "Against the hands that bet",
            pct(found.equity_betting),
            f"{found.ev_call_betting:+.1f} per call",
            delta_color="normal",
            help=(
                "Their range after the bet, narrowed by Bayes' rule for a "
                f"{setup.style} player: strong hands bet more often."
            ),
        )
        verdict = "call" if found.ev_call_betting > 0 else "fold"
        st.markdown(
            f"A {setup.style} player who bets here holds about "
            f"**{found.hands_betting:,.0f}** likely hands instead of {found.hands:,.0f}. "
            f"Against those, **{verdict}** "
            + (
                f"gains {found.ev_call_betting:.1f} chips per call on average."
                if verdict == "call"
                else f"saves {-found.ev_call_betting:.1f} chips per call on average."
            )
        )
    else:
        columns[1].caption(
            "With several opponents the betting range is not narrowed; the figure on the "
            "left assumes their bet says nothing about their cards."
        )
    if setup.street != "preflop" and setup.opponents == 1:
        st.page_link(
            "views/hand_analyzer.py",
            label="Raise or call? Solve the betting tree in the Hand Analyzer",
            icon=":material/account_tree:",
            query_params={
                "hand": setup.hand,
                "opponents": setup.range,
                "board": setup.board,
                "decide": "1",
                "pot": str(pot + bet),
                "to_call": str(bet),
            },
        )
    st.page_link(
        "views/what_if.py",
        label="Vary every assumption of this decision in What-if",
        icon=":material/tune:",
        query_params={"w_pot": str(pot), "w_bet": str(bet)},
    )


def opponents_section(setup: spots.HandSetup) -> None:
    """Equity against one to six opponents."""
    st.subheader("With more or fewer opponents")
    found = by_opponents(setup)
    figure = go.Figure(
        go.Scatter(
            x=[f.opponents for f in found],
            y=[100 * f.equity for f in found],
            mode="lines+markers+text",
            text=[pct(f.equity, 0) for f in found],
            textposition="top center",
            line={"color": "#0072B2"},
            hovertemplate="%{x} opponents: %{y:.1f}%<extra></extra>",
        )
    )
    fair = [100 / (f.opponents + 1) for f in found]
    figure.add_trace(
        go.Scatter(
            x=[f.opponents for f in found],
            y=fair,
            mode="lines",
            line={"color": "#888888", "dash": "dot"},
            name="fair share",
            hovertemplate="fair share: %{y:.1f}%<extra></extra>",
        )
    )
    figure.update_layout(
        height=300,
        showlegend=False,
        margin={"l": 50, "r": 20, "t": 20, "b": 50},
        xaxis={"title": "opponents", "dtick": 1},
        yaxis={"title": "your equity (%)", "range": [0, 100 * max(f.equity for f in found) + 12]},
    )
    st.plotly_chart(figure, theme=None, key="y_count")
    st.caption(
        f"Each opponent holds {setup.holding if setup.holding != spots.CUSTOM else setup.range}."
        " The dotted line is an equal share of the pot: above it, the hand is worth more than "
        "an average hand at a table of that size."
    )
    if len(found) < 6:
        st.caption(
            f"Stops at {len(found)}: their range cannot supply "
            f"{len(found) + 1} hands at once without sharing a card (or such deals are too "
            "rare to sample)."
        )


def short_stack_section(setup: spots.HandSetup) -> None:
    """Push or fold with a short stack, before the flop."""
    if setup.street != "preflop":
        return
    st.subheader("Short stack: push or fold?")
    st.number_input(
        "Effective stack (big blinds)",
        min_value=1.0,
        max_value=spots.SHORT_STACK,
        step=0.5,
        key="y_stack",
        help="The smaller of your stack and your opponent's, heads-up.",
    )
    with st.spinner("Solving push or fold (computed once, then cached)..."):
        found = short_stack(setup.hand, float(st.session_state["y_stack"]))

    def describe(frequency: float) -> str:
        if frequency >= 0.995:
            return "always"
        if frequency <= 0.005:
            return "never"
        return f"{pct(frequency, 0)} of the time"

    columns = st.columns(2)
    columns[0].metric("As the small blind, move all in", describe(found.push))
    columns[1].metric("As the big blind, call an all-in", describe(found.call))
    st.caption(
        f"Heads-up equilibrium at {found.stack:g} big blinds: the small blind pushes "
        f"{pct(found.push_share)} of hands and the big blind calls with {pct(found.call_share)}. "
        "Neither player can gain by changing strategy."
    )
    st.page_link(
        "views/strategy_lab.py",
        label="See the full push and call charts in the Strategy Lab",
        icon=":material/psychology:",
        query_params={"g_stack": str(found.stack)},
    )


def more_section(setup: spots.HandSetup) -> None:
    """Links to the pages that go deeper."""
    st.subheader("Go further")
    columns = st.columns(3)
    columns[0].page_link(
        "views/range_lab.py",
        label="See their range on the grid",
        icon=":material/grid_on:",
        query_params={"range_a": setup.range, "range_board": setup.board},
    )
    columns[1].page_link(
        "views/tournament.py", label="Tournament prize equity (ICM)", icon=":material/trophy:"
    )
    columns[2].page_link(
        "views/bankroll.py", label="Bankroll and risk of ruin", icon=":material/savings:"
    )


def opponents_form() -> None:
    """How many opponents, what they hold and how they play."""
    columns = st.columns([1, 2, 2])
    columns[0].number_input(
        "Opponents", min_value=1, max_value=spots.MAX_OPPONENTS, key="y_opponents"
    )
    columns[1].selectbox(
        "They hold",
        CHOICES["y_holding"],
        key="y_holding",
        help="Any two cards, or only the strongest share of starting hands.",
    )
    columns[2].selectbox(
        "They play",
        spots.STYLES,
        key="y_style",
        help="Used when they bet: aggressive players bet weaker hands too.",
    )
    if st.session_state["y_holding"] == spots.CUSTOM:
        st.text_input(
            "Their range",
            key="y_custom",
            help="For example QQ+, AK, or 22+, A2s+, KTs+. A weight after a colon: KQo:0.5.",
        )


def normalise_cards(*keys: str) -> None:
    """Rewrite card text such as "AsKs" (typed into a link) as "As Ks", the form the page
    counts. Text that does not parse is left alone and reported further down."""
    for key in keys:
        with contextlib.suppress(ValueError):
            st.session_state[key] = " ".join(cards_service.split(str(st.session_state[key])))


st.title("Your hand")
st.caption(
    "Pick your two cards, then the board if one has been dealt. Every number below follows "
    "from the cards and the opponents you set."
)
notice.show()
state.init(PAGE, DEFAULTS, CHOICES)
state.clamp(
    {
        "y_opponents": (1, spots.MAX_OPPONENTS),
        "y_pot": (1.0, math.inf),
        "y_bet": (1.0, math.inf),
        "y_stack": (1.0, spots.SHORT_STACK),
    }
)
normalise_cards("y_hand", "y_board")
cards.deck("y_hand", "y_board", "y_target")
opponents_form()
state.share(list(DEFAULTS))

hand, board = str(st.session_state["y_hand"]), str(st.session_state["y_board"])
if len(hand.split()) != 2:
    st.info("Pick two cards for your hand to start.")
    st.stop()
if len(board.split()) in (1, 2):
    st.info("A board has three cards (the flop), then four, then five. Pick the rest of the flop.")
    st.stop()
try:
    setup = spots.HandSetup(
        hand,
        board,
        int(st.session_state["y_opponents"]),
        str(st.session_state["y_holding"]),
        str(st.session_state["y_custom"]),
        str(st.session_state["y_style"]),
    )
    with st.spinner("Counting..."):
        chances_section(setup)
except ValueError as error:
    st.error(str(error))
    st.stop()


def guarded(section: Callable[[spots.HandSetup], None], setup: spots.HandSetup) -> None:
    """Run one section; a refused input shows a message in place of that section only."""
    try:
        section(setup)
    except ValueError as error:
        st.error(str(error))


st.divider()
guarded(next_card_section, setup)
guarded(final_hand_section, setup)
st.divider()
guarded(bet_section, setup)
st.divider()
guarded(opponents_section, setup)
guarded(short_stack_section, setup)
st.divider()
more_section(setup)

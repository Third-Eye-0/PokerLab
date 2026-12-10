"""Hand Review: import histories, browse, replay and price every decision."""

import plotly.graph_objects as go
import streamlit as st

from app.components import cards, math_panel, table_figure
from pokerlab.services import hands_service as hands

ANYONE = "any player"
OWN = "the file's own player"
SHOWN_CARDS = (0, 3, 4, 5)


def report(result: hands.ImportResult) -> None:
    """Store the outcome of an import for display."""
    st.session_state["h_message"] = (
        f"{result.imported} hands imported, {result.duplicates} already stored; "
        f"{result.players} players known."
    )
    st.session_state["h_errors"] = result.errors


def importer() -> None:
    """File upload, import and the simulated sample."""
    st.markdown(
        "Upload PokerStars-format text files that you own or are allowed to use. They are "
        "read once; nothing is watched or fetched."
    )
    uploads = st.file_uploader(
        "Hand histories", type=["txt"], accept_multiple_files=True, key="h_files"
    )
    anonymise = st.checkbox("Replace screen names by hashes", value=True, key="h_anonymise")
    left, right = st.columns(2)
    if left.button("Import files", type="primary", key="h_import"):
        if not uploads:
            st.error("Choose at least one file.")
        else:
            try:
                files = [(u.name, u.getvalue().decode("utf-8-sig")) for u in uploads]
            except UnicodeDecodeError:
                st.error("A file is not text.")
            else:
                report(hands.import_files(files, anonymise=anonymise))
    if right.button("Load the simulated sample", key="h_sample"):
        # The sample's names are invented, so there is nothing to hide.
        report(hands.import_files([hands.sample_history()], anonymise=False))
    right.caption("60 hands between four simulated bots; no real player is involved.")
    if "h_message" in st.session_state:
        st.success(st.session_state["h_message"])
        for line in st.session_state["h_errors"]:
            st.warning(line)


def browser() -> int | None:
    """Filters and the list of stored hands; returns the chosen hand id."""
    names = [p.name for p in hands.players()]
    left, middle, right = st.columns(3)
    player = left.selectbox("Player", [ANYONE, *names], key="h_player")
    pot = middle.number_input("Smallest pot (bb)", min_value=0.0, value=0.0, key="h_pot")
    showdown = right.checkbox("Went to showdown", key="h_showdown")
    found = hands.list_hands(
        hands.HandFilter(
            player=None if player == ANYONE else player,
            minimum_pot=float(pot),
            showdown_only=showdown,
        )
    )
    if not found:
        st.info("No stored hand passes the filters.")
        return None
    st.dataframe(
        {
            "Id": [h.hand_id for h in found],
            "Played": [h.played_at.strftime("%Y-%m-%d %H:%M") for h in found],
            "Players": [", ".join(h.players) for h in found],
            "Board": [h.board for h in found],
            "Pot (bb)": [h.pot for h in found],
            "Showdown": [h.showdown for h in found],
        },
        hide_index=True,
        width="stretch",
    )
    by_id = {h.hand_id: h for h in found}
    return st.selectbox(
        "Hand",
        list(by_id),
        format_func=lambda i: f"{i}: #{by_id[i].site_hand_id}, pot {by_id[i].pot:g} bb",
        key="h_hand",
    )


def replay(detail: hands.HandDetail) -> None:
    """Step through a hand on the table drawing."""
    step = st.slider("Step", 0, len(detail.actions), 0, key=f"h_step_{detail.summary.hand_id}")
    done = detail.actions[:step]
    street = done[-1].street if done else 0
    board = " ".join(detail.board[: SHOWN_CARDS[street]])
    folded = {a.player for a in done if a.action == "fold"}
    seats = [
        table_figure.Seat(
            s.name,
            s.position,
            round(s.stack - s.posted - sum(a.amount for a in done if a.player == s.name), 2),
            s.cards,
            "folded" if s.name in folded else "",
            s.name not in folded,
        )
        for s in detail.seats
    ]
    pot = sum(s.posted for s in detail.seats) + sum(a.amount for a in done)
    st.plotly_chart(
        table_figure.figure(seats, board, round(pot, 2), "bb"), theme=None, key="replay_table"
    )
    cards.text_row(board, hands.STREETS[street].capitalize())
    if done:
        last = done[-1]
        size = f" {last.amount:g} bb" if last.amount else ""
        st.markdown(f"**{last.player}** {last.action}s{size}.")
    else:
        st.markdown("Blinds are posted.")
    if step == len(detail.actions):
        st.markdown(
            "Result: " + ", ".join(f"{s.name} {s.result:+g} bb" for s in detail.seats if s.result)
        )


def show_review(found: hands.Review) -> None:
    """The review of each decision: alternatives, EV lost and flags."""
    summary, charts, math_tab = st.tabs(["Summary", "Charts", "Show the math"])
    computed = [d for d in found.decisions if d.ev_loss is not None]
    with summary:
        left, middle, right = st.columns(3)
        left.metric("Reviewed player", found.player)
        middle.metric("Total EV loss (bb)", f"{found.total_loss:.2f}" if computed else "-")
        right.metric("Decisions flagged", str(sum(d.flagged for d in computed)))
        for decision in found.decisions:
            title = f"{hands.STREETS[decision.street].capitalize()}: {decision.action}"
            if decision.ev_loss is None:
                st.markdown(f"**{title}** - not computed: {decision.not_computed}")
                continue
            mark = " :red[flagged]" if decision.flagged else ""
            st.markdown(f"**{title}** - EV loss {decision.ev_loss:.2f} bb{mark}")
            st.dataframe(
                {
                    "Alternative": [a.action for a in decision.alternatives],
                    "Chips in (bb)": [a.amount for a in decision.alternatives],
                    "EV (bb)": [a.ev for a in decision.alternatives],
                    "SD (bb)": [a.sd for a in decision.alternatives],
                    "Taken": ["yes" if a.taken else "" for a in decision.alternatives],
                },
                hide_index=True,
                width="stretch",
            )
    with charts:
        if computed:
            figure = go.Figure(
                go.Bar(
                    x=[f"{hands.STREETS[d.street]} {d.action} ({d.seq})" for d in computed],
                    y=[d.ev_loss for d in computed],
                )
            )
            figure.update_layout(title="EV given up at each decision")
            figure.update_yaxes(title="big blinds")
            st.plotly_chart(figure, theme=None, key="loss_chart")
        else:
            st.caption("No decision could be computed.")
    with math_tab:
        math_panel.show(
            "Two-player decisions from the flop on are priced on the abstracted tree. The "
            "opponent's range starts at the chosen type's opening range and is updated by "
            "Bayes' rule with each earlier action; its replies follow the frequencies below.",
            [
                r"\text{loss}=\max_a \mathrm{EV}(a)-\mathrm{EV}(a_{\text{taken}})",
                r"\text{hero stack}=\min(H,\,V+C),\qquad\text{opponent stack}=\min(V,\,H-C)",
            ],
            [rf"\text{{flag if loss}}>{st.session_state['h_threshold']:g}\ \text{{bb}}"],
        )


def reviewer(detail: hands.HandDetail) -> None:
    """Review settings for the chosen hand and the review itself."""
    with st.form("review"):
        left, right = st.columns(2)
        left.selectbox("Review", [OWN, *(s.name for s in detail.seats)], key="h_reviewed")
        right.selectbox("Opponent type", hands.OPPONENT_TYPES, index=0, key="h_type")
        left.slider("Opponent folds to a bet", 0.0, 0.9, 0.4, 0.05, key="h_fold")
        right.slider("Opponent raises a bet", 0.0, 0.5, 0.1, 0.05, key="h_raise")
        left.slider("Opponent bets when checked to", 0.0, 1.0, 0.4, 0.05, key="h_bet")
        right.slider("Bluff share of those bets", 0.0, 1.0, 0.3, 0.05, key="h_bluff")
        left.number_input("Flag losses above (bb)", min_value=0.0, value=1.0, key="h_threshold")
        submitted = st.form_submit_button("Review hand", type="primary", key="h_review")
    if not submitted:
        return
    values = st.session_state
    try:
        settings = hands.ReviewSettings(
            player=None if values["h_reviewed"] == OWN else values["h_reviewed"],
            opponent_type=values["h_type"],
            fold_to_bet=float(values["h_fold"]),
            raise_vs_bet=float(values["h_raise"]),
            bet_when_checked_to=float(values["h_bet"]),
            bluff_share=float(values["h_bluff"]),
            threshold=float(values["h_threshold"]),
        )
        with st.spinner("Pricing every alternative..."):
            found = hands.review(detail.summary.hand_id, settings)
    except ValueError as error:
        st.error(str(error))
    else:
        show_review(found)


def add_note(hand_id: int) -> None:
    """Save the note typed for a hand."""
    key = f"h_note_{hand_id}"
    try:
        hands.add_note(hand_id, st.session_state.get(key, ""))
    except ValueError as error:
        st.session_state["h_note_error"] = str(error)
    else:
        st.session_state[key] = ""


st.title("Hand Review")
importer()
st.header("Hands")
selected = browser()
if selected is not None:
    detail = hands.get_hand(selected)
    st.header("Replay")
    replay(detail)
    st.header("Review")
    reviewer(detail)
    st.header("Notes")
    for note in detail.notes:
        st.markdown(f"- {note}")
    st.text_input("New note", key=f"h_note_{selected}")
    st.button("Add note", key="h_add_note", on_click=add_note, args=(selected,))
    problem = st.session_state.pop("h_note_error", None)
    if problem:
        st.error(problem)

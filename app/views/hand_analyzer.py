"""Hand Analyzer: equity for a spot, exact or Monte Carlo."""

import plotly.graph_objects as go
import streamlit as st

from app.components import cards, math_panel, state, table_figure, tree_figure
from pokerlab.services import cards_service, decision_service, equity_service, range_service

PAGE = "hand"
POSITIONS = ("UTG", "HJ", "CO", "BTN", "SB", "BB")
STREET_ACTIONS = ("-", "check", "bet", "call", "raise")
DEFAULTS: dict[str, object] = {
    "hand": "AsKs",
    "opponents": "QhQd",
    "board": "Js Ts 2h",
    "dead": "",
    "budget": equity_service.DEFAULT_BUDGET,
    "samples": equity_service.DEFAULT_SAMPLES,
    "seed": equity_service.DEFAULT_SEED,
    "hero_position": "BTN",
    "villain_position": "BB",
    "decide": False,
    "pot": 140.0,
    "to_call": 40.0,
    "stack": 200.0,
    "villain_stack": 200.0,
    "position": True,
    "fold_freq": 0.4,
    "raise_freq": 0.1,
    "bet_freq": 0.4,
    "bluffs": 0.3,
    "sizes": [0.75],
    "buckets": "8",
    "utility": "risk neutral",
    "bankroll": 5000.0,
    "act_player": "tight-aggressive",
    "act_preflop": "-",
    "act_flop": "-",
    "act_turn": "-",
    "act_river": "-",
    "breakdown": True,
    "live": False,
}
CHOICES: dict[str, tuple[object, ...]] = {
    "hero_position": POSITIONS,
    "villain_position": POSITIONS,
    "sizes": (0.33, 0.5, 0.75, 1.0),
    "buckets": ("2", "4", "8", "16", "exact"),
    "utility": ("risk neutral", "log", "CRRA, gamma = 2"),
    "act_player": tuple(range_service.STYLES),
    **{f"act_{s}": STREET_ACTIONS for s in ("preflop", "flop", "turn", "river")},
}


@st.cache_data(show_spinner=False)
def compute(request: equity_service.EquityRequest) -> equity_service.EquityResult:
    """Equity for a request (cached)."""
    return equity_service.equity(request)


@st.cache_data(show_spinner=False)
def compute_decision(
    request: decision_service.DecisionRequest,
) -> decision_service.DecisionResult:
    """Decision analysis for a request (cached)."""
    return decision_service.analyze(request)


@st.cache_data(show_spinner=False)
def compute_breakdown(request: equity_service.EquityRequest) -> equity_service.Breakdown:
    """Exact breakdown by combo, street and next card (cached)."""
    return equity_service.breakdown(request)


def percent(value: float) -> str:
    """A probability as a percentage with four decimals."""
    return f"{100 * value:.4f}%"


def show_summary(result: equity_service.EquityResult) -> None:
    """Hero's equity, win, tie and loss, and the per-player table."""
    hero = result.players[0]
    columns = st.columns(4)
    label = "Hero equity (exact)" if result.exact else "Hero equity (estimate)"
    columns[0].metric(label, percent(hero.equity))
    columns[1].metric("Win", percent(hero.win))
    columns[2].metric("Tie", percent(hero.tie))
    columns[3].metric("Loss", percent(hero.loss))
    if hero.interval is not None:
        st.markdown(
            f"**95% Wilson interval for hero equity:** {percent(hero.interval.low)} to "
            f"{percent(hero.interval.high)}"
        )
    table = {
        "Player": ["Hero", *(f"Opponent {i}" for i in range(1, len(result.players)))],
        "Holding": [p.holding for p in result.players],
        "Combos": [p.combos for p in result.players],
        "Equity": [percent(p.equity) for p in result.players],
        "SE": ["exact" if result.exact else percent(p.se) for p in result.players],
        "95% Wilson": [
            "-"
            if p.interval is None
            else f"{percent(p.interval.low)} to {percent(p.interval.high)}"
            for p in result.players
        ],
        "Win": [percent(p.win) for p in result.players],
        "Tie": [percent(p.tie) for p in result.players],
        "Made hand": [p.made_hand or "-" for p in result.players],
    }
    st.dataframe(table, hide_index=True, width="stretch")
    board = result.board or "preflop"
    if result.exact:
        st.caption(
            f"Method: {result.method}, no sampling error. Board: {board}. "
            f"Cases: {result.cases:,} ({result.deals:,} deals x {result.runouts_per_deal:,} "
            f"runouts); evaluated after suit symmetry: {result.evaluated_cases:,}. "
            f"Run time: {result.seconds:.3f} s."
        )
    else:
        st.caption(
            f"Method: {result.method}. N = {result.samples:,}, seed = {result.seed}. "
            f"Board: {board}. Run time: {result.seconds:.3f} s."
        )


def show_bars(result: equity_service.EquityResult) -> None:
    """Bar chart of each player's equity, with intervals when sampled."""
    names = ["Hero", *(f"Opponent {i}" for i in range(1, len(result.players)))]
    errors = None
    if not result.exact:
        errors = {
            "type": "data",
            "symmetric": False,
            "array": [
                100 * (p.interval.high - p.equity) if p.interval else 0 for p in result.players
            ],
            "arrayminus": [
                100 * (p.equity - p.interval.low) if p.interval else 0 for p in result.players
            ],
        }
    figure = go.Figure(go.Bar(x=names, y=[100 * p.equity for p in result.players], error_y=errors))
    kind = "exact" if result.exact else "with 95% Wilson intervals"
    figure.update_layout(title=f"Equity ({kind})", height=320)
    figure.update_yaxes(title="equity (%)", range=[0, 100])
    st.plotly_chart(figure, theme=None, key="equity_bars")


def convergence_figure(
    points: list[equity_service.ConvergencePoint], exact: float | None
) -> go.Figure:
    """Running estimate and its Wilson band against the number of samples."""
    x = [p.samples for p in points]
    figure = go.Figure()
    for name, values, fill in (
        ("95% Wilson low", [100 * p.interval.low for p in points], None),
        ("95% Wilson high", [100 * p.interval.high for p in points], "tonexty"),
    ):
        figure.add_trace(
            go.Scatter(x=x, y=values, name=name, fill=fill, line={"width": 1, "dash": "dot"})
        )
    figure.add_trace(go.Scatter(x=x, y=[100 * p.estimate for p in points], name="estimate"))
    if exact is not None:
        figure.add_hline(y=100 * exact, line={"dash": "dash"}, annotation_text="exact")
    figure.update_layout(title="Monte Carlo estimate as samples accumulate", height=340)
    figure.update_xaxes(title="samples")
    figure.update_yaxes(title="hero equity (%)")
    return figure


def show_live(request: equity_service.EquityRequest, result: equity_service.EquityResult) -> None:
    """Draw the convergence chart while the estimate is being computed."""
    placeholder = st.empty()
    seen: list[equity_service.ConvergencePoint] = []
    exact = result.players[0].equity if result.exact else None

    def draw(point: equity_service.ConvergencePoint) -> None:
        seen.append(point)
        placeholder.plotly_chart(
            convergence_figure(seen, exact), theme=None, key=f"convergence_{len(seen)}"
        )

    equity_service.convergence(request, request.samples, request.seed, report=draw)


def show_charts(parts: equity_service.Breakdown) -> None:
    """Charts of the exact breakdown: equity by combo, by street and by next card."""
    if parts.combos is not None:
        figure = go.Figure(
            go.Histogram(
                x=[100 * e for e in parts.combos.equity],
                y=[100 * p for p in parts.combos.probabilities],
                histfunc="sum",
                xbins={"start": 0, "end": 100.0001, "size": 5},
            )
        )
        figure.update_layout(title="Hero equity against each opponent combo")
        figure.update_xaxes(title="hero equity (%)", range=[0, 100])
        figure.update_yaxes(title="share of opponent range (%)")
        st.plotly_chart(figure, theme=None, key="combo_histogram")
    if parts.streets is not None:
        figure = go.Figure(
            go.Scatter(
                x=[name for name, _ in parts.streets],
                y=[100 * e for _, e in parts.streets],
                mode="lines+markers",
            )
        )
        figure.update_layout(title="Exact hero equity by street")
        figure.update_yaxes(title="equity (%)", range=[0, 100])
        st.plotly_chart(figure, theme=None, key="streets")
    if parts.next_cards is not None:
        ordered = sorted(parts.next_cards, key=lambda row: row[2], reverse=True)
        figure = go.Figure(go.Bar(x=[c for c, _, _ in ordered], y=[100 * e for _, _, e in ordered]))
        figure.update_layout(title="Exact hero equity after each possible next card")
        figure.update_yaxes(title="equity (%)", range=[0, 100])
        st.plotly_chart(figure, theme=None, key="next_cards")
    if parts.outs is not None:
        if parts.outs.ahead:
            st.markdown("**Outs:** hero already holds the best hand.")
        else:
            st.markdown(f"**Outs:** {len(parts.outs.cards)} of {parts.outs.unseen} unseen cards.")
            if parts.outs.cards:
                st.dataframe(
                    {
                        "Card": [o.card for o in parts.outs.cards],
                        "Hero makes": [o.hero_category for o in parts.outs.cards],
                        "Result": ["tie" if o.ties_only else "ahead" for o in parts.outs.cards],
                    },
                    hide_index=True,
                )
    for note in parts.notes:
        st.caption(note)


def show_math(result: equity_service.EquityResult) -> None:
    """The equity formula with this spot's numbers substituted."""
    hero = result.players[0]
    with st.expander("Formulas and method", expanded=True):
        st.latex(
            r"\text{Equity} = P(\text{win}) + \sum_{k \ge 2} \frac{1}{k}\, "
            r"P(\text{tie among } k)"
        )
        if result.exact:
            terms = [f"{hero.win:.6f}"]
            terms += [
                rf"\tfrac{{1}}{{{k}}}({p:.6f})" for k, p in enumerate(hero.tie_by_ways, 2) if p > 0
            ]
            st.latex(
                rf"\text{{Equity}}_{{\text{{hero}}}} = {' + '.join(terms)} = {hero.equity:.6f}"
            )
            st.markdown(
                "Every conflict-free assignment of hole cards is combined with every completion "
                "of the board. Deals are weighted by the product of the players' range weights; "
                "deals that differ only by a relabelling of suits are evaluated once."
            )
        else:
            st.latex(r"\hat p_N = \frac1N\sum_{i=1}^N Y_i,\qquad \mathrm{SE}=\hat\sigma_Y/\sqrt N")
            st.latex(
                rf"\hat p_{{{result.samples}}} = {hero.equity:.6f},\quad "
                rf"\mathrm{{SE}} = {hero.se:.6f}"
            )
            st.latex(
                r"\text{Wilson: }\frac{\hat p + \frac{z^2}{2N} \pm "
                r"z\sqrt{\frac{\hat p(1-\hat p)}{N} + \frac{z^2}{4N^2}}}"
                r"{1 + \frac{z^2}{N}},\quad z = 1.96"
            )
            st.markdown(
                "The spot exceeds the enumeration budget. With cards to come, each sample Y is the "
                "exact average over the last board card given everything else (conditional Monte "
                "Carlo). The Wilson interval assumes variance p(1-p) and is therefore conservative."
            )


def show_decision(result: decision_service.DecisionResult, utility: bool) -> None:
    """Best action, equity against the range, required equity and the ranked actions."""
    columns = st.columns(4)
    if result.reversed_by_utility:
        st.warning(
            f"Utility changes the decision: expected value prefers {result.risk_neutral_best}, "
            f"the chosen utility prefers {result.best}."
        )
    columns[0].metric("Best action", result.best)
    columns[1].metric("Equity vs range", percent(result.equity))
    if result.required_equity is not None and result.pot_odds is not None:
        columns[2].metric("Break-even equity", percent(result.required_equity))
        columns[3].metric("Pot odds", f"{result.pot_odds:.2f} : 1")
    st.dataframe(
        {
            "Action": [a.action for a in result.actions],
            "EV (chips)": [a.ev for a in result.actions],
            "SD (chips)": [a.sd for a in result.actions],
            "ES 5% (chips)": [a.shortfall for a in result.actions],
            "P(lose chips)": [a.loss_probability for a in result.actions],
            "Certainty equivalent": [a.certainty_equivalent for a in result.actions],
        },
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Profit is relative to folding now. Ranked by "
        + ("certainty equivalent." if utility else "expected value.")
        + f" Tree: {result.nodes:,} nodes, {result.seconds:.2f} s. Equities are exact; "
        "the opponent's behaviour is the frequency model entered above."
    )
    if result.fold_needed:
        st.markdown("**Folds needed for a bluff with no equity**")
        st.dataframe(
            {
                "Action": [name for name, _ in result.fold_needed],
                "Fold frequency": [percent(value) for _, value in result.fold_needed],
            },
            hide_index=True,
        )
    if result.swings:
        bars = list(reversed(result.swings))
        figure = go.Figure()
        for label, end in (("input low", "at_low"), ("input high", "at_high")):
            figure.add_trace(
                go.Bar(
                    y=[b.name for b in bars],
                    x=[getattr(b, end) for b in bars],
                    name=label,
                    orientation="h",
                )
            )
        figure.update_layout(title="Value of the decision as one input moves", barmode="group")
        figure.update_xaxes(title="certainty equivalent (chips)")
        st.plotly_chart(figure, theme=None, key="decision_tornado")
    st.plotly_chart(tree_figure.figure(result.tree), theme=None, key="game_tree")
    with st.expander("Game tree as a table"):
        st.dataframe(
            {
                "Line": [r.path for r in result.tree],
                "Mover": [r.mover for r in result.tree],
                "Probability": [r.probability for r in result.tree],
                "Value (chips)": [r.value for r in result.tree],
                "Hero's choice": [r.chosen for r in result.tree],
            },
            hide_index=True,
        )


def decision_math(
    result: decision_service.DecisionResult, request: decision_service.DecisionRequest
) -> None:
    """Pot-odds and EV formulas with this decision's numbers substituted."""
    substituted = []
    if result.required_equity is not None:
        substituted.append(
            rf"e^*=\frac{{{request.to_call:g}}}{{{request.pot:g}+{request.to_call:g}}}"
            rf"={result.required_equity:.4f},\qquad e={result.equity:.4f}"
        )
    math_panel.show(
        "Backward induction on the abstracted betting tree with exact showdown equities; "
        "the opponent acts by the entered frequencies, applied to the range by hand strength.",
        [
            r"V(n)=\begin{cases}\max_a V(n a) & \text{hero}\\ \sum_a P(a\mid n)\,V(n a) & "
            r"\text{opponent or deck}\\ \text{payoff} & \text{terminal}\end{cases}",
            r"\mathrm{EV(call)}=e\,(P+C)-C,\qquad e^*=\frac{C}{P+C}",
        ],
        substituted,
    )


def posterior(opponent: str, known: str, board: str) -> range_service.RangeView | None:
    """The opponent's range after the actions entered, or None if none were."""
    cards_on_board = cards_service.split(board)
    steps = []
    for street, length in zip(("preflop", "flop", "turn", "river"), (0, 3, 4, 5), strict=True):
        action = str(st.session_state[f"act_{street}"])
        if action == "-":
            continue
        if len(cards_on_board) < length:
            raise ValueError(f"the board is too short for a {street} action")
        steps.append(range_service.RangeAction(action, "".join(cards_on_board[:length])))
    if not steps:
        return None
    views = range_service.update_range(
        opponent, steps, player=str(st.session_state["act_player"]), dead=known
    )
    return views[-1]


def draw_table(request: equity_service.EquityRequest) -> None:
    """Draw the poker table with hero, opponents and board."""
    seats = [
        table_figure.Seat(
            "Hero",
            str(st.session_state["hero_position"]),
            float(st.session_state["stack"]),
            request.hand,
        )
    ]
    for number, text in enumerate(request.ranges, 1):
        known = len(text.replace(" ", "")) == 4 and "+" not in text and "," not in text
        try:
            shown = " ".join(cards_service.split(text)) if known else ""
        except ValueError:
            shown = ""
        seats.append(
            table_figure.Seat(
                f"Opponent {number}",
                str(st.session_state["villain_position"]) if number == 1 else "",
                float(st.session_state["villain_stack"]),
                shown,
                "" if shown else f"range: {text[:24]}{'...' if len(text) > 24 else ''}",
            )
        )
    pot = float(st.session_state["pot"]) if st.session_state["decide"] else None
    st.plotly_chart(table_figure.figure(seats, request.board, pot), theme=None, key="table")


def run() -> None:
    """Read the inputs, update the opponent range by the entered actions, and show the results."""
    opponents = [t for t in str(st.session_state["opponents"]).splitlines() if t.strip()]
    hand, board = str(st.session_state["hand"]), str(st.session_state["board"])
    dead = str(st.session_state["dead"])
    try:
        updated = None
        if any(st.session_state[f"act_{s}"] != "-" for s in ("preflop", "flop", "turn", "river")):
            if len(opponents) != 1:
                raise ValueError("actions update the range of exactly one opponent")
            updated = posterior(opponents[0], f"{hand} {dead}".replace(" ", ""), board)
        ranges = tuple(opponents) if updated is None else (updated.expression,)
        request = equity_service.EquityRequest(
            hand=hand,
            ranges=ranges,
            board=board,
            dead=dead,
            budget=int(st.session_state["budget"]),
            samples=int(st.session_state["samples"]),
            seed=int(st.session_state["seed"]),
        )
        with st.spinner("Computing..."):
            outcome = compute(request)
            parts = compute_breakdown(request) if st.session_state["breakdown"] else None
    except ValueError as error:
        st.error(str(error))
        return
    cards.text_row(hand, "Hero")
    cards.text_row(board, "Board")
    draw_table(request)
    if updated is not None:
        st.caption(
            f"Opponent range after the entered actions: {updated.live_combos} combos, "
            f"{updated.effective_combos:.0f} effective."
        )
    names = ["Summary", "Charts", "Show the math"]
    with_decision = bool(st.session_state["decide"])
    tabs = st.tabs([*names, "Decision"] if with_decision else names)
    summary, charts, math_tab = tabs[:3]
    if with_decision:
        with tabs[3]:
            if len(request.ranges) != 1:
                st.error("The decision tree handles exactly one opponent.")
            else:
                show_betting(request)
    with summary:
        show_summary(outcome)
        show_bars(outcome)
    with charts:
        if st.session_state["live"]:
            try:
                show_live(request, outcome)
            except ValueError as error:
                st.error(str(error))
        if parts is None:
            st.caption("Breakdown not requested.")
        else:
            show_charts(parts)
    with math_tab:
        show_math(outcome)


def show_betting(spot: equity_service.EquityRequest) -> None:
    """Solve the betting tree for the entered situation and show the decision."""
    buckets = str(st.session_state["buckets"])
    utility = str(st.session_state["utility"])
    try:
        request = decision_service.DecisionRequest(
            hand=spot.hand,
            villain_range=spot.ranges[0],
            board=spot.board,
            dead=spot.dead,
            pot=float(st.session_state["pot"]),
            to_call=float(st.session_state["to_call"]),
            stack=float(st.session_state["stack"]),
            villain_stack=float(st.session_state["villain_stack"]),
            hero_in_position=bool(st.session_state["position"]),
            fold_to_bet=float(st.session_state["fold_freq"]),
            raise_vs_bet=float(st.session_state["raise_freq"]),
            bet_when_checked_to=float(st.session_state["bet_freq"]),
            bluff_share=float(st.session_state["bluffs"]),
            bet_sizes=tuple(float(s) for s in st.session_state["sizes"]),
            buckets=None if buckets == "exact" else int(buckets),
            gamma={"risk neutral": None, "log": 1.0}.get(utility, 2.0),
            bankroll=float(st.session_state["bankroll"]),
        )
        decision = compute_decision(request)
    except ValueError as error:
        st.error(str(error))
    else:
        show_decision(decision, utility != "risk neutral")
        decision_math(decision, request)


st.title("Hand Analyzer")
state.init(PAGE, DEFAULTS, CHOICES)
cards.picker("the hero hand", "hand", ("board", "dead"), 2)
cards.picker("the board", "board", ("hand", "dead"), 5)
cards.picker("dead cards", "dead", ("hand", "board"), 12)
with st.form("spot"):
    st.text_input("Hero hand", key="hand", help="Two cards, e.g. AsKs")
    st.text_area(
        "Opponents (one range per line)",
        key="opponents",
        help="e.g. QhQd, or 'QQ+, AKs', or 'random'. A token may carry a weight: AKo:0.5",
    )
    st.text_input("Board (0-5 cards)", key="board")
    st.text_input("Dead cards", key="dead")
    with st.expander("Seats and the opponent's actions so far"):
        left, right = st.columns(2)
        left.selectbox("Hero position", POSITIONS, key="hero_position")
        right.selectbox("First opponent's position", POSITIONS, key="villain_position")
        left.number_input("Hero's stack behind", min_value=0.0, key="stack")
        right.number_input("First opponent's stack behind", min_value=0.0, key="villain_stack")
        st.selectbox("Opponent type", range_service.STYLES, key="act_player")
        columns = st.columns(4)
        for column, street in zip(columns, ("preflop", "flop", "turn", "river"), strict=True):
            column.selectbox(street.capitalize(), STREET_ACTIONS, key=f"act_{street}")
        st.caption(
            "Any action entered updates the first opponent's range by Bayes' rule, with the "
            "range above as the prior."
        )
    with st.expander("Computation settings"):
        st.number_input("Enumeration budget (cases)", min_value=0, step=1_000_000, key="budget")
        st.number_input(
            "Monte Carlo samples",
            min_value=equity_service.MIN_SAMPLES,
            max_value=equity_service.MAX_SAMPLES,
            key="samples",
        )
        st.number_input("Seed", min_value=0, key="seed")
        st.checkbox("Live convergence chart (plain Monte Carlo)", key="live")
    with st.expander("Betting situation (flop or later, one opponent)"):
        st.checkbox("Analyse the betting decision", key="decide")
        left, right = st.columns(2)
        left.number_input("Pot incl. bet faced", min_value=1.0, key="pot")
        right.number_input("To call", min_value=0.0, key="to_call")
        right.checkbox("Hero is in position", key="position")
        left.slider("Opponent folds to a bet", 0.0, 0.9, step=0.05, key="fold_freq")
        right.slider("Opponent raises a bet", 0.0, 0.5, step=0.05, key="raise_freq")
        left.slider("Opponent bets when checked to", 0.0, 1.0, step=0.05, key="bet_freq")
        right.slider("Bluff share of those bets", 0.0, 1.0, step=0.05, key="bluffs")
        st.multiselect("Bet sizes (share of pot)", CHOICES["sizes"], key="sizes")
        left.select_slider("Next-card buckets", CHOICES["buckets"], key="buckets")
        right.selectbox("Utility", CHOICES["utility"], key="utility")
        right.number_input("Bankroll", min_value=1.0, key="bankroll")
    st.checkbox("Exact breakdown charts and outs", key="breakdown")
    submitted = st.form_submit_button("Compute equity", type="primary", key="compute")
state.scenarios(PAGE, list(DEFAULTS))

if submitted:
    state.share(list(DEFAULTS))
    run()

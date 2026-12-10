"""Experiments of the decision engine: E3.2 abstraction and E3.3 utility reversals."""

import math
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from typing import Final

import numpy as np
import numpy.typing as npt
import pandas as pd
import plotly.graph_objects as go
from scipy import optimize, stats

from pokerlab.core.game_state import GameState
from pokerlab.core.notation import format_cards, parse_range
from pokerlab.decision.betting import Abstraction, TreeBuilder
from pokerlab.decision.game_tree import solve
from pokerlab.decision.policy import FrequencyPolicy
from pokerlab.decision.utility import Utility
from pokerlab.decision.whatif import Scenario, evaluate
from pokerlab.experiments.export import ExperimentOutput

FloatArray = npt.NDArray[np.float64]
SEED: Final = 20261205
RANGES: Final = (
    "77+, ATs+, KQs, AJo+",
    "22+, A2s+, KTs+, QTs+, JTs, T9s, 98s, ATo+, KQo",
    "random",
)
POT: Final = 100.0
STACK: Final = 200.0
REFERENCE: Final = Abstraction(bet_sizes=(0.33, 0.5, 0.75, 1.0), max_raises=1, buckets=None)


@dataclass(frozen=True)
class E3Config:
    """Sizes and seed of E3.2-E3.3."""

    spots: int = 30
    buckets: tuple[int, ...] = (1, 2, 4, 8, 16)
    size_sets: tuple[tuple[float, ...], ...] = ((0.75,), (0.5, 1.0), (0.33, 0.75, 1.0))
    equity_points: int = 81
    stake_points: int = 99
    seed: int = SEED

    @staticmethod
    def quick() -> "E3Config":
        """Small sizes for checking."""
        return E3Config(
            spots=3, buckets=(1, 4), size_sets=((0.75,),), equity_points=21, stake_points=19
        )


@dataclass(frozen=True)
class RandomSpot:
    """A random post-flop state and the villain's range."""

    state: GameState
    villain: str


def random_spots(count: int, seed: int) -> list[RandomSpot]:
    """Random turn spots: hero checked to in position, pot 100, stacks 200."""
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(32,)))
    spots = []
    for i in range(count):
        cards = [int(c) for c in rng.choice(52, size=6, replace=False)]
        state = GameState((cards[0], cards[1]), tuple(cards[2:]), POT, 0.0, STACK, STACK)
        spots.append(RandomSpot(state, RANGES[i % len(RANGES)]))
    return spots


def _run(spot: RandomSpot, abstraction: Abstraction) -> tuple[float, str, int, float]:
    """Value, root action, node count and wall time, with nothing cached beforehand."""
    start = time.perf_counter()
    builder = TreeBuilder(spot.state, parse_range(spot.villain), FrequencyPolicy(), abstraction)
    solved = solve(builder.build())
    seconds = time.perf_counter() - start
    assert solved.choice is not None
    return solved.value, builder.root_actions()[solved.choice].label, builder.nodes, seconds


def _mean_interval(values: Sequence[float]) -> tuple[float, float]:
    x = np.asarray(values, dtype=np.float64)
    if x.size < 2:
        return float(x.mean()), math.nan
    half = stats.t.ppf(0.975, x.size - 1) * x.std(ddof=1) / math.sqrt(x.size)
    return float(x.mean()), float(half)


def abstraction_accuracy(config: E3Config) -> ExperimentOutput:
    """E3.2: error and run time of card and action abstractions against the full tree."""
    variants: list[tuple[str, str, Abstraction]] = [
        (
            "cards",
            f"{k} buckets",
            Abstraction(bet_sizes=REFERENCE.bet_sizes, max_raises=1, buckets=k),
        )
        for k in config.buckets
    ]
    variants += [
        (
            "actions",
            ", ".join(f"{s:g}" for s in sizes) + " + all-in",
            Abstraction(bet_sizes=sizes, max_raises=1, buckets=None),
        )
        for sizes in config.size_sets
    ]
    spots = random_spots(config.spots, config.seed)
    _run(spots[0], Abstraction(bet_sizes=(1.0,), buckets=2))  # compile before timing
    rows = []
    for index, spot in enumerate(spots):
        truth, action, nodes, seconds = _run(spot, REFERENCE)
        for family, name, abstraction in [("reference", "full", REFERENCE), *variants]:
            value, chosen, size, elapsed = (
                (truth, action, nodes, seconds)
                if family == "reference"
                else _run(spot, abstraction)
            )
            rows.append(
                {
                    "spot": index,
                    "hero": format_cards(spot.state.hero),
                    "board": format_cards(spot.state.board),
                    "villain": spot.villain,
                    "family": family,
                    "variant": name,
                    "value": value,
                    "error_pct_pot": 100 * abs(value - truth) / POT,
                    "signed_error_pct_pot": 100 * (value - truth) / POT,
                    "same_action": chosen == action,
                    "nodes": size,
                    "seconds": elapsed,
                }
            )
    table = pd.DataFrame(rows)
    aggregate = []
    for _, group in table.groupby(["family", "variant"], sort=False):
        family, name = str(group["family"].iloc[0]), str(group["variant"].iloc[0])
        error, error_half = _mean_interval(group["error_pct_pot"].tolist())
        signed, signed_half = _mean_interval(group["signed_error_pct_pot"].tolist())
        seconds_mean, seconds_half = _mean_interval(group["seconds"].tolist())
        aggregate.append(
            {
                "family": family,
                "variant": name,
                "mean_abs_error_pct_pot": error,
                "error_half_width": error_half,
                "max_abs_error_pct_pot": float(group["error_pct_pot"].max()),
                "mean_signed_error_pct_pot": signed,
                "signed_half_width": signed_half,
                "action_agreement": float(group["same_action"].mean()),
                "mean_nodes": float(group["nodes"].mean()),
                "mean_seconds": seconds_mean,
                "seconds_half_width": seconds_half,
            }
        )
    summary = pd.DataFrame(aggregate)
    figure = go.Figure()
    for family, label in (
        ("cards", "card buckets"),
        ("actions", "bet sizes"),
        ("reference", "full tree"),
    ):
        part = summary[summary["family"] == family]
        names = part["variant"].str.replace(" buckets", "", regex=False)
        names = names.str.replace(" + all-in", "", regex=False)
        figure.add_trace(
            go.Scatter(
                x=part["mean_seconds"].tolist(),
                y=part["mean_abs_error_pct_pot"].tolist(),
                error_y={"type": "data", "array": part["error_half_width"].tolist()},
                mode="markers+text",
                text=names.tolist() if family != "reference" else ["full"],
                textposition="middle right",
                name=label,
            )
        )
    figure.update_xaxes(
        type="log",
        title="mean solve time (s)",
        tickvals=[0.02, 0.03, 0.05, 0.1, 0.2],
        exponentformat="none",
        range=[math.log10(0.015), math.log10(0.4)],
    )
    figure.update_yaxes(title="mean |EV error| (% of pot)")
    figure.update_layout(title=f"E3.2 Abstraction error against run time ({config.spots} spots)")
    return ExperimentOutput(
        "E3.2",
        config.seed,
        {
            **asdict(config),
            "pot": POT,
            "stack": STACK,
            "ranges": list(RANGES),
            "reference": asdict(REFERENCE),
        },
        {"aggregate": summary.to_dict("records")},
        {"E3.2_abstraction": figure},
        {"E3.2_by_spot": table, "E3.2_summary": summary},
    )


# --- E3.3 ------------------------------------------------------------------------------

POT_WITH_BET: Final = 140.0
CALL: Final = 40.0
GAMMAS: Final = (0.5, 1.0, 2.0, 4.0)


def indifference_equity(stake_share: float, gamma: float, odds: float) -> float:
    """Equity at which CRRA utility is indifferent between calling and folding.

    The call risks ``stake_share`` s of wealth to win ``odds`` * s of wealth:
    e u(1 + odds s) + (1 - e) u(1 - s) = u(1).
    """
    utility = Utility(gamma, 1.0)
    win, lose = utility.of([odds * stake_share, -stake_share])
    return float(-lose / (win - lose))


def utility_reversals(config: E3Config) -> ExperimentOutput:
    """E3.3: where risk aversion reverses the risk-neutral decision."""
    odds = POT_WITH_BET / CALL
    neutral = CALL / (POT_WITH_BET + CALL)
    stakes = np.linspace(0.01, 0.99, config.stake_points)
    boundary = pd.DataFrame(
        [
            {
                "gamma": gamma,
                "stake_share": float(s),
                "indifference_equity": indifference_equity(float(s), gamma, odds),
                "risk_neutral_equity": neutral,
            }
            for gamma in GAMMAS
            for s in stakes
        ]
    )
    # Check the closed form against root-finding on the decision engine's own evaluation.
    gaps = []
    for share in (0.05, 0.3, 0.8):
        wealth = CALL / share

        def advantage(e: float, wealth: float = wealth) -> float:
            scenario = Scenario(POT_WITH_BET - CALL, CALL, bluff=e, raise_to=CALL)
            utility = Utility(1.0, wealth)
            return utility.value_of(scenario.lottery("call"))

        root = optimize.brentq(advantage, 1e-9, 1 - 1e-9, xtol=1e-14)
        gaps.append(abs(float(root) - indifference_equity(share, 1.0, odds)))

    figure = go.Figure()
    for gamma in GAMMAS:
        part = boundary[boundary["gamma"] == gamma]
        label = "log utility" if gamma == 1.0 else f"CRRA gamma = {gamma:g}"
        figure.add_trace(
            go.Scatter(
                x=part["stake_share"].tolist(),
                y=part["indifference_equity"].tolist(),
                mode="lines",
                name=label,
            )
        )
    figure.add_hline(y=neutral, line_dash="dash", annotation_text="risk neutral")
    figure.update_xaxes(title="call / bankroll")
    figure.update_yaxes(title="equity needed to call", range=[0, 1])
    figure.update_layout(title="E3.3 Calls reversed by risk aversion (pot 140, call 40)")

    # Call or raise: map where log utility picks another action than expected value.
    base = Scenario(100.0, 40.0, bluff=0.3, called_equity=0.35, raise_to=200.0)
    folds = np.linspace(0.0, 1.0, config.equity_points)
    shares = np.linspace(0.01, 0.99, config.stake_points)
    codes = {"fold": 0, "call": 1, "raise": 2}
    rows = []
    for share in shares:
        wealth = base.raise_to / share
        for fold in folds:
            scenario = Scenario(
                100.0, 40.0, bluff=0.3, fold=float(fold), called_equity=0.35, raise_to=200.0
            )
            by_ev = evaluate(scenario).best
            by_log = evaluate(scenario, Utility(1.0, float(wealth))).best
            rows.append(
                {
                    "fold": float(fold),
                    "raise_over_bankroll": float(share),
                    "risk_neutral": by_ev,
                    "log_utility": by_log,
                    "reversed": by_ev != by_log,
                }
            )
    grid = pd.DataFrame(rows)
    z = np.array(
        [
            codes[b] if r else math.nan
            for b, r in zip(grid["log_utility"], grid["reversed"], strict=True)
        ]
    ).reshape(shares.size, folds.size)
    heat = go.Figure(
        go.Heatmap(
            x=folds.tolist(),
            y=shares.tolist(),
            z=z.tolist(),
            zmin=0,
            zmax=2,
            colorscale=[
                [0, "#999999"],
                [0.33, "#999999"],
                [0.34, "#0072B2"],
                [0.66, "#0072B2"],
                [0.67, "#D55E00"],
                [1, "#D55E00"],
            ],
            showscale=False,
        )
    )
    heat.update_xaxes(title="fold probability facing a raise to 200")
    heat.update_yaxes(title="raise / bankroll")
    heat.update_layout(
        title="E3.3 Shaded: expected value raises, log utility calls", margin={"b": 80}
    )
    reversed_share = float(grid["reversed"].mean())

    def indifference(wealth_share: float | None) -> float:
        """Fold probability at which raise and call are worth the same."""

        def advantage(f: float) -> float:
            scenario = replace(base, fold=f)
            utility = Utility()
            if wealth_share is not None:
                utility = Utility(1.0, base.raise_to / wealth_share)
            return utility.value_of(scenario.lottery("raise")) - utility.value_of(
                scenario.lottery("call")
            )

        return float(optimize.brentq(advantage, 0.0, 1.0, xtol=1e-12))

    reversed_cells = grid[grid["reversed"]]
    if not (
        (reversed_cells["risk_neutral"] == "raise") & (reversed_cells["log_utility"] == "call")
    ).all():
        heat.update_layout(title="E3.3 Shaded: log utility reverses the expected-value choice")
    summary = {
        "risk_neutral_required_equity": neutral,
        "log_required_equity": {
            f"{s:g}": indifference_equity(s, 1.0, odds) for s in (0.01, 0.1, 0.25, 0.5, 0.9)
        },
        "consistency_gap_closed_form_vs_engine": max(gaps),
        "risk_neutral_indifference_fold": indifference(None),
        "log_indifference_fold": {f"{s:g}": indifference(s) for s in (0.01, 0.1, 0.25, 0.5)},
        "reversed_share_of_call_raise_grid": reversed_share,
        "reversals": grid[grid["reversed"]]
        .groupby(["risk_neutral", "log_utility"])
        .size()
        .reset_index(name="cells")
        .to_dict("records"),
        "smallest_stake_with_reversal": float(grid[grid["reversed"]]["raise_over_bankroll"].min()),
    }
    return ExperimentOutput(
        "E3.3",
        config.seed,
        {
            **asdict(config),
            "pot_with_bet": POT_WITH_BET,
            "call": CALL,
            "gammas": list(GAMMAS),
            "scenario": asdict(base),
        },
        summary,
        {"E3.3_call_threshold": figure, "E3.3_reversal_map": heat},
        {"E3.3_thresholds": boundary, "E3.3_reversal_grid": grid},
    )

"""Experiments of the tournament engine, E6.1-E6.3.

Run times depend on the machine and are the only outputs not reproduced bit for bit.
"""

import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import partial
from typing import Final

import numpy as np
import numpy.typing as npt
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats

from pokerlab.experiments.export import ExperimentOutput
from pokerlab.experiments.plotting_style import COLORWAY
from pokerlab.opponent.ranges import cell_label
from pokerlab.tournament import icm_naive, malmuth_weitzman
from pokerlab.tournament.icm_dp import finishing_probabilities, icm
from pokerlab.tournament.icm_mc import sample_icm
from pokerlab.tournament.icm_pushfold import (
    Equilibrium,
    solve_blinds,
    solve_three_handed,
)
from pokerlab.tournament.risk_premium import all_in
from pokerlab.tournament.simulator import simulate_places

FloatArray = npt.NDArray[np.float64]
SEED: Final = 20261205
PRIZES: Final = (50.0, 30.0, 20.0)
STRUCTURES: Final[dict[str, tuple[float, ...]]] = {
    "winner takes all": (100.0,),
    "65/35": (65.0, 35.0),
    "50/30/20": PRIZES,
    "three equal seats": (100 / 3, 100 / 3, 100 / 3),
}
DISTRIBUTIONS: Final[dict[str, tuple[int, ...]]] = {
    "50/30/20": (50, 30, 20),
    "90/5/5": (90, 5, 5),
    "40/30/20/10": (40, 30, 20, 10),
    "60/25/10/5": (60, 25, 10, 5),
    "30/25/20/12/8/5": (30, 25, 20, 12, 8, 5),
}
RANKS: Final = list("AKQJT98765432")


@dataclass(frozen=True)
class E6Config:
    """Field sizes, samples and seed of E6.1-E6.3."""

    naive_players: tuple[int, ...] = (3, 4, 5, 6, 7, 8, 9, 10)
    exact_players: tuple[int, ...] = (3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20)
    large_players: tuple[int, ...] = (50, 100, 500)
    samples: tuple[int, ...] = (10_000, 100_000)
    replicates: int = 30
    tournaments: int = 100_000
    hero_stacks: tuple[int, ...] = tuple(range(500, 6001, 250))
    three_handed: bool = True
    seed: int = SEED

    @staticmethod
    def quick() -> "E6Config":
        """Small sizes for checking."""
        return E6Config(
            naive_players=(3, 5),
            exact_players=(3, 5, 8),
            large_players=(30,),
            samples=(2_000,),
            replicates=3,
            tournaments=2_000,
            hero_stacks=(1000, 3000, 5000),
            three_handed=False,
        )


def _rng(seed: int, *key: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=key))


def _timed(function: Callable[[], object], repeats: int = 3) -> float:
    best = math.inf
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        best = min(best, time.perf_counter() - start)
    return best


def _interval(values: npt.ArrayLike) -> tuple[float, float]:
    x = np.asarray(values, dtype=np.float64)
    half = stats.t.ppf(0.975, x.size - 1) * np.std(x, ddof=1) / math.sqrt(x.size)
    return float(np.mean(x)), float(half)


def methods(config: E6Config) -> ExperimentOutput:
    """E6.1: speed and accuracy of the three ICM methods as the field grows."""
    rows = []
    finishing_probabilities([1, 1])  # compile before timing
    sizes = sorted({*config.exact_players, *config.large_players})
    for n in sizes:
        stacks = _rng(config.seed, 61, n).integers(1, 101, n).astype(np.float64)
        prizes = PRIZES[: min(3, n)]
        exact = None
        if n in config.exact_players:
            exact = icm(stacks, prizes).equity
            rows.append(
                {
                    "players": n,
                    "method": "subset programme",
                    "seconds": _timed(partial(icm, stacks, prizes)),
                    "rmse_pct_pool": 0.0,
                    "max_abs_error": 0.0,
                }
            )
        if n in config.naive_players:
            found = icm_naive.equities(stacks, prizes)
            assert exact is not None
            rows.append(
                {
                    "players": n,
                    "method": "enumeration",
                    "seconds": _timed(
                        partial(icm_naive.equities, stacks, prizes), 3 if n < 9 else 1
                    ),
                    "rmse_pct_pool": 100
                    / sum(prizes)
                    * float(np.sqrt(np.mean((found - exact) ** 2))),
                    "max_abs_error": float(np.max(np.abs(found - exact))),
                }
            )
        for samples in config.samples:
            errors, spreads, seconds = [], [], []
            for r in range(config.replicates):
                rng = _rng(config.seed, 62, n, samples, r)
                start = time.perf_counter()
                result = sample_icm(stacks, prizes, samples, rng)
                seconds.append(time.perf_counter() - start)
                spreads.append(float(np.sqrt(np.mean(result.standard_error**2))))
                if exact is not None:
                    errors.append(float(np.mean((result.equity - exact) ** 2)))
            scale = 100 / sum(prizes)
            rows.append(
                {
                    "players": n,
                    "method": f"Monte Carlo, {samples:,}",
                    "seconds": float(np.median(seconds)),
                    "rmse_pct_pool": scale * math.sqrt(np.mean(errors)) if errors else math.nan,
                    "reported_se_pct_pool": scale * float(np.mean(spreads)),
                }
            )
    table = pd.DataFrame(rows)
    figure = make_subplots(
        rows=1, cols=2, subplot_titles=("Time", "Error"), horizontal_spacing=0.14
    )
    for k, name in enumerate(dict.fromkeys(table["method"])):
        part = table[table["method"] == name]
        figure.add_trace(
            go.Scatter(
                x=part["players"],
                y=part["seconds"],
                name=name,
                legendgroup=name,
                mode="lines+markers",
                line={"color": COLORWAY[k]},
            ),
            row=1,
            col=1,
        )
        if name.startswith("Monte"):
            figure.add_trace(
                go.Scatter(
                    x=part["players"],
                    y=part["reported_se_pct_pool"],
                    name=name,
                    legendgroup=name,
                    showlegend=False,
                    mode="lines+markers",
                    line={"color": COLORWAY[k]},
                ),
                row=1,
                col=2,
            )
    figure.update_xaxes(type="log", title="players")
    figure.update_yaxes(type="log", dtick=1, exponentformat="power")
    figure.update_yaxes(title="seconds", row=1, col=1)
    figure.update_yaxes(title="standard error (% of pool)", row=1, col=2)
    figure.update_layout(title="E6.1 Enumeration, subset programme and sampling")
    return ExperimentOutput(
        "E6.1",
        config.seed,
        asdict(config),
        {"methods": table.to_dict("records")},
        {"E6.1_methods": figure},
        {"E6.1_methods": table},
    )


def harville_bias(config: E6Config) -> ExperimentOutput:
    """E6.2: Malmuth-Harville and Malmuth-Weitzman against simulated tournaments."""
    rows, money = [], []
    for d, (label, stacks) in enumerate(DISTRIBUTIONS.items()):
        runs = np.stack(
            [
                simulate_places(stacks, config.tournaments, _rng(config.seed, 63, d, r))
                / config.tournaments
                for r in range(config.replicates)
            ]
        )
        harville = finishing_probabilities(stacks)
        weitzman = malmuth_weitzman.finishing_probabilities(stacks)
        prizes = np.zeros(len(stacks))
        prizes[: len(PRIZES)] = PRIZES
        equity = runs @ prizes
        for i, chips in enumerate(stacks):
            for place in range(len(stacks)):
                mean, half = _interval(runs[:, i, place])
                rows.append(
                    {
                        "stacks": label,
                        "player": i,
                        "chips": chips,
                        "place": place + 1,
                        "simulated": mean,
                        "half_width": half,
                        "harville": harville[i, place],
                        "weitzman": weitzman[i, place],
                    }
                )
            mean, half = _interval(equity[:, i])
            money.append(
                {
                    "stacks": label,
                    "player": i,
                    "chips": chips,
                    "simulated": mean,
                    "half_width": half,
                    "harville_minus_simulated": float(harville[i] @ prizes) - mean,
                    "weitzman_minus_simulated": float(weitzman[i] @ prizes) - mean,
                }
            )
    places = pd.DataFrame(rows)
    equities = pd.DataFrame(money)
    figure = go.Figure()
    positions = list(range(len(equities)))
    ticks = [f"{c}" for c in equities["chips"]]
    for k, (column, name) in enumerate(
        (
            ("harville_minus_simulated", "Malmuth-Harville"),
            ("weitzman_minus_simulated", "Malmuth-Weitzman"),
        )
    ):
        figure.add_trace(
            go.Bar(x=positions, y=equities[column], name=name, marker={"color": COLORWAY[k]})
        )
    start = 0
    for label, stacks in DISTRIBUTIONS.items():
        figure.add_annotation(
            x=start + (len(stacks) - 1) / 2,
            y=1.08 if start % 2 == 0 else 1.01,
            yref="paper",
            text=label,
            showarrow=False,
            font={"size": 10},
        )
        if start:
            figure.add_vline(x=start - 0.5, line={"color": "#999999", "width": 1})
        start += len(stacks)
    figure.update_xaxes(
        tickmode="array", tickvals=positions, ticktext=ticks, title="player's chips", tickangle=-90
    )
    figure.update_yaxes(title="model minus simulated equity (% of pool)")
    figure.update_layout(
        title="E6.2 Equity bias against simulated all-in tournaments (50/30/20)",
        barmode="group",
        margin={"t": 90},
    )
    return ExperimentOutput(
        "E6.2",
        config.seed,
        asdict(config),
        {"equity": equities.to_dict("records")},
        {"E6.2_bias": figure},
        {"E6.2_places": places, "E6.2_equity": equities},
    )


def _grids(chips: Equilibrium, money: Equilibrium, names: list[str], title: str) -> go.Figure:
    figure = make_subplots(
        rows=len(names),
        cols=2,
        subplot_titles=[f"{n}, {kind}" for n in names for kind in ("chips", "ICM")],
        horizontal_spacing=0.08,
        vertical_spacing=0.12,
    )
    for row, name in enumerate(names, 1):
        for column, solved in enumerate((chips, money), 1):
            figure.add_trace(
                go.Heatmap(
                    z=solved.strategies[name].reshape(13, 13),
                    x=RANKS,
                    y=RANKS,
                    text=[[cell_label(r, c) for c in range(13)] for r in range(13)],
                    coloraxis="coloraxis",
                    xgap=0.5,
                    ygap=0.5,
                ),
                row=row,
                col=column,
            )
    figure.update_xaxes(type="category", tickfont={"size": 8}, dtick=1, tickangle=0)
    figure.update_yaxes(type="category", autorange="reversed", tickfont={"size": 8}, dtick=1)
    figure.update_layout(
        title=title,
        coloraxis={"colorscale": "Viridis", "cmin": 0, "cmax": 1},
        height=90 + 290 * len(names),
    )
    return figure


def risk_premiums(config: E6Config) -> ExperimentOutput:
    """E6.3: risk premium by stack distribution and payouts, and its effect on push/fold."""
    rows = []
    for hero in config.hero_stacks:
        rest = (10_000 - 3_000 - hero) / 2
        stacks = (float(hero), 3000.0, rest, rest)
        for name, prizes in STRUCTURES.items():
            spot = all_in(stacks, prizes, 0, 1)
            rows.append(
                {
                    "hero_chips": hero,
                    "villain_chips": 3000,
                    "other_chips_each": rest,
                    "payouts": name,
                    "chip_required": spot.chip_required,
                    "icm_required": spot.required,
                    "risk_premium": spot.risk_premium,
                    "bubble_factor": spot.bubble_factor,
                }
            )
    premiums = pd.DataFrame(rows)
    figure = go.Figure()
    for k, name in enumerate(STRUCTURES):
        part = premiums[premiums["payouts"] == name]
        figure.add_trace(
            go.Scatter(
                x=part["hero_chips"],
                y=100 * part["risk_premium"],
                name=name,
                mode="lines+markers",
                line={"color": COLORWAY[k]},
            )
        )
    figure.update_xaxes(title="hero's chips (of 10,000; villain has 3,000)")
    figure.update_yaxes(title="risk premium (percentage points)")
    figure.update_layout(title="E6.3 Risk premium of calling an all-in, four players")
    solutions = []
    figures = {"E6.3_risk_premium": figure}
    tables = {"E6.3_risk_premium": premiums}
    games: list[tuple[str, tuple[float, ...]]] = [
        ("four equal stacks", (10.0, 10.0, 10.0, 10.0)),
        ("short stack waiting", (10.0, 10.0, 10.0, 2.0)),
    ]
    forms = ["small blind v big blind"] + (["three-handed"] if config.three_handed else [])
    for label, field in games:
        for form in forms:
            solve = solve_blinds if form == forms[0] else solve_three_handed
            chips = solve(field, None)
            money = solve(field, PRIZES)
            for payoff, solved in (("chips", chips), ("ICM", money)):
                for decision, share in solved.shares.items():
                    solutions.append(
                        {
                            "field": label,
                            "format": form,
                            "payoff": payoff,
                            "decision": decision,
                            "share": share,
                            "largest_gain_over_total": max(solved.gains) / solved.total,
                            "iterations": solved.iterations,
                            "converged": solved.converged,
                        }
                    )
            if label == games[0][0] and form == forms[0]:
                figures["E6.3_push_fold"] = _grids(
                    chips,
                    money,
                    ["small blind push", "big blind call"],
                    "E6.3 Blind against blind on the bubble, 10 bb each (50/30/20)",
                )
    pushfold = pd.DataFrame(solutions)
    tables["E6.3_push_fold"] = pushfold
    return ExperimentOutput(
        "E6.3",
        config.seed,
        asdict(config),
        {"push_fold": pushfold.to_dict("records")},
        figures,
        tables,
    )

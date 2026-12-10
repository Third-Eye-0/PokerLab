"""Experiments of game theory, E5.1-E5.5, with the settings registered for each.

Exploitability is in thousandths of the ante per hand (mbb/hand). Wall-clock columns
depend on the machine and are the only outputs not reproduced bit for bit.
"""

import math
import time
from dataclasses import asdict, dataclass
from typing import Final

import numpy as np
import numpy.typing as npt
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from pokerlab.experiments.export import ExperimentOutput
from pokerlab.experiments.plotting_style import COLORWAY
from pokerlab.game_theory.best_response import best_response, combine, game_value
from pokerlab.game_theory.cfr import VANILLA, Solver
from pokerlab.game_theory.cfr_plus import CFR_PLUS
from pokerlab.game_theory.dcfr import DCFR, LINEAR_CFR
from pokerlab.game_theory.exploitability import bracket, exploitability, milli_blinds
from pokerlab.game_theory.fictitious_play import FictitiousPlay
from pokerlab.game_theory.games.kuhn import Kuhn
from pokerlab.game_theory.games.leduc import Leduc
from pokerlab.game_theory.games.pushfold import PushFold, solve_cfr, solve_lp
from pokerlab.game_theory.mccfr import (
    SCHEMES,
    MonteCarloSolver,
    exact_regrets,
    regret_estimates,
)
from pokerlab.game_theory.rnr import restricted_response
from pokerlab.game_theory.sequence_form_lp import reach_weights
from pokerlab.game_theory.sequence_form_lp import solve_lp as solve_tree
from pokerlab.game_theory.tree import Tree, build
from pokerlab.opponent.ranges import cell_label

FloatArray = npt.NDArray[np.float64]
SEED: Final = 20261205
GAMES: Final = ("kuhn", "leduc")
VARIANTS: Final = (VANILLA, CFR_PLUS, DCFR, LINEAR_CFR)
RANKS: Final = list("AKQJT98765432")


@dataclass(frozen=True)
class E5Config:
    """Iterations, seeds and sizes of E5.1-E5.5."""

    kuhn_iterations: int = 100_000
    leduc_iterations: int = 10_000
    sampled_iterations: int = 100_000
    seeds: int = 30
    checkpoints: int = 30
    variance_samples: int = 200_000
    wall_plus: int = 2_000
    wall_external: int = 300_000
    wall_outcome: int = 1_000_000
    stacks: tuple[int, ...] = tuple(range(5, 26))
    shown_stacks: tuple[int, ...] = (5, 10, 15, 25)
    cross_check_stacks: tuple[int, ...] = (5, 10, 15, 20, 25)
    cross_check_iterations: int = 2_000
    hands: tuple[int, ...] = (200, 2_000)
    steps: int = 20
    seed: int = SEED

    @staticmethod
    def quick() -> "E5Config":
        """Small sizes for checking."""
        return E5Config(
            kuhn_iterations=1_000,
            leduc_iterations=200,
            sampled_iterations=1_000,
            seeds=3,
            checkpoints=12,
            variance_samples=5_000,
            wall_plus=50,
            wall_external=2_000,
            wall_outcome=5_000,
            stacks=(5, 10, 15),
            shown_stacks=(5, 15),
            cross_check_stacks=(10,),
            cross_check_iterations=300,
            hands=(200,),
            steps=4,
        )


def _tree(name: str) -> Tree:
    return build(Kuhn() if name == "kuhn" else Leduc())


def _rng(seed: int, *key: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=key))


def _checkpoints(last: int, count: int) -> list[int]:
    return [int(v) for v in np.unique(np.rint(np.geomspace(1, last, count)).astype(np.int64))]


def _slope(iterations: FloatArray, values: FloatArray) -> float:
    """Least-squares slope of ln(value) on ln(T) over the last two decades."""
    keep = (iterations >= np.max(iterations) / 100) & (values > 0)
    if keep.sum() < 3:
        return math.nan
    return float(np.polyfit(np.log(iterations[keep]), np.log(values[keep]), 1)[0])


def _curve(
    tree: Tree, solver: Solver | MonteCarloSolver | FictitiousPlay, last: int, count: int
) -> list[tuple[int, float, float, float, float]]:
    """(iteration, exploitability of the average and of the current strategy in mbb,
    average regret in chips, game value of the average strategy in chips)."""
    out = []
    for target in _checkpoints(last, count):
        solver.run(target - solver.iterations)
        current = (
            milli_blinds(tree, exploitability(tree, solver.current()))
            if isinstance(solver, Solver)
            else math.nan
        )
        average = solver.average()
        out.append(
            (
                target,
                milli_blinds(tree, exploitability(tree, average)),
                current,
                solver.average_regret() if isinstance(solver, Solver) else math.nan,
                game_value(tree, average),
            )
        )
    return out


def convergence(config: E5Config) -> ExperimentOutput:
    """E5.1: exploitability against iterations for every solver."""
    rows = []
    for g, game in enumerate(GAMES):
        tree = _tree(game)
        last = config.kuhn_iterations if game == "kuhn" else config.leduc_iterations
        solvers: list[tuple[str, Solver | FictitiousPlay]] = [
            (v.name, Solver(tree, v)) for v in VARIANTS
        ]
        solvers.append(("fictitious play", FictitiousPlay(tree)))
        for name, solver in solvers:
            for point in _curve(tree, solver, last, config.checkpoints):
                rows.append((game, name, -1, *point))
        for s, scheme in enumerate(SCHEMES):
            for seed in range(config.seeds):
                sampled = MonteCarloSolver(tree, scheme, _rng(config.seed, 51, g, s, seed))
                for point in _curve(tree, sampled, config.sampled_iterations, config.checkpoints):
                    rows.append((game, f"MCCFR {scheme}", seed, *point))
    table = pd.DataFrame(
        rows,
        columns=[
            "game",
            "solver",
            "seed",
            "iteration",
            "exploitability_mbb",
            "current_mbb",
            "average_regret",
            "value",
        ],
    )
    exact = {game: solve_tree(_tree(game)).value for game in GAMES}
    table["value_error"] = (table["value"] - table["game"].map(exact)).abs()
    mean = table.groupby(["game", "solver", "iteration"], sort=False)["exploitability_mbb"].mean()
    slopes = []
    figure = make_subplots(
        rows=1, cols=2, subplot_titles=("Kuhn", "Leduc"), horizontal_spacing=0.12
    )
    names = list(dict.fromkeys(table["solver"]))
    for column, game in enumerate(GAMES, 1):
        for k, name in enumerate(names):
            series = mean.loc[(game, name)]
            x = series.index.to_numpy(dtype=np.float64)
            y = series.to_numpy(dtype=np.float64)
            slopes.append(
                {
                    "game": game,
                    "solver": name,
                    "iterations": int(x[-1]),
                    "final_mbb": float(y[-1]),
                    "slope": _slope(x, y),
                }
            )
            figure.add_trace(
                go.Scatter(
                    x=x,
                    y=y,
                    name=name,
                    legendgroup=name,
                    showlegend=column == 1,
                    mode="lines",
                    line={"color": COLORWAY[k % len(COLORWAY)]},
                ),
                row=1,
                col=column,
            )
    figure.update_xaxes(type="log", title="iterations", dtick=1)
    figure.update_yaxes(type="log", dtick=1)
    figure.update_yaxes(title="exploitability (mbb/hand)", row=1, col=1)
    figure.update_layout(title="E5.1 Convergence to equilibrium")
    extra = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "Kuhn: average regret",
            "Leduc: average regret",
            "Kuhn: error of game value",
            "Leduc: error of game value",
        ),
        horizontal_spacing=0.12,
        vertical_spacing=0.16,
    )
    grouped = table.groupby(["game", "solver", "iteration"], sort=False)[
        ["average_regret", "value_error"]
    ].mean()
    for column, game in enumerate(GAMES, 1):
        for k, name in enumerate(names):
            series = grouped.loc[(game, name)]
            for row, quantity in enumerate(("average_regret", "value_error"), 1):
                kept = series[series[quantity] > 1e-12]
                if kept.empty:
                    continue
                extra.add_trace(
                    go.Scatter(
                        x=kept.index.to_numpy(),
                        y=kept[quantity].to_numpy(),
                        name=name,
                        legendgroup=name,
                        showlegend=column == 1 and row == 2,
                        mode="lines",
                        line={"color": COLORWAY[k % len(COLORWAY)]},
                    ),
                    row=row,
                    col=column,
                )
    extra.update_xaxes(type="log", dtick=1)
    extra.update_xaxes(title="iterations", row=2)
    extra.update_yaxes(type="log", exponentformat="power")
    extra.update_yaxes(title="chips", col=1)
    extra.update_layout(title="E5.1 Average regret and game value", height=720)
    latest = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Kuhn (by iteration)", "Leduc (by iteration)"),
        horizontal_spacing=0.12,
    )
    for column, game in enumerate(GAMES, 1):
        for k, variant in enumerate(VARIANTS):
            part = table[(table["game"] == game) & (table["solver"] == variant.name)]
            for quantity, kind, dash in (
                ("current_mbb", "current", "dot"),
                ("exploitability_mbb", "average", "solid"),
            ):
                latest.add_trace(
                    go.Scatter(
                        x=part["iteration"],
                        y=part[quantity].clip(lower=1e-6),
                        name=f"{variant.name}, {kind}",
                        legendgroup=f"{variant.name} {kind}",
                        showlegend=column == 1,
                        mode="lines",
                        line={"color": COLORWAY[k], "dash": dash},
                    ),
                    row=1,
                    col=column,
                )
    latest.update_xaxes(type="log", dtick=1)
    latest.update_yaxes(type="log", dtick=1, exponentformat="power")
    latest.update_yaxes(title="exploitability (mbb/hand)", row=1, col=1)
    latest.update_layout(title="E5.1 Current and average strategies", height=560, margin={"b": 170})
    summary = pd.DataFrame(slopes)
    return ExperimentOutput(
        "E5.1",
        config.seed,
        asdict(config),
        {"slopes": summary.to_dict("records")},
        {
            "E5.1_convergence": figure,
            "E5.1_current_and_average": latest,
            "E5.1_regret_and_value": extra,
        },
        {"E5.1_curves": table, "E5.1_slopes": summary},
    )


def _total_variation(tree: Tree, first: FloatArray, second: FloatArray, player: int) -> float:
    """Reach-weighted (under ``second``) total variation distance over a player's sets."""
    weights = reach_weights(tree, second) * (tree.arrays.owner == player)
    distance = 0.5 * np.add.reduceat(np.abs(first - second), tree.arrays.offset)
    return float(weights @ distance / weights.sum())


def agreement(config: E5Config) -> ExperimentOutput:
    """E5.2: every CFR variant against the sequence-form linear programme."""
    rows = []
    family = []
    for game in GAMES:
        tree = _tree(game)
        lp = solve_tree(tree)
        iterations = config.kuhn_iterations if game == "kuhn" else config.leduc_iterations
        for variant in VARIANTS:
            solver = Solver(tree, variant)
            solver.run(iterations)
            average = solver.average()
            low, high = bracket(tree, average)
            gap = 0.5 * (high - low)
            value = game_value(tree, average)
            cross = [
                game_value(tree, combine(tree, average, lp.strategy)),
                game_value(tree, combine(tree, lp.strategy, average)),
            ]
            rows.append(
                {
                    "game": game,
                    "solver": variant.name,
                    "iterations": iterations,
                    "lp_value": lp.value,
                    "value": value,
                    "exploitability": gap,
                    "lower": low,
                    "upper": high,
                    "difference_over_exploitability": abs(value - lp.value) / gap,
                    "cfr0_against_lp1": cross[0],
                    "lp0_against_cfr1": cross[1],
                    "lp_and_cross_values_in_bracket": all(
                        low - 1e-9 <= v <= high + 1e-9 for v in (lp.value, *cross)
                    ),
                    "distance_player0": _total_variation(tree, average, lp.strategy, 0),
                    "distance_player1": _total_variation(tree, average, lp.strategy, 1),
                }
            )
            if game == "kuhn":
                for source, strategy in (
                    (variant.name, average),
                    ("linear programme", lp.strategy),
                ):
                    bet = {key: float(strategy[tree.slots_of(key)][1]) for key in tree.keys}
                    family.append(
                        {
                            "solver": source,
                            "alpha": bet["J"],
                            "K_minus_3_alpha": bet["K"] - 3 * bet["J"],
                            "Q_bet": bet["Q"],
                            "Q_call_minus_alpha_minus_third": bet["Qpb"] - bet["J"] - 1 / 3,
                        }
                    )
    table = pd.DataFrame(rows)
    kuhn = pd.DataFrame(family).drop_duplicates("solver")
    figure = go.Figure()
    for k, game in enumerate(GAMES):
        part = table[table["game"] == game]
        figure.add_trace(
            go.Bar(
                x=part["solver"],
                y=part["difference_over_exploitability"],
                name=game,
                marker={"color": COLORWAY[k]},
            )
        )
    figure.add_hline(y=2, line={"dash": "dash", "color": "#1A1A1A"})
    figure.update_yaxes(title="|value - LP value| / exploitability (at most 2)", range=[0, 2.2])
    figure.update_layout(title="E5.2 CFR against the linear programme", barmode="group")
    return ExperimentOutput(
        "E5.2",
        config.seed,
        asdict(config),
        {"comparison": table.to_dict("records"), "kuhn_family": kuhn.to_dict("records")},
        {"E5.2_cfr_against_lp": figure},
        {"E5.2_comparison": table, "E5.2_kuhn_family": kuhn},
    )


def _timed(
    tree: Tree, solver: Solver | MonteCarloSolver, last: int, count: int
) -> list[tuple[int, float, float]]:
    """(iteration, seconds spent solving, exploitability in mbb)."""
    spent = 0.0
    out = []
    for target in _checkpoints(last, count):
        start = time.perf_counter()
        solver.run(target - solver.iterations)
        spent += time.perf_counter() - start
        out.append((target, spent, milli_blinds(tree, exploitability(tree, solver.average()))))
    return out


def sampling(config: E5Config) -> ExperimentOutput:
    """E5.3: variance of the sampled regrets and exploitability against wall-clock time."""
    variances = []
    for g, game in enumerate(GAMES):
        tree = _tree(game)
        sigma = tree.uniform()
        for s, scheme in enumerate(SCHEMES):
            for player in (0, 1):
                exact = exact_regrets(tree, sigma, player)
                mean, variance = regret_estimates(
                    tree,
                    sigma,
                    player,
                    scheme,
                    config.variance_samples,
                    _rng(config.seed, 53, g, s, player),
                )
                error = np.sqrt(variance / config.variance_samples)
                seen = error > 0
                score = np.abs(mean - exact)[seen] / error[seen]
                variances.append(
                    {
                        "game": game,
                        "scheme": scheme,
                        "player": player,
                        "samples": config.variance_samples,
                        "total_variance": float(variance.sum()),
                        "largest_abs_z": float(np.max(score)),
                        "slots_tested": int(seen.sum()),
                    }
                )
    tree = _tree("leduc")
    rows = []
    # One run of each beforehand, so that compilation is not timed.
    Solver(tree, CFR_PLUS).run(1)
    for scheme in SCHEMES:
        MonteCarloSolver(tree, scheme, _rng(config.seed, 54)).run(1)
    for t, seconds, value in _timed(
        tree, Solver(tree, CFR_PLUS), config.wall_plus, config.checkpoints
    ):
        rows.append(("CFR+", -1, t, seconds, value))
    for s, scheme in enumerate(SCHEMES):
        last = config.wall_external if scheme == "external" else config.wall_outcome
        for seed in range(config.seeds):
            solver = MonteCarloSolver(tree, scheme, _rng(config.seed, 55, s, seed))
            for t, seconds, value in _timed(tree, solver, last, config.checkpoints):
                rows.append((f"MCCFR {scheme}", seed, t, seconds, value))
    clock = pd.DataFrame(
        rows, columns=["solver", "seed", "iteration", "seconds", "exploitability_mbb"]
    )
    averaged = clock.groupby(["solver", "iteration"], sort=False)[
        ["seconds", "exploitability_mbb"]
    ].mean()
    figure = go.Figure()
    for k, name in enumerate(dict.fromkeys(clock["solver"])):
        series = averaged.loc[name]
        series = series[series["seconds"] > 1e-4]
        figure.add_trace(
            go.Scatter(
                x=series["seconds"],
                y=series["exploitability_mbb"],
                name=name,
                mode="lines",
                line={"color": COLORWAY[k]},
            )
        )
    figure.update_xaxes(type="log", title="seconds of solving", dtick=1)
    figure.update_yaxes(type="log", title="exploitability (mbb/hand)", dtick=1)
    figure.update_layout(title="E5.3 Leduc: exploitability against wall-clock time")
    table = pd.DataFrame(variances)
    final = clock.groupby("solver", sort=False)["iteration"].transform("max")
    ends = (
        clock[clock["iteration"] == final]
        .groupby("solver", sort=False)[["iteration", "seconds", "exploitability_mbb"]]
        .mean()
        .reset_index()
    )
    return ExperimentOutput(
        "E5.3",
        config.seed,
        asdict(config),
        {"variance": table.to_dict("records"), "final": ends.to_dict("records")},
        {"E5.3_wall_clock": figure},
        {"E5.3_variance": table, "E5.3_wall_clock": clock},
    )


def push_fold(config: E5Config) -> ExperimentOutput:
    """E5.4: push/fold equilibrium as the effective stack deepens."""
    rows = []
    strategies = {}
    for stack in config.stacks:
        game = PushFold.at(stack)
        solved = solve_lp(game)
        strategies[stack] = solved
        row = {
            "stack_bb": stack,
            "push_share": float(game.joint.sum(axis=1) @ solved.push),
            "call_share": float(game.joint.sum(axis=0) @ solved.call),
            "value_bb": solved.value,
            "exploitability_bb": solved.exploitability,
            "mixed_classes": int(
                sum(((v > 1e-6) & (v < 1 - 1e-6)).sum() for v in (solved.push, solved.call))
            ),
        }
        if stack in config.cross_check_stacks:
            cross = solve_cfr(game, config.cross_check_iterations)
            row["cfr_value_bb"] = cross.value
            row["cfr_exploitability_bb"] = cross.exploitability
        rows.append(row)
    table = pd.DataFrame(rows)
    charts = pd.DataFrame(
        [
            (stack, cell_label(i // 13, i % 13), solved.push[i], solved.call[i])
            for stack, solved in strategies.items()
            for i in range(169)
        ],
        columns=["stack_bb", "hand", "push", "call"],
    )
    shares = go.Figure()
    for k, (share, label) in enumerate(
        (("push_share", "small blind pushes"), ("call_share", "big blind calls"))
    ):
        shares.add_trace(
            go.Scatter(
                x=table["stack_bb"],
                y=100 * table[share],
                name=label,
                mode="lines+markers",
                line={"color": COLORWAY[k]},
            )
        )
    shares.update_xaxes(title="effective stack (big blinds)")
    shares.update_yaxes(title="share of hands (%)", range=[0, 100])
    shares.update_layout(title="E5.4 Push/fold ranges by stack depth")
    figures = {"E5.4_ranges": shares}
    for side in ("push", "call"):
        grid = make_subplots(
            rows=1,
            cols=len(config.shown_stacks),
            subplot_titles=[f"{s} bb" for s in config.shown_stacks],
            horizontal_spacing=0.02,
        )
        for column, stack in enumerate(config.shown_stacks, 1):
            values = getattr(strategies[stack], side).reshape(13, 13)
            grid.add_trace(
                go.Heatmap(
                    z=values,
                    x=RANKS,
                    y=RANKS,
                    zmin=0,
                    zmax=1,
                    coloraxis="coloraxis",
                    xgap=0.5,
                    ygap=0.5,
                ),
                row=1,
                col=column,
            )
        grid.update_yaxes(type="category", autorange="reversed", showticklabels=False)
        grid.update_yaxes(showticklabels=True, col=1)
        grid.update_xaxes(type="category", tickfont={"size": 7}, tickangle=0, dtick=1)
        grid.update_yaxes(tickfont={"size": 7}, dtick=1)
        grid.update_layout(
            title=f"E5.4 {side.title()} frequency (suited above the diagonal)",
            coloraxis={"colorscale": "Viridis", "cmin": 0, "cmax": 1},
            height=260,
            margin={"t": 80, "b": 30},
        )
        figures[f"E5.4_{side}_charts"] = grid
    return ExperimentOutput(
        "E5.4",
        config.seed,
        asdict(config),
        {"stacks": table.to_dict("records")},
        figures,
        {"E5.4_stacks": table, "E5.4_strategies": charts},
    )


def passive_mix(tree: Tree, base: FloatArray, share: float) -> FloatArray:
    """``base`` mixed with always calling or checking."""
    out = base.copy()
    for i, names in enumerate(tree.actions):
        start = int(tree.arrays.offset[i])
        passive = names.index("call") if "call" in names else names.index("check")
        out[start : start + len(names)] *= 1 - share
        out[start + passive] += share
    return out


def observed_model(
    tree: Tree,
    truth: FloatArray,
    prior: FloatArray,
    hands: int,
    rng: np.random.Generator,
    weight: float = 2.0,
) -> FloatArray:
    """Posterior mean of player 1's strategy after ``hands`` fully observed hands against
    a uniformly random player 0, with ``weight`` pseudo-observations of ``prior``."""
    a = tree.arrays
    counts = np.zeros(tree.slots)
    for _ in range(hands):
        h = 0
        while a.player[h] != -2:
            first, degree = int(a.first[h]), int(a.degree[h])
            mover = a.player[h]
            if mover == -1:
                p = a.chance[first : first + degree]
            elif mover == 0:
                p = np.full(degree, 1.0 / degree)
            else:
                start = int(a.offset[a.infoset[h]])
                p = truth[start : start + degree]
            chosen = min(int(np.searchsorted(np.cumsum(p), rng.random(), "right")), degree - 1)
            if mover == 1:
                counts[start + chosen] += 1
            h = first + chosen
    totals = np.repeat(np.add.reduceat(counts, a.offset), a.size)
    posterior: FloatArray = (counts + weight * prior) / (totals + weight)
    return combine(tree, prior, posterior)


def restricted(config: E5Config) -> ExperimentOutput:
    """E5.5: the exploitation against safety frontier, with exact and estimated models."""
    rows = []
    levels = np.linspace(0, 1, config.steps + 1)
    for g, game in enumerate(GAMES):
        tree = _tree(game)
        equilibrium = solve_tree(tree)
        truth = combine(tree, equilibrium.strategy, passive_mix(tree, equilibrium.strategy, 0.5))
        models: list[tuple[str, int, FloatArray]] = [("true model", -1, truth)]
        for h, hands in enumerate(config.hands):
            for seed in range(config.seeds):
                rng = _rng(config.seed, 56, g, h, seed)
                model = observed_model(tree, truth, equilibrium.strategy, hands, rng)
                models.append((f"estimated, {hands:,} hands", seed, model))
        for name, seed, model in models:
            for p in levels:
                response = restricted_response(tree, model, float(p))
                actual = game_value(tree, combine(tree, response.strategy, truth))
                rows.append(
                    {
                        "game": game,
                        "model": name,
                        "seed": seed,
                        "p": float(p),
                        "gain_mbb": milli_blinds(tree, actual - equilibrium.value),
                        "believed_gain_mbb": milli_blinds(
                            tree, response.against_model - equilibrium.value
                        ),
                        "exploitability_mbb": milli_blinds(
                            tree, equilibrium.value - response.guarantee
                        ),
                    }
                )
        full = best_response(tree, truth, 0).value
        rows_true = [r for r in rows if r["game"] == game and r["model"] == "true model"]
        top = milli_blinds(tree, full - equilibrium.value)
        if abs(float(str(rows_true[-1]["gain_mbb"])) - top) > 1e-5:
            raise RuntimeError("at p = 1 the response must be a best response to the truth")
    table = pd.DataFrame(rows)
    mean = (
        table.groupby(["game", "model", "p"], sort=False)[
            ["gain_mbb", "believed_gain_mbb", "exploitability_mbb"]
        ]
        .mean()
        .reset_index()
    )
    figure = make_subplots(
        rows=1, cols=2, subplot_titles=("Kuhn", "Leduc"), horizontal_spacing=0.13
    )
    names = list(dict.fromkeys(mean["model"]))
    for column, game in enumerate(GAMES, 1):
        for k, name in enumerate(names):
            part = mean[(mean["game"] == game) & (mean["model"] == name)]
            figure.add_trace(
                go.Scatter(
                    x=part["exploitability_mbb"],
                    y=part["gain_mbb"],
                    customdata=part["p"],
                    name=name,
                    legendgroup=name,
                    showlegend=column == 1,
                    mode="lines+markers",
                    line={"color": COLORWAY[k]},
                    marker={"size": 5},
                ),
                row=1,
                col=column,
            )
    figure.update_xaxes(title="own exploitability (mbb)")
    figure.update_yaxes(title="gain over the game value (mbb)", row=1, col=1)
    figure.update_layout(title="E5.5 Restricted Nash response: exploitation against safety")
    return ExperimentOutput(
        "E5.5",
        config.seed,
        asdict(config),
        {"frontier": mean.to_dict("records")},
        {"E5.5_frontier": figure},
        {"E5.5_runs": table, "E5.5_mean": mean},
    )

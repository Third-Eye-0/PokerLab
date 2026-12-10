"""Experiments of bankroll dynamics, E4.1-E4.5."""

import math
import time
from dataclasses import asdict, dataclass
from typing import Final

import numpy as np
import numpy.typing as npt
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats

from pokerlab.bankroll import kelly, lattice, ruin
from pokerlab.bankroll.diffusion import WinRate
from pokerlab.bankroll.lundberg import exponential_down_ruin, lundberg_bound, lundberg_exponent
from pokerlab.bankroll.rare_event import siegmund
from pokerlab.bankroll.simulate import (
    LOWER,
    first_passage,
    independent,
    log_growth,
    wealth_falls_to,
)
from pokerlab.bankroll.stake_policy import (
    DEFAULT_STAKES,
    StakeProblem,
    buy_in_thresholds,
    evaluate,
    kelly_thresholds,
    solve,
    switches,
    threshold_rule,
)
from pokerlab.bankroll.steps import Discrete, ExponentialDown
from pokerlab.experiments.export import ExperimentOutput
from pokerlab.experiments.plotting_style import COLORWAY

FloatArray = npt.NDArray[np.float64]
SEED: Final = 20261205
SKEW_MEAN: Final = 0.6
SKEW_VARIANCE: Final = 36.0
SKEW_SUPPORTS: Final = ((3, 32), (4, 17), (9, 8), (17, 4), (32, 3))
"""(largest loss D, largest win U) of the three-point steps {-D, 0, U}. D and U share no
factor, so that the lattice is the integers."""


@dataclass(frozen=True)
class E4Config:
    """Sizes and seed of E4.1-E4.5."""

    replicates: int = 30
    paths: int = 10_000
    levels: tuple[float, ...] = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8)
    multiples: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0)
    growth_paths: int = 200
    drawdown_paths: int = 1000
    players: int = 20_000
    samples: tuple[int, ...] = (1_000, 10_000, 100_000, 1_000_000)
    population: tuple[float, float] = (0.02, 0.04)
    sigma: float = 10.0
    periods: int = 100
    points: tuple[int, ...] = (200, 400, 800)
    seed: int = SEED

    @staticmethod
    def quick() -> "E4Config":
        """Small sizes for checking."""
        return E4Config(
            replicates=3,
            paths=500,
            levels=(1e-2, 1e-6),
            multiples=(0.5, 1.0, 2.0),
            growth_paths=20,
            drawdown_paths=100,
            players=2000,
            samples=(1_000, 100_000),
            periods=10,
            points=(100, 200),
        )


def _rng(seed: int, *key: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=key))


def _interval(values: npt.ArrayLike) -> tuple[float, float]:
    x = np.asarray(values, dtype=np.float64)
    if x.size < 2:
        return float(np.mean(x)), math.nan
    half = stats.t.ppf(0.975, x.size - 1) * np.std(x, ddof=1) / math.sqrt(x.size)
    return float(np.mean(x)), float(half)


# --- E4.1 ------------------------------------------------------------------------------


def skewed_step(loss: int, win: int, mean: float, variance: float) -> Discrete:
    """The law on {-loss, 0, win} with the given mean and variance."""
    p_win = (variance + mean**2 + mean * loss) / (win * (win + loss))
    p_loss = (p_win * win - mean) / loss
    if min(p_win, p_loss, 1 - p_win - p_loss) < 0:
        raise ValueError("no such three-point distribution")
    return Discrete.of([-loss, 0, win], [p_loss, 1 - p_win - p_loss, p_win])


def diffusion_accuracy(config: E4Config) -> ExperimentOutput:
    """E4.1: diffusion formula, Lundberg bound and exact ruin of skewed lattice walks."""
    rate = WinRate(SKEW_MEAN, math.sqrt(SKEW_VARIANCE))
    scale = rate.sigma**2 / (2 * rate.mu)
    rows = []
    for loss, win in SKEW_SUPPORTS:
        step = skewed_step(loss, win, SKEW_MEAN, SKEW_VARIANCE)
        skew = float(((step.values - step.mean) ** 3) @ step.probabilities) / step.variance**1.5
        exponent = lundberg_exponent(step)
        for depth in (0.5, 1.0, 2.0, 3.0, 4.0, 6.0):
            bankroll = round(depth * scale)
            exact = lattice.ever_ruin(step, bankroll)
            diffusion = ruin.ruin_probability(rate, bankroll)
            rows.append(
                {
                    "largest_loss": loss,
                    "largest_win": win,
                    "skewness": skew,
                    "bankroll": bankroll,
                    "exact": exact,
                    "diffusion": diffusion,
                    "lundberg_bound": lundberg_bound(exponent, bankroll),
                    "exponent": exponent,
                    "diffusion_exponent": 2 * rate.mu / rate.sigma**2,
                    "diffusion_over_exact": diffusion / exact,
                    "bound_over_exact": lundberg_bound(exponent, bankroll) / exact,
                }
            )
    table = pd.DataFrame(rows)
    figure = make_subplots(rows=1, cols=2, subplot_titles=["diffusion / exact", "bound / exact"])
    for position, (loss, win) in enumerate(SKEW_SUPPORTS):
        part = table[(table["largest_loss"] == loss) & (table["largest_win"] == win)]
        name = f"skew {part['skewness'].iloc[0]:+.1f}"
        for column, key in ((1, "diffusion_over_exact"), (2, "bound_over_exact")):
            figure.add_trace(
                go.Scatter(
                    x=part["bankroll"].tolist(),
                    y=part[key].tolist(),
                    mode="lines+markers",
                    name=name,
                    legendgroup=name,
                    showlegend=column == 1,
                    line={"color": COLORWAY[position]},
                ),
                row=1,
                col=column,
            )
    figure.update_xaxes(title="bankroll")
    figure.update_yaxes(type="log")
    figure.update_yaxes(dtick=1, row=1, col=1)
    figure.update_layout(title="E4.1 Diffusion and Lundberg against exact ruin")
    return ExperimentOutput(
        "E4.1",
        config.seed,
        {"mean": SKEW_MEAN, "variance": SKEW_VARIANCE, "supports": list(SKEW_SUPPORTS)},
        {
            "diffusion_over_exact_range": [
                float(table["diffusion_over_exact"].min()),
                float(table["diffusion_over_exact"].max()),
            ],
            "smallest_bound_over_exact": float(table["bound_over_exact"].min()),
        },
        {"E4.1_ruin_accuracy": figure},
        {"E4.1_ruin": table},
    )


# --- E4.2 ------------------------------------------------------------------------------


def rare_events(config: E4Config) -> ExperimentOutput:
    """E4.2: plain Monte Carlo against Siegmund importance sampling."""
    step = ExponentialDown(up=1.0, p_up=0.6, rate=1.0)
    exponent = lundberg_exponent(step)
    rows = []
    for index, level in enumerate(config.levels):
        bankroll = math.log((1 - exponent / step.rate) / level) / exponent
        exact = exponential_down_ruin(step, bankroll)
        upper = bankroll + 21.0 / exponent
        for replicate in range(config.replicates):
            rng = _rng(config.seed, 42, index, replicate)
            start = time.process_time()
            passage = first_passage(
                independent(step), np.full(config.paths, bankroll), rng, upper=upper
            )
            plain = float(np.mean(passage.state == LOWER))
            middle = time.process_time()
            tilted = siegmund(step, bankroll, config.paths, rng)
            end = time.process_time()
            for method, value, seconds in (
                ("plain Monte Carlo", plain, middle - start),
                ("Siegmund importance sampling", tilted.estimate, end - middle),
            ):
                rows.append(
                    {
                        "level": level,
                        "bankroll": bankroll,
                        "exact": exact,
                        "replicate": replicate,
                        "method": method,
                        "estimate": value,
                        "relative_error": (value - exact) / exact,
                        "cpu_seconds": seconds,
                    }
                )
    table = pd.DataFrame(rows)
    aggregate = []
    for _, group in table.groupby(["level", "method"], sort=False):
        error = group["relative_error"].to_numpy(dtype=np.float64)
        squared, half = _interval(error**2)
        exact = float(group["exact"].iloc[0])
        aggregate.append(
            {
                "level": float(group["level"].iloc[0]),
                "method": str(group["method"].iloc[0]),
                "exact": exact,
                "relative_rmse": math.sqrt(squared),
                "relative_rmse_low": math.sqrt(max(squared - half, 0)),
                "relative_rmse_high": math.sqrt(squared + half),
                "share_without_hits": float(np.mean(group["estimate"] == 0)),
                "binomial_relative_se": math.sqrt((1 - exact) / (exact * config.paths)),
                "mean_cpu_seconds": float(group["cpu_seconds"].mean()),
            }
        )
    summary = pd.DataFrame(aggregate)
    figure = go.Figure()
    for position, method in enumerate(("plain Monte Carlo", "Siegmund importance sampling")):
        part = summary[summary["method"] == method]
        figure.add_trace(
            go.Scatter(
                x=part["exact"].tolist(),
                y=part["relative_rmse"].tolist(),
                error_y={
                    "type": "data",
                    "symmetric": False,
                    "array": (part["relative_rmse_high"] - part["relative_rmse"]).tolist(),
                    # A lower limit of 0 cannot be drawn on a logarithmic axis.
                    "arrayminus": (part["relative_rmse"] - part["relative_rmse_low"])
                    .where(part["relative_rmse_low"] > 0, 0.0)
                    .tolist(),
                },
                mode="lines+markers",
                name=method,
                line={"color": COLORWAY[position]},
            )
        )
    plain_part = summary[summary["method"] == "plain Monte Carlo"]
    figure.add_trace(
        go.Scatter(
            x=plain_part["exact"].tolist(),
            y=plain_part["binomial_relative_se"].tolist(),
            mode="lines",
            name="binomial standard error",
            line={"dash": "dash", "color": "#000000", "width": 1},
        )
    )
    figure.update_xaxes(type="log", title="ruin probability", autorange="reversed")
    figure.update_yaxes(type="log", title="relative root mean square error")
    figure.update_layout(title=f"E4.2 Rare ruin with {config.paths:,} paths")
    return ExperimentOutput(
        "E4.2",
        config.seed,
        {**asdict(config), "step": asdict(step)},
        {"aggregate": summary.to_dict("records")},
        {"E4.2_rare_events": figure},
        {"E4.2_by_replicate": table, "E4.2_summary": summary},
    )


# --- E4.3 ------------------------------------------------------------------------------


def growth_drawdown(config: E4Config) -> ExperimentOutput:
    """E4.3: growth against the probability of halving, for Kelly multiples 0.25-2."""
    rate = WinRate(0.05, 1.0)
    best = kelly.kelly_fraction(rate)
    peak = kelly.growth(rate, best)
    rows = []
    for index, multiple in enumerate(config.multiples):
        growths = []
        halved = []
        for replicate in range(config.replicates):
            rng = _rng(config.seed, 43, index, replicate)
            sample = log_growth(rate, multiple * best, 1000.0, 0.1, config.growth_paths, rng)
            growths.append(float(sample.mean()) / peak)
            if multiple < 2:
                passage, upper = wealth_falls_to(0.5, multiple, config.drawdown_paths, 0.001, rng)
                beyond = kelly.drawdown_probability(0.5 / upper, multiple)
                halved.append(float(np.mean(np.where(passage.state == LOWER, 1.0, beyond))))
        growth_mean, growth_half = _interval(growths)
        halved_mean, halved_half = _interval(halved) if halved else (math.nan, math.nan)
        rows.append(
            {
                "multiple": multiple,
                "growth_over_kelly": kelly.fractional_growth(rate, multiple) / peak,
                "simulated_growth": growth_mean,
                "growth_half_width": growth_half,
                "halving_probability": kelly.drawdown_probability(0.5, multiple),
                "simulated_halving": halved_mean,
                "halving_half_width": halved_half,
            }
        )
    table = pd.DataFrame(rows)
    fine = np.linspace(0.05, 2.0, 200)
    figure = go.Figure(
        go.Scatter(
            x=[kelly.drawdown_probability(0.5, float(c)) for c in fine],
            y=[kelly.fractional_growth(rate, float(c)) / peak for c in fine],
            mode="lines",
            name="formulas",
        )
    )
    simulated = table[table["multiple"] < 2]
    figure.add_trace(
        go.Scatter(
            x=simulated["simulated_halving"].tolist(),
            y=simulated["simulated_growth"].tolist(),
            error_x={"type": "data", "array": simulated["halving_half_width"].tolist()},
            error_y={"type": "data", "array": simulated["growth_half_width"].tolist()},
            mode="markers+text",
            text=[f"{c:g}" for c in simulated["multiple"]],
            textposition="top left",
            name="simulation (labels: Kelly multiple)",
        )
    )
    figure.update_xaxes(title="probability of ever halving", range=[-0.08, 1.05])
    figure.update_yaxes(title="growth / maximum growth", range=[-0.12, 1.15])
    figure.update_layout(title="E4.3 Growth against drawdown risk")
    return ExperimentOutput(
        "E4.3",
        config.seed,
        asdict(config),
        {"by_multiple": table.to_dict("records")},
        {"E4.3_growth_drawdown": figure},
        {"E4.3_summary": table},
    )


# --- E4.4 ------------------------------------------------------------------------------

SIZING: Final = ("point estimate", "flat-prior posterior", "population posterior", "half point")


def parameter_uncertainty(config: E4Config) -> ExperimentOutput:
    """E4.4: realised growth g(f; true mu) when sizing from estimates of mu."""
    mean, spread = config.population
    sigma = config.sigma
    rows = []
    for index, hands in enumerate(config.samples):
        noise = sigma**2 / hands
        for replicate in range(config.replicates):
            rng = _rng(config.seed, 44, index, replicate)
            truth = rng.normal(mean, spread, config.players)
            observed = truth + math.sqrt(noise) * rng.standard_normal(config.players)
            weight = spread**2 / (spread**2 + noise)
            shrunk = mean + weight * (observed - mean)
            oracle = np.maximum(truth, 0) / sigma**2
            best = float(np.mean(oracle * truth - 0.5 * (oracle * sigma) ** 2))
            sizes = dict(
                zip(
                    SIZING,
                    (
                        np.maximum(observed, 0) / sigma**2,
                        np.maximum(observed, 0) / sigma**2,
                        np.maximum(shrunk, 0) / sigma**2,
                        0.5 * np.maximum(observed, 0) / sigma**2,
                    ),
                    strict=True,
                )
            )
            for name, f in sizes.items():
                realised = f * truth - 0.5 * (f * sigma) ** 2
                rows.append(
                    {
                        "hands": hands,
                        "replicate": replicate,
                        "sizing": name,
                        "share_of_oracle_growth": float(np.mean(realised)) / best,
                        "share_betting_over_twice_kelly": float(
                            np.mean(f > 2 * np.maximum(truth, 0) / sigma**2)
                        ),
                    }
                )
    table = pd.DataFrame(rows)
    aggregate = []
    for _, group in table.groupby(["hands", "sizing"], sort=False):
        value, half = _interval(group["share_of_oracle_growth"])
        over, over_half = _interval(group["share_betting_over_twice_kelly"])
        aggregate.append(
            {
                "hands": int(group["hands"].iloc[0]),
                "sizing": str(group["sizing"].iloc[0]),
                "share_of_oracle_growth": value,
                "half_width": half,
                "share_betting_over_twice_kelly": over,
                "over_half_width": over_half,
            }
        )
    summary = pd.DataFrame(aggregate)
    ratios = np.linspace(0, 2.5, 101)
    asymmetry = pd.DataFrame(
        {
            "k": ratios,
            "growth_betting_k_times_kelly": 2 * ratios - ratios**2,
            "growth_betting_kelly_over_k": [
                2 / k - 1 / k**2 if k > 0 else math.nan for k in ratios
            ],
        }
    )
    figure = go.Figure()
    for position, name in enumerate(SIZING):
        if name == "flat-prior posterior":
            continue
        part = summary[summary["sizing"] == name]
        label = "point estimate (= flat prior)" if name == "point estimate" else name
        figure.add_trace(
            go.Scatter(
                x=part["hands"].tolist(),
                y=part["share_of_oracle_growth"].tolist(),
                error_y={"type": "data", "array": part["half_width"].tolist()},
                mode="lines+markers",
                name=label,
                line={"color": COLORWAY[position]},
            )
        )
    figure.add_hline(y=0, line_width=1, line_dash="dot")
    floor = -3.0
    hidden = summary[
        (summary["share_of_oracle_growth"] < floor) & (summary["sizing"] != "flat-prior posterior")
    ]
    if len(hidden):
        lines = [
            f"{r['sizing']}, {r['hands']:,} hands: {r['share_of_oracle_growth']:.1f}"
            for r in hidden.to_dict("records")
        ]
        figure.add_annotation(
            xref="paper",
            yref="paper",
            x=0.98,
            y=0.05,
            xanchor="right",
            yanchor="bottom",
            showarrow=False,
            align="right",
            text="<br>".join(["Below the axis:", *lines]),
        )
    figure.update_xaxes(type="log", title="hands observed")
    figure.update_yaxes(title="growth / growth knowing the win rate", range=[floor, 1.2])
    figure.update_layout(title="E4.4 Cost of not knowing the win rate")
    return ExperimentOutput(
        "E4.4",
        config.seed,
        asdict(config),
        {"aggregate": summary.to_dict("records")},
        {"E4.4_uncertainty": figure},
        {"E4.4_by_replicate": table, "E4.4_summary": summary, "E4.4_asymmetry": asymmetry},
    )


# --- E4.5 ------------------------------------------------------------------------------

STARTS: Final = (500.0, 1000.0, 2500.0, 5000.0, 10_000.0, 20_000.0)


def stake_switching(config: E4Config) -> ExperimentOutput:
    """E4.5: optimal stake switching against rules of thumb (deterministic)."""
    refinement = []
    for points in config.points:
        problem = StakeProblem(DEFAULT_STAKES, periods=config.periods, points=points)
        solution = solve(problem)
        coordinate = np.log(problem.outside_wealth + solution.grid)
        thresholds = {
            f"{problem.labels[a]} to {problem.labels[b]}": x
            for x, a, b in switches(solution.grid, solution.choice[0])
        }
        value = float(
            np.interp(math.log(problem.outside_wealth + 3000), coordinate, solution.value)
        )
        refinement.append({"points": points, "value_at_3000": value, **thresholds})
    rules = {f"{k} buy-ins": buy_in_thresholds(problem, k) for k in (20, 30, 50)}
    rules["one-period Kelly"] = kelly_thresholds(problem)
    results = {"optimal": evaluate(problem, solution.choice)}
    results |= {name: evaluate(problem, threshold_rule(t)) for name, t in rules.items()}
    rows = []
    for name, result in results.items():
        for start in STARTS:
            value = float(
                np.interp(math.log(problem.outside_wealth + start), coordinate, result.value)
            )
            rows.append(
                {
                    "policy": name,
                    "bankroll": start,
                    "certainty_equivalent": math.exp(value) - problem.outside_wealth,
                    "ruin_probability": float(np.interp(start, solution.grid, result.ruin)),
                }
            )
    table = pd.DataFrame(rows)
    best = table[table["policy"] == "optimal"].set_index("bankroll")["certainty_equivalent"]
    table["shortfall"] = table["bankroll"].map(best) - table["certainty_equivalent"]
    over_time = pd.DataFrame(
        [
            {
                "periods_left": config.periods - t,
                "switch": f"{problem.labels[a]} to {problem.labels[b]}",
                "bankroll": x,
            }
            for t in range(config.periods)
            for x, a, b in switches(solution.grid, solution.choice[t])
        ]
    )
    figure = make_subplots(
        rows=1, cols=2, subplot_titles=["optimal switch points", "shortfall of rules"]
    )
    for position, switch in enumerate(sorted(over_time["switch"].unique())):
        part = over_time[over_time["switch"] == switch]
        figure.add_trace(
            go.Scatter(
                x=part["periods_left"].tolist(),
                y=part["bankroll"].tolist(),
                mode="lines",
                name=str(switch),
                line={"color": COLORWAY[position]},
            ),
            row=1,
            col=1,
        )
    for position, name in enumerate(rules):
        part = table[table["policy"] == name]
        figure.add_trace(
            go.Scatter(
                x=part["bankroll"].tolist(),
                y=part["shortfall"].tolist(),
                mode="lines+markers",
                name=name,
                line={"color": COLORWAY[position + 2], "dash": "dot"},
            ),
            row=1,
            col=2,
        )
    figure.update_xaxes(title="periods left", row=1, col=1)
    figure.update_xaxes(title="starting bankroll", type="log", row=1, col=2)
    figure.update_yaxes(title="bankroll", type="log", row=1, col=1)
    figure.update_yaxes(title="certainty-equivalent loss", row=1, col=2)
    figure.update_layout(title="E4.5 Stake switching: optimal against rules of thumb")
    return ExperimentOutput(
        "E4.5",
        config.seed,
        {
            **asdict(config),
            "stakes": [asdict(s) for s in DEFAULT_STAKES],
            "hands_per_period": problem.hands_per_period,
            "outside_wealth": problem.outside_wealth,
        },
        {
            "refinement": refinement,
            "rules": {k: list(v) for k, v in rules.items()},
            "by_policy": table.to_dict("records"),
        },
        {"E4.5_stake_switching": figure},
        {
            "E4.5_policies": table,
            "E4.5_switch_points": over_time,
            "E4.5_refinement": pd.DataFrame(refinement),
        },
    )

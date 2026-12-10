"""Experiments E1.1-E1.3 on Monte Carlo equity estimation.

Every random stream derives from ``SeedSequence`` keys (seed, experiment, spot, method,
sample size, replicate), so results do not depend on how work is split across processes.
E1.3 involves CPU timings, which vary between runs; it runs serially in one process.
"""

import math
import os
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from multiprocessing import get_context
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import pandas as pd
import plotly.graph_objects as go
from scipy import stats

from pokerlab.experiments.e1_spots import BENCHMARK_SPOTS, SPOT_TYPES
from pokerlab.experiments.export import ExperimentOutput
from pokerlab.experiments.plotting_style import COLORWAY
from pokerlab.probability.enumeration import enumerate_equity
from pokerlab.probability.intervals import wilson, within_true_se, z_value
from pokerlab.probability.monte_carlo import (
    DealSampler,
    Estimate,
    NotApplicableError,
    Seed,
    play,
    shares,
)
from pokerlab.probability.qmc import quasi_monte_carlo
from pokerlab.probability.variance_reduction import ESTIMATORS, run_estimator

FloatArray = npt.NDArray[np.float64]
SEED: Final = 20261205
ACCEPTANCE_MIN_N: Final = 1_000
"""Smallest N covered by the 3 true-SE criterion, and the application's minimum."""
NEAR_CERTAIN: Final = 0.01
"""A spot is near-certain for an event whose exact probability p has min(p, 1-p) below this."""

LABELS: Final[dict[str, str]] = {
    "plain": "Plain MC",
    "conditional": "Conditional",
    "stratified_proportional": "Stratified (prop.)",
    "stratified_neyman": "Stratified (Neyman)",
    "control_variate": "Control variate",
    "importance": "Importance",
    "importance_self_normalised": "Importance (self-norm.)",
    "qmc": "RQMC (32 scrambles)",
    "qmc_single": "QMC (1 scramble)",
}
_DASHES: Final = ("solid", "dash", "dot")


@dataclass(frozen=True)
class E1Config:
    """Sizes of the three experiments. ``spots`` indexes :data:`BENCHMARK_SPOTS`."""

    spots: tuple[int, ...] = tuple(range(len(BENCHMARK_SPOTS)))
    convergence_ns: tuple[int, ...] = (256, 1024, 4096, 16384, 65536)
    convergence_replicates: int = 100
    coverage_ns: tuple[int, ...] = (10, 20, 50, 100, 200, 1000, 10000)
    coverage_replicates: int = 1000
    efficiency_n: int = 16384
    efficiency_replicates: int = 40
    seed: int = SEED
    workers: int = 0  # 0 means one per CPU core

    @staticmethod
    def quick() -> "E1Config":
        """A small configuration exercising the same code, for tests."""
        return E1Config(
            spots=(14, 25, 43),
            convergence_ns=(256, 1024, 4096),
            convergence_replicates=30,
            coverage_ns=(20, 1000),
            coverage_replicates=200,
            efficiency_n=2048,
            efficiency_replicates=30,
            workers=2,
        )


def _seeds(config: E1Config, count: int, *key: int) -> list[np.random.SeedSequence]:
    return [np.random.SeedSequence(config.seed, spawn_key=(*key, r)) for r in range(count)]


def _runner(method: str) -> Callable[[DealSampler, int, Seed], Estimate]:
    if method == "qmc_single":
        return lambda sampler, n, seed: quasi_monte_carlo(sampler, n, seed, scrambles=1)
    return lambda sampler, n, seed: run_estimator(method, sampler, n, seed)


def exact_values(config: E1Config) -> dict[int, tuple[float, float]]:
    """``spot index -> (exact equity, exact win probability)`` of the first player."""
    values = {}
    for index in config.spots:
        spot = BENCHMARK_SPOTS[index].build()
        result = enumerate_equity(spot.ranges, spot.board, spot.dead)
        values[index] = (float(result.equity[0]), float(result.win[0]))
    return values


def _parallel(config: E1Config, work: Callable[[Any], Any], tasks: Sequence[Any]) -> list[Any]:
    workers = config.workers or os.cpu_count() or 1
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        return list(pool.map(work, tasks))


def _mean_and_half_width(values: FloatArray) -> tuple[float, float]:
    """Mean and half-width of its 95% t interval."""
    mean = float(np.mean(values))
    if values.shape[0] < 2:
        return mean, math.nan
    error = float(np.std(values, ddof=1)) / math.sqrt(values.shape[0])
    return mean, float(stats.t.ppf(0.975, values.shape[0] - 1)) * error


def _bar_or_line_style(position: int) -> dict[str, Any]:
    return {
        "color": COLORWAY[position % len(COLORWAY)],
        "dash": _DASHES[position // len(COLORWAY) % len(_DASHES)],
    }


# --- E1.1 convergence -----------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class _Cell:
    """The replicates of one (spot, method, N)."""

    samples: int
    error: FloatArray
    se: FloatArray
    within_true_se: FloatArray
    wilson_covers: FloatArray


_Errors = dict[tuple[str, int], _Cell]


def _convergence_spot(task: tuple[E1Config, int, float]) -> tuple[int, _Errors]:
    """``(method, N) ->`` the replicate results."""
    config, index, truth = task
    sampler = DealSampler(BENCHMARK_SPOTS[index].build())
    errors: _Errors = {}
    for m, method in enumerate((*ESTIMATORS, "qmc_single")):
        run = _runner(method)
        try:
            for k, n in enumerate(config.convergence_ns):
                runs = [
                    run(sampler, n, s)
                    for s in _seeds(config, config.convergence_replicates, 1, index, m, k)
                ]
                errors[method, n] = _Cell(
                    samples=runs[0].samples,
                    error=np.array([r.estimate - truth for r in runs]),
                    se=np.array([r.se for r in runs]),
                    within_true_se=np.array(
                        [within_true_se(r.estimate, truth, r.samples) for r in runs], dtype=float
                    ),
                    wilson_covers=np.array(
                        [r.wilson_interval.contains(truth) for r in runs], dtype=float
                    ),
                )
        except NotApplicableError:
            continue
    return index, errors


def _rmse(error: FloatArray) -> float:
    return math.sqrt(float(np.mean(error**2)))


def true_se_acceptance(table: pd.DataFrame) -> dict[str, float]:
    """The acceptance figure of the Monte Carlo engine.

    The share of runs within 3 true standard errors, pooled over all spots, registered
    estimators and N >= 1,000. The single-net QMC variant is not a registered estimator
    and is reported separately.
    """
    eligible = table[table["samples"] >= ACCEPTANCE_MIN_N]
    result = {}
    for prefix, part in (
        ("", eligible[eligible["method"] != "qmc_single"]),
        ("qmc_single_", eligible[eligible["method"] == "qmc_single"]),
    ):
        runs = part["replicates"].to_numpy(dtype=float)
        rate = part["within_3_true_se"].to_numpy(dtype=float)
        result[f"{prefix}runs"] = float(runs.sum())
        result[f"{prefix}rate"] = float(rate @ runs / runs.sum())
    result["spots"] = float(eligible["spot"].nunique())
    return result


def _true_se_summary(table: pd.DataFrame) -> pd.DataFrame:
    """Per method and N: 3 true-SE rate, Wilson coverage and the worst spot."""
    rows = []
    for _, group in table.groupby(["method", "n"], sort=False):
        worst = group.sort_values("within_3_true_se", kind="stable").iloc[0]
        rows.append(
            {
                "method": str(worst["method"]),
                "n": int(worst["n"]),
                "spots": len(group),
                "rate": float(group["within_3_true_se"].mean()),
                "spots_below_99": int((group["within_3_true_se"] < 0.99).sum()),
                "worst_spot_rate": float(worst["within_3_true_se"]),
                "worst_spot": str(worst["spot"]),
                "wilson_coverage": float(group["wilson_coverage"].mean()),
                "worst_spot_wilson_coverage": float(group["wilson_coverage"].min()),
            }
        )
    return pd.DataFrame(rows)


def _three_se_summary(table: pd.DataFrame) -> pd.DataFrame:
    """Diagnostic: share of runs with |error| <= 3 *estimated* SE, per method and N.

    ``rate`` pools all spots and replicates; ``spots_below_99`` counts spots whose own
    rate is under 0.99, and ``worst_spot_rate`` is the smallest of those rates.
    """
    rows = []
    for _, group in table.dropna(subset=["within_3se"]).groupby(["method", "n"], sort=False):
        worst = group.sort_values("within_3se", kind="stable").iloc[0]
        rows.append(
            {
                "method": str(worst["method"]),
                "n": int(worst["n"]),
                "spots": len(group),
                "rate": float(group["within_3se"].mean()),
                "spots_below_99": int((group["within_3se"] < 0.99).sum()),
                "worst_spot_rate": float(worst["within_3se"]),
                "worst_spot": str(worst["spot"]),
                "worst_spot_median_se_over_sd": float(worst["median_se_over_sd"]),
            }
        )
    return pd.DataFrame(rows)


def convergence(config: E1Config) -> ExperimentOutput:
    """E1.1: RMSE against N for every estimator, with fitted log-log slopes.

    The pooled curve is sqrt(mean over spots of the squared error) over the spots where
    all estimators apply, so every curve averages the same spots. Its 95% interval comes
    from the replicates. Slopes are fitted per spot (all applicable spots) and averaged.
    """
    truth = exact_values(config)
    results = dict(
        _parallel(config, _convergence_spot, [(config, i, truth[i][0]) for i in config.spots])
    )
    methods = (*ESTIMATORS, "qmc_single")
    rows = [
        {
            "spot": BENCHMARK_SPOTS[i].label,
            "type": BENCHMARK_SPOTS[i].kind,
            "method": method,
            "n": n,
            "samples": cell.samples,
            "replicates": cell.error.size,
            "exact": truth[i][0],
            "rmse": _rmse(cell.error),
            "within_3_true_se": float(cell.within_true_se.mean()),
            "wilson_coverage": float(cell.wilson_covers.mean()),
            # A single QMC net has no standard error, hence no interval to check.
            "within_3se": math.nan
            if np.isnan(cell.se).any()
            else float(np.mean(np.abs(cell.error) <= 3 * cell.se + 1e-12)),
            "median_se_over_sd": float(np.median(cell.se) / cell.error.std(ddof=1))
            if cell.error.std() > 0
            else math.nan,
        }
        for i, errors in results.items()
        for (method, n), cell in errors.items()
    ]
    three_se = _three_se_summary(pd.DataFrame(rows))
    true_se = _true_se_summary(pd.DataFrame(rows))
    acceptance = true_se_acceptance(pd.DataFrame(rows))
    common = [i for i, e in results.items() if {m for m, _ in e} == set(methods)]
    if not common:
        raise ValueError("no spot supports every estimator")
    pooled = []
    slopes = []
    figure = go.Figure()
    anchor = math.nan  # pooled RMSE of plain MC at the smallest N, for the reference line
    for position, method in enumerate(methods):
        ys, low, high = [], [], []
        for n in config.convergence_ns:
            per_replicate = np.mean([results[i][method, n].error ** 2 for i in common], axis=0)
            mean, half = _mean_and_half_width(per_replicate)
            ys.append(math.sqrt(mean))
            low.append(math.sqrt(max(mean - half, 0.0)))
            high.append(math.sqrt(mean + half))
            pooled.append(
                {"method": method, "n": n, "rmse": ys[-1], "low": low[-1], "high": high[-1]}
            )
        if method == "plain":
            anchor = ys[0]
        fitted = []
        for errors in results.values():
            if (method, config.convergence_ns[0]) not in errors:
                continue
            points = [
                (errors[method, n].samples, _rmse(errors[method, n].error))
                for n in config.convergence_ns
            ]
            if all(rmse > 0 for _, rmse in points):
                x, y = np.log(np.array(points)).T
                fitted.append(float(np.polyfit(x, y, 1)[0]))
        mean_slope, half = _mean_and_half_width(np.array(fitted))
        slopes.append(
            {"method": method, "slope": mean_slope, "ci_half_width": half, "spots": len(fitted)}
        )
        figure.add_trace(
            go.Scatter(
                x=list(config.convergence_ns),
                y=ys,
                name=f"{LABELS[method]} ({mean_slope:.2f})",
                mode="lines+markers",
                line=_bar_or_line_style(position),
                error_y={
                    "type": "data",
                    "symmetric": False,
                    "array": np.subtract(high, ys).tolist(),
                    "arrayminus": np.subtract(ys, low).tolist(),
                },
            )
        )
    figure.add_trace(
        go.Scatter(
            x=list(config.convergence_ns),
            y=[
                anchor * 1.6 * math.sqrt(config.convergence_ns[0] / n)
                for n in config.convergence_ns
            ],
            name="slope -1/2",
            mode="lines",
            line={"color": "#888888", "dash": "longdash", "width": 1},
        )
    )
    figure.update_layout(
        title=f"E1.1 RMSE against samples, pooled over {len(common)} spots",
        legend_title_text="method (mean fitted slope)",
    )
    figure.update_xaxes(
        type="log", title="samples N", tickvals=list(config.convergence_ns), exponentformat="none"
    )
    figure.update_yaxes(type="log", title="RMSE of equity", dtick="D2")
    return ExperimentOutput(
        "E1.1",
        config.seed,
        asdict(config),
        {
            "pooled_spots": len(common),
            "slopes": slopes,
            "pooled": pooled,
            "acceptance_3_true_se": acceptance,
            "within_3_true_se": true_se.to_dict("records"),
            "within_3_estimated_se": three_se.to_dict("records"),
        },
        {"E1.1_convergence": figure},
        {
            "E1.1_rmse_by_spot": pd.DataFrame(rows),
            "E1.1_rmse_pooled": pd.DataFrame(pooled),
            "E1.1_slopes": pd.DataFrame(slopes),
            "E1.1_within_3_true_se": true_se,
            "E1.1_within_3_estimated_se": three_se,
        },
    )


# --- E1.2 coverage --------------------------------------------------------------------

_BATCH_SAMPLES: Final = 500_000


def exact_binomial_coverage(p: float, n: int) -> dict[str, float]:
    """Exact coverage of both 95% intervals for a 0/1 outcome of probability ``p``.

    The number of successes is Binomial(n, p), so coverage is the probability mass of the
    counts whose interval contains p. The Wald standard error uses the sample variance
    with ddof = 1, sqrt(p_hat (1 - p_hat) / (n - 1)), matching plain Monte Carlo.
    """
    k = np.arange(n + 1)
    mass = stats.binom.pmf(k, n, p)
    p_hat = k / n
    wald_hit = np.abs(p_hat - p) <= z_value(0.95) * np.sqrt(p_hat * (1 - p_hat) / (n - 1)) + 1e-12
    wilson_hit = np.array([wilson(float(q), n).contains(p) for q in p_hat])
    return {"wald": float(mass @ wald_hit), "wilson": float(mass @ wilson_hit)}


def _coverage_spot(task: tuple[E1Config, int, float, float]) -> list[dict[str, Any]]:
    config, index, equity, win = task
    sampler = DealSampler(BENCHMARK_SPOTS[index].build())
    unknown = sampler.spot.unknown
    rows = []
    z = z_value(0.95)
    for k, n in enumerate(config.coverage_ns):
        rng = np.random.Generator(np.random.PCG64(_seeds(config, 1, 2, index, k)[0]))
        estimates: dict[str, list[FloatArray]] = {"equity": [], "win": []}
        errors: dict[str, list[FloatArray]] = {"equity": [], "win": []}
        done = 0
        while done < config.coverage_replicates:
            block = min(max(_BATCH_SAMPLES // n, 1), config.coverage_replicates - done)
            holes = sampler.sample(rng, block * n)
            ways, _ = play(sampler, holes, rng.random((block * n, unknown)))
            for event, values in (
                ("equity", shares(ways[:, 0])),
                ("win", (ways[:, 0] == 1).astype(np.float64)),
            ):
                table = values.reshape(block, n)
                estimates[event].append(table.mean(axis=1))
                errors[event].append(table.std(axis=1, ddof=1) / math.sqrt(n))
            done += block
        for event, truth in (("equity", equity), ("win", win)):
            p_hat = np.concatenate(estimates[event])
            se = np.concatenate(errors[event])
            wald_hits = np.abs(p_hat - truth) <= z * se + 1e-12
            wilson_hits = np.array([wilson(float(p), n).contains(truth) for p in p_hat])
            exact = exact_binomial_coverage(truth, n) if event == "win" else {}
            for interval, hits in (("wald", wald_hits), ("wilson", wilson_hits)):
                rows.append(
                    {
                        "spot": BENCHMARK_SPOTS[index].label,
                        "type": BENCHMARK_SPOTS[index].kind,
                        "event": event,
                        "exact": truth,
                        "n": n,
                        "interval": interval,
                        "coverage": float(hits.mean()),
                        "exact_coverage": exact.get(interval, math.nan),
                        "replicates": config.coverage_replicates,
                        "zero_width_fraction": float((se == 0).mean())
                        if interval == "wald"
                        else 0.0,
                    }
                )
    return rows


def _against_exact(group: pd.DataFrame) -> dict[str, float]:
    """Compare simulated with exact coverage (only available for the win event)."""
    known = group.dropna(subset=["exact_coverage"])
    if known.empty:
        return {}
    exact = known["exact_coverage"].to_numpy(dtype=np.float64)
    gap = np.abs(known["coverage"].to_numpy(dtype=np.float64) - exact)
    sd = np.sqrt(np.clip(exact * (1 - exact), 0, None) / known["replicates"].to_numpy(dtype=float))
    return {
        "exact_mean_coverage": float(exact.mean()),
        "exact_spots_in_935_965": float(((exact >= 0.935) & (exact <= 0.965)).sum()),
        "max_abs_gap_to_exact": float(gap.max()),
        "spots_beyond_3sd_of_exact": float((gap > 3 * sd + 1e-3).sum()),
    }


def _coverage_by_type(table: pd.DataFrame) -> pd.DataFrame:
    """Coverage by event, interval, N and spot group.

    Groups are the four spot types, ``near-certain`` (min(p, 1-p) < 0.01 for the event),
    ``not near-certain`` and ``all``; the near-certain spots also belong to their types.
    """
    exact = table["exact"].to_numpy(dtype=np.float64)
    near = np.minimum(exact, 1 - exact) < NEAR_CERTAIN
    groups = [(kind, (table["type"] == kind).to_numpy(dtype=bool)) for kind in SPOT_TYPES]
    groups += [("near-certain", near), ("not near-certain", ~near), ("all", near | ~near)]
    rows = []
    for name, mask in groups:
        for _, part in table[mask].groupby(["event", "interval", "n"]):
            values = part["coverage"].to_numpy(dtype=np.float64)
            mean, half = _mean_and_half_width(values)
            rows.append(
                {
                    "group": name,
                    "event": part["event"].iloc[0],
                    "interval": part["interval"].iloc[0],
                    "n": part["n"].iloc[0],
                    "spots": values.size,
                    "mean_coverage": mean,
                    "ci_half_width": half,
                    "min_coverage": float(values.min()),
                    "exact_mean_coverage": float(part["exact_coverage"].mean())
                    if part["exact_coverage"].notna().all()
                    else math.nan,
                }
            )
    return pd.DataFrame(rows)


def coverage(config: E1Config) -> ExperimentOutput:
    """E1.2: how often the 95% Wald and Wilson intervals contain the exact value.

    Plain Monte Carlo. ``equity`` is the pot share (ties make the Wilson interval
    conservative); ``win`` is a Bernoulli outcome, to which Wilson applies exactly.
    """
    truth = exact_values(config)
    tasks = [(config, i, *truth[i]) for i in config.spots]
    table = pd.DataFrame([row for rows in _parallel(config, _coverage_spot, tasks) for row in rows])
    aggregate = []
    for _, group in table.groupby(["event", "interval", "n"]):
        event, interval, n = (group[c].iloc[0] for c in ("event", "interval", "n"))
        values = group["coverage"].to_numpy()
        mean, half = _mean_and_half_width(values)
        aggregate.append(
            {
                "event": event,
                "interval": interval,
                "n": int(n),
                "mean_coverage": mean,
                "ci_half_width": half,
                "min_coverage": float(values.min()),
                "spots_in_935_965": int(((values >= 0.935) & (values <= 0.965)).sum()),
                "spots": int(values.size),
                **_against_exact(group),
            }
        )
    summary = pd.DataFrame(aggregate)
    by_type = _coverage_by_type(table)

    by_n = go.Figure()
    for position, interval in enumerate(("wald", "wilson")):
        part = summary[(summary["event"] == "win") & (summary["interval"] == interval)]
        by_n.add_trace(
            go.Scatter(
                x=part["n"],
                y=part["mean_coverage"],
                error_y={"type": "data", "array": part["ci_half_width"]},
                name=f"{interval.capitalize()}: mean over spots",
                mode="lines+markers",
                line={"color": COLORWAY[position]},
            )
        )
        by_n.add_trace(
            go.Scatter(
                x=part["n"],
                y=part["min_coverage"],
                name=f"{interval.capitalize()}: worst spot",
                mode="lines+markers",
                line={"color": COLORWAY[position], "dash": "dot"},
            )
        )
    by_n.add_hline(y=0.95, line_dash="longdash", line_color="#888888", line_width=1)
    by_n.update_layout(title="E1.2 Coverage of nominal 95% intervals for P(win)")
    by_n.update_xaxes(type="log", title="samples N")
    by_n.update_yaxes(title="coverage")

    shown = 100 if 100 in config.coverage_ns else config.coverage_ns[0]
    by_p = go.Figure()
    for position, interval in enumerate(("wald", "wilson")):
        part = table[
            (table["event"] == "win") & (table["interval"] == interval) & (table["n"] == shown)
        ]
        by_p.add_trace(
            go.Scatter(
                x=part["exact"],
                y=part["coverage"],
                name=interval.capitalize(),
                mode="markers",
                marker={"color": COLORWAY[position], "symbol": ("circle", "x")[position]},
            )
        )
    by_p.add_hline(y=0.95, line_dash="longdash", line_color="#888888", line_width=1)
    by_p.update_layout(title=f"E1.2 Coverage by spot at N = {shown}")
    by_p.update_xaxes(title="exact P(win)")
    by_p.update_yaxes(title="coverage")
    return ExperimentOutput(
        "E1.2",
        config.seed,
        asdict(config),
        {"aggregate": aggregate, "by_type": by_type.to_dict("records")},
        {"E1.2_coverage_by_n": by_n, "E1.2_coverage_by_spot": by_p},
        {
            "E1.2_coverage_by_spot": table,
            "E1.2_coverage_summary": summary,
            "E1.2_coverage_by_type": by_type,
        },
    )


# --- E1.3 variance reduction and efficiency -------------------------------------------


def _efficiency_rows(config: E1Config, index: int, truth: float) -> list[dict[str, Any]]:
    sampler = DealSampler(BENCHMARK_SPOTS[index].build())
    rows: list[dict[str, Any]] = []
    for m, method in enumerate(ESTIMATORS):
        run = _runner(method)
        try:
            run(sampler, config.efficiency_n, 0)  # compile and fill caches before timing
        except NotApplicableError as error:
            rows.append({"method": method, "applicable": False, "reason": str(error)})
            continue
        runs = [
            run(sampler, config.efficiency_n, s)
            for s in _seeds(config, config.efficiency_replicates, 3, index, m)
        ]
        mse = float(np.mean([(r.estimate - truth) ** 2 for r in runs]))
        cpu = float(np.mean([r.cpu_seconds for r in runs]))
        rows.append(
            {
                "method": method,
                "applicable": True,
                "reason": "",
                "mse": mse,
                "cpu_seconds": cpu,
                "samples": runs[0].samples,
                "evaluations": runs[0].evaluations,
                "efficiency": 1 / (mse * cpu) if mse > 0 and cpu > 0 else math.nan,
            }
        )
    base = rows[0]  # plain, always applicable
    for row in rows:
        row.update(spot=BENCHMARK_SPOTS[index].label, type=BENCHMARK_SPOTS[index].kind)
        if row["applicable"] and row["mse"] > 0:
            row["variance_reduction"] = base["mse"] / row["mse"]
            row["efficiency_ratio"] = row["efficiency"] / base["efficiency"]
    return rows


def _geometric_mean(values: FloatArray) -> tuple[float, float, float]:
    """Geometric mean with a 95% t interval computed on the log scale."""
    mean, half = _mean_and_half_width(np.log(values))
    return math.exp(mean), math.exp(mean - half), math.exp(mean + half)


def efficiency(config: E1Config) -> ExperimentOutput:
    """E1.3: variance-reduction factor and efficiency of every estimator, by spot type.

    Efficiency = 1 / (MSE against the exact equity x CPU seconds). The variance-reduction
    factor is MSE(plain) / MSE(method) at the same number of samples. Both are summarised
    by geometric means over spots.
    """
    truth = exact_values(config)
    table = pd.DataFrame(
        [row for i in config.spots for row in _efficiency_rows(config, i, truth[i][0])]
    )
    aggregate = []
    kinds = [k for k in SPOT_TYPES if k in set(table["type"])]
    for kind in (*kinds, "all"):
        for method in ESTIMATORS:
            part = table[(table["method"] == method) & table["applicable"]]
            if kind != "all":
                part = part[part["type"] == kind]
            part = part.dropna(subset=["variance_reduction", "efficiency_ratio"])
            if part.empty:
                continue
            row: dict[str, Any] = {"type": kind, "method": method, "spots": len(part)}
            for column in ("variance_reduction", "efficiency_ratio"):
                values = part[column].to_numpy(dtype=np.float64)
                row[column], row[f"{column}_low"], row[f"{column}_high"] = _geometric_mean(values)
            aggregate.append(row)
    summary = pd.DataFrame(aggregate)

    figures = {}
    for column, name, title, axis in (
        ("variance_reduction", "E1.3_variance_reduction", "Variance-reduction factor", "VRF"),
        ("efficiency_ratio", "E1.3_efficiency", "Efficiency relative to plain MC", "ratio"),
    ):
        figure = go.Figure()
        methods = [m for m in ESTIMATORS if m != "plain"]
        for position, method in enumerate(methods):
            part = summary[summary["method"] == method]
            figure.add_trace(
                go.Bar(
                    x=part["type"],
                    y=part[column],
                    name=LABELS[method],
                    marker={
                        "color": COLORWAY[position % len(COLORWAY)],
                        "pattern": {"shape": "/" if position >= len(COLORWAY) else ""},
                    },
                    error_y={
                        "type": "data",
                        "symmetric": False,
                        "array": part[f"{column}_high"] - part[column],
                        "arrayminus": part[column] - part[f"{column}_low"],
                        "thickness": 1,
                    },
                )
            )
        figure.add_hline(y=1, line_dash="longdash", line_color="#888888", line_width=1)
        figure.update_layout(title=f"E1.3 {title} (N = {config.efficiency_n})", barmode="group")
        figure.update_xaxes(title="spot type", categoryorder="array", categoryarray=[*kinds, "all"])
        figure.update_yaxes(type="log", title=f"{axis} (geometric mean)")
        figures[name] = figure
    return ExperimentOutput(
        "E1.3",
        config.seed,
        asdict(config),
        {"aggregate": aggregate},
        figures,
        {"E1.3_by_spot": table, "E1.3_summary": summary},
    )

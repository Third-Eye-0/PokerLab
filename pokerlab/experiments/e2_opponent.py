"""Experiments of opponent modelling: E2.1 shrinkage, E2.2 calibration, E2.3 changepoints.

Definitions were fixed before the runs. All data come from the
simulator, so the generating behaviour is known.
"""

import math
from dataclasses import asdict, dataclass
from typing import Final

import numpy as np
import numpy.typing as npt
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats

from pokerlab.core.card import combo_index
from pokerlab.experiments.export import ExperimentOutput
from pokerlab.experiments.plotting_style import COLORWAY
from pokerlab.opponent.bots import ARCHETYPES, STYLES, BoardPool, sample_player, simulate_matches
from pokerlab.opponent.changepoint import alarms
from pokerlab.opponent.hierarchical import fit
from pokerlab.opponent.likelihood import PlayerModel, fit_street
from pokerlab.opponent.records import HandRecord
from pokerlab.opponent.replay import Strengths, range_after, street_observations
from pokerlab.opponent.stats import Beta, count_stats, hand_outcomes
from pokerlab.probability.intervals import wilson

FloatArray = npt.NDArray[np.float64]
SEED: Final = 20261205
RAW_CLIP: Final = 1e-6
E21_STATS: Final = ("vpip", "pfr", "aggression")
METHODS: Final = ("raw frequency", "uniform prior Beta(1,1)", "hierarchical prior")
CALIBRATION_TRUTH: Final = (6.0, 14.0, 400, 80)
"""alpha, beta, players, trials of the population-prior recovery check."""
BIN_EDGES: Final = (
    0.0,
    3e-5,
    1e-4,
    2e-4,
    4e-4,
    6e-4,
    8e-4,
    1e-3,
    1.5e-3,
    2e-3,
    4e-3,
    8e-3,
    1.6e-2,
    1.0,
)


@dataclass(frozen=True)
class E2Config:
    """Sizes and seed of E2.1-E2.3."""

    replicates: int = 30
    players: int = 40
    train_sizes: tuple[int, ...] = (10, 25, 50, 100, 200, 400)
    test_hands: int = 200
    calibration_replicates: int = 3000
    reliability_train: int = 2000
    reliability_test: int = 500
    change_players: int = 100
    change_segment: int = 300
    hazard: float = 1 / 200
    window: int = 20
    burn_in: int = 40
    thresholds: tuple[float, ...] = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    pool: int = 300
    seed: int = SEED

    @staticmethod
    def quick() -> "E2Config":
        """Small sizes for checking."""
        return E2Config(
            replicates=3,
            players=8,
            train_sizes=(10, 100),
            test_hands=50,
            calibration_replicates=40,
            reliability_train=300,
            reliability_test=100,
            change_players=8,
            change_segment=120,
            thresholds=(0.5, 0.8),
            pool=60,
        )


def _rng(seed: int, *key: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=key))


def _interval(values: npt.ArrayLike) -> tuple[float, float]:
    """Mean and half-width of the 95% t interval."""
    x = np.asarray(values, dtype=np.float64)
    if x.size < 2:
        return float(np.mean(x)), math.nan
    half = stats.t.ppf(0.975, x.size - 1) * np.std(x, ddof=1) / math.sqrt(x.size)
    return float(np.mean(x)), float(half)


# --- E2.1 ------------------------------------------------------------------------------


def _log_loss(p: float, successes: int, trials: int) -> float:
    return -(successes * math.log(p) + (trials - successes) * math.log1p(-p))


def hierarchical_calibration(replicates: int, seed: int) -> pd.DataFrame:
    """Bias and 2 SE coverage of the empirical-Bayes fit at the recovery-check settings."""
    alpha, beta, players, trials = CALIBRATION_TRUTH
    n = np.full(int(players), int(trials))
    estimates = []
    for i in range(replicates):
        rng = _rng(seed, 211, i)
        k = rng.binomial(int(trials), rng.beta(alpha, beta, int(players)))
        result = fit(k, n)
        estimates.append((result.prior.alpha, result.prior.beta, result.se_alpha, result.se_beta))
    table = np.array(estimates)
    rows = []
    z = (table[:, :2] - [alpha, beta]) / table[:, 2:]
    for j, (name, truth) in enumerate((("alpha", alpha), ("beta", beta))):
        covered = int(np.sum(np.abs(z[:, j]) <= 2))
        interval = wilson(covered / replicates, replicates)
        rows.append(
            {
                "parameter": name,
                "truth": truth,
                "mean_estimate": float(table[:, j].mean()),
                "sd_estimate": float(table[:, j].std(ddof=1)),
                "mean_se": float(table[:, j + 2].mean()),
                "z_mean": float(z[:, j].mean()),
                "z_sd": float(z[:, j].std(ddof=1)),
                "coverage_2se": covered / replicates,
                "coverage_low": interval.low,
                "coverage_high": interval.high,
                "replicates": replicates,
            }
        )
    return pd.DataFrame(rows)


def shrinkage(config: E2Config) -> ExperimentOutput:
    """E2.1: out-of-sample log loss of three frequency estimators by sample size."""
    pool = BoardPool(config.seed, config.pool)
    longest = max(config.train_sizes)
    rows = []
    for replicate in range(config.replicates):
        rng = _rng(config.seed, 21, replicate)
        models = {i: sample_player(STYLES[i % 4], rng) for i in range(config.players)}
        histories = [
            simulate_matches(models, [i], longest + config.test_hands, pool, rng)
            for i in range(config.players)
        ]
        test = [count_stats(h[longest:], [i])[i] for i, h in enumerate(histories)]
        for size in config.train_sizes:
            train = [count_stats(h[:size], [i])[i] for i, h in enumerate(histories)]
            for name in E21_STATS:
                counts = [t[name] for t in train]
                prior = fit([k for k, _ in counts], [n for _, n in counts]).prior
                loss = dict.fromkeys(METHODS, 0.0)
                opportunities = 0
                contradictions = 0
                for (k, n), later in zip(counts, test, strict=True):
                    successes, trials = later[name]
                    raw = k / n if n else 0.5
                    estimates = (
                        min(max(raw, RAW_CLIP), 1 - RAW_CLIP),
                        Beta(1, 1).posterior(k, n).mean,
                        prior.posterior(k, n).mean,
                    )
                    for method, p in zip(METHODS, estimates, strict=True):
                        loss[method] += _log_loss(p, successes, trials)
                    opportunities += trials
                    if raw == 0.0:
                        contradictions += successes
                    elif raw == 1.0:
                        contradictions += trials - successes
                for method in METHODS:
                    rows.append(
                        {
                            "replicate": replicate,
                            "statistic": name,
                            "train_hands": size,
                            "method": method,
                            "log_loss": loss[method] / opportunities,
                            "test_opportunities": opportunities,
                            "raw_contradiction_share": contradictions / opportunities,
                        }
                    )
    table = pd.DataFrame(rows)
    aggregate = []
    for name in E21_STATS:
        for size in config.train_sizes:
            part = table[(table["statistic"] == name) & (table["train_hands"] == size)]
            wide = part.pivot(index="replicate", columns="method", values="log_loss")
            for method in METHODS:
                mean, half = _interval(wide[method].to_numpy())
                gain, gain_half = _interval((wide[method] - wide[METHODS[2]]).to_numpy())
                aggregate.append(
                    {
                        "statistic": name,
                        "train_hands": size,
                        "method": method,
                        "log_loss": mean,
                        "half_width": half,
                        "excess_over_hierarchical": gain,
                        "excess_half_width": gain_half,
                        "raw_contradiction_share": float(part["raw_contradiction_share"].mean()),
                    }
                )
    summary = pd.DataFrame(aggregate)
    figure = make_subplots(rows=1, cols=3, subplot_titles=list(E21_STATS))
    for column, name in enumerate(E21_STATS, 1):
        for position, method in enumerate(METHODS[1:], 1):
            part = summary[(summary["statistic"] == name) & (summary["method"] == method)]
            figure.add_trace(
                go.Scatter(
                    x=part["train_hands"].tolist(),
                    y=part["log_loss"].tolist(),
                    error_y={"type": "data", "array": part["half_width"].tolist()},
                    name=method,
                    legendgroup=method,
                    showlegend=column == 1,
                    line={"color": COLORWAY[position]},
                    mode="lines+markers",
                ),
                row=1,
                col=column,
            )
        unshrunk = summary[(summary["statistic"] == name) & (summary["method"] == METHODS[0])]
        top = summary[(summary["statistic"] == name) & (summary["method"] == METHODS[1])]
        ceiling = float(top["log_loss"].max()) + 0.05
        figure.add_trace(
            go.Scatter(
                x=unshrunk["train_hands"].tolist(),
                y=unshrunk["log_loss"].tolist(),
                name=METHODS[0] + " (off scale where very large)",
                legendgroup=METHODS[0],
                showlegend=column == 1,
                line={"color": COLORWAY[0]},
                mode="lines+markers",
            ),
            row=1,
            col=column,
        )
        floor = float(summary[summary["statistic"] == name]["log_loss"].min()) - 0.01
        figure.update_yaxes(range=[floor, ceiling], row=1, col=column)
        figure.update_xaxes(
            type="log",
            title="training hands",
            tickvals=list(config.train_sizes),
            tickangle=-90,
            row=1,
            col=column,
        )
    figure.update_yaxes(title="test log loss", row=1, col=1)
    figure.update_layout(title="E2.1 Out-of-sample log loss of player frequencies")
    calibration = hierarchical_calibration(config.calibration_replicates, config.seed)
    return ExperimentOutput(
        "E2.1",
        config.seed,
        {**asdict(config), "raw_clip": RAW_CLIP, "statistics": list(E21_STATS)},
        {
            "aggregate": summary.to_dict("records"),
            "hierarchical_calibration": calibration.to_dict("records"),
        },
        {"E2.1_shrinkage": figure},
        {
            "E2.1_by_replicate": table,
            "E2.1_summary": summary,
            "E2.1_hierarchical_calibration": calibration,
        },
    )


# --- E2.2 ------------------------------------------------------------------------------

SOURCES: Final = ("true model", "fitted on all hands", "fitted on shown hands only")


def reliability(config: E2Config) -> ExperimentOutput:
    """E2.2: calibration of range posteriors on hands that reached showdown."""
    pool = BoardPool(config.seed, config.pool)
    strengths = Strengths()
    edges = np.array(BIN_EDGES)
    bins = edges.size - 1
    rows = []
    scores = []
    for replicate in range(config.replicates):
        rng = _rng(config.seed, 22, replicate)
        models = {i: sample_player(style, rng) for i, style in enumerate(STYLES)}
        train = simulate_matches(models, range(4), config.reliability_train, pool, rng)
        test = simulate_matches(models, range(4), config.reliability_test, pool, rng)
        estimates: dict[str, dict[int, PlayerModel]] = {SOURCES[0]: models}
        for source, shown_only in zip(SOURCES[1:], (False, True), strict=True):
            fitted = {}
            for player in models:
                pre, post = street_observations(strengths, train, player, shown_only=shown_only)
                fitted[player] = PlayerModel(fit_street(pre), fit_street(post))
            estimates[source] = fitted
        shown: list[tuple[HandRecord, int]] = [
            (r, seat) for r in test for seat in (0, 1) if r.shown[seat]
        ]
        for source, by_player in estimates.items():
            pairs = np.zeros(bins)
            predicted = np.zeros(bins)
            observed = np.zeros(bins)
            loss = 0.0
            uniform = 0.0
            for record, seat in shown:
                model = by_player[record.players[seat]]
                posterior = range_after(record, seat, model, strengths, record.hole[1 - seat])
                truth = combo_index(*record.hole[seat])
                live = posterior[posterior > 0]
                index = np.clip(np.searchsorted(edges, live, side="right") - 1, 0, bins - 1)
                pairs += np.bincount(index, minlength=bins)
                predicted += np.bincount(index, weights=live, minlength=bins)
                at = int(np.searchsorted(edges, posterior[truth], side="right")) - 1
                observed[min(at, bins - 1)] += 1
                loss -= math.log(posterior[truth])
                uniform += math.log(math.comb(52 - 7, 2))
            for b in range(bins):
                rows.append(
                    {
                        "replicate": replicate,
                        "source": source,
                        "bin": b,
                        "low": edges[b],
                        "high": edges[b + 1],
                        "pairs": int(pairs[b]),
                        "predicted": predicted[b],
                        "observed": int(observed[b]),
                    }
                )
            scores.append(
                {
                    "replicate": replicate,
                    "source": source,
                    "shown_hands": len(shown),
                    "log_loss": loss / len(shown),
                    "uniform_log_loss": uniform / len(shown),
                    "calibration_error": float(np.abs(observed - predicted).sum() / len(shown)),
                }
            )
    table = pd.DataFrame(rows)
    score = pd.DataFrame(scores)
    curve = []
    for source in SOURCES:
        for b in range(bins):
            part = table[(table["source"] == source) & (table["bin"] == b)]
            total = int(part["pairs"].sum())
            if not total:
                continue
            difference = (part["observed"] - part["predicted"]) / part["pairs"].where(
                part["pairs"] > 0
            )
            _, half = _interval(difference.dropna().to_numpy())
            curve.append(
                {
                    "source": source,
                    "bin": b,
                    "pairs": total,
                    "mean_predicted": float(part["predicted"].sum()) / total,
                    "observed_frequency": float(part["observed"].sum()) / total,
                    "half_width": half,
                }
            )
    curves = pd.DataFrame(curve)
    aggregate = []
    for source in SOURCES:
        part = score[score["source"] == source]
        entry: dict[str, object] = {"source": source}
        for column in ("log_loss", "calibration_error", "uniform_log_loss"):
            entry[column], entry[f"{column}_half_width"] = _interval(part[column].to_numpy())
        aggregate.append(entry)
    figure = go.Figure()
    figure.add_hline(y=1, line_dash="dash", line_width=1, annotation_text="calibrated")
    for position, source in enumerate(SOURCES):
        part = curves[curves["source"] == source]
        figure.add_trace(
            go.Scatter(
                x=part["mean_predicted"].tolist(),
                y=(part["observed_frequency"] / part["mean_predicted"]).tolist(),
                error_y={
                    "type": "data",
                    "array": (part["half_width"].fillna(0) / part["mean_predicted"]).tolist(),
                },
                mode="lines+markers",
                name=source,
                line={"color": COLORWAY[position]},
            )
        )
    figure.update_xaxes(type="log", title="predicted probability of a combo")
    figure.update_yaxes(title="observed frequency / predicted", range=[0.5, 1.6])
    figure.update_layout(title="E2.2 Reliability of range posteriors at showdown")
    summary = pd.DataFrame(aggregate)
    return ExperimentOutput(
        "E2.2",
        config.seed,
        {**asdict(config), "bin_edges": list(BIN_EDGES)},
        {"aggregate": summary.to_dict("records")},
        {"E2.2_reliability": figure},
        {"E2.2_bins": table, "E2.2_curves": curves, "E2.2_summary": summary, "E2.2_scores": score},
    )


# --- E2.3 ------------------------------------------------------------------------------

SOON: Final = 50
"""Observations after the switch (or after the same point of a stationary player) used for
the exposure-matched comparison, added after the first run."""


def _vpip_series(records: list[HandRecord], player: int) -> list[int]:
    series = []
    for record in records:
        successes, trials = hand_outcomes(record, record.seat_of(player))["vpip"]
        if trials:
            series.append(successes)
    return series


def changepoint(config: E2Config) -> ExperimentOutput:
    """E2.3: detection delay and false alarms for a tight player turning loose."""
    pool = BoardPool(config.seed, config.pool)
    switching: list[tuple[list[int], int]] = []
    stationary: list[tuple[list[int], int]] = []
    for i in range(config.change_players):
        for switches in (True, False):
            rng = _rng(config.seed, 23, i, int(switches))
            opponents = {j + 1: ARCHETYPES[style] for j, style in enumerate(STYLES)}
            before = sample_player("tight-aggressive", rng)
            after = sample_player("loose-aggressive", rng) if switches else before
            first = simulate_matches(
                {0: before, **opponents}, [0], config.change_segment, pool, rng
            )
            second = simulate_matches(
                {0: after, **opponents}, [0], config.change_segment, pool, rng
            )
            head = _vpip_series(first, 0)
            series = head + _vpip_series(second, 0)
            if switches:
                switching.append((series, len(head)))
            else:
                stationary.append((series, len(head)))
    rows = []
    summary_rows = []
    for threshold in config.thresholds:

        def detect(series: list[int], threshold: float = threshold) -> list[int]:
            return alarms(
                series,
                hazard=config.hazard,
                window=config.window,
                threshold=threshold,
                burn_in=config.burn_in,
            )

        delays = []
        early = 0
        for i, (series, change) in enumerate(switching):
            found = detect(series)
            after_change = [t - change for t in found if t > change]
            false = sum(t <= change for t in found)
            early += false > 0
            if after_change:
                delays.append(after_change[0])
            rows.append(
                {
                    "threshold": threshold,
                    "player": i,
                    "switching": True,
                    "change_at": change,
                    "observations": len(series),
                    "false_alarms": false,
                    "delay": after_change[0] if after_change else math.nan,
                }
            )
        false_still = 0
        count = 0
        observed = 0
        control = 0
        control_soon = 0
        for i, (series, middle) in enumerate(stationary):
            found = detect(series)
            control += any(t > middle for t in found)
            control_soon += any(0 < t - middle <= SOON for t in found)
            false_still += bool(found)
            count += len(found)
            observed += len(series) - config.burn_in
            rows.append(
                {
                    "threshold": threshold,
                    "player": i,
                    "switching": False,
                    "change_at": math.nan,
                    "observations": len(series),
                    "false_alarms": len(found),
                    "delay": math.nan,
                }
            )
        detected = wilson(len(delays) / len(switching), len(switching))
        still = wilson(false_still / len(stationary), len(stationary))
        quartiles = np.percentile(delays, [25, 50, 75]) if delays else [math.nan] * 3
        summary_rows.append(
            {
                "threshold": threshold,
                "detection_rate": len(delays) / len(switching),
                "detection_low": detected.low,
                "detection_high": detected.high,
                "median_delay": float(quartiles[1]),
                "delay_q25": float(quartiles[0]),
                "delay_q75": float(quartiles[2]),
                "false_alarm_players_stationary": false_still / len(stationary),
                "false_low": still.low,
                "false_high": still.high,
                "false_alarm_players_before_switch": early / len(switching),
                "detected_soon": sum(d <= SOON for d in delays) / len(switching),
                "stationary_flagged_soon": control_soon / len(stationary),
                "stationary_flagged_second_half": control / len(stationary),
                "false_alarms_per_100_observations": 100 * count / observed,
            }
        )
    summary = pd.DataFrame(summary_rows)
    figure = make_subplots(
        rows=1, cols=2, subplot_titles=["rates", "delay after the switch (observations)"]
    )
    x = summary["threshold"].tolist()
    for position, (column, low, high, name) in enumerate(
        (
            ("detection_rate", "detection_low", "detection_high", "switch detected"),
            (
                "false_alarm_players_stationary",
                "false_low",
                "false_high",
                "stationary player flagged",
            ),
        )
    ):
        figure.add_trace(
            go.Scatter(
                x=x,
                y=summary[column].tolist(),
                error_y={
                    "type": "data",
                    "symmetric": False,
                    "array": (summary[high] - summary[column]).tolist(),
                    "arrayminus": (summary[column] - summary[low]).tolist(),
                },
                name=name,
                line={"color": COLORWAY[position]},
            ),
            row=1,
            col=1,
        )
    figure.add_trace(
        go.Scatter(
            x=x,
            y=summary["median_delay"].tolist(),
            error_y={
                "type": "data",
                "symmetric": False,
                "array": (summary["delay_q75"] - summary["median_delay"]).tolist(),
                "arrayminus": (summary["median_delay"] - summary["delay_q25"]).tolist(),
            },
            name="median delay with quartiles",
            line={"color": COLORWAY[2]},
        ),
        row=1,
        col=2,
    )
    for column, name, dash in (
        ("detected_soon", f"detected within {SOON}", "dot"),
        ("stationary_flagged_soon", f"stationary flagged in the same {SOON}", "dot"),
    ):
        figure.add_trace(
            go.Scatter(
                x=x,
                y=summary[column].tolist(),
                name=name,
                line={"color": COLORWAY[int(column.startswith("stationary"))], "dash": dash},
            ),
            row=1,
            col=1,
        )
    figure.update_xaxes(title="alarm threshold")
    figure.update_yaxes(range=[0, 1.02], row=1, col=1)
    figure.update_layout(title="E2.3 Changepoint detection: tight turns loose")
    return ExperimentOutput(
        "E2.3",
        config.seed,
        asdict(config),
        {"by_threshold": summary.to_dict("records")},
        {"E2.3_changepoint": figure},
        {"E2.3_by_player": pd.DataFrame(rows), "E2.3_summary": summary},
    )

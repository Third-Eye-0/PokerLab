"""Experiments of the machine-learning module, E7.1-E7.3.

Replicates are independent simulated data sets and run in separate processes; every number
is a mean over replicates with a 95% t interval.
"""

import hashlib
import math
import os
import warnings
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Final, TypeVar

import numpy as np
import numpy.typing as npt
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
from sklearn.calibration import calibration_curve

from pokerlab.experiments.export import ExperimentOutput
from pokerlab.experiments.plotting_style import COLORWAY
from pokerlab.ml import calibration, evaluation, range_accuracy, real
from pokerlab.ml.dataset import (
    SimulationConfig,
    blocks,
    build,
    simulate,
    split_hands,
    true_probabilities,
)
from pokerlab.ml.features import decision_table, fit_priors
from pokerlab.ml.hands import from_record
from pokerlab.ml.likelihood import LearnedLikelihood
from pokerlab.ml.models import (
    BALANCED,
    BET_TASK,
    BOOSTING,
    MODELS,
    NETWORK,
    POPULATION,
    RESPONSE_TASK,
    TASKS,
    Task,
)
from pokerlab.ml.tuning import Fitted, train
from pokerlab.opponent.bots import BoardPool
from pokerlab.opponent.replay import Strengths

FloatArray = npt.NDArray[np.float64]
T = TypeVar("T")
SEED: Final = 20261205
TOLERANCE: Final = 0.05
ROOT: Final = Path(__file__).resolve().parents[2]
HISTORIES: Final = ROOT / "data" / "raw" / "handhistories"
PHH_HANDS: Final = ROOT / "data" / "raw" / "phh" / "data" / "pluribus"
"""The Pluribus hands of the PHH dataset (MIT licence), fetched by ``make data``."""
SETS: Final = ("public", "with cards")
FITTED_MODELS: Final = (*MODELS, POPULATION, BALANCED)
CURVE_TASKS: Final = (RESPONSE_TASK, BET_TASK)
ARMS: Final = (
    "uniform",
    "true parametric model",
    "parametric, fitted per player",
    "boosting, all cards",
    "boosting, showdowns only",
)


@dataclass(frozen=True)
class E7Config:
    """Sizes, replicates and seed of E7.1-E7.3."""

    players: int = 40
    hands: int = 30_000
    boards: int = 300
    replicates: int = 30
    hands_per_player: tuple[int, ...] = (50, 100, 250, 500, 1000, 1500)
    curve_test_hands: int = 7_500
    scored_hands: int = 750
    workers: int = 8
    seed: int = SEED

    @staticmethod
    def quick() -> "E7Config":
        """Small sizes for checking."""
        return E7Config(
            players=8,
            hands=2_000,
            boards=25,
            replicates=2,
            hands_per_player=(200, 400),
            curve_test_hands=500,
            scored_hands=40,
            workers=2,
        )

    def simulation(self, hands: int | None = None) -> SimulationConfig:
        """Settings of one simulated data set."""
        return SimulationConfig(self.players, hands or self.hands, self.boards, self.seed)


@dataclass(frozen=True, eq=False)
class Replicate:
    """Results of one replicate: scores, learning curves, importances, floors and warnings."""

    rows: list[dict[str, Any]]
    curves: list[dict[str, Any]]
    importance: list[dict[str, Any]]
    floors: list[dict[str, Any]]
    warnings: list[str]


_SHARED: dict[tuple[int, int], tuple[BoardPool, Strengths]] = {}


def _shared(config: E7Config) -> tuple[BoardPool, Strengths]:
    """The board pool and equity cache of this process."""
    key = (config.seed, config.boards)
    if key not in _SHARED:
        _SHARED[key] = (BoardPool(config.seed, config.boards), Strengths())
    return _SHARED[key]


def _integer_seed(seed: int, *key: int) -> int:
    return int(np.random.SeedSequence(seed, spawn_key=key).generate_state(1)[0] % 2**31)


def _quietly(function: Callable[[], T]) -> tuple[T, list[str]]:
    """Run, keeping the names and first lines of any warnings for the record."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = function()
    return result, [f"{w.category.__name__}: {str(w.message).splitlines()[0]}" for w in caught]


def run_replicates(function: Callable[[int], T], replicates: int, workers: int) -> list[T]:
    """``function(r)`` for every replicate, in processes if ``workers`` exceeds one."""
    if workers <= 1:
        return [function(r) for r in range(replicates)]
    # One thread per process: the processes already fill the machine.
    previous = os.environ.get("OMP_NUM_THREADS")
    os.environ["OMP_NUM_THREADS"] = "1"
    try:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            return list(pool.map(function, range(replicates)))
    finally:
        if previous is None:
            del os.environ["OMP_NUM_THREADS"]
        else:
            os.environ["OMP_NUM_THREADS"] = previous


def _interval(values: npt.ArrayLike) -> tuple[float, float]:
    """Mean and half width of the 95% t interval, ignoring missing values."""
    x = np.asarray(values, dtype=np.float64)
    x = x[~np.isnan(x)]
    if x.size < 2:
        return (float(x[0]) if x.size else math.nan), math.nan
    half = stats.t.ppf(0.975, x.size - 1) * np.std(x, ddof=1) / math.sqrt(x.size)
    return float(np.mean(x)), float(half)


def summarise(frame: pd.DataFrame, keys: Sequence[str], values: Sequence[str]) -> pd.DataFrame:
    """Mean and 95% half width of ``values`` over replicates, by ``keys``."""
    rows = []
    for group, part in frame.groupby(list(keys), sort=False):
        row: dict[str, Any] = dict(zip(keys, group, strict=True))
        for name in values:
            row[name], row[f"{name}_half"] = _interval(part[name])
        row["replicates"] = len(part)
        rows.append(row)
    return pd.DataFrame(rows)


# --- E7.1 -------------------------------------------------------------------------------


def _variants(fitted: Fitted, held: pd.DataFrame) -> list[tuple[str, Fitted]]:
    out = [("raw", fitted)]
    for method in calibration.METHODS:
        out.append((method, calibration.recalibrate(fitted, held, method)))
        if hasattr(fitted.search.best_estimator_, "decision_function"):
            out.append(
                (
                    f"{method}, default input",
                    calibration.recalibrate(fitted, held, method, "default"),
                )
            )
    return out


def _reliability(
    task: Task, model: str, features: str, variants: list[tuple[str, Fitted]], test: pd.DataFrame
) -> list[dict[str, Any]]:
    rows = test[task.rows(test)]
    labels = task.labels(rows["action"].tolist())
    out = []
    for variant, fitted in variants:
        if variant not in ("raw", "isotonic"):
            continue
        p = fitted.predict(rows)
        for i, name in enumerate(task.classes):
            observed, forecast = calibration_curve(
                (labels == name).astype(int),
                np.clip(p[:, i], 0, 1),
                n_bins=calibration.BINS,
                strategy="quantile",
            )
            out += [
                {
                    "task": task.name,
                    "features": features,
                    "model": model,
                    "variant": variant,
                    "class": name,
                    "forecast": float(f),
                    "observed": float(o),
                }
                for f, o in zip(forecast, observed, strict=True)
            ]
    return out


def _comparison(config: E7Config, replicate: int) -> Replicate:
    pool, strengths = _shared(config)
    simulation = config.simulation()
    data = build(simulation, pool, strengths, replicate)
    masks = blocks(data.table, config.hands)
    seed = _integer_seed(config.seed, 71, replicate)
    keep = evaluation.held_out_players(config.players, seed)
    other = build(simulation, pool, strengths, replicate, keep)
    seen = other.table["player"].isin(keep).to_numpy()
    unseen = data.table["player"].isin(keep).to_numpy()
    rows: list[dict[str, Any]] = []
    curves: list[dict[str, Any]] = []
    importance: list[dict[str, Any]] = []
    floors: list[dict[str, Any]] = []

    def record(
        task: Task, features: str, model: str, variant: str, arm: str, scores: evaluation.Scores
    ) -> None:
        rows.append(
            {
                "replicate": replicate,
                "task": task.name,
                "features": features,
                "model": model,
                "variant": variant,
                "arm": arm,
                **scores.record(),
                "remainder": scores.brier
                - (scores.reliability - scores.resolution + scores.uncertainty),
            }
        )

    training = data.table[masks["train"]]
    held = data.table[masks["calibration"]]
    test = data.table[masks["test"]]
    unseen_test = data.table[masks["test"] & ~unseen]
    for task in TASKS:
        record(task, "any", "true model", "raw", "all players", evaluation.oracle(task, test))
        record(
            task,
            "any",
            "true model",
            "raw",
            "held-out players",
            evaluation.oracle(task, unseen_test),
        )
        for features in SETS:
            for model in FITTED_MODELS:
                fitted = train(training, task, model, features, seed)
                variants = _variants(fitted, held)
                if model in (BOOSTING, NETWORK):
                    of_task = test[task.rows(test)]
                    isotonic = dict(variants)["isotonic"].predict(of_task)
                    floors.append(
                        {
                            "replicate": replicate,
                            "task": task.name,
                            "features": features,
                            "model": model,
                            "floor_shift": calibration.floor_shift(task.truth(of_task), isotonic),
                        }
                    )
                for variant, found in variants:
                    record(
                        task,
                        features,
                        model,
                        variant,
                        "all players",
                        evaluation.evaluate(found, test),
                    )
                if model not in MODELS:
                    if replicate == 0 and model == BALANCED:
                        curves += _reliability(task, model, features, variants, test)
                    continue
                record(
                    task,
                    features,
                    model,
                    "raw",
                    "held-out players",
                    evaluation.evaluate(fitted, unseen_test),
                )
                without = train(other.table[masks["train"] & seen], task, model, features, seed)
                record(
                    task,
                    features,
                    model,
                    "raw",
                    "held-out players, never trained on",
                    evaluation.evaluate(without, other.table[masks["test"] & ~seen]),
                )
                if replicate == 0:
                    curves += _reliability(task, model, features, variants, test)
                    if model == BOOSTING:
                        table = evaluation.importances(fitted, test, seed, repeats=5)
                        importance += [
                            {
                                "task": task.name,
                                "features": features,
                                **{str(k): v for k, v in r.items()},
                            }
                            for r in table.to_dict("records")
                        ]
    return Replicate(rows, curves, importance, floors, [])


def _comparison_replicate(config: E7Config, replicate: int) -> Replicate:
    result, caught = _quietly(partial(_comparison, config, replicate))
    return Replicate(result.rows, result.curves, result.importance, result.floors, caught)


SCORE_COLUMNS: Final = (
    "log_loss",
    "brier",
    "ece",
    "reliability",
    "resolution",
    "uncertainty",
    "remainder",
    "precision",
    "recall",
    "roc_auc",
    "bins",
    "mean_abs_error",
    "excess_log_loss",
)


def recovery(scores: pd.DataFrame) -> pd.DataFrame:
    """The pre-registered recovery criterion: with cards, tasks B and C."""
    rows = []
    for task in CURVE_TASKS:
        part = scores[
            (scores["task"] == task.name)
            & (scores["features"] == "with cards")
            & (scores["variant"] == "raw")
            & (scores["arm"] == "all players")
            & (scores["model"].isin(MODELS))
        ]
        found = summarise(part, ["model"], ["mean_abs_error"])
        best = found.sort_values("mean_abs_error").iloc[0]
        rows.append(
            {
                "task": task.name,
                "best_model": str(best["model"]),
                "mean_abs_error": float(best["mean_abs_error"]),
                "half_width": float(best["mean_abs_error_half"]),
                "tolerance": TOLERANCE,
                "met": bool(best["mean_abs_error"] <= TOLERANCE),
            }
        )
    return pd.DataFrame(rows)


def ece_reduction(
    scores: pd.DataFrame, variant: str = "isotonic"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """ECE raw minus recalibrated, paired within replicate: the mean over the 12 cells of
    the primary criterion, and every cell of the two models."""
    part = scores[(scores["arm"] == "all players") & scores["model"].isin((BOOSTING, NETWORK))]
    keys = ["replicate", "task", "features", "model"]
    raw = part[part["variant"] == "raw"].set_index(keys)["ece"]
    after = part[part["variant"] == variant].set_index(keys)["ece"]
    if variant.endswith("default input"):
        # Models without a decision function already calibrate probabilities.
        fallback = part[part["variant"] == variant.split(",")[0]].set_index(keys)["ece"]
        after = after.combine_first(fallback)
    difference = (raw - after).dropna().rename("reduction").reset_index()
    per_replicate = difference.groupby("replicate", as_index=False)["reduction"].mean()
    mean, half = _interval(per_replicate["reduction"])
    overall = pd.DataFrame(
        [
            {
                "variant": variant,
                "mean_reduction": mean,
                "half_width": half,
                "cells": len(difference) // max(len(per_replicate), 1),
                "met": bool(mean - half > 0),
            }
        ]
    )
    return overall, summarise(difference, ["task", "features", "model"], ["reduction"])


def _relative(path: Path) -> str:
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def _sources(paths: list[Path]) -> dict[str, int]:
    """Number of files per folder, relative to the repository."""
    counts: dict[str, int] = {}
    for path in paths:
        folder = _relative(path.parent)
        counts[folder] = counts.get(folder, 0) + 1
    return dict(sorted(counts.items()))


def _digest(paths: list[Path]) -> str:
    """SHA-256 over the relative paths and contents of the files, in sorted order: two runs
    used the same data exactly when the digests agree."""
    digest = hashlib.sha256()
    for path in sorted(paths, key=_relative):
        digest.update(_relative(path).encode() + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()


def _real_data(seed: int) -> tuple[dict[str, Any], pd.DataFrame | None]:
    paths = sorted(HISTORIES.glob("*.txt")) if HISTORIES.is_dir() else []
    paths += sorted(PHH_HANDS.rglob("*.phh")) if PHH_HANDS.is_dir() else []
    if not paths:
        return (
            {
                "status": "not run",
                "reason": "no hand-history files in data/raw/handhistories/ or "
                "data/raw/phh/data/pluribus/",
            },
            None,
        )
    loaded = real.load(paths)
    table = real.compare(loaded, seed)
    return (
        {
            "status": "run",
            "sources": _sources(paths),
            "sha256": _digest(paths),
            "hands": len(loaded.hands),
            "unreadable_hands": len(loaded.errors),
        },
        table,
    )


def _bars(frame: pd.DataFrame, value: str, title: str, axis: str) -> go.Figure:
    figure = make_subplots(rows=1, cols=2, subplot_titles=SETS, shared_yaxes=True)
    for k, model in enumerate(dict.fromkeys(frame["model"])):
        for column, features in enumerate(SETS, start=1):
            part = frame[(frame["model"] == model) & (frame["features"] == features)]
            figure.add_trace(
                go.Bar(
                    x=part["task"],
                    y=part[value],
                    error_y={"type": "data", "array": part[f"{value}_half"]},
                    name=model,
                    legendgroup=model,
                    showlegend=column == 1,
                    marker={"color": COLORWAY[k % len(COLORWAY)]},
                ),
                row=1,
                col=column,
            )
    figure.update_yaxes(title=axis, row=1, col=1)
    figure.update_layout(title=title, barmode="group")
    return figure


def comparison(config: E7Config) -> ExperimentOutput:
    """E7.1: models compared on log loss, Brier score and calibration."""
    results = run_replicates(
        partial(_comparison_replicate, config), config.replicates, config.workers
    )
    scores = pd.DataFrame([row for r in results for row in r.rows])
    table = summarise(scores, ["task", "features", "model", "variant", "arm"], SCORE_COLUMNS)
    recovered = recovery(scores)
    overall, cells = ece_reduction(scores)
    secondary, _ = ece_reduction(scores, "isotonic, default input")
    sigmoid, _ = ece_reduction(scores, "sigmoid")
    reductions = pd.concat([overall, secondary, sigmoid], ignore_index=True)
    main = table[
        (table["variant"] == "raw")
        & (table["arm"] == "all players")
        & (table["model"] != "true model")
    ]
    plain = main[main["model"] != BALANCED]
    figures = {
        "E7.1_excess_log_loss": _bars(
            plain, "excess_log_loss", "E7.1 Log loss above the true model", "nats per decision"
        ),
        "E7.1_recovery": _bars(
            plain,
            "mean_abs_error",
            "E7.1 Error of the predicted probabilities",
            "mean absolute error",
        ),
    }
    figures["E7.1_recovery"].add_hline(y=TOLERANCE, line_dash="dash", row=1, col=2)
    cell = cells.assign(cell=cells["task"] + ", " + cells["features"])
    figure = go.Figure()
    for k, model in enumerate((BOOSTING, NETWORK)):
        part = cell[cell["model"] == model]
        figure.add_trace(
            go.Bar(
                x=part["cell"],
                y=part["reduction"],
                error_y={"type": "data", "array": part["reduction_half"]},
                name=model,
                marker={"color": COLORWAY[k + 1]},
            )
        )
    figure.update_layout(title="E7.1 ECE removed by isotonic recalibration", barmode="group")
    figure.update_yaxes(title="ECE raw minus recalibrated")
    figures["E7.1_ece_reduction"] = figure
    curves = pd.DataFrame(results[0].curves)
    panels = [("bet", "bet"), ("response", "fold"), ("response", "raise")]
    reliability = make_subplots(rows=1, cols=3, subplot_titles=[f"P({c})" for _, c in panels])
    for column, (task, name) in enumerate(panels, start=1):
        reliability.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                showlegend=False,
                line={"color": "#999999", "dash": "dot"},
            ),
            row=1,
            col=column,
        )
        lines = (
            (BOOSTING, "raw"),
            (BOOSTING, "isotonic"),
            (BALANCED, "raw"),
            (BALANCED, "isotonic"),
        )
        for k, (model, variant) in enumerate(lines):
            part = curves[
                (curves["task"] == task)
                & (curves["class"] == name)
                & (curves["model"] == model)
                & (curves["variant"] == variant)
                & (curves["features"] == "with cards")
            ]
            label = f"{'boosting' if model == BOOSTING else 'class-weighted logistic'}, {variant}"
            reliability.add_trace(
                go.Scatter(
                    x=part["forecast"],
                    y=part["observed"],
                    mode="lines+markers",
                    name=label,
                    legendgroup=label,
                    showlegend=column == 1,
                    line={"color": COLORWAY[k]},
                ),
                row=1,
                col=column,
            )
    reliability.update_xaxes(title="forecast", range=[0, 1])
    reliability.update_yaxes(range=[0, 1])
    reliability.update_yaxes(title="observed frequency", row=1, col=1)
    reliability.update_layout(title="E7.1 Reliability with cards (one replicate)")
    figures["E7.1_reliability"] = reliability
    importance = pd.DataFrame(results[0].importance)
    ranked = make_subplots(rows=1, cols=2, subplot_titles=SETS, horizontal_spacing=0.25)
    for column, features in enumerate(SETS, start=1):
        part = importance[
            (importance["task"] == "response") & (importance["features"] == features)
        ].head(8)[::-1]
        ranked.add_trace(
            go.Bar(
                x=part["importance"],
                y=part["feature"],
                orientation="h",
                showlegend=False,
                error_x={"type": "data", "array": part["sd"]},
                marker={"color": COLORWAY[0]},
            ),
            row=1,
            col=column,
        )
    ranked.update_xaxes(title="rise in log loss")
    ranked.update_layout(title="E7.1 Permutation importance, boosting, fold/call/raise")
    figures["E7.1_importance"] = ranked
    floors = pd.DataFrame([row for r in results for row in r.floors])
    shift, shift_half = _interval(floors.groupby("replicate")["floor_shift"].mean())
    status, recorded = _real_data(config.seed)
    tables = {
        "E7.1_scores": table,
        "E7.1_recovery": recovered,
        "E7.1_ece_reduction": reductions,
        "E7.1_ece_cells": cells,
        "E7.1_reliability": curves,
        "E7.1_importance": importance,
        "E7.1_bin_floor": summarise(floors, ["task", "features", "model"], ["floor_shift"]),
    }
    if recorded is not None:
        tables["E7.1_real"] = recorded
    return ExperimentOutput(
        "E7.1",
        config.seed,
        asdict(config),
        {
            "recovery": recovered.to_dict("records"),
            "ece_reduction": reductions.to_dict("records"),
            "ece_floor_shift_from_fewer_bins": {"mean": shift, "half_width": shift_half},
            "warnings": sorted({w for r in results for w in r.warnings}),
            "real_data": status,
        },
        figures,
        tables,
    )


# --- E7.2 -------------------------------------------------------------------------------


def _curve(config: E7Config, replicate: int) -> list[dict[str, Any]]:
    pool, strengths = _shared(config)
    largest = config.players * max(config.hands_per_player) // 2
    simulation = config.simulation(largest + config.curve_test_hands)
    population = simulate(simulation, pool, 1000 + replicate)
    hands = tuple(from_record(r) for r in population.records)
    truth = true_probabilities(population.records, population.models, strengths)
    lengths = np.array([len(h.actions) for h in hands])
    starts = np.concatenate(([0], np.cumsum(lengths)))
    seed = _integer_seed(config.seed, 72, replicate)
    rows = []
    for per_player in config.hands_per_player:
        count = config.players * per_player // 2
        sequence = hands[:count] + hands[largest:]
        table = decision_table(sequence, fit_priors(hands[:count]), strengths)
        known = np.concatenate((truth[: starts[count]], truth[starts[largest] :]))
        for i, name in enumerate(("p_fold", "p_check", "p_call", "p_aggress")):
            table[name] = known[:, i]
        training = table[table["hand_id"] < count]
        test = table[table["hand_id"] >= largest]
        for task in CURVE_TASKS:
            for features in SETS:
                for model in (*MODELS, POPULATION):
                    fitted = train(training, task, model, features, seed)
                    scores = evaluation.evaluate(fitted, test)
                    rows.append(
                        {
                            "replicate": replicate,
                            "hands_per_player": per_player,
                            "task": task.name,
                            "features": features,
                            "model": model,
                            "training_decisions": fitted.rows,
                            **scores.record(),
                        }
                    )
    return rows


def _curve_replicate(config: E7Config, replicate: int) -> tuple[list[dict[str, Any]], list[str]]:
    return _quietly(partial(_curve, config, replicate))


def learning_curves(config: E7Config) -> ExperimentOutput:
    """E7.2: performance against the number of training hands per player."""
    results = run_replicates(partial(_curve_replicate, config), config.replicates, config.workers)
    scores = pd.DataFrame([row for rows, _ in results for row in rows])
    table = summarise(
        scores,
        ["hands_per_player", "task", "features", "model"],
        ["log_loss", "excess_log_loss", "mean_abs_error", "ece", "training_decisions"],
    )
    figures = {}
    for value, axis, title in (
        ("excess_log_loss", "log loss above the true model", "E7.2 Learning curves: log loss"),
        ("mean_abs_error", "mean absolute error", "E7.2 Learning curves: probability error"),
    ):
        figure = make_subplots(
            rows=2,
            cols=2,
            shared_xaxes=True,
            vertical_spacing=0.1,
            subplot_titles=[f"{t.title}, {f}" for t in CURVE_TASKS for f in SETS],
        )
        for row, task in enumerate(CURVE_TASKS, start=1):
            for column, features in enumerate(SETS, start=1):
                for k, model in enumerate((*MODELS, POPULATION)):
                    part = table[
                        (table["task"] == task.name)
                        & (table["features"] == features)
                        & (table["model"] == model)
                    ]
                    figure.add_trace(
                        go.Scatter(
                            x=part["hands_per_player"],
                            y=part[value],
                            name=model,
                            error_y={"type": "data", "array": part[f"{value}_half"]},
                            legendgroup=model,
                            showlegend=row == column == 1,
                            mode="lines+markers",
                            line={"color": COLORWAY[k]},
                        ),
                        row=row,
                        col=column,
                    )
        figure.update_xaxes(type="log")
        figure.update_xaxes(title="training hands per player", row=2)
        figure.update_yaxes(title=axis, col=1)
        figure.update_layout(title=title)
        figures[f"E7.2_{value}"] = figure
    last = table[table["hands_per_player"] == max(config.hands_per_player)]
    return ExperimentOutput(
        "E7.2",
        config.seed,
        asdict(config),
        {
            "at_most_hands": last.to_dict("records"),
            "warnings": sorted({w for _, caught in results for w in caught}),
        },
        figures,
        {"E7.2_learning_curves": table},
    )


# --- E7.3 -------------------------------------------------------------------------------


def _ranges(config: E7Config, replicate: int) -> pd.DataFrame:
    pool, strengths = _shared(config)
    data = build(config.simulation(), pool, strengths, 2000 + replicate)
    first_calibration, first_test = split_hands(config.hands)
    training = data.table[data.table["hand_id"] < first_calibration]
    seed = _integer_seed(config.seed, 73, replicate)
    everything = LearnedLikelihood(
        {t.name: train(training, t, BOOSTING, "with cards", seed) for t in TASKS}
    )
    shown = training[training["shown"] & (training["action"] != "fold")]
    showdown = LearnedLikelihood(
        {t.name: train(shown, t, BOOSTING, "with cards", seed) for t in (RESPONSE_TASK, BET_TASK)}
    )
    parametric = {
        ARMS[1]: data.population.models,
        ARMS[2]: range_accuracy.fitted_players(data, first_calibration, strengths),
    }
    found = range_accuracy.score(
        data,
        first_test,
        config.scored_hands,
        parametric,
        {ARMS[3]: everything, ARMS[4]: showdown},
        strengths,
    )
    out = []
    for subset, part in (("did not fold", found), ("shown down", found[found["shown"]])):
        for arm, group in part.groupby("arm", sort=False):
            out.append(
                {
                    "replicate": replicate,
                    "subset": subset,
                    "arm": arm,
                    "gain": float(group["gain"].mean()),
                    "ranges": len(group),
                }
            )
        out.append(
            {
                "replicate": replicate,
                "subset": subset,
                "arm": ARMS[0],
                "gain": 0.0,
                "ranges": len(part) // max(part["arm"].nunique(), 1),
            }
        )
    return pd.DataFrame(out)


def _ranges_replicate(config: E7Config, replicate: int) -> tuple[pd.DataFrame, list[str]]:
    return _quietly(partial(_ranges, config, replicate))


def range_scores(config: E7Config) -> ExperimentOutput:
    """E7.3: range accuracy with parametric and learned likelihoods."""
    results = run_replicates(partial(_ranges_replicate, config), config.replicates, config.workers)
    scores = pd.concat([frame for frame, _ in results], ignore_index=True)
    table = summarise(scores, ["subset", "arm"], ["gain", "ranges"])
    table = table.sort_values(
        ["subset", "arm"],
        key=lambda c: c.map({a: i for i, a in enumerate(ARMS)}).fillna(0) if c.name == "arm" else c,
    ).reset_index(drop=True)
    wide = scores.pivot_table(index=["replicate", "subset"], columns="arm", values="gain")
    pairs = []
    for better, worse in ((ARMS[3], ARMS[2]), (ARMS[3], ARMS[4]), (ARMS[1], ARMS[3])):
        for level, part in wide.groupby(level="subset"):
            mean, half = _interval(part[better] - part[worse])
            pairs.append(
                {
                    "subset": level,
                    "first": better,
                    "second": worse,
                    "difference": mean,
                    "half_width": half,
                }
            )
    differences = pd.DataFrame(pairs)
    figure = go.Figure()
    for k, subset in enumerate(("did not fold", "shown down")):
        part = table[table["subset"] == subset]
        figure.add_trace(
            go.Bar(
                x=part["arm"],
                y=part["gain"],
                name=subset,
                error_y={"type": "data", "array": part["gain_half"]},
                marker={"color": COLORWAY[k]},
            )
        )
    figure.update_layout(title="E7.3 Information about the true hand", barmode="group")
    figure.update_yaxes(title="log score gain over uniform (nats)")
    return ExperimentOutput(
        "E7.3",
        config.seed,
        asdict(config),
        {
            "gain": table.to_dict("records"),
            "paired_differences": differences.to_dict("records"),
            "warnings": sorted({w for _, caught in results for w in caught}),
        },
        {"E7.3_range_accuracy": figure},
        {"E7.3_range_accuracy": table, "E7.3_differences": differences},
    )

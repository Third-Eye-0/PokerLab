"""Machine-learning service: train and compare action predictors.

Every run is stored in the ``ml_models`` table with its fitted pipelines saved beside the
database.
"""

import uuid
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any, Final

import joblib
import numpy as np
from sklearn.calibration import calibration_curve

from pokerlab.db.models import MLModel
from pokerlab.db.session import data_directory, session
from pokerlab.ml import calibration, evaluation, real
from pokerlab.ml.dataset import (
    TRUTH,
    SimulationConfig,
    blocks,
    build,
    simulate,
    split_hands,
    true_probabilities,
)
from pokerlab.ml.features import decision_table, fit_priors
from pokerlab.ml.hands import from_record
from pokerlab.ml.models import MODELS, POPULATION, TASKS, Task
from pokerlab.ml.parser import ParsedHand, parse_text
from pokerlab.ml.tuning import Fitted
from pokerlab.ml.tuning import train as fit_model
from pokerlab.opponent.bots import BoardPool
from pokerlab.opponent.replay import Strengths
from pokerlab.services.progress import Report, check

DEFAULT_SEED: Final = 20261205
TASK_TITLES: Final = {t.name: t.title for t in TASKS}
MODEL_NAMES: Final = (*MODELS, POPULATION)
FEATURE_SET_NAMES: Final = ("public", "with cards")
RECALIBRATIONS: Final = calibration.METHODS
MIN_HANDS: Final = 1_000
MAX_HANDS: Final = 100_000
_BOARDS: Final = 150

__all__ = [
    "DEFAULT_SEED",
    "FEATURE_SET_NAMES",
    "MAX_HANDS",
    "MIN_HANDS",
    "MODEL_NAMES",
    "RECALIBRATIONS",
    "TASK_TITLES",
    "HistoryReport",
    "LearningPoint",
    "TrainConfig",
    "TrainReport",
    "learning_curves",
    "metrics",
    "train",
    "train_on_histories",
]


@dataclass(frozen=True)
class TrainConfig:
    """Simulated heads-up hands; the split is 60% training, 15% calibration, 25% test,
    in time order."""

    players: int = 20
    hands: int = 8_000
    task: str = "response"
    features: str = "with cards"
    models: tuple[str, ...] = MODEL_NAMES
    recalibration: str = "isotonic"

    def __post_init__(self) -> None:
        if not MIN_HANDS <= self.hands <= MAX_HANDS:
            raise ValueError(f"hands must be between {MIN_HANDS} and {MAX_HANDS}")
        if not 4 <= self.players <= 200:
            raise ValueError("players must be between 4 and 200")
        if self.task not in TASK_TITLES or self.features not in FEATURE_SET_NAMES:
            raise ValueError("unknown task or feature set")
        if not self.models or any(m not in MODEL_NAMES for m in self.models):
            raise ValueError("choose at least one known model")
        if self.recalibration not in RECALIBRATIONS:
            raise ValueError("unknown recalibration method")


@dataclass(frozen=True)
class ReliabilityPoint:
    """A point of a reliability curve: mean forecast and observed frequency in one bin."""

    model: str
    variant: str
    outcome: str
    forecast: float
    observed: float


@dataclass(frozen=True)
class Importance:
    """Permutation importance of one feature: mean and standard deviation of the loss increase."""

    feature: str
    mean: float
    sd: float


@dataclass(frozen=True)
class TrainReport:
    """``metrics`` holds one record per model and variant (and one for the true model),
    scored on the test block. ``importance`` is for ``best_model``, the one with the lowest
    test log loss before recalibration."""

    model_id: str
    seed: int
    config: TrainConfig
    classes: tuple[str, ...]
    rows: dict[str, int]
    metrics: tuple[dict[str, Any], ...]
    parameters: dict[str, dict[str, Any]]
    reliability: tuple[ReliabilityPoint, ...]
    best_model: str
    importance: tuple[Importance, ...]


def _task(name: str) -> Task:
    return next(t for t in TASKS if t.name == name)


def train(
    config: TrainConfig, seed: int = DEFAULT_SEED, report: Report | None = None
) -> TrainReport:
    """Simulate, tune, fit, recalibrate and score. ``report`` is called before the data are
    built and before every model; returning False stops the run (:class:`CancelledError`)."""
    if seed < 0:
        raise ValueError("the seed must not be negative")
    steps = len(config.models) + 2
    check(report, 0.0, "simulating")
    pool = BoardPool(seed, _BOARDS)
    simulation = SimulationConfig(config.players, config.hands, _BOARDS, seed)
    data = build(simulation, pool, Strengths())
    masks = blocks(data.table, config.hands)
    task = _task(config.task)
    training, held, test = (data.table[masks[k]] for k in ("train", "calibration", "test"))
    rows = test[task.rows(test)]
    labels = task.labels(rows["action"].tolist())
    records: list[dict[str, Any]] = [
        {"model": "true model", "variant": "raw", **evaluation.oracle(task, test).record()}
    ]
    points: list[ReliabilityPoint] = []
    parameters: dict[str, dict[str, Any]] = {}
    fitted: dict[str, Fitted] = {}
    losses: dict[str, float] = {}
    for number, name in enumerate(config.models, start=1):
        check(report, number / steps, f"fitting {name}")
        model = fit_model(training, task, name, config.features, seed % 2**31)
        fitted[name] = model
        parameters[name] = model.best_parameters
        again = calibration.recalibrate(model, held, config.recalibration)
        for variant, found in (("raw", model), (config.recalibration, again)):
            scores = evaluation.evaluate(found, test)
            records.append({"model": name, "variant": variant, **scores.record()})
            if variant == "raw":
                losses[name] = scores.log_loss
            p = found.predict(rows)
            for i, outcome in enumerate(task.classes):
                observed, forecast = calibration_curve(
                    (labels == outcome).astype(int),
                    np.clip(p[:, i], 0, 1),
                    n_bins=calibration.BINS,
                    strategy="quantile",
                )
                points += [
                    ReliabilityPoint(name, variant, outcome, float(f), float(o))
                    for f, o in zip(forecast, observed, strict=True)
                ]
    best = min(losses, key=lambda k: losses[k])
    check(report, (steps - 1) / steps, "permutation importance")
    table = evaluation.importances(fitted[best], test, seed % 2**31, repeats=5)
    result = TrainReport(
        uuid.uuid4().hex[:12],
        seed,
        config,
        task.classes,
        {k: int(task.rows(data.table[m]).sum()) for k, m in masks.items()},
        tuple(records),
        parameters,
        tuple(points),
        best,
        tuple(
            Importance(str(f), float(m), float(s))
            for f, m, s in zip(table["feature"], table["importance"], table["sd"], strict=True)
        ),
    )
    _store(result, fitted)
    return result


def _store(result: TrainReport, fitted: dict[str, Fitted]) -> None:
    folder = data_directory() / "models"
    folder.mkdir(parents=True, exist_ok=True)
    artifact = folder / f"{result.model_id}.joblib"
    joblib.dump({name: model.search for name, model in fitted.items()}, artifact)
    with session() as db:
        db.add(
            MLModel(
                id=result.model_id,
                model_type=result.best_model,
                features=result.config.features,
                metrics=asdict(result),
                artifact_path=str(artifact),
            )
        )


def metrics(model_id: str) -> TrainReport:
    """The report of an earlier :func:`train` call."""
    with session() as db:
        row = db.get(MLModel, model_id)
    if row is None:
        raise ValueError(f"unknown model id {model_id!r}")
    data = row.metrics
    config = {**data["config"], "models": tuple(data["config"]["models"])}
    return TrainReport(
        data["model_id"],
        data["seed"],
        TrainConfig(**config),
        tuple(data["classes"]),
        data["rows"],
        tuple(data["metrics"]),
        data["parameters"],
        tuple(ReliabilityPoint(**p) for p in data["reliability"]),
        data["best_model"],
        tuple(Importance(**i) for i in data["importance"]),
    )


@dataclass(frozen=True)
class HistoryReport:
    """Hands read from uploaded histories, unreadable hands and the models' scores."""

    hands: int
    unreadable: tuple[str, ...]
    metrics: tuple[dict[str, Any], ...]


def train_on_histories(files: Sequence[tuple[str, str]], seed: int = DEFAULT_SEED) -> HistoryReport:
    """Compare the models on recorded hands: ``files`` are (name, PokerStars-format text)
    pairs that the user chose. Public features only."""
    hands: dict[str, ParsedHand] = {}
    errors: list[str] = []
    for name, text in files:
        result = parse_text(text, name)
        errors += [f"{name}: {e}" for e in result.errors]
        for hand in result.hands:
            hands.setdefault(hand.site_hand_id, hand)
    loaded = real.Loaded(tuple(hands.values()), tuple(errors), tuple(n for n, _ in files))
    table = real.compare(loaded, seed % 2**31)
    records = [{str(k): v for k, v in r.items()} for r in table.to_dict("records")]
    return HistoryReport(len(loaded.hands), loaded.errors, tuple(records))


@dataclass(frozen=True)
class LearningPoint:
    """One model fitted on the first ``training_hands`` hands, scored on the test block."""

    model: str
    training_hands: int
    training_decisions: int
    log_loss: float
    true_log_loss: float
    mean_abs_error: float


def learning_curves(
    config: TrainConfig,
    seed: int = DEFAULT_SEED,
    fractions: tuple[float, ...] = (0.25, 0.5, 1.0),
    report: Report | None = None,
) -> list[LearningPoint]:
    """Test performance against the length of the training prefix, on one simulated data
    set. Population statistics are refitted on each prefix; the test block is fixed.
    Experiment E7.2 repeats this over independent data sets."""
    if seed < 0:
        raise ValueError("the seed must not be negative")
    if not fractions or any(not 0 < f <= 1 for f in fractions):
        raise ValueError("fractions of the training block lie in (0, 1]")
    check(report, 0.0, "simulating")
    pool = BoardPool(seed, _BOARDS)
    strengths = Strengths()
    population = simulate(SimulationConfig(config.players, config.hands, _BOARDS, seed), pool)
    hands = tuple(from_record(r) for r in population.records)
    truth = true_probabilities(population.records, population.models, strengths)
    starts = np.concatenate(([0], np.cumsum([len(h.actions) for h in hands])))
    train_end, _ = split_hands(config.hands)
    test_start = split_hands(config.hands)[1]
    task = _task(config.task)
    points: list[LearningPoint] = []
    total = len(fractions) * len(config.models)
    done = 0
    for fraction in sorted(fractions):
        count = max(round(fraction * train_end), 200)
        table = decision_table(
            hands[:count] + hands[test_start:], fit_priors(hands[:count]), strengths
        )
        known = np.concatenate((truth[: starts[count]], truth[starts[test_start] :]))
        for i, name in enumerate(TRUTH):
            table[name] = known[:, i]
        first = int(starts[count])
        training, test = table.iloc[:first], table.iloc[first:]
        floor = evaluation.oracle(task, test).log_loss
        for model in config.models:
            check(report, done / total, f"{model} on {count:,} hands")
            fitted = fit_model(training, task, model, config.features, seed % 2**31)
            scores = evaluation.evaluate(fitted, test).record()
            points.append(
                LearningPoint(
                    model,
                    count,
                    fitted.rows,
                    float(scores["log_loss"]),
                    float(floor),
                    float(scores["mean_abs_error"]),
                )
            )
            done += 1
    return points

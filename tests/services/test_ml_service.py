"""The machine-learning service."""

import numpy as np
import pytest

from pokerlab.ml.writer import write_hands
from pokerlab.opponent.bots import STYLES, BoardPool, sample_player, simulate_matches
from pokerlab.services import ml_service as ml

CONFIG = ml.TrainConfig(players=8, hands=2000, models=("logistic regression", "population model"))


def test_train_and_metrics() -> None:
    report = ml.train(CONFIG)
    stored = ml.metrics(report.model_id)
    assert (stored.config, stored.best_model, stored.rows) == (
        report.config,
        report.best_model,
        report.rows,
    )
    assert stored.reliability == report.reliability
    assert stored.importance == report.importance
    with pytest.raises(ValueError, match="seed"):
        ml.train(CONFIG, -1)
    assert report.rows["train"] > report.rows["test"] > report.rows["calibration"]
    assert [(r["model"], r["variant"]) for r in report.metrics][:3] == [
        ("true model", "raw"),
        ("logistic regression", "raw"),
        ("logistic regression", "isotonic"),
    ]
    assert report.best_model in CONFIG.models
    assert report.importance[0].mean >= report.importance[-1].mean
    assert {p.outcome for p in report.reliability} == set(report.classes)
    again = ml.train(CONFIG)
    np.testing.assert_allclose(
        [r["log_loss"] for r in again.metrics], [r["log_loss"] for r in report.metrics]
    )
    with pytest.raises(ValueError, match="unknown model id"):
        ml.metrics("nothing")


@pytest.mark.parametrize(
    "changes",
    [
        {"hands": 10},
        {"players": 2},
        {"task": "x"},
        {"features": "x"},
        {"models": ()},
        {"recalibration": "x"},
    ],
)
def test_bad_configurations(changes: dict[str, object]) -> None:
    with pytest.raises(ValueError):  # noqa: PT011
        ml.TrainConfig(**changes)  # type: ignore[arg-type]


def test_histories() -> None:
    rng = np.random.default_rng(3)
    models = {i: sample_player(STYLES[i % 4], rng) for i in range(6)}
    records = simulate_matches(models, list(models), 2500, BoardPool(3, 30), rng)
    text = write_hands(records, {i: f"SimBot{i}" for i in models})
    found = ml.train_on_histories([("a.txt", text)], 1)
    assert found.hands == len(records)
    assert found.metrics
    with pytest.raises(ValueError, match="at least"):
        ml.train_on_histories([("empty.txt", "")], 1)

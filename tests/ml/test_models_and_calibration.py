"""Calibration identities on constructed forecasts, the pipelines and the likelihood."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import brier_score_loss

from pokerlab.core.card import NUM_COMBOS
from pokerlab.ml import calibration, evaluation
from pokerlab.ml.dataset import Dataset, SimulationConfig, blocks, build
from pokerlab.ml.likelihood import LearnedLikelihood
from pokerlab.ml.models import (
    BALANCED,
    BET_TASK,
    BOOSTING,
    FOLD_TASK,
    LOGISTIC,
    NETWORK,
    POPULATION,
    RESPONSE_TASK,
    TASKS,
    build_pipeline,
    columns_for,
)
from pokerlab.ml.tuning import Fitted, train
from pokerlab.opponent.bots import BoardPool
from pokerlab.opponent.replay import Strengths

CONFIG = SimulationConfig(players=8, hands=3000, boards=25, seed=4)
STRENGTHS = Strengths()


@pytest.fixture(scope="module")
def data() -> Dataset:
    return build(CONFIG, BoardPool(CONFIG.seed, CONFIG.boards), STRENGTHS)


def test_ties_share_a_bin() -> None:
    step = np.repeat([0.1, 0.4, 0.9], [500, 3, 7])
    assert np.unique(calibration.bin_ids(step)).size == 3
    many = np.concatenate((np.full(900, 0.2), np.linspace(0, 1, 100)))
    ids = calibration.bin_ids(many)
    assert np.unique(ids[:900]).size == 1
    assert 2 <= np.unique(ids).size <= 15


def test_ece_and_murphy_by_hand() -> None:
    """Two forecast values; the observed frequencies are 0.5 at 0.2 and 0.9 at 0.9."""
    p1 = np.array([0.2] * 10 + [0.9] * 10)
    y = np.array([1] * 5 + [0] * 5 + [1] * 9 + [0])
    p = np.column_stack((1 - p1, p1))
    assert calibration.expected_calibration_error(y, p) == pytest.approx(0.15)
    parts = calibration.murphy(y, p)
    assert parts.remainder == pytest.approx(0, abs=1e-15)
    assert parts.reliability == pytest.approx(2 * 0.5 * 0.09)
    assert parts.resolution == pytest.approx(2 * 0.04)
    assert parts.uncertainty == pytest.approx(2 * 0.7 * 0.3)
    assert parts.brier == pytest.approx(brier_score_loss(y, p, scale_by_half=False))


def test_perfect_forecasts_have_small_error() -> None:
    rng = np.random.default_rng(1)
    p1 = rng.random(200_000)
    y = (rng.random(p1.size) < p1).astype(int)
    p = np.column_stack((1 - p1, p1))
    assert calibration.expected_calibration_error(y, p) < 0.006
    squared = np.column_stack((1 - p1**2, p1**2))
    assert calibration.expected_calibration_error(y, squared) > 0.1
    parts = calibration.murphy(y, p)
    assert abs(parts.remainder) < 0.002
    assert parts.brier == pytest.approx(brier_score_loss(y, p, scale_by_half=False))


def test_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="one outcome"):
        calibration.murphy([0, 1], [0.5, 0.5])
    with pytest.raises(ValueError, match="out of range"):
        calibration.murphy([2], [[0.5, 0.5]])
    with pytest.raises(ValueError, match="unknown model"):
        build_pipeline("magic", ("street",), 0)
    with pytest.raises(ValueError, match="feature set"):
        columns_for(LOGISTIC, "magic")


@pytest.mark.parametrize("model", [LOGISTIC, BOOSTING, NETWORK, POPULATION, BALANCED])
def test_every_pipeline_trains_and_beats_ignorance(data: Dataset, model: str) -> None:
    masks = blocks(data.table, CONFIG.hands)
    fitted = train(data.table[masks["train"]], BET_TASK, model, "with cards", 7)
    scores = evaluation.evaluate(fitted, data.table[masks["test"]])
    floor = evaluation.oracle(BET_TASK, data.table[masks["test"]])
    assert floor.mean_abs_error == 0
    assert scores.excess_log_loss == pytest.approx(scores.log_loss - floor.log_loss)
    if model != BALANCED:
        assert scores.log_loss < np.log(2)
        assert scores.mean_abs_error < 0.2
    for method in calibration.METHODS:
        again = calibration.recalibrate(fitted, data.table[masks["calibration"]], method)
        p = again.predict(data.table[masks["test"]][:50])
        np.testing.assert_allclose(p.sum(axis=1), 1)
    assert fitted.best_parameters


def test_public_models_never_see_cards(data: Dataset) -> None:
    masks = blocks(data.table, CONFIG.hands)
    fitted = train(data.table[masks["train"]], FOLD_TASK, LOGISTIC, "public", 7)
    assert "equity" not in fitted.columns
    table = evaluation.importances(fitted, data.table[masks["test"]], 3, repeats=3)
    assert set(table["feature"]) == set(fitted.columns)
    with pytest.raises(ValueError, match="cards"):
        LearnedLikelihood({"response": fitted, "bet": fitted})


def test_learned_likelihood(data: Dataset) -> None:
    masks = blocks(data.table, CONFIG.hands)
    training = data.table[masks["train"]]
    models = {t.name: train(training, t, LOGISTIC, "with cards", 7) for t in TASKS}
    rows = data.table[masks["test"]].iloc[:40]
    equity = np.tile(np.linspace(0, 1, NUM_COMBOS), (len(rows), 1))
    matrix = LearnedLikelihood(models).matrix(rows, equity)
    assert matrix.shape == (40, NUM_COMBOS, 4)
    np.testing.assert_allclose(matrix.sum(axis=2), 1)
    facing = rows["facing"].to_numpy() > 0
    assert np.all(matrix[~facing][:, :, 0] == 0)
    # The row for a combo equals predicting that combo's row directly.
    where = np.flatnonzero(RESPONSE_TASK.rows(rows))[0]
    single = rows.iloc[[where]].copy()
    single["equity"] = equity[where, 700]
    single["equity_squared"] = equity[where, 700] ** 2
    direct = models["response"].predict(single)[0]
    assert matrix[where, 700, 2] == pytest.approx(direct[0])  # call
    assert matrix[where, 700, 0] == pytest.approx(direct[1])  # fold
    without = LearnedLikelihood({k: v for k, v in models.items() if k != "fold"})
    assert np.all(without.matrix(rows, equity).sum(axis=2) == pytest.approx(1))
    with pytest.raises(ValueError, match="need a model"):
        LearnedLikelihood({})


def test_held_out_players() -> None:
    train_players = evaluation.held_out_players(40, 5)
    assert len(train_players) == 30
    assert train_players == evaluation.held_out_players(40, 5)
    assert train_players != evaluation.held_out_players(40, 6)


@pytest.mark.parametrize("model", [LOGISTIC, BOOSTING, NETWORK, POPULATION])
def test_isotonic_maps_cannot_lose_on_their_own_data(data: Dataset, model: str) -> None:
    """Fitted by least squares over increasing maps of p_c, the identity among them, so on
    the calibration block each class's squared error cannot exceed the raw one. This
    fails when the map is fitted to one logit of a multinomial model."""
    masks = blocks(data.table, CONFIG.hands)
    fitted = train(data.table[masks["train"]], RESPONSE_TASK, model, "with cards", 7)
    held = data.table[masks["calibration"]]
    again = calibration.recalibrate(fitted, held, "isotonic")
    rows = held[RESPONSE_TASK.rows(held)]
    raw = fitted.predict(rows)
    labels = RESPONSE_TASK.labels(rows["action"].tolist())
    (pair,) = again.search.calibrated_classifiers_
    for i, name in enumerate(RESPONSE_TASK.classes):
        outcome = (labels == name).astype(float)
        mapped = pair.calibrators[i].predict(raw[:, i])
        assert np.mean((mapped - outcome) ** 2) <= np.mean((raw[:, i] - outcome) ** 2) + 1e-12
    default = calibration.recalibrate(fitted, held, "isotonic", "default")
    assert default.predict(rows[:20]).shape == (20, 3)
    with pytest.raises(ValueError, match="unknown method"):
        calibration.recalibrate(fitted, held, "isotonic", "logits")
    with pytest.raises(RuntimeError, match="already fitted"):
        calibration.ProbabilityOnly(fitted.search).fit(rows, labels)


class Given(ClassifierMixin, BaseEstimator):  # type: ignore[misc]
    """A "model" whose forecast of the second class is the column ``p``."""

    def fit(self, X: object, y: object) -> "Given":  # noqa: N803
        self.classes_ = np.array(BET_TASK.classes)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
        p = X["p"].to_numpy()
        both: np.ndarray = np.column_stack((1 - p, p))
        return both

    def predict(self, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
        chosen: np.ndarray = self.classes_[(X["p"].to_numpy() > 0.5).astype(int)]
        return chosen


def test_platt_scaling_leaves_calibrated_forecasts_alone() -> None:
    """On log-odds the identity is a Platt map; scaling probabilities directly gives an
    error of several hundredths here."""
    rng = np.random.default_rng(8)
    p = rng.uniform(0.02, 0.98, 100_000)
    table = pd.DataFrame(
        {
            "p": p,
            "facing": 0.0,
            "raise_allowed": 1.0,
            "action": np.where(rng.random(p.size) < p, "check", "bet"),
        }
    )
    held, test = table.iloc[:50_000], table.iloc[50_000:]
    model = Given().fit(None, None)
    fitted = Fitted(BET_TASK, "given", "public", ("p",), BET_TASK.classes, model, 0)
    labels = BET_TASK.labels(test["action"].tolist())
    outcome = (labels == "check").astype(int)
    before = calibration.expected_calibration_error(outcome, fitted.predict(test))
    again = calibration.recalibrate(fitted, held, "sigmoid")
    after = calibration.expected_calibration_error(outcome, again.predict(test))
    assert before < 0.008
    assert after < 0.012


def test_floor_of_coarser_bins() -> None:
    rng = np.random.default_rng(2)
    truth = rng.uniform(0.05, 0.95, 20_000)
    p = np.column_stack((1 - truth, truth))
    assert calibration.floor_shift(p, p) == pytest.approx(0, abs=1e-15)
    coarse = np.round(p * 3) / 3
    predicted = calibration.floor_shift(p, coarse)
    simulated = []
    for _ in range(200):
        y = (rng.random(truth.size) < truth).astype(int)
        simulated.append(
            calibration.expected_calibration_error(y, p)
            - calibration.expected_calibration_error(y, p, int(np.unique(coarse[:, 1]).size))
        )
    assert predicted > 0
    assert predicted == pytest.approx(np.mean(simulated), rel=0.1)

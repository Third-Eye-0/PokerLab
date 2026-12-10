"""Scores, reference points, player hold-out and feature importance."""

from dataclasses import asdict, dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import log_loss, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

from pokerlab.ml.calibration import bins_used, expected_calibration_error, murphy
from pokerlab.ml.models import Task
from pokerlab.ml.tuning import Fitted

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class Scores:
    """``precision``, ``recall`` and ``roc_auc`` are macro averages over classes (NaN for
    the area when a class is absent). The recovery fields need the true probabilities."""

    rows: int
    log_loss: float
    brier: float
    ece: float
    reliability: float
    resolution: float
    uncertainty: float
    precision: float
    recall: float
    roc_auc: float
    bins: float
    mean_abs_error: float = float("nan")
    excess_log_loss: float = float("nan")

    def record(self) -> dict[str, float]:
        """The scores as a plain dictionary of floats."""
        return {k: float(v) for k, v in asdict(self).items()}


def score_probabilities(
    task: Task,
    labels: npt.NDArray[np.str_],
    probabilities: FloatArray,
    truth: FloatArray | None = None,
) -> Scores:
    """Log loss, Brier, ECE, Murphy terms, precision, recall and AUC of predicted probabilities, and
    the error against the true probabilities when known."""
    classes = list(task.classes)
    y = np.array([classes.index(str(v)) for v in labels], dtype=np.int64)
    p = probabilities / probabilities.sum(axis=1, keepdims=True)
    loss = float(log_loss(labels, p, labels=classes))
    decomposition = murphy(y, p)
    predicted = p.argmax(axis=1)
    precision, recall, _, _ = precision_recall_fscore_support(
        y, predicted, labels=range(len(classes)), average="macro", zero_division=0
    )
    area = float("nan")
    if np.unique(y).size == len(classes):
        if len(classes) == 2:
            area = float(roc_auc_score(y, p[:, 1]))
        else:
            area = float(roc_auc_score(y, p, multi_class="ovr", average="macro"))
    error = excess = float("nan")
    if truth is not None:
        error = float(np.mean(np.abs(p - truth)))
        excess = loss - float(log_loss(labels, truth, labels=classes))
    return Scores(
        int(y.size),
        loss,
        decomposition.brier,
        expected_calibration_error(y, p),
        decomposition.reliability,
        decomposition.resolution,
        decomposition.uncertainty,
        float(precision),
        float(recall),
        area,
        bins_used(p),
        error,
        excess,
    )


def evaluate(fitted: Fitted, table: pd.DataFrame) -> Scores:
    """On the rows of ``table`` that belong to the model's task."""
    task = fitted.task
    rows = table[task.rows(table)]
    truth = task.truth(rows) if "p_fold" in rows.columns else None
    return score_probabilities(
        task, task.labels(rows["action"].tolist()), fitted.predict(rows), truth
    )


def oracle(task: Task, table: pd.DataFrame) -> Scores:
    """The scores of the true probabilities themselves: the floor."""
    rows = table[task.rows(table)]
    truth = task.truth(rows)
    return score_probabilities(task, task.labels(rows["action"].tolist()), truth, truth)


def held_out_players(players: int, seed: int, share: float = 0.25) -> frozenset[int]:
    """The players to train on; the rest are held out entirely."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=share, random_state=seed)
    everyone = np.arange(players)
    train, _ = next(splitter.split(everyone, groups=everyone))
    return frozenset(int(i) for i in train)


def importances(fitted: Fitted, table: pd.DataFrame, seed: int, repeats: int = 10) -> pd.DataFrame:
    """Permutation importance on test rows: the increase in log loss when a column is
    shuffled."""
    rows = table[fitted.task.rows(table)]
    result = permutation_importance(
        fitted.search,
        rows[list(fitted.columns)],
        fitted.task.labels(rows["action"].tolist()),
        scoring="neg_log_loss",
        n_repeats=repeats,
        random_state=seed,
    )
    return pd.DataFrame(
        {
            "feature": list(fitted.columns),
            "importance": result.importances_mean,
            "sd": result.importances_std,
        }
    ).sort_values("importance", ascending=False, ignore_index=True)

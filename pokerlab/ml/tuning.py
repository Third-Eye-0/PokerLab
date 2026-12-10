"""Hyperparameter search on chronological folds."""

from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

from pokerlab.ml.models import Task, build_pipeline, columns_for

FOLDS: Final = 4
GAP: Final = 10
"""Rows left out between a training fold and its validation fold, so that one hand is not
on both sides."""
MINIMUM_ROWS: Final = 100


@dataclass(frozen=True, eq=False)
class Fitted:
    """A tuned scikit-learn pipeline with its task, model name, feature set and columns."""

    task: Task
    model: str
    feature_set: str
    columns: tuple[str, ...]
    classes: tuple[str, ...]
    """The classes present in the training rows (all of ``task.classes``, except for
    selected samples such as showdowns)."""
    search: Any
    rows: int

    def predict(self, table: pd.DataFrame) -> npt.NDArray[np.float64]:
        """Probabilities over ``task.classes``; classes never seen in training get 0."""
        found = self.search.predict_proba(table[list(self.columns)])
        out = np.zeros((len(table), len(self.task.classes)))
        for i, name in enumerate(self.classes):
            out[:, self.task.classes.index(name)] = found[:, i]
        return out

    @property
    def best_parameters(self) -> dict[str, Any]:
        """Hyperparameters chosen by the search, without the pipeline prefix."""
        return {k.removeprefix("model__"): v for k, v in self.search.best_params_.items()}


def train(table: pd.DataFrame, task: Task, model: str, feature_set: str, seed: int) -> Fitted:
    """Tune and fit on the rows of ``table`` that belong to the task. ``table`` must be
    the training data only, in time order."""
    rows = table[task.rows(table)]
    columns = columns_for(model, feature_set)
    if len(rows) < MINIMUM_ROWS:
        raise ValueError(f"only {len(rows)} training decisions for the task {task.name!r}")
    if rows[list(columns)].isna().any().any():
        raise ValueError("the chosen features are missing in some rows")
    labels = task.labels(rows["action"].tolist())
    if np.unique(labels).size < 2:
        raise ValueError("the training decisions contain a single class")
    pipeline, grid = build_pipeline(model, columns, seed)
    search = GridSearchCV(
        pipeline,
        grid,
        scoring="neg_log_loss",
        cv=TimeSeriesSplit(FOLDS, gap=GAP),
        n_jobs=1,
        error_score="raise",
    )
    search.fit(rows[list(columns)], labels)
    classes = tuple(str(c) for c in search.classes_)
    return Fitted(task, model, feature_set, columns, classes, search, len(rows))

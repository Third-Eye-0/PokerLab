"""The prediction tasks and the scikit-learn pipelines."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from pokerlab.ml.features import ALL_FEATURES, CARD_FEATURES, PUBLIC_FEATURES, STATE_FEATURES

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]
LABELS: Final = np.dtype("U8")


@dataclass(frozen=True)
class Task:
    """``classes`` are in the sorted order scikit-learn uses."""

    name: str
    title: str
    classes: tuple[str, ...]

    def rows(self, table: pd.DataFrame) -> BoolArray:
        """The decisions the task covers."""
        facing = table["facing"].to_numpy() > 0
        may_raise = table["raise_allowed"].to_numpy() > 0
        if self.name == "fold":
            return np.asarray(facing, dtype=bool)
        wanted = facing if self.name == "response" else ~facing
        return np.asarray(wanted & may_raise, dtype=bool)

    def labels(self, actions: Sequence[str]) -> npt.NDArray[np.str_]:
        """This task's labels for the given actions (for example fold or continue)."""
        if self.name == "fold":
            return np.array(["fold" if a == "fold" else "continue" for a in actions], LABELS)
        if self.name == "response":
            return np.array(["raise" if a == "bet" else a for a in actions], LABELS)
        return np.array(["check" if a == "check" else "bet" for a in actions], LABELS)

    def truth(self, table: pd.DataFrame) -> FloatArray:
        """True probabilities of the classes for simulated rows."""
        columns = {
            "fold": ("p_fold",),
            "continue": ("p_check", "p_call", "p_aggress"),
            "call": ("p_call",),
            "raise": ("p_aggress",),
            "check": ("p_check",),
            "bet": ("p_aggress",),
        }
        stacked = np.stack(
            [table[list(columns[c])].to_numpy().sum(axis=1) for c in self.classes], axis=1
        )
        result: FloatArray = stacked / stacked.sum(axis=1, keepdims=True)
        return result


FOLD_TASK: Final = Task("fold", "fold or continue, facing a bet", ("continue", "fold"))
RESPONSE_TASK: Final = Task("response", "fold, call or raise", ("call", "fold", "raise"))
BET_TASK: Final = Task("bet", "check or bet", ("bet", "check"))
TASKS: Final = (FOLD_TASK, RESPONSE_TASK, BET_TASK)

LOGISTIC: Final = "logistic regression"
BOOSTING: Final = "gradient boosting"
NETWORK: Final = "neural network"
BALANCED: Final = "logistic, class-weighted (control)"
POPULATION: Final = "population model"
MODELS: Final = (LOGISTIC, BOOSTING, NETWORK)

FEATURE_SETS: Final[dict[str, tuple[str, ...]]] = {
    "public": PUBLIC_FEATURES,
    "with cards": ALL_FEATURES,
}


def columns_for(model: str, feature_set: str) -> tuple[str, ...]:
    """The population model sees no player statistics."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"unknown feature set {feature_set!r}")
    if model != POPULATION:
        return FEATURE_SETS[feature_set]
    return STATE_FEATURES + (CARD_FEATURES if feature_set == "with cards" else ())


def _scaled(columns: Sequence[str]) -> ColumnTransformer:
    rest = [c for c in columns if c != "street"]
    return ColumnTransformer(
        [
            (
                "street",
                OneHotEncoder(categories=[[0.0, 1.0, 2.0, 3.0]], sparse_output=False),
                ["street"],
            ),
            ("scale", StandardScaler(), rest),
        ]
    )


def _selected(columns: Sequence[str]) -> ColumnTransformer:
    return ColumnTransformer([("keep", "passthrough", list(columns))])


def build_pipeline(
    model: str, columns: Sequence[str], seed: int
) -> tuple[Pipeline, dict[str, Any]]:
    """The unfitted pipeline, preprocessing included, and its hyperparameter grid."""
    if model in (LOGISTIC, POPULATION, BALANCED):
        estimator = LogisticRegression(
            max_iter=5000, class_weight="balanced" if model == BALANCED else None
        )
        return (
            Pipeline([("prepare", _scaled(columns)), ("model", estimator)]),
            {"model__C": [0.1, 1.0, 10.0]},
        )
    if model == BOOSTING:
        boosting = HistGradientBoostingClassifier(
            max_iter=150, early_stopping=False, random_state=seed
        )
        return (
            Pipeline([("prepare", _selected(columns)), ("model", boosting)]),
            {"model__learning_rate": [0.05, 0.1], "model__max_depth": [3, 6]},
        )
    if model == NETWORK:
        network = MLPClassifier(
            early_stopping=True, max_iter=200, batch_size=256, random_state=seed
        )
        return (
            Pipeline([("prepare", _scaled(columns)), ("model", network)]),
            {"model__hidden_layer_sizes": [(32,), (64, 32)], "model__alpha": [1e-4, 1e-2]},
        )
    raise ValueError(f"unknown model {model!r}")

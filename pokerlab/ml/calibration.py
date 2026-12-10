"""Calibration: expected calibration error, the Brier decomposition of Murphy (1973),
reliability curves and recalibration.

For probabilities P (rows, classes) and outcomes y, per class c with forecasts f and
indicators o, grouped into bins b of weight w_b:

    ECE_c = sum_b w_b |mean_b(o) - mean_b(f)|,
    Brier_c = REL - RES + UNC + remainder,
    REL = sum_b w_b (mean_b f - mean_b o)^2,  RES = sum_b w_b (mean_b o - mean o)^2,
    UNC = mean o (1 - mean o),

with remainder zero when forecasts are constant within bins. ECE is averaged over classes
and the Brier terms are summed.
"""

from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator

from pokerlab.ml.tuning import Fitted

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BINS: Final = 15
METHODS: Final = ("isotonic", "sigmoid")
INPUTS: Final = ("probability", "default")
CLIP: Final = 1e-12


def bin_ids(forecasts: npt.ArrayLike, bins: int = BINS) -> IntArray:
    """A bin for every forecast, equal forecasts always sharing one: one bin per distinct
    value if there are at most ``bins``, otherwise quantile bins with repeated edges
    merged."""
    f = np.asarray(forecasts, dtype=np.float64)
    values = np.unique(f)
    if values.size <= bins:
        return np.searchsorted(values, f).astype(np.int64)
    edges = np.unique(np.quantile(f, np.linspace(0, 1, bins + 1))[1:-1])
    return np.searchsorted(edges, f, side="right").astype(np.int64)


def _binned(outcomes: FloatArray, forecasts: FloatArray, bins: int) -> tuple[FloatArray, ...]:
    ids = bin_ids(forecasts, bins)
    count = np.bincount(ids).astype(np.float64)
    used = count > 0
    weight = count[used] / forecasts.size
    forecast = np.bincount(ids, weights=forecasts)[used] / count[used]
    observed = np.bincount(ids, weights=outcomes)[used] / count[used]
    return weight, forecast, observed


def _check(outcomes: npt.ArrayLike, probabilities: npt.ArrayLike) -> tuple[IntArray, FloatArray]:
    y = np.asarray(outcomes, dtype=np.int64)
    p = np.asarray(probabilities, dtype=np.float64)
    if p.ndim != 2 or y.shape != (p.shape[0],) or y.size == 0:
        raise ValueError("need one outcome index per row of probabilities")
    if np.min(y) < 0 or np.max(y) >= p.shape[1] or np.any(p < -1e-12) or np.any(p > 1 + 1e-12):
        raise ValueError("outcomes or probabilities out of range")
    return y, p


def expected_calibration_error(
    outcomes: npt.ArrayLike, probabilities: npt.ArrayLike, bins: int = BINS
) -> float:
    """Mean over classes of the binned expected calibration error (equal-width bins)."""
    y, p = _check(outcomes, probabilities)
    errors = []
    for c in range(p.shape[1]):
        weight, forecast, observed = _binned((y == c).astype(np.float64), p[:, c], bins)
        errors.append(float(np.sum(weight * np.abs(observed - forecast))))
    return float(np.mean(errors))


@dataclass(frozen=True)
class Murphy:
    """Murphy's decomposition of the Brier score: reliability - resolution + uncertainty."""

    brier: float
    reliability: float
    resolution: float
    uncertainty: float

    @property
    def remainder(self) -> float:
        """Brier score minus the sum of the three terms (zero up to binning effects)."""
        return self.brier - (self.reliability - self.resolution + self.uncertainty)


def murphy(outcomes: npt.ArrayLike, probabilities: npt.ArrayLike, bins: int = BINS) -> Murphy:
    """The multi-class Brier score mean sum_c (p_c - o_c)^2 and its decomposition."""
    y, p = _check(outcomes, probabilities)
    brier = reliability = resolution = uncertainty = 0.0
    for c in range(p.shape[1]):
        o = (y == c).astype(np.float64)
        weight, forecast, observed = _binned(o, p[:, c], bins)
        base = float(o.mean())
        brier += float(np.mean((p[:, c] - o) ** 2))
        reliability += float(np.sum(weight * (forecast - observed) ** 2))
        resolution += float(np.sum(weight * (observed - base) ** 2))
        uncertainty += base * (1 - base)
    return Murphy(brier, reliability, resolution, uncertainty)


class ProbabilityOnly(ClassifierMixin, BaseEstimator):  # type: ignore[misc]
    """A fitted classifier showing only its probabilities.

    ``CalibratedClassifierCV`` prefers ``decision_function``. With more than two classes
    P(c) = softmax(z)_c depends on every score, so a one-vs-rest map of z_c alone loses
    information; calibrating the probabilities does not.
    """

    def __init__(self, estimator: Any) -> None:
        self.estimator = estimator

    @property
    def classes_(self) -> npt.NDArray[Any]:
        """Classes of the wrapped classifier."""
        return np.asarray(self.estimator.classes_)

    def fit(self, X: Any, y: Any) -> "ProbabilityOnly":  # noqa: N803
        """Refuse to refit: the wrapped classifier is already fitted."""
        raise RuntimeError("the wrapped classifier is already fitted; freeze this adapter")

    def __sklearn_is_fitted__(self) -> bool:
        return True

    def predict_proba(self, X: Any) -> FloatArray:  # noqa: N803
        """Class probabilities of the wrapped classifier."""
        found: FloatArray = self.estimator.predict_proba(X)
        return found

    def predict(self, X: Any) -> npt.NDArray[Any]:  # noqa: N803
        """Predicted classes of the wrapped classifier."""
        found: npt.NDArray[Any] = self.estimator.predict(X)
        return found


class LogOdds(ClassifierMixin, BaseEstimator):  # type: ignore[misc]
    """A fitted classifier showing log(p_c / (1 - p_c)) as its decision function.

    Platt scaling maps a score s to 1 / (1 + exp(A s + B)). On log-odds the identity is a
    member of that family (A = -1, B = 0); on probabilities in [0, 1] it is not, so
    scaling probabilities directly distorts forecasts that are already calibrated.
    """

    def __init__(self, estimator: Any) -> None:
        self.estimator = estimator

    @property
    def classes_(self) -> npt.NDArray[Any]:
        """Classes of the wrapped classifier."""
        return np.asarray(self.estimator.classes_)

    def fit(self, X: Any, y: Any) -> "LogOdds":  # noqa: N803
        """Refuse to refit: the wrapped classifier is already fitted."""
        raise RuntimeError("the wrapped classifier is already fitted; freeze this adapter")

    def __sklearn_is_fitted__(self) -> bool:
        return True

    def decision_function(self, X: Any) -> FloatArray:  # noqa: N803
        """Log-odds of the wrapped classifier's probabilities, for sigmoid recalibration."""
        p = np.clip(self.estimator.predict_proba(X), CLIP, 1 - CLIP)
        scores: FloatArray = np.log(p) - np.log1p(-p)
        return scores[:, 1] if scores.shape[1] == 2 else scores

    def predict(self, X: Any) -> npt.NDArray[Any]:  # noqa: N803
        """Predicted classes of the wrapped classifier."""
        found: npt.NDArray[Any] = self.estimator.predict(X)
        return found


def recalibrate(
    fitted: Fitted, table: pd.DataFrame, method: str, input_: str = "probability"
) -> Fitted:
    """A recalibrated copy, the model frozen and the calibration map fitted on ``table``
    (data neither used for training nor for testing). ``input_`` is what the map reads:
    ``"probability"`` (the probabilities for isotonic regression, their log-odds for
    Platt scaling) or scikit-learn's default (``decision_function`` where the model has
    one)."""
    if method not in METHODS or input_ not in INPUTS:
        raise ValueError(f"unknown method {method!r} or input {input_!r}")
    rows = table[fitted.task.rows(table)]
    labels = fitted.task.labels(rows["action"].tolist())
    adapter = ProbabilityOnly if method == "isotonic" else LogOdds
    base = adapter(fitted.search) if input_ == "probability" else fitted.search
    wrapper = CalibratedClassifierCV(FrozenEstimator(base), method=method)
    wrapper.fit(rows[list(fitted.columns)], labels)
    return Fitted(
        fitted.task,
        fitted.model,
        fitted.feature_set,
        fitted.columns,
        tuple(str(c) for c in wrapper.classes_),
        wrapper,
        fitted.rows,
    )


def bins_used(probabilities: npt.ArrayLike, bins: int = BINS) -> float:
    """Mean over classes of the number of bins the tie rule leaves."""
    p = np.asarray(probabilities, dtype=np.float64)
    return float(np.mean([np.unique(bin_ids(p[:, c], bins)).size for c in range(p.shape[1])]))


def floor_shift(probabilities: npt.ArrayLike, recalibrated: npt.ArrayLike) -> float:
    """How much lower the ECE of the *true* probabilities is, in expectation, with the
    number of bins that the ``recalibrated`` forecasts occupy than with :data:`BINS`:
    the part of an ECE reduction that comes from coarser binning alone. Evaluated as the
    mean over classes of the noise floor sum_b w_b sqrt(2 v_b / (pi n_b)), v_b the mean
    outcome variance in bin b (the expected absolute value of a normal deviate)."""
    p = np.asarray(probabilities, dtype=np.float64)
    q = np.asarray(recalibrated, dtype=np.float64)

    def floor(c: int, bins: int) -> float:
        ids = bin_ids(p[:, c], bins)
        count = np.bincount(ids).astype(np.float64)
        variance = np.bincount(ids, weights=p[:, c] * (1 - p[:, c]))
        used = count > 0
        deviation = np.sqrt(2 * variance[used] / np.pi) / count[used]
        return float(np.sum(count[used] / ids.size * deviation))

    shifts = [
        floor(c, BINS) - floor(c, max(int(np.unique(bin_ids(q[:, c])).size), 1))
        for c in range(p.shape[1])
    ]
    return float(np.mean(shifts))

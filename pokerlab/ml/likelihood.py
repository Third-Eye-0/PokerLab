"""A learned P(a | features) in place of the parametric likelihood of Module 2.

For a recorded decision the model is asked about every combo the actor could hold: the
public columns stay and the two card columns take that combo's equity.
"""

from collections.abc import Mapping

import numpy as np
import numpy.typing as npt
import pandas as pd

from pokerlab.core.card import NUM_COMBOS
from pokerlab.ml.models import BET_TASK, FOLD_TASK, RESPONSE_TASK
from pokerlab.ml.tuning import Fitted
from pokerlab.opponent.likelihood import AGGRESS, CALL, CHECK, FOLD

FloatArray = npt.NDArray[np.float64]


class LearnedLikelihood:
    """``models`` by task name. The fold task is needed only for decisions facing a bet
    with no raise allowed, and may be absent (as for a showdown-only sample, which has no
    folds)."""

    def __init__(self, models: Mapping[str, Fitted]) -> None:
        for name in (RESPONSE_TASK.name, BET_TASK.name):
            if name not in models:
                raise ValueError(f"need a model of the {name!r} task")
        if any(m.feature_set != "with cards" for m in models.values()):
            raise ValueError("a likelihood over hands needs models that see the cards")
        self.models = dict(models)

    def matrix(self, decisions: pd.DataFrame, equity: FloatArray) -> FloatArray:
        """P(a | combo) for each decision: shape (decisions, 1326, 4), columns fold,
        check, call, bet-or-raise. ``equity`` has a row of 1,326 equities per decision."""
        count = len(decisions)
        if equity.shape != (count, NUM_COMBOS):
            raise ValueError("need 1,326 equities per decision")
        out = np.zeros((count, NUM_COMBOS, 4))
        facing = decisions["facing"].to_numpy() > 0
        may_raise = decisions["raise_allowed"].to_numpy() > 0
        groups = (
            (
                facing & may_raise,
                RESPONSE_TASK.name,
                {"fold": FOLD, "call": CALL, "raise": AGGRESS},
            ),
            (facing & ~may_raise, FOLD_TASK.name, {"fold": FOLD, "continue": CALL}),
            (~facing & may_raise, BET_TASK.name, {"check": CHECK, "bet": AGGRESS}),
        )
        out[~facing & ~may_raise, :, CHECK] = 1.0
        for mask, name, codes in groups:
            where = np.flatnonzero(mask)
            if where.size == 0:
                continue
            if name not in self.models:
                out[where, :, CALL] = 1.0
                continue
            fitted = self.models[name]
            chosen = decisions.iloc[np.repeat(where, NUM_COMBOS)].copy()
            values = equity[where].ravel()
            chosen["equity"] = values
            chosen["equity_squared"] = values * values
            found = fitted.predict(chosen).reshape(where.size, NUM_COMBOS, -1)
            for i, label in enumerate(fitted.task.classes):
                out[where, :, codes[label]] = found[:, :, i]
        return out

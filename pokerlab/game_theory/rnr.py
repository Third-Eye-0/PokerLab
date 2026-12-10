"""Restricted Nash response (Johanson, Zinkevich and Bowling, 2008).

The opponent plays a fixed model y_fix with probability p and freely otherwise. In
sequence form the hero's problem is the linear programme

    max_{x, v}  p x^T A y_fix + (1 - p) f^T v   s.t.  F^T v <= A^T x,  E x = e,  x >= 0,

so p = 0 gives an equilibrium strategy and p = 1 a best response to the model.
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy import optimize, sparse

from pokerlab.game_theory.best_response import best_response, combine, game_value
from pokerlab.game_theory.sequence_form_lp import behaviour, realisation_plan, sequence_form
from pokerlab.game_theory.tree import Tree

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True, eq=False)
class RestrictedResponse:
    """``strategy`` holds the hero's response (other slots are the model's);
    ``against_model`` is the hero's value against the model and ``guarantee`` its value
    against a best-responding opponent."""

    p: float
    strategy: FloatArray
    against_model: float
    guarantee: float


def restricted_response(
    tree: Tree, model: FloatArray, p: float, *, hero: int = 0
) -> RestrictedResponse:
    """Solve the restricted game for ``hero`` against the opponent part of ``model``."""
    if hero not in (0, 1) or not 0 <= p <= 1:
        raise ValueError("hero is 0 or 1 and p is in [0, 1]")
    form = sequence_form(tree)
    villain = 1 - hero
    payoff = form.payoff if hero == 0 else (-form.payoff.T).tocsr()
    own = form.constraint[hero]
    other = form.constraint[villain]
    fixed = realisation_plan(tree, form, model, villain)
    n_x, n_v = own.shape[1], other.shape[0]
    cost = np.zeros(n_x + n_v)
    cost[:n_x] = -p * (payoff @ fixed)
    cost[n_x] = -(1 - p)
    upper = sparse.hstack((-payoff.T, other.T), format="csr")
    equal = sparse.hstack((own, sparse.csr_matrix((own.shape[0], n_v))), format="csr")
    rhs = np.zeros(own.shape[0])
    rhs[0] = 1.0
    result = optimize.linprog(
        cost,
        A_ub=upper,
        b_ub=np.zeros(upper.shape[0]),
        A_eq=equal,
        b_eq=rhs,
        bounds=[(0, None)] * n_x + [(None, None)] * n_v,
        method="highs",
    )
    if not result.success or result.x is None or result.fun is None:
        raise RuntimeError(f"the linear programme failed: {result.message}")
    x = np.asarray(result.x[:n_x], dtype=np.float64)
    plans = (x, fixed) if hero == 0 else (fixed, x)
    mine = behaviour(tree, form, plans)
    strategy = combine(tree, mine, model) if hero == 0 else combine(tree, model, mine)
    sign = 1.0 if hero == 0 else -1.0
    return RestrictedResponse(
        p,
        strategy,
        sign * game_value(tree, strategy),
        -best_response(tree, strategy, villain).value,
    )

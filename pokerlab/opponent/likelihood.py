"""Parametric action likelihood P(a | h, s).

With e the hand's equity against a uniform range and sigma the logistic function, an
aggressive action has the value/bluff mixture

    A(e) = rho_v sigma(kappa (e - theta_v)) + rho_b (1 - sigma(kappa (e - theta_b))).

The constraint theta_b <= theta_v keeps A(e) <= max(rho_v, rho_b) <= 1.

When nobody has bet the choice is check or bet, P(bet) = A(e). Facing a bet or raise,
P(raise) = A_r(e) with its own parameters; of the rest, P(fold) is the share
sigma(kappa_f (theta_f - e)) and calling the remainder. If raising is not allowed its
probability goes to calling. Rows are therefore probability vectors for all admissible
parameters. Preflop and postflop have separate parameters.
"""

from collections.abc import Sequence
from dataclasses import astuple, dataclass

import numpy as np
import numpy.typing as npt
from scipy import optimize
from scipy.special import expit, logit

from pokerlab.core.card import NUM_COMBOS
from pokerlab.decision.policy import AGGRESSIVE, OpponentContext
from pokerlab.probability.strength import uniform_equity

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

FOLD, CHECK, CALL, AGGRESS = range(4)
"""Action codes: columns of :func:`action_matrix`."""


@dataclass(frozen=True)
class Mixture:
    """Parameters of the value/bluff mixture."""

    rho_value: float
    rho_bluff: float
    kappa: float
    theta_value: float
    theta_bluff: float

    def __post_init__(self) -> None:
        if not (0 <= self.rho_value <= 1 and 0 <= self.rho_bluff <= 1):
            raise ValueError("rho must be in [0, 1]")
        if self.kappa <= 0 or self.theta_bluff > self.theta_value + 1e-12:
            raise ValueError("need kappa > 0 and theta_bluff <= theta_value")

    def probability(self, equity: npt.ArrayLike) -> FloatArray:
        """Probability of the aggressive action at each equity: a rising value part plus a falling
        bluff part."""
        e = np.asarray(equity, dtype=np.float64)
        value = self.rho_value * expit(self.kappa * (e - self.theta_value))
        bluff = self.rho_bluff * expit(self.kappa * (self.theta_bluff - e))
        result: FloatArray = np.clip(value + bluff, 0.0, 1.0)  # rounding only
        return result


@dataclass(frozen=True)
class StreetModel:
    """Behaviour on one group of streets."""

    bet: Mixture
    raise_: Mixture
    theta_fold: float
    kappa_fold: float

    def __post_init__(self) -> None:
        if self.kappa_fold <= 0:
            raise ValueError("kappa_fold must be positive")


@dataclass(frozen=True)
class PlayerModel:
    """A player's action model: one street model before the flop and one after."""

    preflop: StreetModel
    postflop: StreetModel

    def street(self, street: int) -> StreetModel:
        """The model for a street (0 = preflop, later streets share one model)."""
        return self.preflop if street == 0 else self.postflop


def action_matrix(
    model: StreetModel, equity: npt.ArrayLike, facing: bool, raise_allowed: bool = True
) -> FloatArray:
    """P(a | e) with one row per equity and columns fold, check, call, bet-or-raise."""
    e = np.atleast_1d(np.asarray(equity, dtype=np.float64))
    out = np.zeros((e.size, 4))
    if not facing:
        bet = model.bet.probability(e) if raise_allowed else np.zeros(e.size)
        out[:, AGGRESS] = bet
        out[:, CHECK] = 1.0 - bet
        return out
    raising = model.raise_.probability(e)
    folding = expit(model.kappa_fold * (model.theta_fold - e))
    rest = 1.0 - raising
    out[:, FOLD] = rest * folding
    out[:, CALL] = rest * (1.0 - folding)
    if raise_allowed:
        out[:, AGGRESS] = raising
    else:
        out[:, CALL] += raising
    return out


_CODE = {"fold": FOLD, "check": CHECK, "call": CALL, "bet": AGGRESS, "raise": AGGRESS}


class LikelihoodPolicy:
    """A :class:`PlayerModel` as an opponent policy for the game tree (post-flop).

    The probability of betting or raising is split equally between the sizes offered.
    """

    def __init__(
        self, model: PlayerModel, cache: dict[tuple[int, ...], FloatArray] | None = None
    ) -> None:
        self.model = model
        self._cache = {} if cache is None else cache

    def equity(self, board: tuple[int, ...]) -> FloatArray:
        """Equity of every combo against a random hand on this board (cached by board)."""
        key = tuple(sorted(board))
        if key not in self._cache:
            self._cache[key] = np.nan_to_num(uniform_equity(key), nan=0.0)
        return self._cache[key]

    def action_probabilities(self, context: OpponentContext) -> FloatArray:
        """Matrix (1326, actions) from the player's fitted action model at each combo's equity."""
        kinds = [a.kind for a in context.actions]
        aggressive = [i for i, k in enumerate(kinds) if k in AGGRESSIVE]
        street = 0 if not context.board else 1
        table = action_matrix(
            self.model.street(street),
            self.equity(context.board),
            context.to_call > 0,
            bool(aggressive),
        )
        matrix = np.zeros((NUM_COMBOS, len(kinds)))
        for i, kind in enumerate(kinds):
            share = 1.0 / len(aggressive) if i in aggressive else 1.0
            matrix[:, i] = table[:, _CODE[kind]] * share
        return matrix


# --- Maximum likelihood ----------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Observations:
    """Decisions of one player on one street group, with the hand's equity known."""

    equity: FloatArray
    facing: npt.NDArray[np.bool_]
    raise_allowed: npt.NDArray[np.bool_]
    action: IntArray

    def __post_init__(self) -> None:
        if not (
            self.equity.shape == self.facing.shape == self.raise_allowed.shape == self.action.shape
        ):
            raise ValueError("observation arrays must have equal length")

    def __len__(self) -> int:
        return int(self.equity.size)


def _mixture(x: FloatArray) -> Mixture:
    theta_bluff = float(x[3])
    return Mixture(
        float(expit(x[0])),
        float(expit(x[1])),
        float(np.exp(x[2])),
        theta_bluff + float(np.logaddexp(0.0, x[4])),
        theta_bluff,
    )


def _street(x: FloatArray) -> StreetModel:
    return StreetModel(_mixture(x[0:5]), _mixture(x[5:10]), float(x[10]), float(np.exp(x[11])))


def _unconstrained(model: StreetModel) -> FloatArray:
    out = []
    for mixture in (model.bet, model.raise_):
        rho_v, rho_b, kappa, theta_v, theta_b = astuple(mixture)
        gap = max(theta_v - theta_b, 1e-3)
        out += [
            logit(np.clip(rho_v, 1e-4, 1 - 1e-4)),
            logit(np.clip(rho_b, 1e-4, 1 - 1e-4)),
            np.log(kappa),
            theta_b,
            np.log(np.expm1(gap)),
        ]
    out += [model.theta_fold, np.log(model.kappa_fold)]
    return np.array(out, dtype=np.float64)


DEFAULT_START = StreetModel(
    Mixture(0.6, 0.2, 12.0, 0.65, 0.3), Mixture(0.3, 0.05, 12.0, 0.75, 0.25), 0.4, 12.0
)
_BOUNDS = [(-9.0, 9.0), (-9.0, 9.0), (0.0, np.log(80.0)), (-0.5, 1.5), (-8.0, 1.0)] * 2 + [
    (-0.5, 1.5),
    (0.0, np.log(80.0)),
]


def log_likelihood(model: StreetModel, data: Observations) -> float:
    """Sum of log P(observed action | equity, situation)."""
    total = 0.0
    for facing in (False, True):
        for allowed in (False, True):
            mask = (data.facing == facing) & (data.raise_allowed == allowed)
            if mask.any():
                table = action_matrix(model, data.equity[mask], facing, allowed)
                chosen = table[np.arange(table.shape[0]), data.action[mask]]
                total += float(np.log(np.maximum(chosen, 1e-300)).sum())
    return total


def fit_street(
    data: Observations,
    *,
    centre: StreetModel | None = None,
    prior_sd: float = 1.0,
    starts: Sequence[StreetModel] = (DEFAULT_START,),
) -> StreetModel:
    """Maximum likelihood, or maximum a posteriori around ``centre``.

    With ``centre`` (typically the population fit) the unconstrained parameters get
    independent normal priors of standard deviation ``prior_sd`` (equities and thresholds
    are scaled so one unit of threshold counts as ten). Without data the centre is
    returned.
    """
    if len(data) == 0:
        return centre if centre is not None else starts[0]
    anchor = None if centre is None else _unconstrained(centre)
    scale = np.tile([1.0, 1.0, 1.0, 0.1, 1.0], 2)
    scale = np.concatenate((scale, [0.1, 1.0])) * prior_sd

    def objective(x: FloatArray) -> float:
        value = -log_likelihood(_street(x), data)
        if anchor is not None:
            value += 0.5 * float((((x - anchor) / scale) ** 2).sum())
        return value

    candidates = [_unconstrained(s) for s in starts]
    if anchor is not None:
        candidates.append(anchor)
    lower = np.array([b[0] for b in _BOUNDS])
    upper = np.array([b[1] for b in _BOUNDS])
    results = [
        optimize.minimize(objective, np.clip(x0, lower, upper), method="L-BFGS-B", bounds=_BOUNDS)
        for x0 in candidates
    ]
    return _street(min(results, key=lambda r: float(r.fun)).x)

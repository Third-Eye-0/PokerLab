"""A parametric single decision for what-if analysis.

The opponent bets ``bet`` B into ``pot_before_bet`` P. A fraction ``bluff`` of the betting
hands are bluffs that hero always beats; against the rest hero wins with
``equity_vs_value``. Hero may fold, call, or raise to a total of ``raise_to`` R: the
opponent then folds with probability ``fold``, and otherwise calls, hero winning with
``called_equity``. Fold and calling-range equity are independent inputs. Ties are not
modelled. Amounts are chips; EV is relative to folding.

    EV(call)  = e (P + 2B) - B,   e = bluff + (1 - bluff) equity_vs_value
    EV(raise) = f (P + B) + (1 - f)(e_c (P + 2R) - R)
"""

from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace

from pokerlab.decision.risk import Lottery
from pokerlab.decision.sensitivity import Sensitivity, tornado
from pokerlab.decision.utility import RISK_NEUTRAL, Utility

ACTIONS = ("fold", "call", "raise")


@dataclass(frozen=True)
class Scenario:
    """A single decision facing a bet: pot, bet, opponent's bluff share, equities and fold-to-raise
    frequency, raise size."""

    pot_before_bet: float = 100.0
    bet: float = 40.0
    bluff: float = 0.25
    equity_vs_value: float = 0.0
    fold: float = 0.35
    called_equity: float = 0.2
    raise_to: float = 120.0

    def __post_init__(self) -> None:
        for name in ("bluff", "equity_vs_value", "fold", "called_equity"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be a probability")
        if self.pot_before_bet <= 0 or self.bet <= 0 or self.raise_to < self.bet:
            raise ValueError("need a positive pot and bet, and a raise at least the bet")

    @property
    def equity(self) -> float:
        """Hero's equity when calling: always ahead of bluffs, ``equity_vs_value`` against value
        bets."""
        return self.bluff + (1 - self.bluff) * self.equity_vs_value

    def lottery(self, action: str) -> Lottery:
        """Outcomes in chips of folding, calling or raising, with their probabilities."""
        p, b, r = self.pot_before_bet, self.bet, self.raise_to
        if action == "fold":
            return Lottery.certain(0.0)
        if action == "call":
            return Lottery.of([p + b, -b], [self.equity, 1 - self.equity])
        if action == "raise":
            called = 1 - self.fold
            return Lottery.of(
                [p + b, p + r, -r],
                [self.fold, called * self.called_equity, called * (1 - self.called_equity)],
            )
        raise ValueError(f"unknown action {action!r}")


@dataclass(frozen=True)
class ActionReport:
    """EV, standard deviation, expected shortfall, loss probability and certainty equivalent of one
    action."""

    action: str
    ev: float
    sd: float
    shortfall: float
    loss_probability: float
    certainty_equivalent: float


@dataclass(frozen=True)
class Evaluation:
    """Every action's report for a scenario, and the best action under the chosen utility."""

    scenario: Scenario
    actions: tuple[ActionReport, ...]
    best: str


def report(
    action: str, lottery: Lottery, utility: Utility, loss_threshold: float = 0.0
) -> ActionReport:
    """The risk and utility report of one action's lottery."""
    return ActionReport(
        action,
        lottery.mean,
        lottery.sd,
        lottery.expected_shortfall(0.05),
        lottery.probability_of_loss_above(loss_threshold),
        utility.value_of(lottery),
    )


def evaluate(
    scenario: Scenario, utility: Utility = RISK_NEUTRAL, loss_threshold: float = 0.0
) -> Evaluation:
    """All three actions, ranked by certainty equivalent (EV when risk neutral)."""
    reports = [report(a, scenario.lottery(a), utility, loss_threshold) for a in ACTIONS]
    ranked = sorted(reports, key=lambda r: r.certainty_equivalent, reverse=True)
    return Evaluation(scenario, tuple(ranked), ranked[0].action)


def indifference_fold(scenario: Scenario, bluff: float) -> float | None:
    """Fold probability at which EV(raise) = EV(call) for a given bluff frequency.

    From f (P + B - V) + V = EV(call), where V = e_c (P + 2R) - R is the value of a called
    raise. Returns None if no f in [0, 1] solves it.
    """
    at = replace(scenario, bluff=bluff)
    called = at.called_equity * (at.pot_before_bet + 2 * at.raise_to) - at.raise_to
    slope = at.pot_before_bet + at.bet - called
    if abs(slope) < 1e-12:
        return None
    root = (at.lottery("call").mean - called) / slope
    return root if -1e-12 <= root <= 1 + 1e-12 else None


def sensitivities(scenario: Scenario, action: str) -> list[Sensitivity]:
    """Tornado data for the EV of ``action``: probabilities +/- 0.1, amounts +/- 25%."""

    def model(inputs: Mapping[str, float]) -> float:
        return Scenario(**inputs).lottery(action).mean

    base = asdict(scenario)
    ranges: dict[str, tuple[float, float]] = {}
    bounds: dict[str, tuple[float, float]] = {}
    for name in ("bluff", "equity_vs_value", "fold", "called_equity"):
        ranges[name] = (base[name] - 0.1, base[name] + 0.1)
        bounds[name] = (0.0, 1.0)
    low_raise = min(scenario.raise_to, max(scenario.bet, 0.75 * scenario.raise_to))
    ranges["pot_before_bet"] = (0.75 * scenario.pot_before_bet, 1.25 * scenario.pot_before_bet)
    ranges["bet"] = (0.75 * scenario.bet, min(1.25 * scenario.bet, scenario.raise_to))
    ranges["raise_to"] = (low_raise, 1.25 * scenario.raise_to)
    bounds["pot_before_bet"] = (1e-9, float("inf"))
    bounds["bet"] = (1e-9, scenario.raise_to)
    bounds["raise_to"] = (scenario.bet, float("inf"))
    return tornado(model, base, ranges, bounds)

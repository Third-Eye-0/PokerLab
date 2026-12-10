"""Sensitivities of a decision to its inputs.

The analytic equity delta of a call is d EV / d e = P + C (without rake). Other partial
derivatives are central differences of the full evaluation.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass

Model = Callable[[Mapping[str, float]], float]


def equity_delta(pot: float, call: float) -> float:
    """Chips gained per unit of equity when calling: P + C, P including the bet."""
    if pot <= 0 or call < 0:
        raise ValueError("need a positive pot and a non-negative call")
    return pot + call


@dataclass(frozen=True)
class Sensitivity:
    """Effect of moving one input between ``low`` and ``high`` with the others at base.

    ``derivative`` is the central difference at the base value, per unit of the input.
    """

    name: str
    base: float
    low: float
    high: float
    at_low: float
    at_high: float
    derivative: float

    @property
    def swing(self) -> float:
        """Absolute change of the output between the low and the high input."""
        return abs(self.at_high - self.at_low)


def partial_derivative(
    model: Model, inputs: Mapping[str, float], name: str, step: float, bounds: tuple[float, float]
) -> float:
    """Central difference, one-sided where ``bounds`` cut the step off."""
    low = max(bounds[0], inputs[name] - step)
    high = min(bounds[1], inputs[name] + step)
    if high <= low:
        raise ValueError(f"no room to differentiate {name}")
    return (model({**inputs, name: high}) - model({**inputs, name: low})) / (high - low)


def tornado(
    model: Model,
    inputs: Mapping[str, float],
    ranges: Mapping[str, tuple[float, float]],
    bounds: Mapping[str, tuple[float, float]],
    *,
    step: float = 1e-5,
) -> list[Sensitivity]:
    """One bar per input named in ``ranges``, largest swing first.

    ``ranges`` are the low and high values shown; ``bounds`` the admissible domain.
    """
    bars = []
    for name, (low, high) in ranges.items():
        limit = bounds[name]
        low, high = max(low, limit[0]), min(high, limit[1])
        bars.append(
            Sensitivity(
                name,
                inputs[name],
                low,
                high,
                model({**inputs, name: low}),
                model({**inputs, name: high}),
                partial_derivative(model, inputs, name, step * max(1.0, abs(inputs[name])), limit),
            )
        )
    return sorted(bars, key=lambda bar: bar.swing, reverse=True)

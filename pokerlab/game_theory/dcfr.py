"""Discounted CFR (Brown and Sandholm, 2019).

After iteration t positive accumulated regrets are multiplied by t^a / (t^a + 1), negative
ones by t^b / (t^b + 1) and the average-strategy sum by (t / (t + 1))^g, with alternating
updates. The paper's recommendation is (a, b, g) = (3/2, 0, 2); (1, 1, 1) is linear CFR.
"""

from pokerlab.game_theory.cfr import Variant


def discounted(alpha: float, beta: float, gamma: float, name: str = "discounted CFR") -> Variant:
    """A discounted-CFR variant: positive regrets weighted by t^alpha, negative by t^beta, the
    average by t^gamma."""
    return Variant(name, alternating=True, discount=(alpha, beta, gamma))


DCFR = discounted(1.5, 0.0, 2.0)
LINEAR_CFR = discounted(1.0, 1.0, 1.0, "linear CFR")

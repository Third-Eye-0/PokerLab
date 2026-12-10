"""Fictitious play in extensive form, the non-regret baseline.

Each iteration both players best-respond to the opponent's average strategy, and averages
are taken in realisation-plan space: x_t = x_{t-1} + (br_t - x_{t-1}) / (t + 1).
Averaging behaviour probabilities per information set would be a different process.
"""

import numpy as np
import numpy.typing as npt

from pokerlab.game_theory.best_response import best_response, combine
from pokerlab.game_theory.sequence_form_lp import behaviour, realisation_plan, sequence_form
from pokerlab.game_theory.tree import Tree

FloatArray = npt.NDArray[np.float64]


class FictitiousPlay:
    """Fictitious play in sequence form: each player's realisation plan averages best responses to
    the other's average."""

    def __init__(self, tree: Tree) -> None:
        self.tree = tree
        self.form = sequence_form(tree)
        uniform = tree.uniform()
        self.plans = (
            realisation_plan(tree, self.form, uniform, 0),
            realisation_plan(tree, self.form, uniform, 1),
        )
        self.iterations = 0

    def average(self) -> FloatArray:
        """The average strategy in behaviour form."""
        return behaviour(self.tree, self.form, self.plans)

    def run(self, iterations: int) -> None:
        """Run ``iterations`` more rounds of best response and averaging."""
        if iterations < 0:
            raise ValueError("iterations must be non-negative")
        for _ in range(iterations):
            sigma = self.average()
            replies = combine(
                self.tree,
                best_response(self.tree, sigma, 0).strategy,
                best_response(self.tree, sigma, 1).strategy,
            )
            self.iterations += 1
            for player, plan in enumerate(self.plans):
                reply = realisation_plan(self.tree, self.form, replies, player)
                plan += (reply - plan) / (self.iterations + 1)
        for plan in self.plans:
            np.clip(plan, 0.0, 1.0, out=plan)

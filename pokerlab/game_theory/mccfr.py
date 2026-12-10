"""Monte Carlo CFR (Lanctot et al., 2009): external and outcome sampling.

External sampling: for the updating player all actions are traversed; chance and the
opponent are sampled. v(I, a) - v(I) is then an unbiased estimate of the counterfactual
regret, and the opponent's strategy is added to its average where visited.

Outcome sampling: one terminal history is sampled, the updater exploring with probability
epsilon. With w = u_i(z) / q_i(z), q_i the updater's sampling probability, and t(a) the
updater's own probability of reaching z from after a, the regret estimates are
w (t - sigma(a*) t) at the sampled action a* and -w sigma(a*) t elsewhere. The opponent's
average adds sigma / q_i where visited.

Players alternate; each call of :meth:`MonteCarloSolver.run` iteration updates both.
"""

import numpy as np
import numpy.typing as npt

from pokerlab.core.jit import compiled, compiled_uncached
from pokerlab.game_theory.cfr import normalised
from pokerlab.game_theory.kernels import accumulate, regret_matching
from pokerlab.game_theory.tree import Arrays, Tree

FloatArray = npt.NDArray[np.float64]
SCHEMES = ("external", "outcome")


@compiled
def _strategy_at(basis: FloatArray, tree: Arrays, infoset: int) -> FloatArray:
    start = tree.offset[infoset]
    size = tree.size[infoset]
    out = np.empty(size)
    total = 0.0
    for a in range(size):
        out[a] = max(basis[start + a], 0.0)
        total += out[a]
    for a in range(size):
        out[a] = out[a] / total if total > 0 else 1.0 / size
    return out


@compiled
def _choose(probabilities: FloatArray, u: float) -> int:
    cumulative = 0.0
    for a in range(probabilities.shape[0]):
        cumulative += probabilities[a]
        if u < cumulative:
            return a
    # Rounding left a sliver: take the last action with positive probability.
    for a in range(probabilities.shape[0] - 1, -1, -1):
        if probabilities[a] > 0:
            return a
    return 0


@compiled_uncached
def _external(
    h: int,
    player: int,
    tree: Arrays,
    basis: FloatArray,
    regret: FloatArray,
    average: FloatArray,
    rng: np.random.Generator,
) -> float:
    mover = tree.player[h]
    if mover == -2:
        return float(tree.payoff[h] if player == 0 else -tree.payoff[h])
    first = tree.first[h]
    if mover == -1:
        chosen = _choose(tree.chance[first : first + tree.degree[h]], rng.random())
        return _external(first + chosen, player, tree, basis, regret, average, rng)
    infoset = tree.infoset[h]
    sigma = _strategy_at(basis, tree, infoset)
    start = tree.offset[infoset]
    if mover != player:
        for a in range(sigma.shape[0]):
            average[start + a] += sigma[a]
        chosen = _choose(sigma, rng.random())
        return _external(first + chosen, player, tree, basis, regret, average, rng)
    results = np.empty(sigma.shape[0])
    value = 0.0
    for a in range(sigma.shape[0]):
        results[a] = _external(first + a, player, tree, basis, regret, average, rng)
        value += sigma[a] * results[a]
    for a in range(sigma.shape[0]):
        regret[start + a] += results[a] - value
    return value


@compiled_uncached
def _outcome(
    h: int,
    player: int,
    sampled: float,
    epsilon: float,
    tree: Arrays,
    basis: FloatArray,
    regret: FloatArray,
    average: FloatArray,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Returns (u / q, own probability of the sampled continuation from ``h``)."""
    mover = tree.player[h]
    if mover == -2:
        utility = tree.payoff[h] if player == 0 else -tree.payoff[h]
        return utility / sampled, 1.0
    first = tree.first[h]
    if mover == -1:
        chosen = _choose(tree.chance[first : first + tree.degree[h]], rng.random())
        return _outcome(first + chosen, player, sampled, epsilon, tree, basis, regret, average, rng)
    infoset = tree.infoset[h]
    sigma = _strategy_at(basis, tree, infoset)
    start = tree.offset[infoset]
    n = sigma.shape[0]
    if mover != player:
        for a in range(n):
            average[start + a] += sigma[a] / sampled
        chosen = _choose(sigma, rng.random())
        return _outcome(first + chosen, player, sampled, epsilon, tree, basis, regret, average, rng)
    explore = epsilon / n + (1.0 - epsilon) * sigma
    chosen = _choose(explore, rng.random())
    weight, tail = _outcome(
        first + chosen,
        player,
        sampled * explore[chosen],
        epsilon,
        tree,
        basis,
        regret,
        average,
        rng,
    )
    whole = sigma[chosen] * tail
    for a in range(n):
        if a == chosen:
            regret[start + a] += weight * (tail - whole)
        else:
            regret[start + a] -= weight * whole
    return weight, whole


@compiled_uncached
def _train(
    tree: Arrays,
    regret: FloatArray,
    average: FloatArray,
    iterations: int,
    external: bool,
    epsilon: float,
    rng: np.random.Generator,
) -> None:
    for _ in range(iterations):
        for player in range(2):
            if external:
                _external(0, player, tree, regret, regret, average, rng)
            else:
                _outcome(0, player, 1.0, epsilon, tree, regret, regret, average, rng)


@compiled_uncached
def _estimates(
    tree: Arrays,
    sigma: FloatArray,
    player: int,
    samples: int,
    external: bool,
    epsilon: float,
    rng: np.random.Generator,
) -> tuple[FloatArray, FloatArray]:
    slots = sigma.shape[0]
    delta = np.zeros(slots)
    unused = np.zeros(slots)
    total = np.zeros(slots)
    squares = np.zeros(slots)
    for _ in range(samples):
        delta[:] = 0.0
        if external:
            _external(0, player, tree, sigma, delta, unused, rng)
        else:
            _outcome(0, player, 1.0, epsilon, tree, sigma, delta, unused, rng)
        total += delta
        squares += delta * delta
    mean = total / samples
    variance = (squares - samples * mean * mean) / (samples - 1)
    return mean, variance


def _check(scheme: str, epsilon: float) -> bool:
    if scheme not in SCHEMES:
        raise ValueError(f"unknown sampling scheme {scheme!r}")
    if not 0 < epsilon <= 1:
        raise ValueError("epsilon must be in (0, 1]")
    return scheme == "external"


class MonteCarloSolver:
    """Monte Carlo CFR with external or outcome sampling, using the given random generator."""

    def __init__(
        self, tree: Tree, scheme: str, rng: np.random.Generator, *, epsilon: float = 0.6
    ) -> None:
        self.external = _check(scheme, epsilon)
        self.tree = tree
        self.scheme = scheme
        self.rng = rng
        self.epsilon = epsilon
        self.iterations = 0
        self.regret: FloatArray = np.zeros(tree.slots)
        self.weights: FloatArray = np.zeros(tree.slots)

    def run(self, iterations: int) -> None:
        """Run ``iterations`` more sampled iterations."""
        if iterations < 0:
            raise ValueError("iterations must be non-negative")
        _train(
            self.tree.arrays,
            self.regret,
            self.weights,
            iterations,
            self.external,
            self.epsilon,
            self.rng,
        )
        self.iterations += iterations

    def average(self) -> FloatArray:
        """The average strategy."""
        return normalised(self.weights, self.tree)


def regret_estimates(
    tree: Tree,
    strategy: FloatArray,
    player: int,
    scheme: str,
    samples: int,
    rng: np.random.Generator,
    *,
    epsilon: float = 0.6,
) -> tuple[FloatArray, FloatArray]:
    """Mean and variance per slot of single-sample regret estimates of a fixed strategy."""
    external = _check(scheme, epsilon)
    if samples < 2:
        raise ValueError("need at least two samples")
    mean, variance = _estimates(tree.arrays, strategy, player, samples, external, epsilon, rng)
    return mean, variance


def exact_regrets(tree: Tree, strategy: FloatArray, player: int) -> FloatArray:
    """The counterfactual regrets the estimates target, by full traversal."""
    regret = np.zeros(tree.slots)
    accumulate(strategy, tree.arrays, player, regret, np.zeros(tree.slots), 1.0)
    return regret


__all__ = ["SCHEMES", "MonteCarloSolver", "exact_regrets", "regret_estimates", "regret_matching"]

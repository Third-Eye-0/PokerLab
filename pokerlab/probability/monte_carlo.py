"""Monte Carlo equity: spots, deal sampling, kernels and the plain estimator.

For N independent deals with pot shares X_i,

    p_hat = (1/N) sum X_i,    SE = sigma_hat / sqrt(N)    (sigma_hat with ddof = 1).

Sampling distribution
---------------------
A deal is drawn with probability proportional to the product of the players' combo
weights among conflict-free assignments, then the board is completed uniformly from the
unseen cards: exactly the distribution that enumeration sums over.

All random numbers come from a NumPy ``Generator`` (PCG64). Compiled kernels only map
uniforms to cards, so results do not depend on thread count and the quasi-Monte Carlo
estimator reuses the same kernels. CPU times are process time in seconds.
"""

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import Final

import numpy as np
import numpy.typing as npt

from pokerlab.core.card import COMBOS, cards_to_mask, remaining_cards
from pokerlab.core.deck import draw_card
from pokerlab.core.evaluator import add_card, strength_of_state
from pokerlab.core.jit import compiled
from pokerlab.probability.enumeration import (
    EnumerationTooLargeError,
    NoDealError,
    check_ranges,
    joint_deals,
)
from pokerlab.probability.intervals import Interval, wald, wilson

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
Seed = int | np.random.SeedSequence

MAX_JOINT_PRODUCT: Final = 4_000_000
"""Joint deal lists are built when the product of the players' combo counts is at most this."""

_REJECTION_ROUNDS: Final = 200


class NotApplicableError(ValueError):
    """The estimator is not defined, or degenerate, for this spot."""


def generator(seed: Seed) -> np.random.Generator:
    """A PCG64 generator from an integer seed or a ``SeedSequence``."""
    return np.random.Generator(np.random.PCG64(seed))


@dataclass(frozen=True, eq=False)
class Spot:
    """An equity problem: one combo weight vector per player, plus board and dead cards."""

    ranges: tuple[FloatArray, ...]
    board: tuple[int, ...] = ()
    dead: tuple[int, ...] = ()

    @staticmethod
    def of(
        ranges: Sequence[npt.ArrayLike], board: Sequence[int] = (), dead: Sequence[int] = ()
    ) -> "Spot":
        """Validate the inputs and build a spot."""
        vectors = tuple(check_ranges(ranges))
        if len(board) > 5:
            raise ValueError("the board has at most five cards")
        if cards_to_mask(board) & cards_to_mask(dead):
            raise ValueError("board and dead cards overlap")
        if 52 - len(board) - len(dead) - 2 * len(vectors) < 5 - len(board):
            raise ValueError("not enough cards left to complete the board")
        return Spot(vectors, tuple(board), tuple(dead))

    @property
    def players(self) -> int:
        """Number of players."""
        return len(self.ranges)

    @property
    def unknown(self) -> int:
        """Board cards still to come."""
        return 5 - len(self.board)

    @property
    def blocked_mask(self) -> int:
        """52-bit mask of the board and dead cards."""
        return cards_to_mask(self.board) | cards_to_mask(self.dead)


@dataclass(frozen=True, eq=False)
class JointDeals:
    """Every conflict-free deal: combo indices ``(deals, players)`` and probabilities."""

    deals: IntArray
    probabilities: FloatArray

    @property
    def count(self) -> int:
        """Number of deals."""
        return int(self.deals.shape[0])


class DealSampler:
    """Draws hole cards for a spot.

    When the joint deal list is small enough it is materialised and sampled by inverting
    its distribution function; otherwise each player is drawn independently and
    conflicting assignments are rejected, which gives the same distribution.
    """

    def __init__(self, spot: Spot) -> None:
        self.spot = spot
        self.available: IntArray = remaining_cards(spot.blocked_mask)
        self.board: IntArray = np.array(spot.board, dtype=np.int64)
        masks = (np.int64(1) << COMBOS[:, 0]) | (np.int64(1) << COMBOS[:, 1])
        self._options: list[IntArray] = []
        for player, vector in enumerate(spot.ranges):
            options = np.flatnonzero((vector > 0) & (masks & spot.blocked_mask == 0))
            if options.size == 0:
                raise ValueError(f"player {player} has no combo compatible with the dead cards")
            self._options.append(options)
        self._masks = masks

    @cached_property
    def joint(self) -> JointDeals | None:
        """The joint deal list, or ``None`` when it is too large to build."""
        if math.prod(o.size for o in self._options) > MAX_JOINT_PRODUCT:
            return None
        try:
            deals, weights = joint_deals(self.spot.ranges, self.spot.blocked_mask)
        except EnumerationTooLargeError:  # pragma: no cover - guarded by the product above
            return None
        return JointDeals(deals, weights / weights.sum())

    def require_joint(self) -> JointDeals:
        """The joint deal list, raising :class:`NotApplicableError` if unavailable."""
        if self.joint is None:
            raise NotApplicableError("the joint deal list is too large for this estimator")
        return self.joint

    def sample(self, rng: np.random.Generator, n: int) -> IntArray:
        """Hole cards ``(n, players, 2)`` of ``n`` independent deals."""
        joint = self.joint
        if joint is not None:
            return self.holes_from_uniforms(rng.random(n))
        cdfs = [_cdf(v[o]) for v, o in zip(self.spot.ranges, self._options, strict=True)]
        accepted: list[IntArray] = []
        total = 0
        for _ in range(_REJECTION_ROUNDS):
            size = max(2 * (n - total), 1024)
            columns = [
                o[np.searchsorted(c, rng.random(size), side="right")]
                for o, c in zip(self._options, cdfs, strict=True)
            ]
            used = np.zeros(size, dtype=np.int64)
            valid = np.ones(size, dtype=bool)
            for column in columns:
                valid &= used & self._masks[column] == 0
                used |= self._masks[column]
            chosen = np.column_stack(columns)[valid]
            accepted.append(chosen)
            total += chosen.shape[0]
            if total >= n:
                result: IntArray = COMBOS[np.concatenate(accepted)[:n]]
                return result
        raise NoDealError("card conflicts between the ranges make sampling impractical")

    def holes_from_uniforms(self, u: FloatArray) -> IntArray:
        """Map points of [0, 1) to deals through the joint distribution function."""
        joint = self.require_joint()
        index = np.searchsorted(_cdf(joint.probabilities), u, side="right")
        result: IntArray = COMBOS[joint.deals[index]]
        return result


def _cdf(weights: FloatArray) -> FloatArray:
    cumulative = np.cumsum(weights)
    cumulative /= cumulative[-1]
    cumulative[-1] = 1.0
    return cumulative


# --- Kernels --------------------------------------------------------------------------


@compiled
def _fill_deck(holes: IntArray, available: IntArray, skip: int, deck: IntArray) -> int:
    size = 0
    for card in available:
        held = card == skip
        for p in range(holes.shape[0]):
            if holes[p, 0] == card or holes[p, 1] == card:
                held = True
        if not held:
            deck[size] = card
            size += 1
    return size


@compiled
def _play_kernel(
    holes: IntArray,
    board: IntArray,
    available: IntArray,
    first: IntArray,
    uniforms: FloatArray,
    ways: IntArray,
    flush: IntArray,
) -> None:
    players = holes.shape[1]
    deck = np.empty(available.shape[0], dtype=np.int64)
    strengths = np.empty(players, dtype=np.int64)
    suits = np.empty(4, dtype=np.int64)
    for i in range(holes.shape[0]):
        size = _fill_deck(holes[i], available, first[i], deck)
        state = (0, 0, 0, 0, 0, 0, 0, 0)
        suits[:] = 0
        suits[holes[i, 0, 0] & 3] += 1
        suits[holes[i, 0, 1] & 3] += 1
        for j in range(board.shape[0]):
            state = add_card(state, board[j])
            suits[board[j] & 3] += 1
        if first[i] >= 0:
            state = add_card(state, first[i])
            suits[first[i] & 3] += 1
        for j in range(uniforms.shape[1]):
            card = draw_card(deck, size, uniforms[i, j])
            size -= 1
            state = add_card(state, card)
            suits[card & 3] += 1
        flush[i] = 1 if max(suits[0], suits[1], suits[2], suits[3]) >= 5 else 0
        best = -1
        count = 0
        for p in range(players):
            value = strength_of_state(add_card(add_card(state, holes[i, p, 0]), holes[i, p, 1]))
            strengths[p] = value
            if value > best:
                best = value
                count = 1
            elif value == best:
                count += 1
        for p in range(players):
            ways[i, p] = count if strengths[p] == best else 0


@compiled
def _conditional_kernel(
    holes: IntArray,
    board: IntArray,
    available: IntArray,
    uniforms: FloatArray,
    out: FloatArray,
) -> None:
    """Sample all but the last board card and average exactly over the last one."""
    players = holes.shape[1]
    deck = np.empty(available.shape[0], dtype=np.int64)
    strengths = np.empty(players, dtype=np.int64)
    for i in range(holes.shape[0]):
        size = _fill_deck(holes[i], available, -1, deck)
        state = (0, 0, 0, 0, 0, 0, 0, 0)
        for j in range(board.shape[0]):
            state = add_card(state, board[j])
        for j in range(uniforms.shape[1]):
            card = draw_card(deck, size, uniforms[i, j])
            size -= 1
            state = add_card(state, card)
        for r in range(size):
            full = add_card(state, deck[r])
            best = -1
            count = 0
            for p in range(players):
                value = strength_of_state(add_card(add_card(full, holes[i, p, 0]), holes[i, p, 1]))
                strengths[p] = value
                if value > best:
                    best = value
                    count = 1
                elif value == best:
                    count += 1
            for p in range(players):
                if strengths[p] == best:
                    out[i, p, 0 if count == 1 else 1] += 1.0
                    out[i, p, 2] += 1.0 / count
        for p in range(players):
            for k in range(3):
                out[i, p, k] /= size


def play(
    sampler: DealSampler, holes: IntArray, uniforms: FloatArray, first: IntArray | None = None
) -> tuple[IntArray, IntArray]:
    """Complete the board for each sampled deal and find the winners.

    ``uniforms`` has one column per board card still to draw; ``first`` optionally fixes
    the next board card of each sample. Returns ``ways (n, players)``, the number of
    players sharing the pot if that player is among them and 0 otherwise, and a 0/1 vector
    marking samples where the first player holds five or more cards of one suit.
    """
    n = holes.shape[0]
    forced = np.full(n, -1, dtype=np.int64) if first is None else first
    if uniforms.shape != (n, sampler.spot.unknown - (first is not None)):
        raise ValueError("uniforms do not match the number of cards to draw")
    ways = np.empty((n, holes.shape[1]), dtype=np.int64)
    flush = np.empty(n, dtype=np.int64)
    _play_kernel(holes, sampler.board, sampler.available, forced, uniforms, ways, flush)
    return ways, flush


def play_conditional(sampler: DealSampler, holes: IntArray, uniforms: FloatArray) -> FloatArray:
    """``(n, players, 3)`` conditional win, tie and share given all but the last card."""
    n = holes.shape[0]
    if uniforms.shape != (n, sampler.spot.unknown - 1):
        raise ValueError("uniforms must cover all board cards but the last")
    out = np.zeros((n, holes.shape[1], 3))
    _conditional_kernel(holes, sampler.board, sampler.available, uniforms, out)
    return out


def shares(ways: IntArray) -> FloatArray:
    """Pot shares from winner counts: 1/k for each of k tied winners, 0 otherwise."""
    result: FloatArray = np.where(ways > 0, 1.0 / np.maximum(ways, 1), 0.0)
    return result


# --- Results --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Estimate:
    """An estimate of the first player's equity.

    ``samples`` counts sampled points including any pilot; ``evaluations`` counts hand
    evaluations. ``interval`` is the normal interval (a t interval for randomised QMC).
    ``win``, ``tie``, ``equity_all`` and ``equity_all_se`` hold per-player values where the
    estimator provides them.
    """

    method: str
    estimate: float
    se: float
    samples: int
    evaluations: int
    cpu_seconds: float
    interval: Interval
    win: FloatArray | None = None
    tie: FloatArray | None = None
    equity_all: FloatArray | None = None
    equity_all_se: FloatArray | None = None
    diagnostics: Mapping[str, float] = field(default_factory=dict)

    @property
    def wilson_interval(self) -> Interval:
        """95% Wilson interval of the estimate.

        ``n`` is the number of samples entering the estimate (any pilot excluded), and the
        estimate is first clipped to [0, 1]. The formula assumes variance p(1-p)/n: it is
        conservative for estimators that reduce variance, and can be somewhat narrow for
        one whose variance exceeds that.
        """
        used = self.samples - int(self.diagnostics.get("pilot_samples", 0))
        return wilson(min(max(self.estimate, 0.0), 1.0), used)


def mean_and_se(values: FloatArray) -> tuple[float, float]:
    """Sample mean and its standard error (ddof = 1)."""
    return float(values.mean()), float(values.std(ddof=1) / math.sqrt(values.shape[0]))


def check_samples(n: int, minimum: int = 2) -> None:
    """Raise ValueError if fewer than ``minimum`` samples are requested."""
    if n < minimum:
        raise ValueError(f"need at least {minimum} samples, got {n}")


def plain(sampler: DealSampler, n: int, seed: Seed, *, level: float = 0.95) -> Estimate:
    """Plain Monte Carlo with Wald and Wilson intervals."""
    check_samples(n)
    start = time.process_time()
    rng = generator(seed)
    holes = sampler.sample(rng, n)
    ways, _ = play(sampler, holes, rng.random((n, sampler.spot.unknown)))
    values = shares(ways)
    hero, se = mean_and_se(values[:, 0])
    equity_all = values.mean(axis=0)
    all_se = values.std(axis=0, ddof=1) / math.sqrt(n)
    win = (ways == 1).mean(axis=0)
    tie = (ways > 1).mean(axis=0)
    elapsed = time.process_time() - start
    return Estimate(
        method="plain",
        estimate=hero,
        se=se,
        samples=n,
        evaluations=n * sampler.spot.players,
        cpu_seconds=elapsed,
        interval=wald(hero, se, level),
        win=win,
        tie=tie,
        equity_all=equity_all,
        equity_all_se=all_se,
    )

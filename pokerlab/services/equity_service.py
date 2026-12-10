"""Equity service. Probabilities are fractions of 1; times in seconds."""

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np

from pokerlab.core.card import COMBOS
from pokerlab.core.evaluator import describe_hand
from pokerlab.core.notation import format_card, format_cards, parse_cards, parse_range
from pokerlab.probability.analysis import (
    equity_by_opponent_combo,
    find_outs,
    next_card_runout,
    street_equities,
)
from pokerlab.probability.enumeration import (
    EnumerationResult,
    EnumerationTooLargeError,
    enumerate_equity,
    hand_weights,
)
from pokerlab.probability.intervals import Interval, wald, wilson
from pokerlab.probability.monte_carlo import DealSampler, NotApplicableError, Spot, plain
from pokerlab.probability.variance_reduction import ESTIMATORS, conditional, run_estimator

DEFAULT_BUDGET: Final = 2_000_000_000
"""Default largest number of cases (after suit reduction) that will be enumerated."""

DEFAULT_SAMPLES: Final = 200_000
DEFAULT_SEED: Final = 20261205
MIN_SAMPLES: Final = 1_000
"""Smallest Monte Carlo sample the application accepts."""
MAX_SAMPLES: Final = 5_000_000
EXACT: Final = "exact enumeration"
METHODS: Final[tuple[str, ...]] = tuple(ESTIMATORS)

__all__ = [
    "DEFAULT_BUDGET",
    "DEFAULT_SAMPLES",
    "DEFAULT_SEED",
    "EXACT",
    "MAX_SAMPLES",
    "METHODS",
    "MIN_SAMPLES",
    "Breakdown",
    "ComboBreakdown",
    "Comparison",
    "ConvergencePoint",
    "CoverageRow",
    "EnumerationTooLargeError",
    "EquityRequest",
    "EquityResult",
    "EstimatorRow",
    "OutCard",
    "OutsBreakdown",
    "PlayerEquity",
    "RmseRow",
    "breakdown",
    "compare_estimators",
    "convergence",
    "coverage_study",
    "equity",
    "rmse_study",
]


@dataclass(frozen=True)
class EquityRequest:
    """Hero's two cards against one range expression per opponent.

    ``hand``, ``board`` and ``dead`` use card notation (``"AsKs"``); ``ranges`` use range
    notation (``"QQ+, AKs"``, ``"random"``). Spots needing more than ``budget`` cases are
    estimated by Monte Carlo with ``samples`` draws from ``seed``.
    """

    hand: str
    ranges: tuple[str, ...]
    board: str = ""
    dead: str = ""
    budget: int = DEFAULT_BUDGET
    samples: int = DEFAULT_SAMPLES
    seed: int = DEFAULT_SEED


@dataclass(frozen=True)
class PlayerEquity:
    """One player's outcome probabilities.

    For exact results ``se`` is 0, ``interval`` is None and ``tie_by_ways[i]`` is the
    probability of an ``i + 2``-way tie. For Monte Carlo results ``interval`` is the 95%
    Wilson interval of the equity and ``tie_by_ways`` is empty. ``made_hand`` describes
    the current best hand of a specific holding once three board cards are known.
    """

    holding: str
    combos: int
    win: float
    tie: float
    loss: float
    equity: float
    se: float
    interval: Interval | None
    tie_by_ways: tuple[float, ...]
    made_hand: str | None


@dataclass(frozen=True)
class EquityResult:
    """Results for hero (first) and each opponent, with how they were obtained.

    Enumeration fills the case counts; Monte Carlo fills ``samples`` and ``seed``.
    """

    players: tuple[PlayerEquity, ...]
    board: str
    method: str
    seconds: float
    deals: int | None = None
    runouts_per_deal: int | None = None
    cases: int | None = None
    evaluated_cases: int | None = None
    samples: int | None = None
    seed: int | None = None

    @property
    def exact(self) -> bool:
        """Whether the result is exact (enumeration) rather than sampled."""
        return self.method == EXACT


def _spot(request: EquityRequest) -> Spot:
    hero = parse_cards(request.hand)
    if len(hero) != 2:
        raise ValueError("hero's hand must be exactly two cards")
    if not request.ranges:
        raise ValueError("give at least one opponent range")
    board = parse_cards(request.board)
    dead = parse_cards(request.dead)
    if set(hero) & {*board, *dead}:
        raise ValueError("hero's cards also appear on the board or among the dead cards")
    vectors = [hand_weights(hero), *(parse_range(text) for text in request.ranges)]
    return Spot.of(vectors, board, dead)


def _check_samples(samples: int) -> None:
    if not MIN_SAMPLES <= samples <= MAX_SAMPLES:
        raise ValueError(f"samples must be between {MIN_SAMPLES:,} and {MAX_SAMPLES:,}")


def _try_exact(spot: Spot, budget: int) -> EnumerationResult | None:
    try:
        return enumerate_equity(spot.ranges, spot.board, spot.dead, max_cases=budget)
    except EnumerationTooLargeError:
        return None


_Row = tuple[float, float, float, float, Interval | None, tuple[float, ...]]
"""(win, tie, equity, se, interval, tie_by_ways) of one player."""


def _possible(spot: Spot, player: int) -> int:
    """Combos of ``player`` with positive weight that use no board or dead card and no card
    of another player whose holding is a single known combo."""
    blocked = set(spot.board) | set(spot.dead)
    for other, vector in enumerate(spot.ranges):
        if other != player and np.count_nonzero(vector) == 1:
            blocked.update(int(c) for c in COMBOS[np.flatnonzero(vector)[0]])
    live = np.flatnonzero(spot.ranges[player])
    return sum(1 for k in live if not blocked.intersection(int(c) for c in COMBOS[k]))


def _players(
    request: EquityRequest,
    spot: Spot,
    rows: Sequence[_Row],
) -> tuple[PlayerEquity, ...]:
    players = []
    holdings = (request.hand, *request.ranges)
    for index, (text, vector, row) in enumerate(zip(holdings, spot.ranges, rows, strict=True)):
        win, tie, share, se, interval, by_ways = row
        combos = _possible(spot, index)
        made = None
        if combos == 1 and len(spot.board) >= 3:
            held = COMBOS[np.flatnonzero(vector)[0]]
            made = describe_hand((int(held[0]), int(held[1]), *spot.board)).description
        players.append(
            PlayerEquity(
                text.strip(),
                combos,
                win,
                tie,
                max(0.0, 1.0 - win - tie),
                share,
                se,
                interval,
                by_ways,
                made,
            )
        )
    return tuple(players)


def equity(request: EquityRequest) -> EquityResult:
    """Enumerate exactly if the spot fits ``request.budget``, otherwise run Monte Carlo.

    The Monte Carlo estimator is conditional MC (it never has larger variance per sample
    than plain MC), or plain MC when the board is complete. Raises ``ValueError`` for
    invalid input.
    """
    spot = _spot(request)
    board = format_cards(spot.board, symbols=True)
    start = time.perf_counter()
    exact = _try_exact(spot, request.budget)
    if exact is not None:
        rows: list[_Row] = [
            (
                float(exact.win[p]),
                float(exact.tie[p]),
                float(exact.equity[p]),
                0.0,
                None,
                tuple(float(x) for x in exact.tie_by_ways[p, 2:]),
            )
            for p in range(spot.players)
        ]
        return EquityResult(
            players=_players(request, spot, rows),
            board=board,
            method=EXACT,
            seconds=time.perf_counter() - start,
            deals=exact.deals,
            runouts_per_deal=exact.runouts_per_deal,
            cases=exact.cases,
            evaluated_cases=exact.evaluated_cases,
        )

    _check_samples(request.samples)
    estimator = conditional if spot.unknown else plain
    estimate = estimator(DealSampler(spot), request.samples, request.seed)
    assert estimate.win is not None  # both estimators report per-player outcomes
    assert estimate.tie is not None
    assert estimate.equity_all is not None
    assert estimate.equity_all_se is not None
    rows = [
        (
            float(estimate.win[p]),
            float(estimate.tie[p]),
            float(estimate.equity_all[p]),
            float(estimate.equity_all_se[p]),
            wilson(float(estimate.equity_all[p]), estimate.samples),
            (),
        )
        for p in range(spot.players)
    ]
    return EquityResult(
        players=_players(request, spot, rows),
        board=board,
        method=f"Monte Carlo ({estimate.method})",
        seconds=time.perf_counter() - start,
        samples=estimate.samples,
        seed=request.seed,
    )


# --- Estimator comparison -------------------------------------------------------------


@dataclass(frozen=True)
class EstimatorRow:
    """One estimator's run on the spot; numeric fields are None if it does not apply.

    ``interval`` is the 95% Wilson interval. ``efficiency`` is
    1 / (SE^2 * CPU seconds), from this run's estimated variance.
    """

    method: str
    reason: str | None
    estimate: float | None = None
    se: float | None = None
    interval: Interval | None = None
    samples: int | None = None
    evaluations: int | None = None
    cpu_seconds: float | None = None
    error: float | None = None
    efficiency: float | None = None


@dataclass(frozen=True)
class Comparison:
    """Hero equity from several estimators; ``exact`` is None if enumeration is too large."""

    exact: float | None
    rows: tuple[EstimatorRow, ...]
    samples: int
    seed: int


def compare_estimators(
    request: EquityRequest, methods: Sequence[str], samples: int, seed: int
) -> Comparison:
    """Run each named estimator on the spot with ``samples`` draws from ``seed``."""
    _check_samples(samples)
    unknown = [m for m in methods if m not in ESTIMATORS]
    if unknown or not methods:
        raise ValueError(f"choose methods from: {', '.join(METHODS)}")
    spot = _spot(request)
    result = _try_exact(spot, request.budget)
    truth = None if result is None else float(result.equity[0])
    sampler = DealSampler(spot)
    plain(sampler, 2, seed)  # load compiled kernels and the deal list before timing
    rows = []
    for method in methods:
        try:
            run = run_estimator(method, sampler, samples, seed)
        except (NotApplicableError, ValueError) as error:
            rows.append(EstimatorRow(method, str(error)))
            continue
        if run.samples < MIN_SAMPLES:
            reason = f"would use only {run.samples:,} points; raise N to a power of two"
            rows.append(EstimatorRow(method, reason))
            continue
        usable = math.isfinite(run.se) and run.se > 0 and run.cpu_seconds > 0
        rows.append(
            EstimatorRow(
                method=method,
                reason=None,
                estimate=run.estimate,
                se=run.se,
                interval=run.wilson_interval,
                samples=run.samples,
                evaluations=run.evaluations,
                cpu_seconds=run.cpu_seconds,
                error=None if truth is None else run.estimate - truth,
                efficiency=1 / (run.se**2 * run.cpu_seconds) if usable else None,
            )
        )
    return Comparison(truth, tuple(rows), samples, seed)


# --- Breakdown of a spot --------------------------------------------------------------


@dataclass(frozen=True)
class ComboBreakdown:
    """Hero equity against each combo of the single opponent's range."""

    combos: tuple[str, ...]
    probabilities: tuple[float, ...]
    equity: tuple[float, ...]


@dataclass(frozen=True)
class OutCard:
    """A next card that improves hero to the lead: the card, hero's hand class and whether it only
    ties."""

    card: str
    hero_category: str
    ties_only: bool


@dataclass(frozen=True)
class OutsBreakdown:
    """See :class:`pokerlab.probability.analysis.Outs`."""

    ahead: bool
    unseen: int
    cards: tuple[OutCard, ...]


@dataclass(frozen=True)
class Breakdown:
    """Exact extras: breakdowns of a spot. A part is None, with a note, when it does not apply.

    ``streets`` holds (street, hero equity); ``next_cards`` holds (card, probability,
    hero equity) for every possible next board card.
    """

    combos: ComboBreakdown | None
    streets: tuple[tuple[str, float], ...] | None
    next_cards: tuple[tuple[str, float, float], ...] | None
    outs: OutsBreakdown | None
    notes: tuple[str, ...]


def breakdown(request: EquityRequest) -> Breakdown:
    """Per-combo equity (heads-up), per-street runout, next-card equities and outs."""
    spot = _spot(request)
    hero = parse_cards(request.hand)
    notes: list[str] = []
    combos = None
    if spot.players != 2:
        notes.append("Equity by opponent combo is shown for a single opponent only.")
    else:
        try:
            per = equity_by_opponent_combo(
                hero, spot.ranges[1], spot.board, spot.dead, max_cases=request.budget
            )
            combos = ComboBreakdown(
                tuple(format_cards((int(b), int(a)), symbols=True) for a, b in per.combos),
                tuple(map(float, per.probabilities)),
                tuple(map(float, per.equity)),
            )
        except EnumerationTooLargeError as error:
            notes.append(f"Equity by opponent combo skipped: {error}.")

    streets = None
    next_cards = None
    if len(spot.board) >= 3:
        try:
            streets = tuple(
                (name, float(values[0]))
                for name, values in street_equities(spot, max_cases=request.budget)
            )
        except EnumerationTooLargeError as error:
            notes.append(f"Per-street runout skipped: {error}.")
        if spot.unknown:
            try:
                next_cards = tuple(
                    (format_card(n.card, symbols=True), n.probability, float(n.equity[0]))
                    for n in next_card_runout(spot, max_cases=request.budget)
                )
            except EnumerationTooLargeError as error:
                notes.append(f"Next-card equities skipped: {error}.")
    else:
        notes.append("Street runouts need a board of at least three cards.")

    outs = None
    specific = all(np.count_nonzero(v) == 1 for v in spot.ranges)
    if len(spot.board) in (3, 4) and specific:
        hands = [[int(c) for c in COMBOS[np.flatnonzero(v)[0]]] for v in spot.ranges]
        found = find_outs(hands, spot.board, spot.dead)
        outs = OutsBreakdown(
            found.ahead,
            found.unseen,
            tuple(
                OutCard(
                    format_card(o.card, symbols=True),
                    o.category.name.replace("_", " ").capitalize(),
                    o.ties,
                )
                for o in found.outs
            ),
        )
    else:
        notes.append("Outs need a flop or turn and specific hands for every opponent.")
    return Breakdown(combos, streets, next_cards, outs, tuple(notes))


# --- Convergence studies ----------------------------------------------------------------


@dataclass(frozen=True)
class ConvergencePoint:
    """Hero equity from the first ``samples`` deals, with its 95% Wilson interval."""

    samples: int
    estimate: float
    se: float
    interval: Interval


def convergence(
    request: EquityRequest,
    samples: int = 100_000,
    seed: int = DEFAULT_SEED,
    batches: int = 40,
    report: Callable[[ConvergencePoint], None] | None = None,
) -> list[ConvergencePoint]:
    """Plain Monte Carlo in equal independent batches, reporting the running estimate."""
    _check_samples(samples)
    if not 2 <= batches <= samples // 2:
        raise ValueError("use at least two batches of at least two samples")
    sampler = DealSampler(_spot(request))
    size = samples // batches
    total = squares = 0.0
    done = 0
    points = []
    for sequence in np.random.SeedSequence(seed, spawn_key=(81,)).spawn(batches):
        found = plain(sampler, size, sequence)
        total += size * found.estimate
        # Sum of squares recovered from the batch mean and standard error.
        squares += (size - 1) * size * found.se**2 + size * found.estimate**2
        done += size
        mean = total / done
        se = math.sqrt(max(squares - done * mean**2, 0.0) / (done - 1) / done)
        point = ConvergencePoint(done, mean, se, wilson(mean, done))
        points.append(point)
        if report is not None:
            report(point)
    return points


@dataclass(frozen=True)
class RmseRow:
    """Root mean square error against the exact equity over independent replicates."""

    method: str
    samples: int
    rmse: float


@dataclass(frozen=True)
class CoverageRow:
    """Share of replicates whose 95% interval contains the exact equity, with the 95%
    Wilson interval of that share."""

    kind: str
    samples: int
    coverage: float
    band: Interval


def _exact_truth(spot: Spot, budget: int) -> float:
    result = _try_exact(spot, budget)
    if result is None:
        raise ValueError("this study needs a spot that can be enumerated exactly")
    return float(result.equity[0])


def _check_study(sizes: Sequence[int], replicates: int, total_limit: int, methods: int) -> None:
    if not sizes or not 10 <= replicates <= 2000:
        raise ValueError("use at least one sample size and 10-2,000 replicates")
    for size in sizes:
        _check_samples(size)
    if sum(sizes) * replicates * methods > total_limit:
        raise ValueError(f"the study would draw more than {total_limit:,} samples")


def rmse_study(
    request: EquityRequest,
    methods: Sequence[str],
    sizes: Sequence[int],
    replicates: int = 50,
    seed: int = DEFAULT_SEED,
) -> list[RmseRow]:
    """RMSE against N for each estimator that applies to the spot."""
    unknown = [m for m in methods if m not in ESTIMATORS]
    if unknown or not methods:
        raise ValueError(f"choose methods from: {', '.join(METHODS)}")
    _check_study(sizes, replicates, 200_000_000, len(methods))
    spot = _spot(request)
    truth = _exact_truth(spot, request.budget)
    sampler = DealSampler(spot)
    rows = []
    for m, method in enumerate(methods):
        for k, size in enumerate(sizes):
            errors = []
            sequences = np.random.SeedSequence(seed, spawn_key=(82, m, k)).spawn(replicates)
            try:
                for sequence in sequences:
                    run = run_estimator(method, sampler, size, sequence)
                    errors.append(run.estimate - truth)
            except (NotApplicableError, ValueError):
                break
            rows.append(RmseRow(method, size, float(np.sqrt(np.mean(np.square(errors))))))
    return rows


def coverage_study(
    request: EquityRequest,
    sizes: Sequence[int],
    replicates: int = 200,
    seed: int = DEFAULT_SEED,
) -> list[CoverageRow]:
    """Coverage of the Wald and Wilson intervals of plain Monte Carlo."""
    _check_study(sizes, replicates, 200_000_000, 1)
    spot = _spot(request)
    truth = _exact_truth(spot, request.budget)
    sampler = DealSampler(spot)
    rows = []
    for k, size in enumerate(sizes):
        hits = {"Wald": 0, "Wilson": 0}
        for sequence in np.random.SeedSequence(seed, spawn_key=(83, k)).spawn(replicates):
            run = plain(sampler, size, sequence)
            for kind, interval in (
                ("Wald", wald(run.estimate, run.se)),
                ("Wilson", wilson(run.estimate, size)),
            ):
                hits[kind] += interval.low <= truth <= interval.high
        for kind, count in hits.items():
            share = count / replicates
            rows.append(CoverageRow(kind, size, share, wilson(share, replicates)))
    return rows

"""Tournament service: ICM equities, all-in analysis and push/fold."""

import functools
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np

from pokerlab.opponent.ranges import cell_label
from pokerlab.tournament import malmuth_weitzman
from pokerlab.tournament.field import validate
from pokerlab.tournament.icm_dp import MAX_PLAYERS as MAX_EXACT
from pokerlab.tournament.icm_dp import icm
from pokerlab.tournament.icm_mc import sample_icm
from pokerlab.tournament.icm_pushfold import TOLERANCE, solve_blinds, solve_three_handed
from pokerlab.tournament.risk_premium import all_in

DEFAULT_SEED: Final = 20261205
DEFAULT_SAMPLES: Final = 200_000
MAX_SAMPLES: Final = 5_000_000
FORMATS: Final = ("small blind v big blind", "three-handed")

__all__ = [
    "DEFAULT_SAMPLES",
    "DEFAULT_SEED",
    "FORMATS",
    "MAX_EXACT",
    "AllInReport",
    "EquityReport",
    "PushFoldReport",
    "allin",
    "equity",
    "push_fold",
]


@dataclass(frozen=True)
class EquityReport:
    """Per player. ``standard_error`` is zero for the exact method. ``places`` are
    finishing probabilities (paid places only when sampled)."""

    method: str
    stacks: tuple[float, ...]
    prizes: tuple[float, ...]
    equity: tuple[float, ...]
    standard_error: tuple[float, ...]
    places: tuple[tuple[float, ...], ...]
    chip_share: tuple[float, ...]
    weitzman: tuple[float, ...] | None


def equity(
    stacks: Sequence[float],
    payouts: Sequence[float],
    *,
    samples: int = DEFAULT_SAMPLES,
    seed: int = DEFAULT_SEED,
) -> EquityReport:
    """Malmuth-Harville equity: exact up to 22 players, sampled beyond."""
    s, p = validate(stacks, payouts)
    pool = p.sum()
    if pool <= 0:
        raise ValueError("give at least one positive prize")
    chips = tuple(float(v) for v in s / s.sum() * pool)
    given = tuple(float(v) for v in p[: len(payouts)])
    if s.size <= MAX_EXACT:
        exact = icm(s, p)
        weitzman = tuple(float(v) for v in malmuth_weitzman.equities(s, p))
        return EquityReport(
            "exact (subset programme)",
            tuple(float(v) for v in s),
            given,
            tuple(float(v) for v in exact.equity),
            (0.0,) * s.size,
            tuple(tuple(float(v) for v in row) for row in exact.places),
            chips,
            weitzman,
        )
    if not 1000 <= samples <= MAX_SAMPLES:
        raise ValueError(f"samples must be between 1,000 and {MAX_SAMPLES:,}")
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(73,)))
    sampled = sample_icm(s, p, samples, rng)
    return EquityReport(
        f"Monte Carlo ({samples:,} finishing orders)",
        tuple(float(v) for v in s),
        given,
        tuple(float(v) for v in sampled.equity),
        tuple(float(v) for v in sampled.standard_error),
        tuple(tuple(float(v) for v in row) for row in sampled.places),
        chips,
        None,
    )


@dataclass(frozen=True)
class AllInReport:
    """Chip and ICM required equity, risk premium, bubble factor and the equities in each
    outcome."""

    hero: int
    villain: int
    chip_required: float
    required: float
    risk_premium: float
    bubble_factor: float
    equity_now: tuple[float, ...]
    equity_fold: tuple[float, ...]
    equity_win: tuple[float, ...]
    equity_lose: tuple[float, ...]


def allin(
    stacks: Sequence[float],
    payouts: Sequence[float],
    hero: int,
    villain: int,
    posted: Sequence[float] | None = None,
) -> AllInReport:
    """Calling an all-in; players are numbered from 0."""
    if len(stacks) > MAX_EXACT:
        raise ValueError(f"all-in analysis is exact and limited to {MAX_EXACT} players")
    spot = all_in(stacks, payouts, hero, villain, posted)

    def row(values: np.ndarray[tuple[int, ...], np.dtype[np.float64]]) -> tuple[float, ...]:
        return tuple(float(v) for v in values)

    return AllInReport(
        hero,
        villain,
        spot.chip_required,
        spot.required,
        spot.risk_premium,
        spot.bubble_factor,
        row(spot.equity_now),
        row(spot.equity_fold),
        row(spot.equity_win),
        row(spot.equity_lose),
    )


@dataclass(frozen=True)
class Decision:
    """13 x 13 frequencies of pushing or calling at one decision."""

    name: str
    share: float
    chip_share: float
    grid: tuple[tuple[float, ...], ...]
    chip_grid: tuple[tuple[float, ...], ...]


@dataclass(frozen=True)
class PushFoldReport:
    """The prize-money equilibrium beside the chip-EV one. ``gain`` is the largest
    best-response gain in prize money and ``converged`` whether it is within tolerance."""

    labels: tuple[tuple[str, ...], ...]
    decisions: tuple[Decision, ...]
    values: tuple[float, ...]
    gain: float
    tolerance: float
    converged: bool
    iterations: int


def _grid(
    values: np.ndarray[tuple[int, ...], np.dtype[np.float64]],
) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(float(v) for v in values[13 * r : 13 * r + 13]) for r in range(13))


@functools.lru_cache(maxsize=16)
def _solve(
    stacks: tuple[float, ...], payouts: tuple[float, ...], form: str, seats: tuple[int, ...]
) -> PushFoldReport:
    if form == FORMATS[0]:
        money = solve_blinds(stacks, payouts, *seats)
        chips = solve_blinds(stacks, None, *seats)
    else:
        money = solve_three_handed(stacks, payouts, *seats)
        chips = solve_three_handed(stacks, None, *seats)
    return PushFoldReport(
        tuple(tuple(cell_label(r, c) for c in range(13)) for r in range(13)),
        tuple(
            Decision(
                name,
                money.shares[name],
                chips.shares[name],
                _grid(money.strategies[name]),
                _grid(chips.strategies[name]),
            )
            for name in money.strategies
        ),
        tuple(float(v) for v in money.values),
        float(max(money.gains)),
        TOLERANCE * money.total,
        money.converged,
        money.iterations,
    )


def push_fold(
    stacks: Sequence[float], payouts: Sequence[float], form: str, seats: Sequence[int]
) -> PushFoldReport:
    """Push/fold equilibrium with prize-money payoffs. Stacks in big blinds; ``seats`` are
    (small blind, big blind) or (button, small blind, big blind)."""
    if form not in FORMATS:
        raise ValueError(f"unknown format {form!r}")
    if len(seats) != (2 if form == FORMATS[0] else 3):
        raise ValueError("wrong number of seats for the format")
    if len(stacks) > 9:
        raise ValueError("push/fold is offered for at most 9 players")
    validate(stacks, payouts)
    return _solve(
        tuple(float(v) for v in stacks),
        tuple(float(v) for v in payouts),
        form,
        tuple(int(v) for v in seats),
    )

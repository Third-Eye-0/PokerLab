"""Required equity, risk premium and bubble factor of calling an all-in.

    e_req = ($fold - $lose) / ($win - $lose),
    risk premium = e_req - (chip-EV required equity),
    bubble factor = ($fold - $lose) / ($win - $fold),

all relative to folding; ties are ignored.
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from pokerlab.tournament.icm_dp import icm

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True, eq=False)
class AllIn:
    """Stacks and equities after folding, after calling and winning, and after calling and
    losing; one entry per player."""

    hero: int
    villain: int
    stacks_fold: FloatArray
    stacks_win: FloatArray
    stacks_lose: FloatArray
    equity_now: FloatArray
    equity_fold: FloatArray
    equity_win: FloatArray
    equity_lose: FloatArray
    chip_required: float
    required: float

    @property
    def risk_premium(self) -> float:
        """ICM required equity minus chip required equity."""
        return self.required - self.chip_required

    @property
    def bubble_factor(self) -> float:
        """Equity lost by losing the all-in over equity gained by winning it, both relative to
        folding."""
        h = self.hero
        return float(
            (self.equity_fold[h] - self.equity_lose[h]) / (self.equity_win[h] - self.equity_fold[h])
        )


def all_in(
    stacks: npt.ArrayLike,
    prizes: npt.ArrayLike,
    hero: int,
    villain: int,
    posted: npt.ArrayLike | None = None,
) -> AllIn:
    """The villain is all in and the hero decides. ``stacks`` are before the hand and
    ``posted`` the blinds and antes already in the pot (included in the stacks)."""
    s = np.asarray(stacks, dtype=np.float64)
    forced = np.zeros_like(s) if posted is None else np.asarray(posted, dtype=np.float64)
    if s.ndim != 1 or s.size < 2 or np.any(s <= 0):
        raise ValueError("need at least two players with positive stacks")
    if not (0 <= hero < s.size and 0 <= villain < s.size) or hero == villain:
        raise ValueError("hero and villain must be two different players")
    if forced.shape != s.shape or np.any(forced < 0) or np.any(forced > s):
        raise ValueError("posted chips must lie between 0 and each stack")
    matched = min(s[hero], s[villain])
    if forced[hero] >= matched:
        raise ValueError("the hero is already all in")
    fold = s - forced
    fold[villain] += forced.sum()
    others = forced.sum() - forced[hero] - forced[villain]
    pot = 2 * matched + others
    win = s - forced
    win[hero] = s[hero] - matched + pot
    win[villain] = s[villain] - matched
    lose = s - forced
    lose[hero] = s[hero] - matched
    lose[villain] = s[villain] - matched + pot
    now, after_fold, after_win, after_lose = (
        icm(v, prizes, s).equity for v in (s, fold, win, lose)
    )
    gain = after_win[hero] - after_lose[hero]
    if gain <= 0:
        raise ValueError("winning must be worth more than losing; check the prizes")
    chips = float((fold[hero] - lose[hero]) / (win[hero] - lose[hero]))
    required = float((after_fold[hero] - after_lose[hero]) / gain)
    return AllIn(
        hero, villain, fold, win, lose, now, after_fold, after_win, after_lose, chips, required
    )

"""A heads-up simulator with bots of known behaviour: ground truth for experiments.

Every decision is drawn from a :class:`PlayerModel` applied to the bot's own hand's
equity against a uniform range, so P(a | h, public state) can be queried exactly
afterwards. Game: blinds 0.5 and 1, equal stacks of 100 big blinds, at most two preflop
raises (to three times the current bet) and one post-flop raise per street; post-flop
bets are two thirds of the pot, raises add the pot after calling.

Boards are drawn from a fixed random pool, so that hand strengths can be cached.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Final

import numpy as np
import numpy.typing as npt

from pokerlab.core.card import combo_index
from pokerlab.core.evaluator import evaluate
from pokerlab.opponent.likelihood import (
    AGGRESS,
    CALL,
    CHECK,
    FOLD,
    Mixture,
    PlayerModel,
    StreetModel,
    action_matrix,
)
from pokerlab.opponent.records import ActionRecord, HandRecord
from pokerlab.probability.strength import preflop_equity, uniform_equity

FloatArray = npt.NDArray[np.float64]
STACK: Final = 100.0
BET_FRACTION: Final = 2.0 / 3.0
PREFLOP_RAISES: Final = 2
POSTFLOP_RAISES: Final = 1
STYLES: Final[tuple[str, ...]] = (
    "tight-aggressive",
    "loose-aggressive",
    "tight-passive",
    "loose-passive",
)


def _model(tight: bool, aggressive: bool) -> PlayerModel:
    # Preflop equities lie in about 0.29-0.85, post-flop in 0-1.
    pre_fold = 0.50 if tight else 0.39
    post_fold = 0.50 if tight else 0.30
    rho_v, rho_b = (0.85, 0.30) if aggressive else (0.30, 0.04)
    shift = 0.0 if tight else -0.06
    preflop = StreetModel(
        Mixture(rho_v, rho_b, 25.0, 0.55 + shift, 0.38),
        Mixture(rho_v, rho_b * 0.5, 25.0, 0.58 + shift, 0.36),
        pre_fold,
        30.0,
    )
    postflop = StreetModel(
        Mixture(rho_v, rho_b, 14.0, 0.62 + shift, 0.28),
        Mixture(rho_v * 0.6, rho_b * 0.4, 14.0, 0.78 + shift, 0.20),
        post_fold,
        14.0,
    )
    return PlayerModel(preflop, postflop)


ARCHETYPES: Final[dict[str, PlayerModel]] = {
    "tight-aggressive": _model(True, True),
    "loose-aggressive": _model(False, True),
    "tight-passive": _model(True, False),
    "loose-passive": _model(False, False),
}


def _jitter_street(model: StreetModel, rng: np.random.Generator, spread: float) -> StreetModel:
    def mixture(m: Mixture) -> Mixture:
        bluff = m.theta_bluff + spread * float(rng.normal(0, 0.03))
        value = max(bluff, m.theta_value + spread * float(rng.normal(0, 0.03)))
        factor = np.exp(spread * rng.normal(0, 0.2, 2))
        return Mixture(
            float(min(0.98, m.rho_value * factor[0])),
            float(min(0.98, m.rho_bluff * factor[1])),
            m.kappa,
            value,
            bluff,
        )

    return replace(
        model,
        bet=mixture(model.bet),
        raise_=mixture(model.raise_),
        theta_fold=model.theta_fold + spread * float(rng.normal(0, 0.03)),
    )


def sample_player(style: str, rng: np.random.Generator, spread: float = 1.0) -> PlayerModel:
    """An individual around an archetype; ``spread`` 0 returns the archetype itself."""
    base = ARCHETYPES[style]
    return PlayerModel(
        _jitter_street(base.preflop, rng, spread), _jitter_street(base.postflop, rng, spread)
    )


@dataclass(frozen=True, eq=False)
class _Deal:
    board: tuple[int, ...]
    strength: tuple[FloatArray, ...]  # per street


class BoardPool:
    """``size`` random five-card boards with the strength of every combo on each street."""

    def __init__(self, seed: int, size: int = 300) -> None:
        if size < 1:
            raise ValueError("the pool needs at least one board")
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(40,)))
        self._cards = [
            tuple(int(c) for c in rng.choice(52, size=5, replace=False)) for _ in range(size)
        ]
        self._deals: dict[int, _Deal] = {}

    def __len__(self) -> int:
        return len(self._cards)

    def deal(self, index: int) -> _Deal:
        """The board of index ``index`` with every combo's strength on each street (computed once,
        then cached)."""
        if index not in self._deals:
            board = self._cards[index]
            later = (np.nan_to_num(uniform_equity(board[:n]), nan=0.0) for n in (3, 4, 5))
            strength = (preflop_equity(), *later)
            self._deals[index] = _Deal(board, strength)
        return self._deals[index]


@dataclass
class _Hand:
    pot: float
    stacks: list[float]
    committed: list[float]  # on the current street
    actions: list[ActionRecord]


def _betting_round(
    hand: _Hand,
    street: int,
    first: int,
    models: Sequence[PlayerModel],
    strengths: Sequence[float],
    rng: np.random.Generator,
) -> int | None:
    """Play one street; return the seat that folded, if any."""
    actor = first
    acted = [False, False]
    raises = 0
    limit = PREFLOP_RAISES if street == 0 else POSTFLOP_RAISES
    while True:
        other = 1 - actor
        to_call = max(0.0, hand.committed[other] - hand.committed[actor])
        current = hand.committed[other]
        facing = to_call > 0
        # A bet is not a raise: it does not count against the raise limit.
        may_raise = (
            hand.stacks[actor] > to_call
            and hand.stacks[other] > 0
            and (raises < limit or (not facing and street > 0))
        )
        table = action_matrix(models[actor].street(street), strengths[actor], facing, may_raise)
        code = int(np.searchsorted(np.cumsum(table[0]), rng.random() * table[0].sum()))
        pot_before = hand.pot
        amount = 0.0
        if code == FOLD:
            name = "fold"
        elif code == CHECK:
            name = "check"
        elif code == CALL:
            name = "call"
            amount = min(to_call, hand.stacks[actor])
        else:
            assert code == AGGRESS
            if street == 0:
                name = "raise"
                total = 3 * max(current, hand.committed[actor])
                extra = total - hand.committed[actor]
                raises += 1
            elif facing:
                name = "raise"
                extra = to_call + (hand.pot + to_call)
                raises += 1
            else:
                name = "bet"
                extra = BET_FRACTION * hand.pot
            amount = min(extra, hand.stacks[actor], to_call + hand.stacks[other])
        hand.actions.append(
            ActionRecord(
                len(hand.actions), street, actor, name, amount, pot_before, to_call, may_raise
            )
        )
        hand.pot += amount
        hand.stacks[actor] -= amount
        hand.committed[actor] += amount
        acted[actor] = True
        if name == "fold":
            return actor
        aggressive = name in ("bet", "raise")
        if not aggressive and acted[other] and hand.committed[0] == hand.committed[1]:
            return None
        if name == "call" and (street > 0 or hand.committed[actor] > 1.0):
            return None
        actor = other


def play_hand(
    hand_id: int,
    players: tuple[int, int],
    models: Sequence[PlayerModel],
    pool: BoardPool,
    rng: np.random.Generator,
) -> HandRecord:
    """Deal and play one hand; ``models[s]`` controls seat ``s``."""
    deal = pool.deal(int(rng.integers(len(pool))))
    deck = np.setdiff1d(np.arange(52), np.array(deal.board), assume_unique=True)
    cards = rng.choice(deck, size=4, replace=False)
    hole = ((int(cards[0]), int(cards[1])), (int(cards[2]), int(cards[3])))
    combos = [combo_index(*h) for h in hole]
    hand = _Hand(1.5, [STACK - 0.5, STACK - 1.0], [0.5, 1.0], [])
    folded: int | None = None
    reached = 0
    for street in range(4):
        if street > 0:
            hand.committed = [0.0, 0.0]
        if street > 0 and min(hand.stacks) <= 1e-9:
            reached = 3
            break
        reached = street
        strengths = [float(deal.strength[street][c]) for c in combos]
        folded = _betting_round(hand, street, 0 if street == 0 else 1, models, strengths, rng)
        if folded is not None:
            break
    invested = [STACK - s for s in hand.stacks]
    if folded is not None:
        winner = 1 - folded
        # The uncalled part of the last bet returns to the bettor.
        matched = min(invested)
        net = [0.0, 0.0]
        net[winner] = matched
        net[folded] = -matched
        shown = (False, False)
        board = deal.board[: (0, 3, 4, 5)[reached]]
    else:
        ranks = [evaluate((*h, *deal.board)) for h in hole]
        matched = min(invested)
        if ranks[0] == ranks[1]:
            net = [0.0, 0.0]
        else:
            winner = int(ranks[1] > ranks[0])
            net = [0.0, 0.0]
            net[winner] = matched
            net[1 - winner] = -matched
        shown = (True, True)
        board = deal.board
    return HandRecord(
        hand_id, players, hole, board, tuple(hand.actions), shown, (net[0], net[1]), STACK
    )


def simulate_matches(
    models: dict[int, PlayerModel],
    targets: Sequence[int],
    hands_each: int,
    pool: BoardPool,
    rng: np.random.Generator,
) -> list[HandRecord]:
    """Each target plays ``hands_each`` hands against opponents drawn from the others,
    taking the button every second hand."""
    others = list(models)
    if len(others) < 2:
        raise ValueError("need at least two players")
    records: list[HandRecord] = []
    for target in targets:
        candidates = [p for p in others if p != target]
        for i in range(hands_each):
            opponent = int(candidates[int(rng.integers(len(candidates)))])
            seats = (target, opponent) if i % 2 == 0 else (opponent, target)
            records.append(play_hand(len(records), seats, [models[s] for s in seats], pool, rng))
    return records

"""Simulated hands with the true action probabilities of every decision."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt
import pandas as pd

from pokerlab.core.card import combo_index
from pokerlab.ml.features import decision_table, fit_priors
from pokerlab.ml.hands import TableHand, from_record
from pokerlab.opponent.bots import STYLES, BoardPool, play_hand, sample_player
from pokerlab.opponent.likelihood import PlayerModel, action_matrix
from pokerlab.opponent.records import HandRecord
from pokerlab.opponent.replay import Strengths
from pokerlab.opponent.stats import Beta

FloatArray = npt.NDArray[np.float64]
TRUTH: Final[tuple[str, ...]] = ("p_fold", "p_check", "p_call", "p_aggress")
TRAIN_SHARE: Final = 0.60
CALIBRATION_SHARE: Final = 0.15


@dataclass(frozen=True)
class SimulationConfig:
    """Size and seed of a simulated data set: players, hands, distinct boards."""

    players: int = 40
    hands: int = 30_000
    boards: int = 300
    seed: int = 20261205

    def __post_init__(self) -> None:
        if self.players < 4 or self.hands < 100 or self.boards < 1:
            raise ValueError("need at least 4 players, 100 hands and one board")


@dataclass(frozen=True, eq=False)
class Population:
    """Simulated hands, each player's true action model and style name."""

    records: tuple[HandRecord, ...]
    models: dict[int, PlayerModel]
    styles: dict[int, str]


def simulate(config: SimulationConfig, pool: BoardPool, replicate: int = 0) -> Population:
    """``config.hands`` hands in time order, each between two players chosen at random."""
    rng = np.random.default_rng(
        np.random.SeedSequence(config.seed, spawn_key=(80, replicate, config.players))
    )
    styles = {i: STYLES[i % len(STYLES)] for i in range(config.players)}
    models = {i: sample_player(styles[i], rng) for i in range(config.players)}
    records = []
    for number in range(config.hands):
        first, second = (int(v) for v in rng.choice(config.players, 2, replace=False))
        records.append(
            play_hand(number, (first, second), (models[first], models[second]), pool, rng)
        )
    return Population(tuple(records), models, styles)


def true_probabilities(
    records: Sequence[HandRecord], models: dict[int, PlayerModel], strengths: Strengths
) -> FloatArray:
    """P(fold, check, call, bet or raise) of the bot at every action, in table order."""
    rows = []
    for record in records:
        for action in record.actions:
            equity = strengths(record.board_at(action.street))[
                combo_index(*record.hole[action.seat])
            ]
            model = models[record.players[action.seat]].street(action.street)
            rows.append(action_matrix(model, equity, action.to_call > 0, action.raise_allowed)[0])
    return np.array(rows)


def split_hands(hands: int) -> tuple[int, int]:
    """First hand of the calibration block and of the test block."""
    first = round(TRAIN_SHARE * hands)
    return first, first + round(CALIBRATION_SHARE * hands)


def blocks(table: pd.DataFrame, hands: int) -> dict[str, npt.NDArray[np.bool_]]:
    """Chronological masks of the training, calibration and test rows."""
    first, second = split_hands(hands)
    number = table["hand_id"].to_numpy()
    return {
        "train": number < first,
        "calibration": (number >= first) & (number < second),
        "test": number >= second,
    }


@dataclass(frozen=True, eq=False)
class Dataset:
    """``table`` has the features and, from :data:`TRUTH`, the true probabilities."""

    table: pd.DataFrame
    hands: tuple[TableHand, ...]
    population: Population
    priors: dict[str, Beta]
    train_players: frozenset[int]


def build(
    config: SimulationConfig,
    pool: BoardPool,
    strengths: Strengths,
    replicate: int = 0,
    train_players: frozenset[int] | None = None,
) -> Dataset:
    """Simulate and compute features. The prior of the statistics is fitted on the
    training block (of ``train_players`` only, when players are held out)."""
    population = simulate(config, pool, replicate)
    hands = tuple(from_record(r) for r in population.records)
    included = frozenset(range(config.players)) if train_players is None else train_players
    first, _ = split_hands(config.hands)
    priors = fit_priors(hands[:first], set(included))
    table = decision_table(hands, priors, strengths)
    truth = true_probabilities(population.records, population.models, strengths)
    for i, name in enumerate(TRUTH):
        table[name] = truth[:, i]
    return Dataset(table, hands, population, priors, included)

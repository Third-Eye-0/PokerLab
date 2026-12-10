"""Opponent service: profiles with uncertainty.

Players are simulated bots with known parameters, so every profile can be compared with
the truth.
"""

import functools
from dataclasses import dataclass
from typing import Final

import numpy as np
from scipy import stats as distributions

from pokerlab.core.notation import parse_cards
from pokerlab.opponent.bots import STYLES, BoardPool, sample_player, simulate_matches
from pokerlab.opponent.changepoint import alarms, run_lengths
from pokerlab.opponent.hierarchical import HierarchicalFit, fit
from pokerlab.opponent.likelihood import PlayerModel, action_matrix, fit_street
from pokerlab.opponent.profiling import FEATURES, TYPES, TypeModel, fit_types
from pokerlab.opponent.records import HandRecord
from pokerlab.opponent.replay import Strengths, street_observations
from pokerlab.opponent.stats import STATS, count_stats, hand_outcomes

DEFAULT_SEED: Final = 20261205
HAZARD: Final = 1 / 200
WINDOW: Final = 20
BURN_IN: Final = 40
THRESHOLD: Final = 0.5

__all__ = [
    "DEFAULT_SEED",
    "STATS",
    "TYPES",
    "ActionForecast",
    "PopulationInfo",
    "Profile",
    "StatSummary",
    "beta_density",
    "population",
    "profile",
]


@dataclass(frozen=True, eq=False)
class _Population:
    records: tuple[HandRecord, ...]
    models: dict[int, PlayerModel]
    styles: dict[int, str]
    priors: dict[str, HierarchicalFit]
    types: TypeModel
    pooled: tuple[PlayerModel, ...]
    strengths: Strengths
    players: int
    hands: int


@dataclass(frozen=True)
class PopulationInfo:
    """A simulated population: size, hands per player, seed and styles."""

    players: int
    hands_each: int
    seed: int
    styles: tuple[str, ...]


@dataclass(frozen=True)
class StatSummary:
    """Posterior of one frequency under the fitted population prior (90% interval)."""

    name: str
    successes: int
    trials: int
    mean: float
    low: float
    high: float
    population_mean: float
    density_alpha: float
    density_beta: float


@dataclass(frozen=True)
class ActionForecast:
    """Predicted probabilities of the next decision, averaged over a uniform hand."""

    situation: str
    probabilities: tuple[tuple[str, float], ...]
    true_probabilities: tuple[tuple[str, float], ...]


@dataclass(frozen=True)
class Profile:
    """A player's statistics, type memberships and changepoint evidence."""

    player_id: int
    true_style: str
    hands: int
    stats: tuple[StatSummary, ...]
    memberships: tuple[tuple[str, float], ...]
    recent_change: tuple[float, ...]
    change_alarms: tuple[int, ...]
    forecasts: tuple[ActionForecast, ...]


@functools.lru_cache(maxsize=4)
def _population(seed: int, players: int, hands: int) -> _Population:
    if not 8 <= players <= 60 or not 100 <= hands <= 3000:
        raise ValueError("use 8-60 players with 100-3,000 hands each")
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(50,)))
    pool = BoardPool(seed, 200)
    styles = {i: STYLES[i % len(STYLES)] for i in range(players)}
    models = {i: sample_player(s, rng) for i, s in styles.items()}
    records = simulate_matches(models, range(players), hands, pool, rng)
    counts = count_stats(records, list(range(players)))
    priors = {
        name: fit(
            [counts[i][name][0] for i in range(players)],
            [counts[i][name][1] for i in range(players)],
        )
        for name in STATS
    }
    features = [[priors[s].estimate(*counts[i][s]) for s in FEATURES] for i in range(players)]
    strengths = Strengths()
    pre, post = street_observations(strengths, records)
    pooled = PlayerModel(fit_street(pre), fit_street(post))
    return _Population(
        tuple(records),
        models,
        styles,
        priors,
        fit_types(features, seed=seed),
        (pooled,),
        strengths,
        players,
        hands,
    )


def population(seed: int = DEFAULT_SEED, players: int = 16, hands: int = 400) -> PopulationInfo:
    """Simulate (once) and describe a population of bots."""
    built = _population(seed, players, hands)
    return PopulationInfo(players, hands, seed, tuple(built.styles[i] for i in range(players)))


def _forecast(
    name: str,
    fitted: PlayerModel,
    truth: PlayerModel,
    equity: np.ndarray,
    street: int,
    facing: bool,
) -> ActionForecast:
    labels = ("fold", "check", "call", "bet or raise")
    keep = (0, 2, 3) if facing else (1, 3)

    def average(model: PlayerModel) -> tuple[tuple[str, float], ...]:
        table = action_matrix(model.street(street), equity, facing).mean(axis=0)
        return tuple((labels[i], float(table[i])) for i in keep)

    return ActionForecast(name, average(fitted), average(truth))


def profile(
    player_id: int,
    seed: int = DEFAULT_SEED,
    players: int = 16,
    hands: int = 400,
    board: str = "Qs7s2d",
) -> Profile:
    """Posterior statistics, type membership, changepoint series and next-action forecast.

    Hand counts include hands played as an opponent of others.
    """
    built = _population(seed, players, hands)
    if player_id not in built.models:
        raise ValueError(f"no player {player_id} in this population")
    mine = [r for r in built.records if player_id in r.players]
    counts = count_stats(mine, [player_id])[player_id]
    summaries = []
    for name in STATS:
        prior = built.priors[name].prior
        posterior = prior.posterior(*counts[name])
        low, high = posterior.interval(0.9)
        summaries.append(
            StatSummary(
                name,
                counts[name][0],
                counts[name][1],
                posterior.mean,
                low,
                high,
                prior.mean,
                posterior.alpha,
                posterior.beta,
            )
        )
    features = [built.priors[s].estimate(*counts[s]) for s in FEATURES]
    membership = built.types.memberships(features)[0]
    sequence = []
    for record in mine:
        k, n = hand_outcomes(record, record.seat_of(player_id))["vpip"]
        if n:
            sequence.append(k)
    recent = run_lengths(sequence, hazard=HAZARD).recent(WINDOW)
    found = alarms(sequence, hazard=HAZARD, window=WINDOW, threshold=THRESHOLD, burn_in=BURN_IN)
    pre, post = street_observations(built.strengths, mine, player_id)
    pooled = built.pooled[0]
    fitted = PlayerModel(
        fit_street(pre, centre=pooled.preflop), fit_street(post, centre=pooled.postflop)
    )
    cards = parse_cards(board)
    if len(cards) not in (3, 4, 5):
        raise ValueError("the forecast board has 3-5 cards")
    truth = built.models[player_id]
    forecasts = []
    for name, street, at in (("preflop", 0, ()), ("post-flop", 1, cards)):
        vector = built.strengths(at)
        equity = vector[vector > 0]
        for facing in (False, True):
            label = f"{name}, {'facing a bet' if facing else 'nobody has bet'}"
            forecasts.append(_forecast(label, fitted, truth, equity, street, facing))
    return Profile(
        player_id,
        built.styles[player_id],
        len(mine),
        tuple(summaries),
        tuple((t, float(p)) for t, p in zip(TYPES, membership, strict=True)),
        tuple(float(v) for v in recent),
        tuple(found),
        tuple(forecasts),
    )


def beta_density(alpha: float, beta: float, points: int = 201) -> list[tuple[float, float]]:
    """(p, density) of a Beta(alpha, beta) posterior at evenly spaced interior points."""
    if alpha <= 0 or beta <= 0 or points < 3:
        raise ValueError("need positive parameters and at least three points")
    x = np.linspace(0, 1, points + 2)[1:-1]
    y = distributions.beta.pdf(x, alpha, beta)
    return [(float(a), float(b)) for a, b in zip(x, y, strict=True)]

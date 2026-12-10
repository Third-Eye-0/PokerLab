"""E3.1: value of an opponent-specific model over a population model.

Each decision is made in the game tree under a believed opponent model and then valued
exactly in the tree of the opponent's true model. Spots are turn and
river positions with hero in position after the opponent has checked or bet.
"""

import math
from dataclasses import asdict, dataclass
from typing import Final

import numpy as np
import numpy.typing as npt
import pandas as pd
import plotly.graph_objects as go
from scipy import stats

from pokerlab.core.card import NUM_COMBOS
from pokerlab.core.game_state import GameState
from pokerlab.core.notation import format_cards
from pokerlab.decision.betting import Abstraction, Showdowns, TreeBuilder
from pokerlab.decision.game_tree import Solved, solve, value_under
from pokerlab.experiments.export import ExperimentOutput
from pokerlab.experiments.plotting_style import COLORWAY
from pokerlab.opponent.bayes_update import remove_cards, update
from pokerlab.opponent.bots import (
    BET_FRACTION,
    STYLES,
    BoardPool,
    sample_player,
    simulate_matches,
)
from pokerlab.opponent.likelihood import (
    AGGRESS,
    CHECK,
    LikelihoodPolicy,
    PlayerModel,
    action_matrix,
    fit_street,
)
from pokerlab.opponent.replay import Strengths, street_observations

FloatArray = npt.NDArray[np.float64]
SEED: Final = 20261205
POT: Final = 10.0
STACK: Final = 95.0
TREE: Final = Abstraction(bet_sizes=(BET_FRACTION,), raise_sizes=(1.0,), all_in=False, max_raises=1)


@dataclass(frozen=True)
class VoiConfig:
    """Sizes and seed of E3.1."""

    players: int = 30
    spots: int = 20
    histories: tuple[int, ...] = (100, 300, 1000, 3000)
    population_players: int = 40
    population_hands: int = 500
    pool: int = 300
    seed: int = SEED

    @staticmethod
    def quick() -> "VoiConfig":
        """Small sizes for checking."""
        return VoiConfig(
            players=3,
            spots=2,
            histories=(100,),
            population_players=8,
            population_hands=150,
            pool=60,
        )


@dataclass(frozen=True, eq=False)
class Spot:
    """A decision spot and whether the opponent bet."""

    state: GameState
    bet: bool  # whether the opponent bet (otherwise checked)


def draw_spot(truth: PlayerModel, street_cards: int, rng: np.random.Generator) -> Spot:
    """Random cards; the opponent's first action is drawn from its true marginal."""
    cards = [int(c) for c in rng.choice(52, size=2 + street_cards, replace=False)]
    hero, board = (cards[0], cards[1]), tuple(cards[2:])
    strengths = LikelihoodPolicy(truth).equity(board)
    prior = remove_cards(np.full(NUM_COMBOS, 1.0 / NUM_COMBOS), cards)
    aggression = action_matrix(truth.postflop, strengths, False)[:, AGGRESS]
    bet = bool(rng.random() < float(prior @ aggression))
    size = BET_FRACTION * POT if bet else 0.0
    state = GameState(hero, board, POT + size, size, STACK, STACK - size)
    return Spot(state, bet)


def solve_under(
    spot: Spot,
    model: PlayerModel,
    showdowns: Showdowns,
    cache: dict[tuple[int, ...], FloatArray],
) -> Solved:
    """Hero's solved tree believing ``model``, including its range after the first action."""
    policy = LikelihoodPolicy(model, cache)
    state = spot.state
    prior = remove_cards(np.full(NUM_COMBOS, 1.0 / NUM_COMBOS), (*state.hero, *state.board))
    table = action_matrix(model.postflop, policy.equity(state.board), False)
    posterior = update(prior, table[:, AGGRESS if spot.bet else CHECK])
    return solve(TreeBuilder(state, posterior, policy, TREE, showdowns).build())


def _interval(values: npt.ArrayLike) -> tuple[float, float]:
    x = np.asarray(values, dtype=np.float64)
    if x.size < 2:
        return float(np.mean(x)), math.nan
    half = stats.t.ppf(0.975, x.size - 1) * np.std(x, ddof=1) / math.sqrt(x.size)
    return float(np.mean(x)), float(half)


def value_of_information(config: VoiConfig) -> ExperimentOutput:
    """E3.1: exact value of decisions made with population, specific and true models."""
    root = np.random.SeedSequence(config.seed, spawn_key=(31,))
    population_seed, target_seed = root.spawn(2)
    rng = np.random.default_rng(population_seed)
    pool = BoardPool(config.seed, config.pool)
    strengths = Strengths()
    everyone = {i: sample_player(STYLES[i % 4], rng) for i in range(config.population_players)}
    records = simulate_matches(everyone, list(everyone), config.population_hands, pool, rng)
    pre, post = street_observations(strengths, records)
    population = PlayerModel(fit_street(pre), fit_street(post))

    rows = []
    for index, child in enumerate(target_seed.spawn(config.players)):
        rng = np.random.default_rng(child)
        style = STYLES[index % 4]
        truth = sample_player(style, rng)
        field = {0: truth, **{i + 1: m for i, m in enumerate(everyone.values())}}
        history = simulate_matches(field, [0], max(config.histories), pool, rng)
        believed: dict[str, PlayerModel] = {"population": population}
        for size in config.histories:
            pre, post = street_observations(strengths, history[:size], 0)
            believed[f"specific, {size} hands"] = PlayerModel(
                fit_street(pre, centre=population.preflop),
                fit_street(post, centre=population.postflop),
            )
        for number in range(config.spots):
            spot = draw_spot(truth, 4 + number % 2, rng)
            showdowns = Showdowns(spot.state.hero)
            cache: dict[tuple[int, ...], FloatArray] = {}
            oracle = solve_under(spot, truth, showdowns, cache)
            for name, model in believed.items():
                plan = solve_under(spot, model, showdowns, cache)
                value, missing = value_under(oracle.node, plan)
                rows.append(
                    {
                        "player": index,
                        "style": style,
                        "spot": number,
                        "hero": format_cards(spot.state.hero),
                        "board": format_cards(spot.state.board),
                        "opponent_bet": spot.bet,
                        "model": name,
                        "value": value,
                        "oracle_value": oracle.value,
                        "regret_pct_pot": 100 * (oracle.value - value) / POT,
                        "same_first_action": plan.choice == oracle.choice,
                        "unplanned_decisions": missing,
                    }
                )
    table = pd.DataFrame(rows)
    base = table[table["model"] == "population"].set_index(["player", "spot"])["value"]
    aggregate = []
    for label, group in table.groupby("model", sort=False):
        # Players are the independent units; spots are averaged within each.
        regret = group.groupby("player")["regret_pct_pot"].mean()
        values = group.set_index(["player", "spot"])["value"]
        gain = (100 * (values - base) / POT).groupby("player").mean()
        mean, half = _interval(regret.to_numpy())
        gained, gained_half = _interval(gain.to_numpy())
        aggregate.append(
            {
                "model": str(label),
                "regret_pct_pot": mean,
                "regret_half_width": half,
                "value_over_population_pct_pot": gained,
                "value_half_width": gained_half,
                "first_action_matches_oracle": float(group["same_first_action"].mean()),
                "unplanned_decisions": int(group["unplanned_decisions"].sum()),
            }
        )
    summary = pd.DataFrame(aggregate)
    specific = summary[summary["model"] != "population"]
    reference = summary[summary["model"] == "population"].iloc[0]
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=list(config.histories),
            y=specific["regret_pct_pot"].tolist(),
            error_y={"type": "data", "array": specific["regret_half_width"].tolist()},
            name="opponent-specific model",
            line={"color": COLORWAY[0]},
            mode="lines+markers",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=[min(config.histories), max(config.histories)],
            y=[float(reference["regret_pct_pot"])] * 2,
            error_y={"type": "data", "array": [float(reference["regret_half_width"])] * 2},
            name="population model",
            line={"color": COLORWAY[1], "dash": "dash"},
            mode="lines",
        )
    )
    figure.update_xaxes(type="log", title="hands observed of this opponent")
    figure.update_yaxes(title="EV lost to the true-model decision (% of pot)", rangemode="tozero")
    figure.update_layout(title="E3.1 Value of an opponent-specific model")
    return ExperimentOutput(
        "E3.1",
        config.seed,
        {**asdict(config), "pot": POT, "stack": STACK, "abstraction": asdict(TREE)},
        {"aggregate": summary.to_dict("records")},
        {"E3.1_value_of_information": figure},
        {"E3.1_by_spot": table, "E3.1_summary": summary},
    )

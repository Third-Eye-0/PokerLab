"""The likelihood model, the simulator and recovery of its parameters."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pokerlab.core.card import COMBOS, NUM_COMBOS, combo_index
from pokerlab.core.evaluator import evaluate
from pokerlab.core.game_state import GameState
from pokerlab.core.notation import parse_cards, parse_range
from pokerlab.decision.betting import Abstraction, TreeBuilder
from pokerlab.decision.game_tree import solve
from pokerlab.decision.policy import OpponentContext
from pokerlab.opponent.bots import ARCHETYPES, STYLES, BoardPool, sample_player, simulate_matches
from pokerlab.opponent.likelihood import (
    AGGRESS,
    CALL,
    CHECK,
    FOLD,
    LikelihoodPolicy,
    Mixture,
    Observations,
    StreetModel,
    action_matrix,
    fit_street,
    log_likelihood,
)
from pokerlab.opponent.records import HandRecord
from pokerlab.opponent.replay import Strengths, range_after, street_observations

unit = st.floats(0, 1)
position = st.floats(-0.5, 1.5)


@st.composite
def mixtures(draw: st.DrawFn) -> Mixture:
    low, high = sorted((draw(position), draw(position)))
    return Mixture(draw(unit), draw(unit), draw(st.floats(0.5, 80)), high, low)


@settings(max_examples=80, deadline=None, derandomize=True)
@given(mixtures(), mixtures(), position, st.floats(0.5, 80), st.booleans(), st.booleans())
def test_rows_are_probability_vectors(
    bet: Mixture, raising: Mixture, theta: float, kappa: float, facing: bool, allowed: bool
) -> None:
    model = StreetModel(bet, raising, theta, kappa)
    table = action_matrix(model, np.linspace(0, 1, 51), facing, allowed)
    assert np.min(table) >= -1e-12
    np.testing.assert_allclose(table.sum(axis=1), 1.0, atol=1e-12)
    impossible = [CHECK] if facing else [FOLD, CALL]
    assert np.all(table[:, impossible] == 0)
    if not allowed:
        assert np.all(table[:, AGGRESS] == 0)


def test_mixture_by_hand_and_constraint() -> None:
    mixture = Mixture(0.8, 0.2, 10.0, 0.6, 0.3)

    def sigma(x: float) -> float:
        return float(1 / (1 + np.exp(-x)))

    expected = 0.8 * sigma(10 * (0.9 - 0.6)) + 0.2 * (1 - sigma(10 * (0.9 - 0.3)))
    assert float(mixture.probability(0.9)) == pytest.approx(expected, abs=1e-12)
    with pytest.raises(ValueError, match="theta"):
        Mixture(0.5, 0.5, 10, 0.2, 0.8)


def test_policy_matches_the_action_matrix() -> None:
    model = ARCHETYPES["loose-aggressive"]
    policy = LikelihoodPolicy(model)
    board = parse_cards("Qs7s2d4c9h")
    state = GameState((0, 5), board, 100, 0, 200, 200)
    builder = TreeBuilder(state, parse_range("random"), policy, Abstraction(bet_sizes=(0.5, 1.0)))
    assert np.isfinite(solve(builder.build()).value)
    actions = builder.root_actions()
    matrix = policy.action_probabilities(
        OpponentContext(board, builder.probabilities, actions, 100, 0)
    )
    combo = combo_index(*parse_cards("AsKs"))
    table = action_matrix(model.postflop, policy.equity(board)[combo], False)
    assert matrix[combo, 0] == pytest.approx(table[0, CHECK])
    assert matrix[combo, 1:].sum() == pytest.approx(table[0, AGGRESS])
    assert np.ptp(matrix[combo, 1:]) == pytest.approx(0)


@pytest.fixture(scope="module")
def match() -> tuple[BoardPool, list[HandRecord]]:
    pool = BoardPool(11, 150)
    models = {i: ARCHETYPES[s] for i, s in enumerate(STYLES)}
    return pool, simulate_matches(models, range(4), 1500, pool, np.random.default_rng(5))


def test_simulated_hands_are_consistent(match: tuple[BoardPool, list[HandRecord]]) -> None:
    _, records = match
    assert len(records) == 6000
    for record in records[:2000]:
        cards = [*record.board, *record.hole[0], *record.hole[1]]
        assert len(set(cards)) == len(cards)
        assert sum(record.net) == pytest.approx(0, abs=1e-9)
        pot = 1.5
        invested = [0.5, 1.0]
        for action in record.actions:
            assert action.pot_before == pytest.approx(pot)
            pot += action.amount
            invested[action.seat] += action.amount
        assert max(invested) <= record.stack + 1e-9
        folded = any(a.action == "fold" for a in record.actions)
        assert record.shown == ((False, False) if folded else (True, True))
        assert abs(record.net[0]) <= min(invested) + 1e-9
        if not folded:
            assert len(record.board) == 5
            assert invested[0] == pytest.approx(invested[1])
            ranks = [evaluate((*h, *record.board)) for h in record.hole]
            assert np.sign(record.net[0]) == np.sign(ranks[0] - ranks[1])


def test_simulation_is_reproducible() -> None:
    pool = BoardPool(11, 20)
    models = {0: ARCHETYPES["tight-aggressive"], 1: ARCHETYPES["loose-passive"]}
    first = simulate_matches(models, [0], 50, pool, np.random.default_rng(3))
    assert first == simulate_matches(models, [0], 50, pool, np.random.default_rng(3))


@pytest.mark.parametrize("player", range(4))
@pytest.mark.parametrize("group", [0, 1])
def test_maximum_likelihood_recovers_every_bot(
    match: tuple[BoardPool, list[HandRecord]], player: int, group: int
) -> None:
    pool, records = match
    truth = ARCHETYPES[STYLES[player]].street(group)
    data = street_observations(pool, records, player)[group]
    fitted = fit_street(data)
    assert log_likelihood(fitted, data) >= log_likelihood(truth, data) - 1e-6
    for facing in (False, True):
        seen = data.equity[data.facing == facing]
        error = action_matrix(fitted, seen, facing) - action_matrix(truth, seen, facing)
        assert np.abs(error).mean() < 0.04


def test_prior_centre_dominates_without_data() -> None:
    empty = Observations(np.empty(0), np.empty(0, bool), np.empty(0, bool), np.empty(0, np.int64))
    centre = ARCHETYPES["tight-passive"].postflop
    assert fit_street(empty, centre=centre) == centre


def test_sampled_players_vary_around_their_style() -> None:
    rng = np.random.default_rng(1)
    base = ARCHETYPES["tight-aggressive"]
    assert sample_player("tight-aggressive", rng, 0.0) == base
    assert sample_player("tight-aggressive", rng) != base


def test_range_replay_matches_a_direct_calculation(
    match: tuple[BoardPool, list[HandRecord]],
) -> None:
    _, records = match
    record = next(r for r in records if r.shown[0] and len(r.actions) >= 6)
    strengths = Strengths()
    model = ARCHETYPES[STYLES[record.players[0]]]
    posterior = range_after(record, 0, model, strengths, record.hole[1])
    assert posterior.sum() == pytest.approx(1)
    blocked = [*record.board, *record.hole[1]]
    assert np.all(posterior[np.isin(COMBOS, blocked).any(axis=1)] == 0)
    # Directly: product of the likelihoods of every action, then card removal.
    product = np.ones(NUM_COMBOS)
    for a in (a for a in record.actions if a.seat == 0):
        table = action_matrix(
            model.street(a.street),
            strengths(record.board_at(a.street)),
            a.to_call > 0,
            a.raise_allowed,
        )
        code = {"fold": FOLD, "check": CHECK, "call": CALL}.get(a.action, AGGRESS)
        product *= table[:, code]
    product[np.isin(COMBOS, blocked).any(axis=1)] = 0
    np.testing.assert_allclose(posterior, product / product.sum(), rtol=1e-9, atol=1e-15)
    shown = street_observations(strengths, records[:500], shown_only=True)
    everything = street_observations(strengths, records[:500])
    assert 0 < len(shown[1]) < len(everything[1])

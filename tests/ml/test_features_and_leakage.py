"""Features by hand, the stored truth, and the absence of leakage."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from pokerlab.core.card import combo_index
from pokerlab.core.notation import parse_cards
from pokerlab.ml.dataset import Dataset, SimulationConfig, blocks, build, simulate, split_hands
from pokerlab.ml.features import (
    ALL_FEATURES,
    DEFAULT_PRIOR,
    STAT_FEATURES,
    board_texture,
    decision_table,
    state_rows,
)
from pokerlab.ml.hands import TableHand, chronological
from pokerlab.ml.models import BET_TASK, LOGISTIC, TASKS
from pokerlab.ml.parser import parse_hand
from pokerlab.ml.tuning import train
from pokerlab.opponent.bots import BoardPool
from pokerlab.opponent.replay import Strengths
from pokerlab.opponent.stats import STATS, count_stats

FIXTURES = Path(__file__).parent / "fixtures"
CONFIG = SimulationConfig(players=8, hands=1500, boards=25, seed=3)
POOL = BoardPool(CONFIG.seed, CONFIG.boards)
STRENGTHS = Strengths()


@pytest.fixture(scope="module")
def data() -> Dataset:
    return build(CONFIG, POOL, STRENGTHS)


def test_board_texture_by_hand() -> None:
    assert board_texture(()) == (0, 0, 0, 0, 0)
    assert board_texture(parse_cards("Ah7h2h")) == (0, 1, 0, 0, 12)
    assert board_texture(parse_cards("KsKd4s")) == (1, 0, 1, 0, 11)
    assert board_texture(parse_cards("As2d4c"))[3] == 1  # the ace plays low
    assert board_texture(parse_cards("9s8d5c"))[3] == 1
    assert board_texture(parse_cards("9s8d4c"))[3] == 0


def test_state_features_of_the_side_pot_hand() -> None:
    hands, ids = chronological([parse_hand((FIXTURES / "side_pot.txt").read_text())])
    assert len(ids) == 3
    rows = state_rows(hands[0])
    names = dict(zip(ALL_FEATURES, range(len(ALL_FEATURES)), strict=False))
    short = rows[5]  # Anna calls all in for less on the flop
    assert short[names["street"]] == 1
    assert short[names["button"]] == 1
    assert short[names["players_dealt"]] == 3
    assert short[names["log_pot"]] == pytest.approx(np.log(69))  # 138 chips, big blind 2
    # Facing 30 big blinds into a pot of 69 that already holds the bet and the call.
    assert short[names["bet_faced"]] == pytest.approx(30 / 39)
    assert short[names["pot_odds"]] == pytest.approx(30 / 99)
    assert short[names["stack_to_pot"]] == pytest.approx(22 / 69)
    assert short[names["raise_allowed"]] == 0


def test_features_never_contain_the_action_being_predicted() -> None:
    """Changing the size of the last action leaves every feature as it was."""
    hands, _ = chronological([parse_hand((FIXTURES / "uncalled.txt").read_text())])
    hand = hands[0]
    index = 3  # Dan bets the flop
    actions = list(hand.actions)
    actions[index] = replace(actions[index], amount=actions[index].amount * 5)
    changed = replace(hand, actions=tuple(actions))
    assert state_rows(changed)[: index + 1] == state_rows(hand)[: index + 1]


def test_statistics_use_earlier_hands_only(data: Dataset) -> None:
    hands = data.hands[:60]
    table = decision_table(hands, data.priors)
    columns = list(STAT_FEATURES[:-1])
    row = table[table["hand_id"] == 59].iloc[0]
    from pokerlab.opponent.records import HandRecord

    earlier: list[HandRecord] = list(data.population.records[:59])
    counts = count_stats(earlier, [int(row["player"])])[int(row["player"])]
    expected = [data.priors[s].posterior(*counts[s]).mean for s in STATS]
    assert row[columns].to_numpy(dtype=float) == pytest.approx(expected)


def perturbed(hands: tuple[TableHand, ...], first: int) -> tuple[TableHand, ...]:
    """Hands from ``first`` on, with the players swapped and everyone folding at once."""
    out = list(hands[:first])
    for hand in hands[first:]:
        action = replace(hand.actions[0], action="fold", amount=0.0)
        out.append(
            replace(
                hand, players=hand.players[::-1], actions=(action,), board=(), shown=(False, False)
            )
        )
    return tuple(out)


def test_no_leakage_into_features_or_fitted_models(data: Dataset) -> None:
    """With the prior held fixed (it is fitted on the training block as a whole), editing
    every later hand changes neither earlier features nor anything fitted on the training
    block."""
    first, _ = split_hands(CONFIG.hands)
    original = decision_table(data.hands, data.priors, STRENGTHS)
    altered = decision_table(perturbed(data.hands, first), data.priors, STRENGTHS)
    before = original[original["hand_id"] < first]
    after = altered[altered["hand_id"] < first]
    assert before.equals(after)
    one = train(before, BET_TASK, LOGISTIC, "with cards", 1)
    two = train(after, BET_TASK, LOGISTIC, "with cards", 1)
    final_one = one.search.best_estimator_.named_steps["model"]
    final_two = two.search.best_estimator_.named_steps["model"]
    np.testing.assert_array_equal(final_one.coef_, final_two.coef_)
    np.testing.assert_array_equal(
        one.search.cv_results_["mean_test_score"], two.search.cv_results_["mean_test_score"]
    )


def test_prior_is_fitted_on_the_training_block_only(data: Dataset) -> None:
    from pokerlab.ml.features import fit_priors

    first, _ = split_hands(CONFIG.hands)
    assert fit_priors(perturbed(data.hands, first)[:first]) == data.priors
    some = fit_priors(data.hands[:first], {0, 1, 2, 3})
    assert some != data.priors


def test_chronological_blocks(data: Dataset) -> None:
    masks = blocks(data.table, CONFIG.hands)
    total = sum(m.astype(int) for m in masks.values())
    assert np.all(total == 1)
    ids = data.table["hand_id"].to_numpy()
    assert ids[masks["train"]].max() < ids[masks["calibration"]].min()
    assert ids[masks["calibration"]].max() < ids[masks["test"]].min()
    assert split_hands(1000) == (600, 750)


def test_stored_truth_is_the_bots_own(data: Dataset) -> None:
    """The strengths used are the ones the bot played with; every action taken had
    positive probability; and the probabilities are calibrated against the actions."""
    for index in range(len(POOL)):
        deal = POOL.deal(index)
        for street, vector in enumerate(deal.strength):
            board = deal.board[: (0, 3, 4, 5)[street]]
            np.testing.assert_allclose(STRENGTHS(board), vector, rtol=0, atol=1e-12)
    table = data.table
    code = {
        "fold": "p_fold",
        "check": "p_check",
        "call": "p_call",
        "bet": "p_aggress",
        "raise": "p_aggress",
    }
    taken = np.array([table[code[a]].iloc[i] for i, a in enumerate(table["action"])])
    assert np.all(taken > 0)
    for task in TASKS:
        rows = table[task.rows(table)]
        truth = task.truth(rows)
        labels = task.labels(rows["action"].tolist())
        for i, name in enumerate(task.classes):
            difference = (labels == name).astype(float) - truth[:, i]
            error = np.sqrt(np.mean(truth[:, i] * (1 - truth[:, i])) / len(rows))
            assert abs(difference.mean()) < 4 * error
    record = data.population.records[0]
    first = table.iloc[0]
    hole = record.hole[record.actions[0].seat]
    assert first["equity"] == STRENGTHS(())[combo_index(*hole)]


def test_card_features_are_refused_for_partly_hidden_hands() -> None:
    hands, _ = chronological([parse_hand((FIXTURES / "uncalled.txt").read_text())])
    priors = dict.fromkeys(STATS, DEFAULT_PRIOR)
    with pytest.raises(ValueError, match="every player's cards"):
        decision_table(hands, priors, STRENGTHS)
    assert decision_table(hands, priors)["equity"].isna().all()


def test_showdown_statistic_on_heads_up_hands() -> None:
    """Heads-up simulated hands show both cards exactly when both reach the end, so the
    definition by who is left agrees with the cards shown."""
    from pokerlab.opponent.stats import hand_outcomes

    config = SimulationConfig(players=8, hands=2000, boards=25, seed=12)
    records = simulate(config, BoardPool(config.seed, config.boards)).records
    reached = 0
    for record in records:
        for seat in (0, 1):
            k, n = hand_outcomes(record, seat)["went_to_showdown"]
            if n:
                folded = any(a.seat == seat and a.action == "fold" for a in record.actions)
                assert k == int(record.shown[seat] and not folded)
                reached += k
    assert reached > 100

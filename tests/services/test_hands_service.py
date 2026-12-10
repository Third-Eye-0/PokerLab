"""Importing, browsing and reviewing hand histories."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from pokerlab.core.notation import format_cards
from pokerlab.ml.parser import parse_hand, parse_text
from pokerlab.ml.writer import write_hands
from pokerlab.opponent.bots import ARCHETYPES, STYLES, BoardPool, sample_player, simulate_matches
from pokerlab.opponent.replay import Strengths, range_after
from pokerlab.services import decision_service
from pokerlab.services import hands_service as hands

FIXTURES = Path(__file__).resolve().parents[1] / "ml" / "fixtures"


def fixtures() -> list[tuple[str, str]]:
    return [(p.name, p.read_text()) for p in sorted(FIXTURES.glob("*.txt"))]


def simulated(count: int = 30) -> str:
    rng = np.random.default_rng(3)
    models = {i: sample_player(STYLES[i % 4], rng) for i in range(4)}
    records = simulate_matches(models, list(models), count, BoardPool(3, 20), rng)
    return write_hands(records, {i: f"SimBot{i}" for i in models})


def test_import_is_idempotent_and_reports_errors(database: Path) -> None:
    first = hands.import_files(fixtures(), anonymise=False)
    assert (first.imported, first.duplicates, first.players, first.errors) == (3, 0, 8, ())
    broken = ("bad.txt", "PokerStars Hand #1: nonsense")
    second = hands.import_files([*fixtures()[:1], broken], anonymise=False)
    assert (second.imported, second.duplicates) == (0, 1)
    assert second.errors[0].startswith("bad.txt")


def test_names_are_hidden_by_default(database: Path) -> None:
    hands.import_files(fixtures())
    assert all(p.name.startswith("p_") for p in hands.players())


def test_list_detail_notes_players_and_results(database: Path) -> None:
    hands.import_files(fixtures(), anonymise=False)
    everything = hands.list_hands()
    assert [h.site_hand_id for h in everything] == ["1001", "1002", "1003"]
    assert [h.site_hand_id for h in hands.list_hands(hands.HandFilter(player="Anna"))] == ["1001"]
    assert len(hands.list_hands(hands.HandFilter(game_type="tournament"))) == 1
    assert len(hands.list_hands(hands.HandFilter(showdown_only=True))) == 2
    assert [h.site_hand_id for h in hands.list_hands(hands.HandFilter(minimum_pot=50))] == ["1001"]
    assert len(hands.list_hands(hands.HandFilter(limit=2))) == 2
    side = everything[0]
    assert side.pot == 91  # 182 chips, big blind 2
    detail = hands.get_hand(side.hand_id)
    assert [s.result for s in detail.seats] == [48.5, -17, -33]
    assert detail.board == ("Ah", "7h", "2s", "Kd", "3c")
    hands.add_note(side.hand_id, " check the river ")
    assert hands.get_hand(side.hand_id).notes == ("check the river",)
    with pytest.raises(ValueError, match="empty"):
        hands.add_note(side.hand_id, "  ")
    with pytest.raises(ValueError, match="no stored hand"):
        hands.get_hand(999)
    anna = next(p for p in hands.players() if p.name == "Anna")
    assert anna.hands == 1
    vpip = anna.stats[0]
    assert (vpip.name, vpip.successes, vpip.trials) == ("vpip", 1, 1)
    assert vpip.low < vpip.mean < vpip.high
    assert hands.results("Anna") == (48.5,)
    with pytest.raises(ValueError, match="no stored hands"):
        hands.results("Nobody")


def test_review_says_what_it_cannot_compute(database: Path) -> None:
    hands.import_files(fixtures(), anonymise=False)
    side, uncalled, _ = hands.list_hands()
    multiway = hands.review(side.hand_id, hands.ReviewSettings(player="Anna"))
    assert [d.not_computed.split(":")[0] for d in multiway.decisions] == [
        "preflop",
        "more than two players remain",
    ]
    hidden = hands.review(uncalled.hand_id, hands.ReviewSettings(player="Eve"))
    assert hidden.decisions[-1].not_computed == "the player's cards are unknown"
    assert hidden.total_loss == 0
    with pytest.raises(ValueError, match="not in the hand"):
        hands.review(side.hand_id, hands.ReviewSettings(player="Eve"))
    with pytest.raises(ValueError, match="player type"):
        hands.ReviewSettings(opponent_type="x")


def test_default_player_is_the_one_dealt(database: Path) -> None:
    hands.import_files(fixtures(), anonymise=False)
    side, uncalled, _ = hands.list_hands()
    assert hands.review(side.hand_id).player == "Clara"
    with pytest.raises(ValueError, match="name a player"):
        hands.review(uncalled.hand_id)


@pytest.mark.parametrize(
    ("seq", "hero", "expected"),
    [
        # Dan faces Eve's check-raise: 93 behind against 65, 8 to call.
        (5, "Dan", (22, 8, 73, 65)),
        # Eve faces Dan's bet of 4: 77 behind against 93.
        (4, "Eve", (10, 4, 77, 73)),
        # Eve first to act on the flop: 77 against 97.
        (2, "Eve", (6, 0, 77, 77)),
    ],
)
def test_stakes_by_hand(seq: int, hero: str, expected: tuple[float, ...]) -> None:
    parsed = parse_hand((FIXTURES / "uncalled.txt").read_text(), anonymise=False)
    index = [p.name for p in parsed.players].index(hero)
    assert parsed.actions[seq].player == index
    money = hands._stakes(parsed, seq, index, 1 - index)
    assert (money.pot, money.to_call, money.hero, money.villain) == expected


def test_raising_all_in_is_offered_to_the_deeper_player(database: Path) -> None:
    """Eve faces a bet with a shorter stack than Dan; Dan then faces her raise holding more
    than she does, and can still raise her all in."""
    text = (FIXTURES / "uncalled.txt").read_text()
    text = text.replace("Dealt to Dan", "Dealt to Dan").replace(
        "*** HOLE CARDS ***", "*** HOLE CARDS ***\nDealt to Dan [As Ks]"
    )
    hands.import_files([("u.txt", text)], anonymise=False)
    (only,) = hands.list_hands()
    facing = hands.review(only.hand_id).decisions[-1]
    assert facing.action == "fold"
    amounts = {a.action: a.amount for a in facing.alternatives}
    assert {"fold", "call", "raise all-in"} <= set(amounts)
    # 93 behind against 65 with 8 to call: 73 can go in, not 65.
    assert amounts["raise all-in"] == 73
    assert amounts["call"] == 8


def test_review_against_the_engine_and_the_range_update(database: Path) -> None:
    """For decisions without and with a bet to face: the opponent's range equals the
    Module 2 update of the simulated record, and the EVs equal a direct analysis."""
    rng = np.random.default_rng(3)
    models = {i: sample_player(STYLES[i % 4], rng) for i in range(4)}
    records = simulate_matches(models, list(models), 40, BoardPool(3, 20), rng)
    text = write_hands(records, {i: f"SimBot{i}" for i in models})
    hands.import_files([("sim.txt", text)], anonymise=False)
    parsed = parse_text(text, anonymise=False).hands
    summaries = {s.site_hand_id: s for s in hands.list_hands(hands.HandFilter(limit=1000))}
    checked: set[bool] = set()
    for record, hand in zip(records, parsed, strict=True):
        for index, action in enumerate(hand.actions):
            facing = action.to_call > 0
            same = all(
                a.raise_allowed == b.raise_allowed
                for a, b in zip(record.actions[:index], hand.actions, strict=False)
            )
            if action.street != 3 or action.player != 0 or facing in checked or not same:
                continue
            checked.add(facing)
            cards = record.hole[0]
            truncated = replace(
                record, actions=record.actions[:index], board=record.board_at(action.street)
            )
            expected = range_after(truncated, 1, ARCHETYPES["tight-aggressive"], Strengths(), cards)
            found = hands._opponent_range(hand, index, 1, cards, "tight-aggressive")
            np.testing.assert_allclose(found, expected, atol=1e-6)
            reviewed = hands.review(summaries[hand.site_hand_id].hand_id)
            decision = next(d for d in reviewed.decisions if d.seq == index)
            assert decision.ev_loss is not None, decision.not_computed
            assert sum(a.taken for a in decision.alternatives) == 1
            taken = next(a.ev for a in decision.alternatives if a.taken)
            assert decision.ev_loss == pytest.approx(decision.alternatives[0].ev - taken)
            assert decision.flagged == (decision.ev_loss > 1.0)
            money = hands._stakes(hand, index, 0, 1)
            bets: tuple[float, ...] = (0.5, 1.0)
            raises: tuple[float, ...] = (1.0,)
            if action.action == "bet" and not action.all_in:
                bets = (action.amount / money.pot, 0.5, 1.0)
            if action.action == "raise" and not action.all_in:
                share = (action.amount - money.to_call) / (money.pot + money.to_call)
                raises = (share, 1.0)
            direct = decision_service.analyze(
                decision_service.DecisionRequest(
                    hand=format_cards(cards).replace(" ", ""),
                    villain_range="22+",
                    villain_weights=tuple(float(w) for w in expected),
                    board=format_cards(record.board).replace(" ", ""),
                    pot=money.pot,
                    to_call=money.to_call,
                    stack=money.hero,
                    villain_stack=money.villain,
                    hero_in_position=True,
                    bet_sizes=bets,
                    raise_sizes=raises,
                    with_sensitivities=False,
                )
            )
            engine = {a.action: a.ev for a in direct.actions}
            for alternative in decision.alternatives:
                assert alternative.ev == pytest.approx(engine[alternative.action], abs=1e-4)
        if checked == {False, True}:
            break
    assert checked == {False, True}

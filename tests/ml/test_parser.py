"""The parser against hand-written histories with hand-computed amounts."""

from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from pokerlab.core.notation import parse_cards
from pokerlab.ml.hands import TableHand, chronological
from pokerlab.ml.parser import ParseError, parse_hand, parse_text, positions, pseudonym
from pokerlab.ml.writer import write_hands
from pokerlab.opponent.bots import STYLES, BoardPool, sample_player, simulate_matches
from pokerlab.opponent.records import ActionRecord
from pokerlab.opponent.stats import STATS, hand_outcomes

FIXTURES = Path(__file__).parent / "fixtures"


def read(name: str) -> str:
    return (FIXTURES / f"{name}.txt").read_text()


def test_side_pot_all_in_for_less_and_rake() -> None:
    hand = parse_hand(read("side_pot"), anonymise=False)
    assert hand.site_hand_id == "1001"
    assert hand.played_at == datetime(2024, 1, 5, 12)
    assert (hand.small_blind, hand.big_blind, hand.game_type) == (1, 2, "cash")
    assert [p.name for p in hand.players] == ["Anna", "Boris Q: Public", "Clara"]
    assert [p.position for p in hand.players] == ["BTN", "SB", "BB"]
    # Anna: 147 - 50; Boris: 32 - 66; Clara: -66; together minus the rake of 3.
    assert [p.net_result for p in hand.players] == [97, -34, -66]
    assert (hand.total_pot, hand.rake) == (182, 3)
    raise_, call, big = hand.actions[:3]
    assert (raise_.action, raise_.amount, raise_.to_call, raise_.pot_before) == ("raise", 6, 2, 3)
    assert (call.amount, call.to_call, call.pot_before) == (5, 5, 9)
    assert (big.amount, big.to_call) == (4, 4)
    short = hand.actions[5]
    assert (short.action, short.amount, short.to_call, short.all_in) == ("call", 44, 60, True)
    assert not short.raise_allowed
    assert short.pot_before == 138
    assert hand.board == parse_cards("Ah7h2sKd3c")
    assert hand.players[2].hole_cards == parse_cards("7c7d")
    assert [p.shown for p in hand.players] == [True, True, False]
    assert [p.dealt for p in hand.players] == [False, False, True]


def test_uncalled_bet_and_raise_to() -> None:
    hand = parse_hand(read("uncalled"), anonymise=False)
    assert [p.name for p in hand.players] == ["Dan", "Eve"]
    assert [p.position for p in hand.players] == ["BTN", "BB"]
    assert [p.net_result for p in hand.players] == [-7, 7]
    check_raise = hand.actions[4]
    assert (check_raise.action, check_raise.amount, check_raise.to_call) == ("raise", 12, 4)
    assert [p.hole_cards for p in hand.players] == [None, None]
    assert hand.total_pot == 14


def test_antes_commas_and_split_pot() -> None:
    hand = parse_hand(read("tournament_split"), anonymise=False)
    assert (hand.game_type, hand.big_blind, hand.button_seat) == ("tournament", 1000, 9)
    assert [p.name for p in hand.players] == ["Hal", "Fay", "Gus"]
    assert [p.net_result for p in hand.players] == [550, 550, -1100]
    assert [p.posted for p in hand.players] == [100, 600, 1100]
    shove = hand.actions[0]
    # Antes do not count towards the bet; the pot holds 3 antes and both blinds.
    assert (shove.amount, shove.to_call, shove.pot_before, shove.all_in) == (8900, 1000, 1800, True)
    assert hand.actions[1].amount == 8400


def test_names_are_pseudonymised_by_default() -> None:
    hand = parse_hand(read("uncalled"))
    assert hand.players[0].name == pseudonym("Dan")
    assert "Dan" not in str(hand.players)
    assert pseudonym("Dan", "a") != pseudonym("Dan", "b")


def test_a_file_of_hands_and_reported_errors() -> None:
    broken = read("uncalled").replace("Total pot $14", "Total pot $15").replace("#1002", "#9")
    result = parse_text("\n\n\n".join([read("side_pot"), broken, read("uncalled")]), "x.txt")
    assert [h.site_hand_id for h in result.hands] == ["1001", "1002"]
    assert result.hands[0].source_file == "x.txt"
    assert len(result.errors) == 1
    assert "total" in result.errors[0]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (("Eve collected $14", "Eve collected $13"), "rake"),
        (("Eve: checks", "Eve: dances"), "unknown line"),
        (("Eve: checks", "something odd"), "unknown line"),
        (("Hold'em No Limit", "Omaha Pot Limit"), "Hold'em"),
        (("PokerStars Hand", "OtherSite Hand"), "header"),
        (("Dan: bets $4", "Dan: bets $400"), "stack"),
        (("*** FLOP ***", "*** FIRST FLOP ***"), "section"),
    ],
)
def test_inconsistent_hands_raise(change: tuple[str, str], message: str) -> None:
    with pytest.raises(ParseError, match=message):
        parse_hand(read("uncalled").replace(*change))


def test_position_names() -> None:
    assert positions(2) == ("BTN", "BB")
    assert positions(3) == ("BTN", "SB", "BB")
    assert positions(4) == ("BTN", "SB", "BB", "CO")
    assert positions(6) == ("BTN", "SB", "BB", "UTG", "HJ", "CO")
    assert positions(9) == ("BTN", "SB", "BB", "UTG", "UTG+1", "UTG+2", "LJ", "HJ", "CO")


def test_writer_round_trip() -> None:
    """Consistency of the writer and the parser (not a substitute for the fixtures)."""
    rng = np.random.default_rng(5)
    models = {i: sample_player(STYLES[i % 4], rng) for i in range(4)}
    records = simulate_matches(models, list(models), 150, BoardPool(5, 30), rng)
    names = {i: f"SimBot{i}" for i in models}
    result = parse_text(write_hands(records, names), anonymise=False)
    assert not result.errors, result.errors[:3]
    assert len(result.hands) == len(records)
    for record, hand in zip(records, result.hands, strict=True):
        assert [p.name for p in hand.players] == [names[p] for p in record.players]
        assert [a.action for a in hand.actions] == [a.action for a in record.actions]
        # The simulator also caps the number of raises, which no history can express.
        pairs = zip(record.actions, hand.actions, strict=True)
        assert all(b.raise_allowed for a, b in pairs if a.raise_allowed)
        assert [a.amount for a in hand.actions] == pytest.approx(
            [a.amount for a in record.actions], abs=0.05
        )
        assert hand.board == record.board
        assert [p.net_result for p in hand.players] == pytest.approx(list(record.net), abs=0.05)


def outcomes(name: str) -> dict[str, dict[str, tuple[int, int]]]:
    hand = parse_hand(read(name), anonymise=False)
    table = chronological([hand])[0][0]
    return {p.name: hand_outcomes(table, seat) for seat, p in enumerate(hand.players)}


def stats_of(*pairs: tuple[int, int]) -> dict[str, tuple[int, int]]:
    return dict(zip(STATS, pairs, strict=True))


def test_statistics_of_multiway_hands_by_hand() -> None:
    """Order: VPIP, PFR, 3-bet, fold to c-bet, went to showdown, aggression."""
    side = outcomes("side_pot")
    assert side["Anna"] == stats_of((1, 1), (1, 1), (0, 0), (0, 0), (1, 1), (0, 1))
    # Boris leads into the raiser: not a continuation bet.
    assert side["Boris Q: Public"] == stats_of((1, 1), (0, 1), (0, 1), (0, 0), (1, 1), (1, 1))
    # Clara mucks at showdown but went there.
    assert side["Clara"] == stats_of((1, 1), (0, 1), (0, 1), (0, 0), (1, 1), (0, 1))
    split = outcomes("tournament_split")
    assert split["Hal"] == stats_of((1, 1), (1, 1), (0, 0), (0, 0), (1, 1), (0, 0))
    assert split["Fay"] == stats_of((1, 1), (0, 1), (0, 1), (0, 0), (1, 1), (0, 0))
    assert split["Gus"] == stats_of((0, 1), (0, 1), (0, 1), (0, 0), (0, 0), (0, 0))
    uncalled = outcomes("uncalled")
    assert uncalled["Eve"] == stats_of((1, 1), (0, 1), (0, 1), (0, 1), (0, 1), (1, 1))
    assert uncalled["Dan"] == stats_of((1, 1), (1, 1), (0, 0), (0, 0), (0, 1), (1, 1))


def test_a_raised_continuation_bet_is_no_longer_faced() -> None:
    def act(seq: int, street: int, seat: int, action: str) -> ActionRecord:
        return ActionRecord(seq, street, seat, action, 1.0, 3.0, 1.0, True)

    steps = [
        (0, 0, "raise"), (0, 1, "call"), (0, 2, "call"),
        (1, 1, "check"), (1, 2, "check"), (1, 0, "bet"),
        (1, 1, "raise"), (1, 2, "fold"), (1, 0, "call"),
    ]  # fmt: skip
    actions = tuple(act(i, *s) for i, s in enumerate(steps))
    hand = TableHand(
        0, (0, 1, 2), (100, 100, 100), (0, 0.5, 1), actions, (0, 1, 2, 3, 4),
        (None, None, None), (False, False, False),
    )  # fmt: skip
    assert hand_outcomes(hand, 1)["fold_to_cbet"] == (0, 1)
    assert hand_outcomes(hand, 2)["fold_to_cbet"] == (0, 0)
    assert hand_outcomes(hand, 0)["went_to_showdown"] == (1, 1)

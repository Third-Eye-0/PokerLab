"""What is stored can be read back exactly."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from pokerlab.db.models import Player, PlayerStat
from pokerlab.db.repositories import refresh_player_stats, store_hands, stored_hands
from pokerlab.db.session import session
from pokerlab.ml.features import DEFAULT_PRIOR, decision_table
from pokerlab.ml.hands import chronological
from pokerlab.ml.parser import ParsedHand, parse_text
from pokerlab.ml.writer import write_hands
from pokerlab.opponent.bots import STYLES, BoardPool, sample_player, simulate_matches
from pokerlab.opponent.stats import STATS, hand_outcomes

FIXTURES = Path(__file__).resolve().parents[1] / "ml" / "fixtures"


def hands() -> list[ParsedHand]:
    rng = np.random.default_rng(6)
    models = {i: sample_player(STYLES[i % 4], rng) for i in range(4)}
    records = simulate_matches(models, list(models), 60, BoardPool(6, 10), rng)
    text = write_hands(records, {i: f"SimBot{i}" for i in models}, first=5000)
    found = list(parse_text(text, "sim.txt").hands)
    for path in sorted(FIXTURES.glob("*.txt")):
        found += parse_text(path.read_text(), path.name).hands
    return found


def test_round_trip(database: Path) -> None:
    original = hands()
    with session() as db:
        assert store_hands(db, original) == (len(original), 0)
    with session() as db:
        assert store_hands(db, original[:7]) == (0, 7)
        stored = stored_hands(db)
    ordered = sorted(original, key=lambda h: (h.played_at, h.site_hand_id))
    assert list(stored.parsed) == ordered
    expected, names = chronological(original)
    assert list(stored.table) == expected
    assert stored.names == names
    priors = dict.fromkeys(STATS, DEFAULT_PRIOR)
    pd.testing.assert_frame_equal(
        decision_table(stored.table, priors), decision_table(expected, priors), check_exact=True
    )
    assert database.exists()


def test_player_statistics(database: Path) -> None:
    original = hands()
    with session() as db:
        store_hands(db, original)
        count = refresh_player_stats(db)
        refresh_player_stats(db)  # updating in place adds no rows
        rows = list(db.scalars(select(PlayerStat)))
        players = {p.id: p.name for p in db.scalars(select(Player))}
    assert count == len(players)
    assert len(rows) == count * len(STATS)
    table, names = chronological(original)
    expected = {(n, s): [0, 0] for n in names for s in STATS}
    inverse = {v: k for k, v in names.items()}
    for hand in table:
        for seat, player in enumerate(hand.players):
            for stat, (k, n) in hand_outcomes(hand, seat).items():
                expected[inverse[player], stat][0] += k
                expected[inverse[player], stat][1] += n
    for row in rows:
        k, n = expected[players[row.player_id], row.stat_name]
        assert (row.successes, row.trials) == (k, n)
        # A conjugate update: the posterior holds the prior plus these counts.
        assert row.alpha > k
        assert row.beta > n - k


def add_twice() -> None:
    with session() as db:
        db.add(Player(name="a", site="x"))
        db.add(Player(name="a", site="x"))


def test_a_failed_transaction_leaves_nothing(database: Path) -> None:
    with pytest.raises(IntegrityError):
        add_twice()
    with session() as db:
        assert db.scalar(select(Player)) is None

"""PHH conversion, checked against hand-written hands and, when downloaded, against the
finishing stacks of every Pluribus hand."""

import tomllib
from pathlib import Path

import pytest

from pokerlab.core.notation import parse_cards
from pokerlab.ml import phh, real
from pokerlab.ml.parser import parse_text

FIXTURES = Path(__file__).parent / "fixtures" / "phh"
PLURIBUS = Path(__file__).resolve().parents[2] / "data" / "raw" / "phh" / "data" / "pluribus"


def test_hand_written_hands() -> None:
    paths = sorted(FIXTURES.rglob("*.phh"))
    assert [p.parent.name for p in phh.ordered(paths)] == ["2", "10"]
    text, errors = phh.convert(paths)
    assert errors == []
    assert "Cid: raises 20 to 30" in text
    assert "Ann: raises 970 to 1000 and is all-in" in text
    assert "Cid: calls 470 and is all-in" in text
    assert "Uncalled bet (500) returned to Ann" in text
    parsed = parse_text(text, anonymise=False)
    assert parsed.errors == ()
    showdown, folded = parsed.hands
    assert showdown.played_at < folded.played_at
    nets = {p.name: p.net_result for p in showdown.players}
    assert nets == {"Ann": 510, "Bob": -10, "Cid": -500}
    assert showdown.board == parse_cards("2c3d4h7s9c")
    assert {p.name: p.position for p in showdown.players} == {
        "Cid": "BTN",
        "Ann": "SB",
        "Bob": "BB",
    }
    assert {p.name for p in showdown.players if p.shown} == {"Ann", "Cid"}
    # The mucked hand stays unknown; hole cards dealt in PHH are not public.
    assert all(p.hole_cards is None for p in folded.players)
    assert {p.name: p.net_result for p in folded.players} == {"Ann": -5, "Bob": -25, "Cid": 30}
    assert [(a.action, a.amount) for a in folded.actions] == [
        ("raise", 25),
        ("fold", 0),
        ("call", 15),
        ("check", 0),
        ("bet", 30),
    ]


def test_unsupported_and_inconsistent_hands_are_reported(tmp_path: Path) -> None:
    source = (FIXTURES / "2" / "0.phh").read_text()
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "0.phh").write_text(source.replace("'NT'", "'FT'"))
    (tmp_path / "a" / "1.phh").write_text(source.replace("[1510, 990, 0]", "[1500, 990, 0]"))
    text, errors = phh.convert(sorted(tmp_path.rglob("*.phh")))
    assert text == ""
    assert len(errors) == 2
    assert "no-limit" in errors[0]
    assert "finishing stacks" in errors[1]


@pytest.mark.skipif(not PLURIBUS.is_dir(), reason="Pluribus hands not downloaded (make data)")
def test_every_pluribus_hand_matches_its_finishing_stacks() -> None:
    paths = phh.ordered(sorted(PLURIBUS.rglob("*.phh")))
    assert len(paths) == 10_000
    text, errors = phh.convert(paths)
    assert errors == []
    parsed = parse_text(text, anonymise=False)
    assert parsed.errors == ()
    for path, hand in zip(paths, parsed.hands, strict=True):
        record = tomllib.loads(path.read_text())
        expected = {
            n: f - s
            for n, s, f in zip(
                record["players"],
                record["starting_stacks"],
                record["finishing_stacks"],
                strict=True,
            )
        }
        assert {p.name: p.net_result for p in hand.players} == expected, path
        moves = [a for a in record["actions"] if a.split()[0] != "d" and a.split()[1] != "sm"]
        assert len(hand.actions) == len(moves), path
    assert len(real.load(paths).hands) == 10_000

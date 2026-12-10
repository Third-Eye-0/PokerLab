"""Services added for the app: cards, ranges, studies, scenarios, glossary and samples."""

import math
from pathlib import Path

import numpy as np
import pytest
from scipy.special import ndtr

from pokerlab.core.notation import parse_cards, parse_range
from pokerlab.opponent.ranges import CELL
from pokerlab.probability.enumeration import enumerate_equity
from pokerlab.services import bankroll_service as bank
from pokerlab.services import cards_service as cards
from pokerlab.services import equity_service as equity
from pokerlab.services import hands_service as hands
from pokerlab.services import ml_service as ml
from pokerlab.services import opponent_service as opponents
from pokerlab.services import range_service as ranges
from pokerlab.services import reference_service as reference
from pokerlab.services import scenario_service as scenarios
from pokerlab.services import solver_service as solver

ROOT = Path(__file__).resolve().parents[2]


def test_cards() -> None:
    deck = cards.deck()
    assert len(set(deck)) == 52
    assert deck[0] == "As"
    assert cards.split("as Td") == ("As", "Td")
    with pytest.raises(ValueError, match="duplicate"):
        cards.split("AsAs")


def test_grid_counts_and_card_removal() -> None:
    shown = ranges.grid("AA, AKs:0.5", dead="As")
    assert shown.blocked[0][0] == 0.5  # three of the six pairs of aces use the ace of spades
    assert shown.weight[0][0] == 1.0
    assert shown.weight[0][1] == 0.5
    assert shown.combos == pytest.approx(3 + 0.5 * 3)
    assert shown.removed == pytest.approx(3 + 0.5)
    assert shown.share == pytest.approx(shown.combos / math.comb(51, 2))


def test_toggling_cells_round_trips() -> None:
    text = ranges.toggle_cell("", 0, 1)
    assert text == "AKs"
    text = ranges.toggle_cell(text, 1, 1, 0.25)
    assert text == "AKs, KK:0.25"
    assert ranges.toggle_cell(text, 0, 1) == "KK:0.25"
    mixed = "AsKs, QQ"
    again = ranges.toggle_cell(ranges.toggle_cell(mixed, 12, 12), 12, 12)
    np.testing.assert_allclose(parse_range(again), parse_range(mixed))
    with pytest.raises(ValueError, match="cell"):
        ranges.toggle_cell("", 13, 0)


def test_top_percent() -> None:
    everything = ranges.grid(ranges.top_percent(100))
    assert everything.share == pytest.approx(1)
    strongest = ranges.grid(ranges.top_percent(3))
    assert strongest.weight[0][0] == pytest.approx(1)
    assert strongest.share == pytest.approx(0.03, abs=1e-9)


def test_range_against_range_matches_enumeration() -> None:
    board = "Ks 8h 3d 2c"
    found = ranges.versus("AA, KQs, 76s", "QQ+, AKs", board)
    direct = enumerate_equity(
        [parse_range("AA, KQs, 76s"), parse_range("QQ+, AKs")], parse_cards(board)
    )
    assert found.exact
    assert found.se == 0
    assert found.equity == pytest.approx(float(direct.equity[0]), abs=1e-12)
    assert sum(found.weights) == pytest.approx(1)


def test_range_against_range_by_sampling_before_the_flop() -> None:
    found = ranges.versus("QQ", "KK, AKs, 72o, 98s, 55, A5o, JTs, 22+", samples=2000, seed=3)
    truth = enumerate_equity(
        [parse_range("QQ"), parse_range("KK, AKs, 72o, 98s, 55, A5o, JTs, 22+")]
    )
    assert not found.exact
    assert 0 < found.se < 0.5 / math.sqrt(2000)
    assert found.equity == pytest.approx(float(truth.equity[0]), abs=4 * found.se)


SPOT = equity.EquityRequest(hand="AsKs", ranges=("QhQd",), board="Js Ts 2h")


def test_convergence_ends_near_the_exact_value() -> None:
    exact = equity.equity(SPOT).players[0]
    seen: list[equity.ConvergencePoint] = []
    points = equity.convergence(SPOT, 40_000, 5, 20, seen.append)
    assert points == seen
    assert [p.samples for p in points][-1] == 40_000
    last = points[-1]
    assert abs(last.estimate - exact.equity) < 4 * last.se
    variance = exact.win + 0.25 * exact.tie - exact.equity**2
    assert last.se == pytest.approx(math.sqrt(variance / 40_000), rel=0.02)


def test_rmse_matches_the_exact_standard_deviation() -> None:
    exact = equity.equity(SPOT).players[0]
    variance = exact.win + 0.25 * exact.tie - exact.equity**2
    rows = equity.rmse_study(SPOT, ("plain",), (1_000, 16_000), 200, 11)
    for row in rows:
        assert row.rmse == pytest.approx(math.sqrt(variance / row.samples), rel=0.2)


def test_coverage_study() -> None:
    rows = equity.coverage_study(SPOT, (2_000,), 400, 13)
    assert {r.kind for r in rows} == {"Wald", "Wilson"}
    for row in rows:
        assert row.band.low <= 0.95 <= row.band.high


def test_studies_refuse_large_requests() -> None:
    with pytest.raises(ValueError, match="more than"):
        equity.rmse_study(SPOT, ("plain",), (5_000_000,), 100)
    preflop = equity.EquityRequest(hand="AsKs", ranges=("random", "random"), budget=10)
    with pytest.raises(ValueError, match="exactly"):
        equity.coverage_study(preflop, (1_000,), 10)


def test_ruin_before_a_target_simulated_beside_the_formula() -> None:
    source = bank.WinRateInput(10.0, 100.0)
    report = bank.ruin_report(source, 1000.0, target=2000.0, paths=4000, seed=2)
    assert report.with_target is not None
    assert report.with_target_simulated is not None
    assert report.with_target_se is not None
    # The walk overshoots the barriers, which moves the probability by well under 0.005.
    assert (
        abs(report.with_target_simulated - report.with_target) < 4 * report.with_target_se + 0.005
    )


def test_stake_bands() -> None:
    sure = bank.stake_bands(10**12, periods=20, draws=20)
    plain = bank.stake_policy(periods=20)
    assert sure.central == plain.optimal
    assert sure.low == sure.central == sure.high
    unsure = bank.stake_bands(50_000, periods=20, draws=100)
    assert unsure.central == sure.central
    assert all(a <= b for a, b in zip(unsure.low, unsure.high, strict=True))
    assert unsure.low != unsure.high
    np.testing.assert_allclose(np.sum(unsure.probability, axis=0), 1)
    _, low, quoted, high = unsure.win_rates[0]
    assert quoted - low == pytest.approx(high - quoted)
    with pytest.raises(ValueError, match="hands"):
        bank.stake_bands(0)


def test_chance_of_sitting_out_against_the_posterior() -> None:
    """One stake, 5 bb/100 over 10,000 hands (posterior SD 10 bb/100). A losing stake is
    never optimal, and at 4,000 total wealth a log-utility player also declines a winner
    below about sigma^2 bb / (2 wealth) = 0.6 bb/100."""
    only = (bank.StakeInput("NL50", 0.5, 5.0, 100.0),)
    found = bank.stake_bands(10_000, only, periods=1, draws=2000, bankroll=3000.0)
    at = int(np.argmin(np.abs(np.array(found.bankrolls) - 3000)))
    slack = 4 * math.sqrt(0.25 / 2000)
    assert ndtr(-0.5) - slack < found.probability[0][at] < ndtr(-0.5 + 0.125) + slack


def test_best_responses_agree_with_exploitability(database: Path) -> None:
    result = solver.run("kuhn", "CFR+", 200)
    assert [r.player for r in result.best_responses] == [0, 1]
    assert all(r.gain >= -1e-12 for r in result.best_responses)
    gap = 0.5 * sum(r.gain for r in result.best_responses)
    assert 1000 * gap == pytest.approx(result.curve[-1].exploitability, abs=1e-9)
    assert solver.load_run(result.run_id).best_responses == result.best_responses


def test_beta_density() -> None:
    points = opponents.beta_density(30, 70, 2001)
    x, y = np.array(points).T
    assert float(np.trapezoid(y, x)) == pytest.approx(1, abs=1e-5)
    assert float(np.trapezoid(x * y, x)) == pytest.approx(0.3, abs=1e-5)
    assert x[np.argmax(y)] == pytest.approx(29 / 98, abs=1e-3)


def test_learning_curve_ends_at_the_trained_model(database: Path) -> None:
    config = ml.TrainConfig(players=6, hands=1500, models=(ml.MODEL_NAMES[-1],))
    points = ml.learning_curves(config, 4, (0.3, 1.0))
    assert [p.training_hands for p in points] == [270, 900]
    full = ml.train(config, 4)
    raw = next(
        r for r in full.metrics if r["model"] == ml.MODEL_NAMES[-1] and r["variant"] == "raw"
    )
    assert points[-1].log_loss == pytest.approx(raw["log_loss"], abs=1e-12)
    assert points[0].true_log_loss == pytest.approx(points[-1].true_log_loss)


def test_scenarios_and_activity(database: Path) -> None:
    saved = scenarios.save("flush draw", "hand", {"hand": "AsKs", "seed": "7"})
    scenarios.save("flush draw", "hand", {"hand": "AhKh"})
    scenarios.save("river", "whatif", {"pot": "100"})
    assert [s.name for s in scenarios.list_scenarios()] == ["river", "flush draw"]
    assert scenarios.load("flush draw").values == {"hand": "AhKh"}
    assert [s.name for s in scenarios.list_scenarios("hand")] == ["flush draw"]
    solver.run("kuhn", "CFR+", 5)
    activity = scenarios.recent_activity()
    assert activity.counts["Saved scenarios"] == 2
    assert activity.counts["Solver runs"] == 1
    assert activity.latest[0][0] == "solver"
    scenarios.delete("river")
    with pytest.raises(ValueError, match="no scenario"):
        scenarios.load("river")
    with pytest.raises(ValueError, match="no scenario"):
        scenarios.delete("river")
    with pytest.raises(ValueError, match="name"):
        scenarios.save(" ", "hand", {})
    assert saved.page == "hand"


def test_glossary() -> None:
    assert len({entry.term for entry in reference.ENTRIES}) == len(reference.ENTRIES)
    assert reference.search("kelly")[0].term == "Kelly fraction"
    assert all(e.topic == "Bankroll" for e in reference.search(topic="Bankroll"))
    assert reference.search("no such words") == ()
    assert "Game theory" in reference.topics()


def test_bundled_sample_is_the_generated_one(database: Path) -> None:
    name, text = hands.sample_history()
    assert (ROOT / "data" / "sample_hands" / name).read_text() == text
    assert "PokerLab Simulation" in text
    result = hands.import_files([(name, text)])
    assert result.imported == 60
    assert not result.errors


def test_an_updated_range_survives_its_notation() -> None:
    """The posterior is passed on as range notation."""
    steps = (ranges.RangeAction("raise"), ranges.RangeAction("bet", "Qs7s2d"))
    view = ranges.update_range("BTN", steps, dead="AhKd")[-1]
    weights = parse_range(view.expression)
    assert float(np.max(weights)) == 1.0
    totals = np.bincount(CELL, weights / weights.sum(), 169).reshape(13, 13)
    np.testing.assert_allclose(totals, view.probability, rtol=0, atol=1e-9)
    assert int((weights > 0).sum()) == view.live_combos


def test_tiny_weights_round_trip() -> None:
    """Weights below 1e-4 are written in exponent form, which the parser reads."""
    text = ranges.toggle_cell("AA", 0, 1, 1.2e-05)
    assert "e-05" in text
    assert float(parse_range(text).sum()) == pytest.approx(6 + 4 * 1.2e-05, rel=1e-12)

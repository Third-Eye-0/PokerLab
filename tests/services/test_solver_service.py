"""Unit tests for the solver service."""

import pytest

from pokerlab.services import solver_service as service


@pytest.mark.parametrize("variant", service.VARIANTS)
def test_every_variant_runs_on_kuhn(variant: str) -> None:
    result = service.run("kuhn", variant, 400, 1)
    assert result.iterations == 400
    assert not result.stopped
    assert result.curve[-1].exploitability < result.curve[0].exploitability
    assert len(result.strategy) == 12
    assert result.lp is not None
    assert result.lp.consistent
    assert service.strategy(result.run_id) == result.strategy


def test_progress_can_stop_a_run() -> None:
    seen: list[int] = []

    def stop_after_five(point: service.Checkpoint, total: int) -> bool:
        seen.append(point.iteration)
        assert total == 10_000
        return len(seen) < 5

    result = service.run("leduc", "CFR+", 10_000, progress=stop_after_five)
    assert result.stopped
    assert result.iterations == seen[-1] < 10_000
    assert len(result.curve) == 5


def test_flop_subgame_run() -> None:
    result = service.run(service.FLOP, "CFR+", 30, ranges=("AA, 76s", "KQs, 99"))
    assert result.lp is None
    assert result.curve[-1].exploitability < result.curve[0].exploitability
    for row in result.strategy:
        assert sum(row.probabilities) == pytest.approx(1)


def test_lp_and_push_fold() -> None:
    assert service.lp_solve("kuhn").value == pytest.approx(-1 / 18)
    chart = service.push_fold(10)
    assert chart.labels[0][0] == "AA"
    assert chart.push[0][0] == pytest.approx(1)
    assert 0.5 < chart.push_share < 0.65
    assert 0.3 < chart.call_share < 0.45


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (("chess", "CFR+", 10), "unknown game"),
        (("kuhn", "magic", 10), "not available"),
        ((service.FLOP, "fictitious play", 10), "not available"),
        (("kuhn", "CFR+", 0), "between"),
    ],
)
def test_invalid_runs(arguments: tuple[str, str, int], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        service.run(*arguments)


def test_unknown_run_and_game() -> None:
    with pytest.raises(ValueError, match="no run"):
        service.strategy(-1)
    with pytest.raises(ValueError, match="programme"):
        service.lp_solve(service.FLOP)

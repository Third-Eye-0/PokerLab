"""Unit tests for the tournament service."""

import pytest

from pokerlab.services import icm_service as service


def test_equity_exact_and_sampled_agree() -> None:
    exact = service.equity([50, 30, 20], [50, 30, 20])
    assert exact.equity[0] == pytest.approx(38.392857142857)
    assert exact.standard_error == (0, 0, 0)
    assert exact.weitzman is not None
    assert sum(exact.chip_share) == pytest.approx(100)
    large = [100.0 + i for i in range(30)]
    sampled = service.equity(large, [50, 30, 20], samples=50_000)
    assert sampled.weitzman is None
    assert sum(sampled.equity) == pytest.approx(100)
    assert all(e > 0 for e in sampled.standard_error)
    assert sampled == service.equity(large, [50, 30, 20], samples=50_000)


def test_allin() -> None:
    report = service.allin([3000, 3000, 3000, 1000], [50, 30, 20], 0, 1)
    assert report.required > report.chip_required == pytest.approx(0.5)
    assert report.risk_premium == pytest.approx(report.required - 0.5)
    assert sum(report.equity_win) == pytest.approx(100)


@pytest.mark.parametrize(
    ("form", "seats", "decisions"),
    [(service.FORMATS[0], (0, 1), 2), (service.FORMATS[1], (0, 1, 2), 6)],
)
def test_push_fold(form: str, seats: tuple[int, ...], decisions: int) -> None:
    report = service.push_fold([10, 10, 10, 10], [50, 30, 20], form, seats)
    assert report.converged
    assert len(report.decisions) == decisions
    assert sum(report.values) == pytest.approx(100)
    assert report.labels[0][0] == "AA"


def test_invalid() -> None:
    with pytest.raises(ValueError, match="positive prize"):
        service.equity([1, 2], [])
    with pytest.raises(ValueError, match="samples"):
        service.equity([1.0] * 30, [1], samples=10)
    with pytest.raises(ValueError, match="format"):
        service.push_fold([10, 10], [1], "six-max", (0, 1))
    with pytest.raises(ValueError, match="seats"):
        service.push_fold([10, 10], [1], service.FORMATS[0], (0,))
    with pytest.raises(ValueError, match="limited"):
        service.allin([1.0] * 30, [1], 0, 1)

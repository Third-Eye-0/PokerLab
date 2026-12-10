"""Intervals against SciPy's independent implementations."""

import pytest
from hypothesis import given
from hypothesis import strategies as st
from scipy import stats

from pokerlab.probability.intervals import student_t, wald, wilson, within_true_se


@given(st.integers(1, 100_000).flatmap(lambda n: st.tuples(st.integers(0, n), st.just(n))))
def test_wilson_matches_scipy(case: tuple[int, int]) -> None:
    k, n = case
    truth = stats.binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")
    mine = wilson(k / n, n)
    assert mine.low == pytest.approx(truth.low, abs=1e-12)
    assert mine.high == pytest.approx(truth.high, abs=1e-12)


def test_wald_and_t() -> None:
    interval = wald(0.5, 0.1)
    assert interval.low == pytest.approx(0.5 - 0.1959963984540054)
    assert interval.width == pytest.approx(0.3919927969080108)
    truth = stats.t.interval(0.95, 31, loc=0.2, scale=0.01)
    mine = student_t(0.2, 0.01, 31)
    assert (mine.low, mine.high) == pytest.approx(truth)


def test_wald_collapses_without_variance_but_wilson_does_not() -> None:
    assert wald(0.0, 0.0).width == 0.0
    assert wilson(0.0, 20).high > 0.1


@pytest.mark.parametrize(("p", "n"), [(1.5, 10), (0.5, 0)])
def test_invalid(p: float, n: int) -> None:
    with pytest.raises(ValueError, match=r"."):
        wilson(p, n)


def test_within_true_se_uses_the_exact_value() -> None:
    # p = 0.2, n = 100: the true SE is 0.04.
    assert within_true_se(0.319, 0.2, 100)
    assert not within_true_se(0.321, 0.2, 100)
    assert not within_true_se(0.079, 0.2, 100)
    # A near-certain value: an estimate of exactly 1 is 1.0 true SE from 0.999 at n = 1000.
    assert within_true_se(1.0, 0.999, 1000)
    assert within_true_se(1.0, 1.0, 10)
    assert not within_true_se(0.99, 1.0, 10)


@pytest.mark.parametrize(("exact", "n"), [(1.2, 10), (0.5, 0)])
def test_within_true_se_rejects_bad_input(exact: float, n: int) -> None:
    with pytest.raises(ValueError, match=r"."):
        within_true_se(0.5, exact, n)

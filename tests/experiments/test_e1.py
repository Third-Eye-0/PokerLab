"""End-to-end smoke runs of E1.1-E1.3 in the reduced configuration, same code paths."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
from scipy import stats

from pokerlab.experiments.__main__ import main
from pokerlab.experiments.e1_mc import E1Config, convergence, exact_binomial_coverage
from pokerlab.experiments.e1_spots import BENCHMARK_SPOTS, SPOT_TYPES
from pokerlab.experiments.export import ExperimentOutput
from pokerlab.experiments.plotting_style import COLORWAY
from pokerlab.experiments.registry import EXPERIMENTS, select


def test_benchmark_set() -> None:
    assert len(BENCHMARK_SPOTS) == 50
    assert {s.kind for s in BENCHMARK_SPOTS} == set(SPOT_TYPES)
    assert len({s.label for s in BENCHMARK_SPOTS}) == 50
    for spot in BENCHMARK_SPOTS:
        built = spot.build()
        assert built.unknown >= 2
        assert (built.players > 2) == (spot.kind == "multiway")


@pytest.mark.parametrize(("p", "n"), [(0.5, 20), (0.97, 50), (0.001, 200)])
def test_exact_binomial_coverage_by_direct_sum(p: float, n: int) -> None:
    wald = wilson = 0.0
    for k in range(n + 1):
        mass = float(stats.binom.pmf(k, n, p))
        sample = np.array([1.0] * k + [0.0] * (n - k))
        half = stats.norm.ppf(0.975) * sample.std(ddof=1) / np.sqrt(n)
        wald += mass * (abs(sample.mean() - p) <= half + 1e-12)
        interval = stats.binomtest(k, n).proportion_ci(method="wilson")
        wilson += mass * (interval.low - 1e-12 <= p <= interval.high + 1e-12)
    result = exact_binomial_coverage(p, n)
    assert result["wald"] == pytest.approx(wald, abs=1e-9)
    assert result["wilson"] == pytest.approx(wilson, abs=1e-9)


def test_experiment_figures_carry_the_shared_style() -> None:
    output = ExperimentOutput("X", 1, {}, {}, {"f": go.Figure()}, {})
    layout = output.figures["f"].layout.template.layout
    assert tuple(layout.colorway) == COLORWAY
    assert layout.plot_bgcolor == "#FFFFFF"


def test_selection() -> None:
    assert [e.experiment_id for e in select(["e1"])] == ["E1.1", "E1.2", "E1.3"]
    assert [e.experiment_id for e in select(["E1.3", "e1.1"])] == ["E1.1", "E1.3"]
    assert len(select(["all"])) == len(EXPERIMENTS)
    with pytest.raises(ValueError, match="unknown experiment"):
        select(["E9"])


def test_acceptance_runs_are_within_three_true_standard_errors() -> None:
    """Acceptance: at least 99% of seeded runs, all 50 spots.

    N = 1,024 is the hardest point of the allowed range N >= 1,000. Sizes and seed root
    were fixed before the first run.
    """
    output = convergence(E1Config(convergence_ns=(1024, 4096), convergence_replicates=30))
    figure = output.summary["acceptance_3_true_se"]
    assert figure["spots"] == len(BENCHMARK_SPOTS) == 50
    assert figure["runs"] >= 20_000
    assert figure["rate"] >= 0.99


def test_experiments_run_end_to_end(tmp_path: Path) -> None:
    main(["E1", "--quick", "--output", str(tmp_path)])
    for experiment, figures in (
        ("E1.1", ["E1.1_convergence"]),
        ("E1.2", ["E1.2_coverage_by_n", "E1.2_coverage_by_spot"]),
        ("E1.3", ["E1.3_variance_reduction", "E1.3_efficiency"]),
    ):
        record = json.loads((tmp_path / "results" / f"{experiment}.json").read_text())
        assert record["seed"] == 20261205
        assert record["git_commit"]
        assert record["summary"]
        for name in figures:
            assert (tmp_path / "figures" / f"{name}.pdf").read_bytes().startswith(b"%PDF")
            assert "<svg" in (tmp_path / "figures" / f"{name}.svg").read_text()[:500]
    slopes = pd.read_csv(tmp_path / "results" / "E1.1_slopes.csv")
    plain = slopes.loc[slopes["method"] == "plain", "slope"].to_numpy(dtype=float)
    assert -0.65 < plain[0] < -0.35
    true_rates = pd.read_csv(tmp_path / "results" / "E1.1_within_3_true_se.csv")
    assert "qmc_single" in set(true_rates["method"])
    by_type = pd.read_csv(tmp_path / "results" / "E1.2_coverage_by_type.csv")
    quick_types = {BENCHMARK_SPOTS[i].kind for i in E1Config.quick().spots}
    assert quick_types | {"not near-certain", "all"} <= set(by_type["group"])
    assert set(by_type["interval"]) == {"wald", "wilson"}
    rates = pd.read_csv(tmp_path / "results" / "E1.1_within_3_estimated_se.csv")
    assert "qmc_single" not in set(rates["method"])
    by_spot = pd.read_csv(tmp_path / "results" / "E1.1_rmse_by_spot.csv")
    # 2c2d v AA (equity 0.001) is left out: at N = 256 it usually sees no win, SE = 0.
    ordinary = by_spot[~by_spot["spot"].str.startswith("2c2d")]
    assert ordinary.groupby("method")["within_3se"].mean().dropna().min() > 0.95
    covered = pd.read_csv(tmp_path / "results" / "E1.2_coverage_by_spot.csv")
    win = covered[covered["event"] == "win"]
    assert (abs(win["coverage"] - win["exact_coverage"]) < 0.08).all()  # 200 replicates
    table = pd.read_csv(tmp_path / "results" / "E1.3_by_spot.csv")
    assert set(table["method"]) >= {"plain", "qmc", "importance"}
    assert (table.loc[table["method"] == "plain", "efficiency_ratio"] == 1).all()

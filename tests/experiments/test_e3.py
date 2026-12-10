"""Smoke runs and exact checks of E3.2 and E3.3."""

import math
from pathlib import Path

import pandas as pd
import pytest

from pokerlab.experiments.__main__ import main
from pokerlab.experiments.e3_decision import (
    E3Config,
    abstraction_accuracy,
    indifference_equity,
    utility_reversals,
)


def test_log_threshold_by_hand() -> None:
    # Risk a quarter of wealth to win a half: e ln 1.5 + (1 - e) ln 0.75 = 0.
    expected = -math.log(0.75) / (math.log(1.5) - math.log(0.75))
    assert indifference_equity(0.25, 1.0, 2.0) == pytest.approx(expected, abs=1e-12)
    assert indifference_equity(1e-7, 1.0, 3.5) == pytest.approx(40 / 180, abs=1e-6)
    assert indifference_equity(0.5, 0.0, 3.5) == pytest.approx(40 / 180, abs=1e-12)


def test_reversal_experiment() -> None:
    output = utility_reversals(E3Config.quick())
    assert output.summary["consistency_gap_closed_form_vs_engine"] < 1e-9
    thresholds = output.tables["E3.3_thresholds"]
    assert (thresholds["indifference_equity"] >= thresholds["risk_neutral_equity"] - 1e-12).all()
    neutral = output.summary["risk_neutral_indifference_fold"]
    logged = list(output.summary["log_indifference_fold"].values())
    assert logged == sorted(logged)
    assert logged[0] > neutral


def test_abstraction_experiment() -> None:
    output = abstraction_accuracy(E3Config.quick())
    summary = {str(row["variant"]): row for row in output.summary["aggregate"]}
    assert summary["full"]["mean_abs_error_pct_pot"] == 0
    assert summary["1 buckets"]["mean_nodes"] < summary["full"]["mean_nodes"]


def test_runs_from_the_command_line(tmp_path: Path) -> None:
    main(["E3", "--quick", "--output", str(tmp_path)])
    assert (tmp_path / "figures" / "E3.2_abstraction.pdf").exists()
    assert len(pd.read_csv(tmp_path / "results" / "E3.3_thresholds.csv")) == 4 * 19

"""The machine-learning experiments at reduced size, and the real-data path."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pokerlab.experiments import e7_ml
from pokerlab.ml import real
from pokerlab.ml.writer import write_hands
from pokerlab.opponent.bots import STYLES, BoardPool, sample_player, simulate_matches

CONFIG = e7_ml.E7Config.quick()


def test_comparison() -> None:
    output = e7_ml.comparison(CONFIG)
    scores = output.tables["E7.1_scores"]
    assert set(scores["arm"]) == {
        "all players",
        "held-out players",
        "held-out players, never trained on",
    }
    truth = scores[scores["model"] == "true model"]
    assert np.all(truth["mean_abs_error"] < 1e-12)
    assert len(output.summary["recovery"]) == 2
    primary = output.summary["ece_reduction"][0]
    assert primary["cells"] == 12
    assert output.summary["real_data"]["status"] in ("run", "not run")
    assert len(output.figures) == 5


def test_ece_reduction_is_paired() -> None:
    rows = []
    for replicate, shift in enumerate((0.0, 0.1)):
        for model in ("gradient boosting", "neural network"):
            for variant, value in (("raw", 0.03 + shift), ("isotonic", 0.01 + shift)):
                rows.append(
                    {
                        "replicate": replicate,
                        "task": "bet",
                        "features": "public",
                        "model": model,
                        "variant": variant,
                        "arm": "all players",
                        "ece": value,
                    }
                )
    overall, cells = e7_ml.ece_reduction(pd.DataFrame(rows))
    assert overall["mean_reduction"][0] == pytest.approx(0.02)
    assert overall["half_width"][0] == pytest.approx(0, abs=1e-12)
    assert len(cells) == 2


def test_learning_curves() -> None:
    output = e7_ml.learning_curves(CONFIG)
    table = output.tables["E7.2_learning_curves"]
    assert set(table["hands_per_player"]) == set(CONFIG.hands_per_player)
    decisions = table.groupby("hands_per_player")["training_decisions"].mean()
    assert decisions.is_monotonic_increasing


def test_range_accuracy() -> None:
    output = e7_ml.range_scores(CONFIG)
    table = output.tables["E7.3_range_accuracy"]
    assert set(table["arm"]) == set(e7_ml.ARMS)
    gain = table[table["subset"] == "did not fold"].set_index("arm")["gain"]
    assert gain["uniform"] == 0
    assert gain["true parametric model"] > 0


def test_replicates_in_processes_match_those_in_turn() -> None:
    assert e7_ml.run_replicates(str, 3, 2) == e7_ml.run_replicates(str, 3, 1)


def test_real_data_path_on_written_files(tmp_path: Path) -> None:
    """The route real files take, exercised with simulated hands written as text."""
    rng = np.random.default_rng(9)
    models = {i: sample_player(STYLES[i % 4], rng) for i in range(6)}
    records = simulate_matches(models, list(models), 2500, BoardPool(9, 30), rng)
    path = tmp_path / "written.txt"
    path.write_text(write_hands(records, {i: f"SimBot{i}" for i in models}))
    loaded = real.load([path, path])
    assert len(loaded.hands) == len(records)
    assert not loaded.errors
    table = real.compare(loaded, 1)
    assert set(table["variant"]) == {"raw", "isotonic"}
    assert np.all(table["log_loss_low"] <= table["log_loss"])
    assert np.all(table["log_loss"] <= table["log_loss_high"])
    assert "equity" not in table.columns
    with pytest.raises(ValueError, match="at least"):
        real.compare(real.Loaded(loaded.hands[:10], (), ()), 1)

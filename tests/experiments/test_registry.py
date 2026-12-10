"""The experiment registry."""

import json
from pathlib import Path

import pytest

from pokerlab.experiments.registry import EXPERIMENTS, run_experiments, select

REPORT = Path(__file__).resolve().parents[2] / "report"
IDS = [f"E{i}.{j}" for i, n in enumerate((3, 3, 3, 5, 5, 3, 3), start=1) for j in range(1, n + 1)]


def test_every_experiment_is_registered() -> None:
    assert list(EXPERIMENTS) == IDS
    figures = [f for e in EXPERIMENTS.values() for f in e.figures]
    assert len(figures) == len(set(figures))
    for experiment in EXPERIMENTS.values():
        assert experiment.title
        assert experiment.figures
        assert all(f.startswith(f"{experiment.experiment_id}_") for f in experiment.figures)
        assert experiment.parameters()["seed"] == experiment.seed
        assert experiment.parameters(quick=True).keys() == experiment.parameters().keys()


def test_committed_outputs_match_the_registry() -> None:
    expected = {
        f"{name}.{suffix}"
        for e in EXPERIMENTS.values()
        for name in e.figures
        for suffix in ("pdf", "svg")
    }
    assert {p.name for p in (REPORT / "figures").glob("*.[ps][dv][fg]")} == expected
    for experiment in EXPERIMENTS.values():
        record = json.loads((REPORT / "results" / f"{experiment.experiment_id}.json").read_text())
        assert record["seed"] == experiment.seed
        declared = json.loads(json.dumps(experiment.parameters()))
        # Each record holds the part of the configuration the experiment uses, and may add
        # constants of its module.
        shared = declared.keys() & record["parameters"].keys()
        assert {k: record["parameters"][k] for k in shared} == {k: declared[k] for k in shared}
        assert len(record["git_commit"]) == 40
        assert record["git_dirty"] is False


def test_a_run_that_changes_its_figures_is_rejected(tmp_path: Path) -> None:
    from dataclasses import replace

    wrong = replace(EXPERIMENTS["E4.1"], figures=("E4.1_other",))
    with pytest.raises(RuntimeError, match="registered"):
        wrong.run(True)
    with pytest.raises(ValueError, match="unknown experiment"):
        select(["E9"])
    written = run_experiments(["E4.1"], tmp_path, quick=True)
    assert tmp_path / "figures" / "E4.1_ruin_accuracy.pdf" in written

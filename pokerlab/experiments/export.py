"""Saving experiment outputs: vector figures, raw tables and a provenance record."""

import json
import platform
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

from pokerlab.experiments.plotting_style import build_template

FIGURE_WIDTH: Final = 630
"""Pixels; the 16.6 cm text width of the report (A4 with 2.2 cm margins) at 96 dpi."""
FIGURE_HEIGHT: Final = 480
_ROOT: Final = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class GitState:
    """The current commit and whether the code differs from it."""

    commit: str
    dirty: bool


def git_state() -> GitState:
    """Current commit and whether the working tree differs from it."""

    def git(*arguments: str) -> str:
        done = subprocess.run(
            ["git", *arguments], cwd=_ROOT, capture_output=True, text=True, check=False
        )
        return done.stdout.strip() if done.returncode == 0 else ""

    commit = git("rev-parse", "HEAD")
    if not commit:
        return GitState("unknown", True)
    return GitState(
        commit, bool(git("status", "--porcelain", "--", "pokerlab", "pyproject.toml", "uv.lock"))
    )


@dataclass(frozen=True, eq=False)
class ExperimentOutput:
    """Everything one experiment produces. Figure and table names become file names."""

    experiment_id: str
    seed: int
    parameters: Mapping[str, Any]
    summary: Mapping[str, Any]
    figures: Mapping[str, go.Figure]
    tables: Mapping[str, pd.DataFrame]

    def __post_init__(self) -> None:
        """Give every figure the shared report style, however it will be displayed."""
        for figure in self.figures.values():
            figure.update_layout(
                template=build_template(),
                legend={
                    "orientation": "h",
                    "x": 0,
                    "xanchor": "left",
                    "y": -0.22,
                    "yanchor": "top",
                    "title": {"side": "top"},
                },
            )


def save(
    output: ExperimentOutput,
    directory: Path,
    state: GitState,
    seconds: float,
    formats: tuple[str, ...] = ("pdf", "svg"),
) -> list[Path]:
    """Write ``figures/*`` in ``formats``, ``results/*.csv`` and ``results/<id>.json``."""
    figures = directory / "figures"
    results = directory / "results"
    figures.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name, figure in output.figures.items():
        for suffix in formats:
            path = figures / f"{name}.{suffix}"
            pio.write_image(figure, path, width=FIGURE_WIDTH, height=FIGURE_HEIGHT)
            written.append(path)
    for name, table in output.tables.items():
        path = results / f"{name}.csv"
        table.to_csv(path, index=False, float_format="%.10g")
        written.append(path)
    record = {
        "experiment": output.experiment_id,
        "seed": output.seed,
        "parameters": dict(output.parameters),
        "git_commit": state.commit,
        "git_dirty": state.dirty,
        "run_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "runtime_seconds": round(seconds, 2),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "summary": dict(output.summary),
        "files": sorted(str(p.relative_to(directory)) for p in written),
    }
    path = results / f"{output.experiment_id}.json"
    path.write_text(json.dumps(record, indent=2) + "\n")
    return [*written, path]
